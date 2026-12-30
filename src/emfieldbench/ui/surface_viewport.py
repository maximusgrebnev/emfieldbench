"""CAD-grade Hybrid 3D + 2D orthographic viewport for solid 3D metallic surfaces.

Matches the visual language and interaction ergonomics of ``wire_editor.py``'s
Hybrid 3D+2D wire workbench while adding full 3D surface rendering:
- Multi-view modes: ``Hybrid 3D+2D`` (default), ``3D``, ``XY``, ``XZ``, ``YZ``, ``3D+3×2D``
- Adaptive 1-2-5 metric engineering net (3D floor/back-wall lattice & 2D grid + scale bar)
- Two-sided studio-shaded translucent faces with live Opacity (Alpha) slider (15%–100%)
- 4-tier CAD edge thickness hierarchy:
    0. Interior coplanar triangle mesh (ultra-thin, subtle)
    1. Sharp crease / fold / T-junction edges (medium)
    2. Open outer boundary / rim / slot contours (bold)
    3. Active RWG feed port edges (accent highlight + diamonds)
- Toggleable Display Layers (Solid, Mesh, Outline, Ports, Net, Ground) +
  per-part Structural Layers (e.g. Ground Plane, Radiating Layer, Upper/Parasitic,
  Feed Probes, Walls/Fins, 3D Shell/Reflector).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..formulation.surface_layers import (
    SurfaceLayerInfo,
    SurfaceVisualTopology,
    analyze_surface_topology,
)
from .theme import DARK_PALETTE, SODIUM_LAYER_COLORS

__all__ = [
    "SurfaceCanvas2D",
    "SurfaceCanvas3D",
    "SurfaceDisplayState",
    "SurfaceEditorViewport",
]


@dataclass
class SurfaceDisplayState:
    """Shared display & layer visibility settings across 3D and 2D panes."""

    show_solid: bool = True
    show_mesh: bool = True
    show_outline: bool = True
    show_ports: bool = True
    show_net: bool = True
    show_ground: bool = True
    alpha: float = 0.72
    explode: float = 0.0
    edge_weight: str = "normal"  # "fine" | "normal" | "bold"
    hidden_layers: set[str] = field(default_factory=set)

    @property
    def weight_scale(self) -> float:
        return {"fine": 0.72, "normal": 1.0, "bold": 1.38}.get(
            self.edge_weight, 1.0
        )


def _nice_grid_step(span_m: float) -> float:
    """Choose a clean 1-2-5 metric grid step so ~5–8 cells span the object."""
    raw = max(float(span_m), 1e-4) / 6.0
    exp = math.floor(math.log10(raw))
    base = 10.0 ** exp
    for mult in (1.0, 2.0, 5.0, 10.0):
        cand = mult * base
        if cand >= raw * 0.85:
            return cand
    return 10.0 * base


def _fmt_metric_len(val_m: float, *, ru: bool = False) -> str:
    """Compact metric formatting (mm / cm / m) matching wire_editor."""
    v = abs(float(val_m))
    if v < 0.01 - 1e-12:
        u = "мм" if ru else "mm"
        return f"{v * 1e3:g} {u}"
    if v < 0.1 - 1e-12:
        u = "мм" if ru else "mm"
        return f"{v * 1e3:g} {u}"
    if v < 1.0 - 1e-12:
        u = "см" if ru else "cm"
        return f"{v * 1e2:g} {u}"
    u = "м" if ru else "m"
    return f"{v:g} {u}"


def _shade_rgb(base: QColor, factor: float) -> tuple[int, int, int]:
    """Scale base RGB by studio shading factor, with subtle specular lift > 1."""
    r = base.red()
    g = base.green()
    b = base.blue()
    if factor <= 1.0:
        return (
            max(0, min(255, int(round(r * factor)))),
            max(0, min(255, int(round(g * factor)))),
            max(0, min(255, int(round(b * factor)))),
        )
    lift = min(factor - 1.0, 0.35)
    return (
        max(0, min(255, int(round(r + (255 - r) * lift)))),
        max(0, min(255, int(round(g + (255 - g) * lift)))),
        max(0, min(255, int(round(b + (255 - b) * lift)))),
    )


def _layer_palette_colors(
    topo: SurfaceVisualTopology, *, is_dark: bool, instrument_mode: bool = False
) -> list[QColor]:
    if instrument_mode:
        return [
            QColor(SODIUM_LAYER_COLORS.get(lyr.key, "#F5A623"))
            for lyr in topo.layers
        ]
    return [
        QColor(lyr.color_dark if is_dark else lyr.color_light)
        for lyr in topo.layers
    ]


def _layer_explode_dz(
    topo: SurfaceVisualTopology, explode: float
) -> np.ndarray:
    """Compute per-layer vertical Z offsets (metres) for exploded view."""
    n_l = len(topo.layers)
    exp = max(0.0, min(1.0, float(explode or 0.0)))
    if exp <= 0.0 or n_l <= 1 or len(topo.verts) == 0:
        return np.zeros((n_l,), dtype=np.float64)
    span_max = max(
        float((topo.verts.max(axis=0) - topo.verts.min(axis=0)).max()), 1e-4
    )
    z_means = [float(lyr.z_mean_m) for lyr in topo.layers]
    z_order = np.argsort(z_means)
    dz = np.zeros((n_l,), dtype=np.float64)
    for pos, idx in enumerate(z_order):
        rank = float(pos) / max(n_l - 1, 1)
        dz[int(idx)] = exp * 0.25 * span_max * rank
    return dz


def _visible_tri_mask(
    topo: SurfaceVisualTopology, hidden_layers: set[str]
) -> np.ndarray:
    n_t = len(topo.tris)
    if n_t == 0:
        return np.zeros((0,), dtype=bool)
    if not hidden_layers:
        return np.ones((n_t,), dtype=bool)
    vis_lids = {
        idx
        for idx, lyr in enumerate(topo.layers)
        if lyr.key not in hidden_layers
    }
    if len(vis_lids) == len(topo.layers):
        return np.ones((n_t,), dtype=bool)
    if not vis_lids:
        return np.zeros((n_t,), dtype=bool)
    return np.isin(topo.tri_layer_ids, list(vis_lids))


def _visible_edge_mask(
    topo: SurfaceVisualTopology, tri_vis: np.ndarray
) -> np.ndarray:
    if len(topo.edge_verts) == 0:
        return np.zeros((0,), dtype=bool)
    if tri_vis.all():
        return np.ones((len(topo.edge_verts),), dtype=bool)
    t0 = topo.edge_tris[:, 0]
    t1 = topo.edge_tris[:, 1]
    v0 = np.where(t0 >= 0, tri_vis[np.maximum(t0, 0)], False)
    v1 = np.where(t1 >= 0, tri_vis[np.maximum(t1, 0)], False)
    return v0 | v1


def _paint_surface_geometry(
    p: QPainter,
    topo: SurfaceVisualTopology,
    state: SurfaceDisplayState,
    sx: np.ndarray,
    sy: np.ndarray,
    depth: np.ndarray,
    *,
    eye_vec: np.ndarray,
    is_dark: bool,
    pal: dict[str, Any],
    layer_screen_deltas: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> None:
    """Shared high-speed CAD renderer for shaded faces, 4-tier edges, and ports."""
    n_t = len(topo.tris)
    if n_t == 0:
        return
    tri_vis = _visible_tri_mask(topo, state.hidden_layers)
    if not tri_vis.any():
        return

    has_exp = layer_screen_deltas is not None
    if has_exp:
        dsx_l, dsy_l, dd_l = layer_screen_deltas
    else:
        n_l = max(len(topo.layers), 1)
        dsx_l = np.zeros((n_l,), dtype=np.float64)
        dsy_l = np.zeros((n_l,), dtype=np.float64)
        dd_l = np.zeros((n_l,), dtype=np.float64)

    # 1. Shaded translucent surface triangles (Painter's algorithm back-to-front)
    if state.show_solid:
        vis_idx = np.flatnonzero(tri_vis)
        tris_v = topo.tris[vis_idx]
        tri_d = (depth[tris_v[:, 0]] + depth[tris_v[:, 1]] + depth[tris_v[:, 2]]) / 3.0
        if has_exp:
            tri_d = tri_d + dd_l[topo.tri_layer_ids[vis_idx]]
        order = vis_idx[np.argsort(tri_d, kind="mergesort")]

        # Two-sided studio key + rim fill lighting in world space
        key_l = np.array([0.46, -0.52, 0.72], dtype=np.float64)
        fill_l = np.array([-0.62, 0.50, -0.60], dtype=np.float64)
        norms = topo.tri_normals[order]
        # Flip normals toward eye so two-sided metallic sheets light naturally
        eye_dot = norms @ eye_vec
        sign_e = np.where(eye_dot >= 0.0, 1.0, -1.0)
        n_eff = norms * sign_e[:, None]
        nd_key = np.clip(n_eff @ key_l, 0.0, 1.0)
        nd_fill = np.clip(n_eff @ fill_l, 0.0, 1.0)
        nd_eye = np.abs(eye_dot)
        # Ambient + diffuse + subtle view-aligned sheen
        shade = 0.36 + 0.54 * nd_key + 0.16 * nd_fill + 0.16 * (nd_eye ** 2)

        inst = bool(pal.get("instrument_mode", False))
        layer_cols = _layer_palette_colors(
            topo, is_dark=is_dark, instrument_mode=inst
        )
        alpha_i = max(24, min(255, int(round(255.0 * state.alpha))))
        lids = topo.tri_layer_ids[order]
        tris_ord = topo.tris[order]

        p.setPen(Qt.PenStyle.NoPen)
        # Quantize shading into 24 steps per layer to reuse QBrush objects
        brush_cache: dict[tuple[int, int], QBrush] = {}
        sx_t = sx[tris_ord]
        sy_t = sy[tris_ord]
        if has_exp:
            sx_t = sx_t + dsx_l[lids, None]
            sy_t = sy_t + dsy_l[lids, None]
        for k in range(len(order)):
            lid = int(lids[k])
            qbin = int(round(float(shade[k]) * 20.0))
            ckey = (lid, qbin)
            br = brush_cache.get(ckey)
            if br is None:
                r, g, b = _shade_rgb(layer_cols[lid], qbin / 20.0)
                br = QBrush(QColor(r, g, b, alpha_i))
                brush_cache[ckey] = br
            p.setBrush(br)
            poly = QPolygonF((
                QPointF(float(sx_t[k, 0]), float(sy_t[k, 0])),
                QPointF(float(sx_t[k, 1]), float(sy_t[k, 1])),
                QPointF(float(sx_t[k, 2]), float(sy_t[k, 2])),
            ))
            p.drawPolygon(poly)

    # 2. Variable-thickness 4-tier CAD edge hierarchy (batched QLineF draws!)
    e_vis = _visible_edge_mask(topo, tri_vis)
    w_sc = state.weight_scale
    d_mid = float(np.median(depth)) if depth.size else 0.0
    if has_exp and dd_l.size > 0:
        d_mid += 0.5 * float(dd_l.max() + dd_l.min())

    def _draw_edge_tier(
        tier_code: int,
        base_col: QColor,
        lw: float,
        alpha_front: int,
        alpha_back: int,
    ) -> None:
        idx = np.flatnonzero(e_vis & (topo.edge_tiers == tier_code))
        if idx.size == 0:
            return
        ev = topo.edge_verts[idx]
        x0 = sx[ev[:, 0]]
        y0 = sy[ev[:, 0]]
        x1 = sx[ev[:, 1]]
        y1 = sy[ev[:, 1]]
        ed = 0.5 * (depth[ev[:, 0]] + depth[ev[:, 1]])
        front_lines: list[QLineF] = []
        back_lines: list[QLineF] = []
        if has_exp:
            et = topo.edge_tris[idx]
            for k in range(idx.size):
                t0_i, t1_i = int(et[k, 0]), int(et[k, 1])
                l0 = (
                    int(topo.tri_layer_ids[t0_i])
                    if (t0_i >= 0 and tri_vis[t0_i])
                    else -1
                )
                l1 = (
                    int(topo.tri_layer_ids[t1_i])
                    if (t1_i >= 0 and tri_vis[t1_i])
                    else -1
                )
                lids_e = (l0,) if (l1 < 0 or l1 == l0) else ((l1,) if l0 < 0 else (l0, l1))
                for lid_e in lids_e:
                    if lid_e < 0:
                        continue
                    dx_e = float(dsx_l[lid_e])
                    dy_e = float(dsy_l[lid_e])
                    ln = QLineF(
                        float(x0[k]) + dx_e,
                        float(y0[k]) + dy_e,
                        float(x1[k]) + dx_e,
                        float(y1[k]) + dy_e,
                    )
                    if float(ed[k]) + float(dd_l[lid_e]) >= d_mid:
                        front_lines.append(ln)
                    else:
                        back_lines.append(ln)
        else:
            for k in range(idx.size):
                ln = QLineF(float(x0[k]), float(y0[k]), float(x1[k]), float(y1[k]))
                if ed[k] >= d_mid:
                    front_lines.append(ln)
                else:
                    back_lines.append(ln)
        if back_lines:
            cb = QColor(base_col)
            cb.setAlpha(alpha_back)
            pen_b = QPen(cb, lw)
            pen_b.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen_b)
            p.drawLines(back_lines)
        if front_lines:
            cf = QColor(base_col)
            cf.setAlpha(alpha_front)
            pen_f = QPen(cf, lw)
            pen_f.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen_f)
            p.drawLines(front_lines)

    inst = bool(pal.get("instrument_mode", False))

    # Tier 0: Interior coplanar triangle mesh (very thin & subtle)
    if state.show_mesh:
        mesh_col = QColor(
            "#FFD89B" if inst else ("#DCE8FF" if is_dark else "#1B3352")
        )
        a_f = 78 if state.show_solid else 135
        a_b = 42 if state.show_solid else 78
        _draw_edge_tier(0, mesh_col, 0.65 * w_sc, a_f, a_b)

    # Tier 1: Sharp creases / 90° corners / T-junction joins (medium crisp)
    if state.show_outline:
        crease_col = QColor(
            "#FFE7B8" if inst else ("#E6F0FF" if is_dark else "#102845")
        )
        _draw_edge_tier(1, crease_col, 1.40 * w_sc, 220, 130)

        # Tier 2: Open outer boundaries / silhouette rims / slot edges (bold crisp)
        bnd_col = QColor(
            "#FFF3D6" if inst else ("#F5F9FF" if is_dark else "#0B1E38")
        )
        _draw_edge_tier(2, bnd_col, 1.95 * w_sc, 245, 165)

    # Tier 3: Active RWG feed port edges + diamonds
    if state.show_ports:
        feed_col = QColor(
            str(pal.get("err_color", "#FF453A"))
            if is_dark
            else "#E03131"
        )
        _draw_edge_tier(3, feed_col, 2.55 * w_sc, 255, 210)
        if topo.feed_points:
            # Draw diamonds at visible feed edges
            ev_f = topo.feed_edge_verts
            f_vis_idx = np.flatnonzero(e_vis & (topo.edge_tiers == 3))
            if f_vis_idx.size > 0:
                ev_show = topo.edge_verts[f_vis_idx]
                mx = 0.5 * (sx[ev_show[:, 0]] + sx[ev_show[:, 1]])
                my = 0.5 * (sy[ev_show[:, 0]] + sy[ev_show[:, 1]])
                if has_exp:
                    ft0 = topo.edge_tris[f_vis_idx, 0]
                    flids = topo.tri_layer_ids[np.maximum(ft0, 0)]
                    mx = mx + dsx_l[flids]
                    my = my + dsy_l[flids]
            elif len(ev_f) > 0:
                mx = 0.5 * (sx[ev_f[:, 0]] + sx[ev_f[:, 1]])
                my = 0.5 * (sy[ev_f[:, 0]] + sy[ev_f[:, 1]])
            else:
                mx = np.empty(0)
                my = np.empty(0)
            p.setPen(QPen(QColor("#FFF0A8" if inst else "#FFFFFF"), 1.3))
            p.setBrush(QBrush(feed_col))
            r_f = 4.2 if len(mx) <= 20 else 3.4
            for k in range(len(mx)):
                cx_f, cy_f = float(mx[k]), float(my[k])
                diamond = QPolygonF((
                    QPointF(cx_f, cy_f - r_f),
                    QPointF(cx_f + r_f, cy_f),
                    QPointF(cx_f, cy_f + r_f),
                    QPointF(cx_f - r_f, cy_f),
                ))
                p.drawPolygon(diamond)


class SurfaceCanvas3D(QWidget):
    """Interactive 3D CAD surface canvas (orbit, Shift-pan, zoom, net, alpha, layers)."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        state: SurfaceDisplayState | None = None,
        palette: dict[str, Any] | None = None,
        lang: str = "en",
    ) -> None:
        super().__init__(parent)
        self._state = state or SurfaceDisplayState()
        self._pal = palette or DARK_PALETTE
        self._lang = lang
        self._ru = lang == "ru"
        self._topo: SurfaceVisualTopology | None = None
        self._ground_mode: str = "free"
        self._info_text: str = ""
        self._error_text: str = ""

        self._az_deg: float = 38.0
        self._el_deg: float = 26.0
        self._zoom: float = 1.0
        self._pan_u: float = 0.0
        self._pan_v: float = 0.0
        self._drag_pos: QPointF | None = None
        self._drag_pan: bool = False

        self.setMinimumSize(280, 240)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self.update()

    def set_lang(self, lang: str) -> None:
        self._lang = "ru" if lang == "ru" else "en"
        self._ru = self._lang == "ru"
        self.update()

    def set_topology(
        self,
        topo: SurfaceVisualTopology | None,
        *,
        ground_mode: str = "free",
        info_text: str = "",
        error_text: str = "",
    ) -> None:
        self._topo = topo
        self._ground_mode = str(ground_mode or "free")
        self._info_text = str(info_text or "")
        self._error_text = str(error_text or "")
        self.update()

    def reset_view(self) -> None:
        self._az_deg = 38.0
        self._el_deg = 26.0
        self._zoom = 1.0
        self._pan_u = 0.0
        self._pan_v = 0.0
        self.update()

    def _basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        az = math.radians(self._az_deg)
        el = math.radians(self._el_deg)
        ca, sa = math.cos(az), math.sin(az)
        ce, se = math.cos(el), math.sin(el)
        eye = np.array([ce * ca, ce * sa, se], dtype=np.float64)
        right = np.array([-sa, ca, 0.0], dtype=np.float64)
        up = np.cross(eye, right)
        return right, up, eye

    # -- mouse interaction -------------------------------------------------

    def mousePressEvent(self, event) -> None:  # noqa: N802
        btn = event.button()
        if btn in (
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.RightButton,
        ):
            self._drag_pos = event.position()
            is_shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self._drag_pan = is_shift or btn != Qt.MouseButton.LeftButton
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_pos is not None:
            pos = event.position()
            dx = float(pos.x() - self._drag_pos.x())
            dy = float(pos.y() - self._drag_pos.y())
            self._drag_pos = pos
            if self._drag_pan:
                self._pan_u += dx
                self._pan_v += dy
            else:
                self._az_deg = (self._az_deg - dx * 0.62) % 360.0
                self._el_deg = max(-89.0, min(89.0, self._el_deg + dy * 0.52))
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._drag_pos is not None:
            self._drag_pos = None
            self._drag_pan = False
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        self.reset_view()
        event.accept()

    def wheelEvent(self, event) -> None:  # noqa: N802
        px = event.pixelDelta().y()
        ang = event.angleDelta().y()
        if px != 0:
            delta_log = float(px) * 0.0014
        elif ang != 0:
            delta_log = float(ang) * 0.00042
        else:
            return
        delta_log = max(-0.16, min(0.16, delta_log))
        self._zoom = max(0.22, min(10.0, self._zoom * math.exp(delta_log)))
        self.update()
        event.accept()

    # -- painting ----------------------------------------------------------

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pal = self._pal
        is_dark = bool(pal.get("is_dark", True))

        bg = QColor(
            pal.get("bg")
            or pal.get("plot_bg")
            or pal.get("vp_bg")
            or ("#14171F" if is_dark else "#FFFFFF")
        )
        border = QColor(pal.get("border", "#2D3240" if is_dark else "#D6DBE4"))
        text_col = QColor(pal.get("text", "#ECEFF5" if is_dark else "#1D2433"))
        muted_col = QColor(pal.get("muted", "#98A1B3" if is_dark else "#5E687B"))
        inst = bool(pal.get("instrument_mode", False))
        if inst:
            pill_bg = QColor(17, 10, 2, 225)
            err_bg = QColor(68, 22, 4, 230)
            err_col = QColor(str(pal.get("err_color", "#FF5714")))
        else:
            pill_bg = (
                QColor(20, 23, 31, 210)
                if is_dark
                else QColor(246, 248, 252, 230)
            )
            err_bg = QColor(72, 22, 24, 225) if is_dark else QColor(255, 236, 236, 235)
            err_col = QColor("#FF6B6B" if is_dark else "#C92A2A")

        w_px, h_px = float(self.width()), float(self.height())
        frame_r = QRectF(0.5, 0.5, w_px - 1.0, h_px - 1.0)
        p.setPen(QPen(border, 1.0))
        p.setBrush(QBrush(bg))
        p.drawRoundedRect(frame_r, 8.0, 8.0)

        clip_path = QPainterPath()
        clip_path.addRoundedRect(frame_r.adjusted(1.0, 1.0, -1.0, -1.0), 10.0, 10.0)
        p.setClipPath(clip_path)

        topo = self._topo
        if topo is None or len(topo.verts) == 0:
            p.setPen(err_col if self._error_text else muted_col)
            p.drawText(
                frame_r.adjusted(20.0, 20.0, -20.0, -20.0),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self._error_text
                or (
                    "Настройте параметры для предпросмотра"
                    if self._ru
                    else "Adjust parameters to preview 3D geometry"
                ),
            )
            p.end()
            return

        verts = topo.verts
        layer_dz = _layer_explode_dz(topo, self._state.explode)
        max_dz = float(layer_dz.max()) if layer_dz.size else 0.0
        vmin = verts.min(axis=0).copy()
        vmax = verts.max(axis=0).copy()
        vmax[2] += max_dz
        span_raw = max(float((vmax - vmin).max()), 1e-4)
        has_ground = self._ground_mode in ("perfect", "real")
        z_lo_frame = (
            min(float(vmin[2]), 0.0)
            if (has_ground and -0.1 <= float(vmin[2]) <= 3.0 * span_raw)
            else float(vmin[2])
        )
        center = np.array(
            [
                0.5 * (vmin[0] + vmax[0]),
                0.5 * (vmin[1] + vmax[1]),
                0.5 * (z_lo_frame + vmax[2]),
            ],
            dtype=np.float64,
        )

        right, up, eye = self._basis()
        rel = verts - center
        u_all = rel @ right
        v_all = rel @ up
        d_all = rel @ eye

        u_min, u_max = float(u_all.min()), float(u_all.max())
        v_min, v_max = float(v_all.min()), float(v_all.max())
        if max_dz > 0.0:
            du_top = max_dz * float(right[2])
            dv_top = max_dz * float(up[2])
            u_min = min(u_min, u_min + du_top)
            u_max = max(u_max, u_max + du_top)
            v_min = min(v_min, v_min + dv_top)
            v_max = max(v_max, v_max + dv_top)
        if has_ground and z_lo_frame == 0.0:
            g0 = np.array([center[0], center[1], 0.0]) - center
            u_min = min(u_min, float(g0 @ right))
            u_max = max(u_max, float(g0 @ right))
            v_min = min(v_min, float(g0 @ up))
            v_max = max(v_max, float(g0 @ up))

        u_span = max(u_max - u_min, 1e-4)
        v_span = max(v_max - v_min, 1e-4)
        u_mid = 0.5 * (u_min + u_max)
        v_mid = 0.5 * (v_min + v_max)

        pad_x = 38.0
        pad_top = 46.0
        pad_bot = 30.0
        avail_w = max(40.0, w_px - 2.0 * pad_x)
        avail_h = max(40.0, h_px - pad_top - pad_bot)
        base_scale = min(avail_w / u_span, avail_h / v_span) * 0.80
        scale = base_scale * self._zoom
        scr_cx = w_px * 0.5 + self._pan_u
        scr_cy = pad_top + avail_h * 0.5 + self._pan_v

        def _proj_pt(pt: tuple[float, float, float]) -> QPointF:
            dx = pt[0] - center[0]
            dy = pt[1] - center[1]
            dz = pt[2] - center[2]
            u = dx * right[0] + dy * right[1] + dz * right[2]
            v_c = dx * up[0] + dy * up[1] + dz * up[2]
            return QPointF(scr_cx + (u - u_mid) * scale, scr_cy - (v_c - v_mid) * scale)

        # 1. Adaptive 3D coordinate net box (floor + subtle camera-aware back walls + lattice dots)
        step_m = _nice_grid_step(span_raw)
        if self._state.show_net:
            def _ticks(lo: float, hi: float, pad: int = 1) -> list[float]:
                k0 = int(math.floor(lo / step_m)) - pad
                k1 = int(math.ceil(hi / step_m)) + pad
                if k1 - k0 < 2:
                    mid = (k0 + k1) // 2
                    k0, k1 = mid - 1, mid + 1
                # Cap grid lines so extreme aspect ratios stay crisp
                while k1 - k0 > 12:
                    k0 += 1
                    k1 -= 1
                return [k * step_m for k in range(k0, k1 + 1)]

            gx = _ticks(float(vmin[0]), float(vmax[0]), pad=1)
            gy = _ticks(float(vmin[1]), float(vmax[1]), pad=1)
            has_z = (float(vmax[2]) - float(vmin[2])) > 0.05 * step_m
            gz = (
                _ticks(float(vmin[2]), float(vmax[2]), pad=1)
                if has_z
                else [
                    math.floor(float(vmin[2]) / step_m) * step_m,
                    math.floor(float(vmin[2]) / step_m) * step_m + step_m,
                ]
            )
            x_back = gx[0] if eye[0] >= 0.0 else gx[-1]
            y_back = gy[0] if eye[1] >= 0.0 else gy[-1]
            z_back = gz[0] if eye[2] >= 0.0 else gz[-1]

            gcol_xy = QColor(pal.get("grid", "#2A3040" if is_dark else "#DCE2EC"))
            gcol_xy.setAlpha(175 if is_dark else 195)
            p.setPen(QPen(gcol_xy, 0.85))
            floor_lines: list[QLineF] = []
            for xv in gx:
                floor_lines.append(
                    QLineF(_proj_pt((xv, gy[0], z_back)), _proj_pt((xv, gy[-1], z_back)))
                )
            for yv in gy:
                floor_lines.append(
                    QLineF(_proj_pt((gx[0], yv, z_back)), _proj_pt((gx[-1], yv, z_back)))
                )
            p.drawLines(floor_lines)

            gcol_wall = QColor(pal.get("grid", "#2A3040" if is_dark else "#DCE2EC"))
            gcol_wall.setAlpha(95 if has_z else 58)
            p.setPen(QPen(gcol_wall, 0.72))
            wall_lines: list[QLineF] = []
            for xv in gx:
                wall_lines.append(
                    QLineF(_proj_pt((xv, y_back, gz[0])), _proj_pt((xv, y_back, gz[-1])))
                )
            for zv in gz:
                wall_lines.append(
                    QLineF(_proj_pt((gx[0], y_back, zv)), _proj_pt((gx[-1], y_back, zv)))
                )
            for yv in gy:
                wall_lines.append(
                    QLineF(_proj_pt((x_back, yv, gz[0])), _proj_pt((x_back, yv, gz[-1])))
                )
            for zv in gz:
                wall_lines.append(
                    QLineF(_proj_pt((x_back, gy[0], zv)), _proj_pt((x_back, gy[-1], zv)))
                )
            p.drawLines(wall_lines)

            dot_col = QColor(pal.get("grid_major", "#3E475C" if is_dark else "#BCC5D6"))
            dot_col.setAlpha(160 if is_dark else 185)
            p.setPen(QPen(dot_col, 2.2))
            for xv in gx:
                for yv in gy:
                    p.drawPoint(_proj_pt((xv, yv, z_back)))

        # 2. Translucent z = 0 ground sheet when ground active
        if has_ground and self._state.show_ground:
            if inst:
                if self._ground_mode == "real":
                    g_fill = QColor(156, 98, 28, 42)
                    g_edge = QColor("#9E631B")
                else:
                    g_fill = QColor(196, 128, 36, 36)
                    g_edge = QColor("#B87822")
            elif self._ground_mode == "real":
                g_fill = QColor(168, 128, 88, 36 if is_dark else 42)
                g_edge = QColor("#B88B5A" if is_dark else "#8C633B")
            else:
                g_fill = QColor(78, 152, 200, 32 if is_dark else 38)
                g_edge = QColor("#5FA8D3" if is_dark else "#366D8F")
            half_g = max(0.75 * span_raw, step_m * 1.5)
            corners = [
                _proj_pt((center[0] - half_g, center[1] - half_g, 0.0)),
                _proj_pt((center[0] + half_g, center[1] - half_g, 0.0)),
                _proj_pt((center[0] + half_g, center[1] + half_g, 0.0)),
                _proj_pt((center[0] - half_g, center[1] + half_g, 0.0)),
            ]
            p.setBrush(QBrush(g_fill))
            p.setPen(QPen(g_edge, 1.1, Qt.PenStyle.DashLine))
            p.drawPolygon(QPolygonF(corners))
            if float(vmin[2]) > 1e-4:
                p.setPen(QPen(QColor("#F59F00"), 1.3, Qt.PenStyle.DashLine))
                p.drawLine(
                    _proj_pt((center[0], center[1], float(vmin[2]))),
                    _proj_pt((center[0], center[1], 0.0)),
                )

        # 3. Color-coded world axes at origin (subtle behind geometry)
        ax_len = max(0.28 * span_raw, step_m * 0.8)
        o_pt = _proj_pt((0.0, 0.0, 0.0))
        ax_font = QFont(self.font())
        ax_font.setPointSizeF(8.2)
        p.setFont(ax_font)
        ax_specs = (
            (
                ((ax_len, 0.0, 0.0), "#FF7722", "+X"),
                ((0.0, ax_len, 0.0), "#FFCC33", "+Y"),
                ((0.0, 0.0, ax_len), "#FFF0A8", "+Z"),
            )
            if inst
            else (
                ((ax_len, 0.0, 0.0), "#FF5A5F", "+X"),
                ((0.0, ax_len, 0.0), "#30D158", "+Y"),
                ((0.0, 0.0, ax_len), "#5E9EFF", "+Z"),
            )
        )
        for vec, col, name in ax_specs:
            ep = _proj_pt(vec)
            c_ax = QColor(col)
            c_ax.setAlpha(185)
            p.setPen(QPen(c_ax, 1.4))
            p.drawLine(o_pt, ep)
            p.drawText(QPointF(ep.x() + 3.0, ep.y() + 3.0), name)

        # 4. Shaded translucent 3D surface + 4-tier CAD edges + feed ports
        sx = scr_cx + (u_all - u_mid) * scale
        sy = scr_cy - (v_all - v_mid) * scale
        exp_deltas = (
            (
                layer_dz * float(right[2]) * scale,
                -layer_dz * float(up[2]) * scale,
                layer_dz * float(eye[2]),
            )
            if max_dz > 0.0
            else None
        )
        _paint_surface_geometry(
            p,
            topo,
            self._state,
            sx,
            sy,
            d_all,
            eye_vec=eye,
            is_dark=is_dark,
            pal=pal,
            layer_screen_deltas=exp_deltas,
        )

        # 5. Bottom-left rotating 3D axis triad
        ox, oy = 34.0, h_px - 30.0
        tri_len = 20.0
        tri_font = QFont(self.font())
        tri_font.setPointSize(9)
        tri_font.setBold(True)
        p.setFont(tri_font)
        triad = (
            [
                (np.array([1.0, 0.0, 0.0]), "X", QColor("#FF7722")),
                (np.array([0.0, 1.0, 0.0]), "Y", QColor("#FFCC33")),
                (np.array([0.0, 0.0, 1.0]), "Z", QColor("#FFF0A8")),
            ]
            if inst
            else [
                (np.array([1.0, 0.0, 0.0]), "X", QColor("#FF5C5C")),
                (np.array([0.0, 1.0, 0.0]), "Y", QColor("#34C759")),
                (np.array([0.0, 0.0, 1.0]), "Z", QColor("#3B82F6")),
            ]
        )
        t_proj = sorted(
            ((float(v @ eye), float(v @ right), float(v @ up), lbl, col) for v, lbl, col in triad),
            key=lambda item: item[0],
        )
        for _d, u_t, v_t, lbl, col in t_proj:
            ex = ox + u_t * tri_len
            ey = oy - v_t * tri_len
            if math.hypot(ex - ox, ey - oy) < 2.0:
                continue
            p.setPen(QPen(col, 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(ox, oy), QPointF(ex, ey))
            p.drawText(
                QPointF(ox + u_t * (tri_len + 8.5) - 4.0, oy - v_t * (tri_len + 8.5) + 3.5),
                lbl,
            )

        # 6. Top-left CAD status caption + compact info pill
        cap_font = QFont(self.font())
        cap_font.setPointSizeF(9.5)
        p.setFont(cap_font)
        p.setPen(muted_col)
        net_s = (
            f" · {'сетка' if self._ru else 'net'} {_fmt_metric_len(step_m, ru=self._ru)}"
            if self._state.show_net
            else ""
        )
        alpha_s = (
            f" · α {int(round(self._state.alpha * 100))}%"
            if self._state.show_solid
            else ""
        )
        exp_s = (
            f" · {'разн.' if self._ru else 'explode'} {int(round(self._state.explode * 100))}%"
            if max_dz > 0.0
            else ""
        )
        hint = (
            "3D (вращ · Shift=сдвиг · 2×=сброс)"
            if self._ru
            else "3D (orbit · Shift=pan · 2×=reset)"
        )
        cap_txt = QFontMetrics(cap_font).elidedText(
            hint + net_s + alpha_s + exp_s,
            Qt.TextElideMode.ElideRight,
            max(40, int(w_px - 20)),
        )
        p.drawText(10, 17, cap_txt)

        if self._info_text:
            hud_font = QFont(self.font())
            hud_font.setPointSize(9)
            p.setFont(hud_font)
            fm = QFontMetrics(hud_font)
            txt = fm.elidedText(
                self._info_text, Qt.TextElideMode.ElideRight, int(w_px - 28)
            )
            tw = fm.horizontalAdvance(txt)
            th = fm.height()
            pill = QRectF(10.0, 24.0, tw + 14.0, th + 6.0)
            p.setPen(QPen(border, 1.0))
            p.setBrush(QBrush(pill_bg))
            p.drawRoundedRect(pill, 5.0, 5.0)
            p.setPen(text_col)
            p.drawText(pill, Qt.AlignmentFlag.AlignCenter, txt)

        if self._error_text:
            err_font = QFont(self.font())
            err_font.setPointSize(10)
            p.setFont(err_font)
            fm = QFontMetrics(err_font)
            etxt = fm.elidedText(
                self._error_text, Qt.TextElideMode.ElideRight, int(w_px - 90)
            )
            ew = fm.horizontalAdvance(etxt)
            eh = fm.height()
            epill = QRectF(w_px - ew - 24.0, h_px - eh - 18.0, ew + 14.0, eh + 8.0)
            p.setPen(QPen(err_col, 1.0))
            p.setBrush(QBrush(err_bg))
            p.drawRoundedRect(epill, 6.0, 6.0)
            p.setPen(err_col)
            p.drawText(epill, Qt.AlignmentFlag.AlignCenter, etxt)

        p.end()


class SurfaceCanvas2D(QWidget):
    """Orthographic 2D CAD projection (XY / XZ / YZ) with metric net, alpha, layers & scale bar."""

    _PLANES: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, str]] = {
        "xy": (
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            "XY (X/Y)",
        ),
        "xz": (
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([0.0, -1.0, 0.0]),
            "XZ (X/Z)",
        ),
        "yz": (
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([1.0, 0.0, 0.0]),
            "YZ (Y/Z)",
        ),
    }

    def __init__(
        self,
        plane: str,
        parent: QWidget | None = None,
        *,
        state: SurfaceDisplayState | None = None,
        palette: dict[str, Any] | None = None,
        lang: str = "en",
    ) -> None:
        super().__init__(parent)
        self.plane = plane if plane in self._PLANES else "xy"
        self._state = state or SurfaceDisplayState()
        self._pal = palette or DARK_PALETTE
        self._lang = lang
        self._ru = lang == "ru"
        self._topo: SurfaceVisualTopology | None = None
        self._ground_mode: str = "free"

        self._zoom: float = 1.0
        self._pan_u: float = 0.0
        self._pan_v: float = 0.0
        self._drag_pos: QPointF | None = None

        self.setMinimumSize(220, 200)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self.update()

    def set_lang(self, lang: str) -> None:
        self._lang = "ru" if lang == "ru" else "en"
        self._ru = self._lang == "ru"
        self.update()

    def set_topology(
        self,
        topo: SurfaceVisualTopology | None,
        *,
        ground_mode: str = "free",
    ) -> None:
        self._topo = topo
        self._ground_mode = str(ground_mode or "free")
        self.update()

    def reset_view(self) -> None:
        self._zoom = 1.0
        self._pan_u = 0.0
        self._pan_v = 0.0
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() in (
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.RightButton,
        ):
            self._drag_pos = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_pos is not None:
            pos = event.position()
            self._pan_u += float(pos.x() - self._drag_pos.x())
            self._pan_v += float(pos.y() - self._drag_pos.y())
            self._drag_pos = pos
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._drag_pos is not None:
            self._drag_pos = None
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        self.reset_view()
        event.accept()

    def wheelEvent(self, event) -> None:  # noqa: N802
        px = event.pixelDelta().y()
        ang = event.angleDelta().y()
        if px != 0:
            delta_log = float(px) * 0.0014
        elif ang != 0:
            delta_log = float(ang) * 0.00042
        else:
            return
        delta_log = max(-0.16, min(0.16, delta_log))
        self._zoom = max(0.22, min(10.0, self._zoom * math.exp(delta_log)))
        self.update()
        event.accept()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pal = self._pal
        is_dark = bool(pal.get("is_dark", True))

        bg = QColor(
            pal.get("bg")
            or pal.get("plot_bg")
            or pal.get("vp_bg")
            or ("#14171F" if is_dark else "#FFFFFF")
        )
        border = QColor(pal.get("border", "#2D3240" if is_dark else "#D6DBE4"))
        muted_col = QColor(pal.get("muted", "#98A1B3" if is_dark else "#5E687B"))
        grid_col = QColor(pal.get("grid", "#2A3040" if is_dark else "#DCE2EC"))
        major_col = QColor(pal.get("grid_major", "#3E475C" if is_dark else "#BCC5D6"))

        w_px, h_px = float(self.width()), float(self.height())
        frame_r = QRectF(0.5, 0.5, w_px - 1.0, h_px - 1.0)
        p.setPen(QPen(border, 1.0))
        p.setBrush(QBrush(bg))
        p.drawRoundedRect(frame_r, 8.0, 8.0)

        clip_path = QPainterPath()
        clip_path.addRoundedRect(frame_r.adjusted(1.0, 1.0, -1.0, -1.0), 10.0, 10.0)
        p.setClipPath(clip_path)

        topo = self._topo
        right, up, eye, title = self._PLANES[self.plane]
        if topo is None or len(topo.verts) == 0:
            p.setPen(muted_col)
            p.drawText(10, 17, title)
            p.end()
            return

        verts = topo.verts
        layer_dz = _layer_explode_dz(topo, self._state.explode)
        max_dz = float(layer_dz.max()) if layer_dz.size else 0.0
        u_all = verts @ right
        v_all = verts @ up
        d_all = verts @ eye

        u_min, u_max = float(u_all.min()), float(u_all.max())
        v_min, v_max = float(v_all.min()), float(v_all.max())
        if max_dz > 0.0:
            du_top = max_dz * float(right[2])
            dv_top = max_dz * float(up[2])
            u_min = min(u_min, u_min + du_top)
            u_max = max(u_max, u_max + du_top)
            v_min = min(v_min, v_min + dv_top)
            v_max = max(v_max, v_max + dv_top)
        u_span = max(u_max - u_min, 1e-4)
        v_span = max(v_max - v_min, 1e-4)
        u_mid = 0.5 * (u_min + u_max)
        v_mid = 0.5 * (v_min + v_max)

        pad_x = 34.0
        pad_top = 30.0
        pad_bot = 30.0
        avail_w = max(40.0, w_px - 2.0 * pad_x)
        avail_h = max(40.0, h_px - pad_top - pad_bot)
        scale = min(avail_w / u_span, avail_h / v_span) * 0.78 * self._zoom
        scr_cx = w_px * 0.5 + self._pan_u
        scr_cy = pad_top + avail_h * 0.5 + self._pan_v

        # 1. Full-viewport adaptive metric grid net + origin crosshairs
        step_m = _nice_grid_step(max(u_span, v_span))
        step_vis = step_m
        while step_vis * scale < 16.0:
            step_vis *= 2.0
        while step_vis * scale > 96.0:
            step_vis *= 0.5

        u_lo_vis = u_mid + (0.0 - scr_cx) / max(scale, 1e-9)
        u_hi_vis = u_mid + (w_px - scr_cx) / max(scale, 1e-9)
        v_lo_vis = v_mid - (h_px - scr_cy) / max(scale, 1e-9)
        v_hi_vis = v_mid - (0.0 - scr_cy) / max(scale, 1e-9)

        if self._state.show_net:
            iu0 = int(math.floor(u_lo_vis / step_vis))
            iu1 = int(math.ceil(u_hi_vis / step_vis))
            iv0 = int(math.floor(v_lo_vis / step_vis))
            iv1 = int(math.ceil(v_hi_vis / step_vis))
            g_c = QColor(grid_col)
            g_c.setAlpha(155 if is_dark else 185)
            p.setPen(QPen(g_c, 0.85))
            glines: list[QLineF] = []
            for iu in range(iu0, iu1 + 1):
                x_g = scr_cx + (iu * step_vis - u_mid) * scale
                glines.append(QLineF(x_g, 0.0, x_g, h_px))
            for iv in range(iv0, iv1 + 1):
                y_g = scr_cy - (iv * step_vis - v_mid) * scale
                glines.append(QLineF(0.0, y_g, w_px, y_g))
            p.drawLines(glines)

            # Subtle intersection dots when cell spacing is comfortable
            if step_vis * scale >= 22.0 and (iu1 - iu0) * (iv1 - iv0) <= 650:
                dc = QColor(major_col)
                dc.setAlpha(140 if is_dark else 160)
                p.setPen(QPen(dc, 1.9))
                for iu in range(iu0, iu1 + 1):
                    x_g = scr_cx + (iu * step_vis - u_mid) * scale
                    for iv in range(iv0, iv1 + 1):
                        y_g = scr_cy - (iv * step_vis - v_mid) * scale
                        p.drawPoint(QPointF(x_g, y_g))

            # Dashed origin axes u = 0 and v = 0
            p.setPen(QPen(major_col, 1.0, Qt.PenStyle.DashLine))
            ox = scr_cx + (0.0 - u_mid) * scale
            oy = scr_cy - (0.0 - v_mid) * scale
            if 0.0 <= ox <= w_px:
                p.drawLine(QPointF(ox, 0.0), QPointF(ox, h_px))
            if 0.0 <= oy <= h_px:
                p.drawLine(QPointF(0.0, oy), QPointF(w_px, oy))

        # Ground line in XZ / YZ elevation views
        if (
            self.plane in ("xz", "yz")
            and self._ground_mode in ("perfect", "real")
            and self._state.show_ground
        ):
            gy0 = scr_cy - (0.0 - v_mid) * scale
            if 0.0 <= gy0 <= h_px:
                inst_2d = bool(pal.get("instrument_mode", False))
                if inst_2d:
                    g_fill = (
                        QColor(156, 98, 28, 38)
                        if self._ground_mode == "real"
                        else QColor(196, 128, 36, 32)
                    )
                    g_edge = (
                        QColor("#9E631B")
                        if self._ground_mode == "real"
                        else QColor("#B87822")
                    )
                else:
                    g_fill = (
                        QColor(168, 128, 88, 32)
                        if self._ground_mode == "real"
                        else QColor(78, 152, 200, 28)
                    )
                    g_edge = (
                        QColor("#B88B5A" if is_dark else "#8C633B")
                        if self._ground_mode == "real"
                        else QColor("#5FA8D3" if is_dark else "#366D8F")
                    )
                p.fillRect(QRectF(0.0, gy0, w_px, h_px - gy0), g_fill)
                p.setPen(QPen(g_edge, 1.3, Qt.PenStyle.DashLine))
                p.drawLine(QPointF(0.0, gy0), QPointF(w_px, gy0))

        # 2. Shaded translucent 2D projection + 4-tier CAD edge hierarchy + feed ports
        sx = scr_cx + (u_all - u_mid) * scale
        sy = scr_cy - (v_all - v_mid) * scale
        exp_deltas = (
            (
                layer_dz * float(right[2]) * scale,
                -layer_dz * float(up[2]) * scale,
                layer_dz * float(eye[2]),
            )
            if max_dz > 0.0
            else None
        )
        _paint_surface_geometry(
            p,
            topo,
            self._state,
            sx,
            sy,
            d_all,
            eye_vec=eye,
            is_dark=is_dark,
            pal=pal,
            layer_screen_deltas=exp_deltas,
        )

        # 3. Top-left caption + bottom-right metric scale bar (matches wire_editor!)
        cap_font = QFont(self.font())
        cap_font.setPointSizeF(9.5)
        p.setFont(cap_font)
        p.setPen(muted_col)
        net_s = (
            f" · {'сетка' if self._ru else 'net'} {_fmt_metric_len(step_vis, ru=self._ru)}"
            if self._state.show_net
            else ""
        )
        exp_s = (
            f" · {'разн.' if self._ru else 'explode'} {int(round(self._state.explode * 100))}%"
            if (max_dz > 0.0 and self.plane in ("xz", "yz"))
            else ""
        )
        p.drawText(10, 17, f"{title}{net_s}{exp_s}")

        # Metric scale bar in bottom-right corner
        bar_m = step_vis
        bar_px = bar_m * scale
        while bar_px < 44.0:
            bar_m *= 2.0
            bar_px = bar_m * scale
        while bar_px > 125.0:
            bar_m *= 0.5
            bar_px = bar_m * scale
        bx1 = w_px - 14.0
        bx0 = max(14.0, bx1 - bar_px)
        by = h_px - 12.0
        p.setPen(QPen(muted_col, 1.4))
        p.drawLine(QPointF(bx0, by), QPointF(bx1, by))
        p.drawLine(QPointF(bx0, by - 4.0), QPointF(bx0, by + 2.0))
        p.drawLine(QPointF(bx1, by - 4.0), QPointF(bx1, by + 2.0))
        s_font = QFont(self.font())
        s_font.setPointSizeF(8.5)
        p.setFont(s_font)
        p.drawText(
            QPointF(bx0, by - 6.0),
            _fmt_metric_len(bar_m, ru=self._ru),
        )

        p.end()


class SurfaceEditorViewport(QWidget):
    """Left-pane Hybrid 3D+2D CAD viewport for ``build_surface_editor_dialog``.

    Provides the exact top-bar ergonomics of ``build_wire_editor_dialog``:
    - Segmented view-mode switcher: ``Hybrid 3D+2D | 3D | XY | XZ | YZ | 3D+3×2D``
    - ``1:1`` reset button
    - Quick Display Layer toggles: ``Solid``, ``Mesh``, ``Ports``, ``Net``, ``Ground``
    - Compact ``Alpha`` opacity slider (15%–100%, default 72%)
    - Optional Undo / Redo buttons inline in the top toolbar
    """

    display_changed = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        palette: dict[str, Any] | None = None,
        lang: str = "en",
        extra_toolbar_widgets: list[QWidget] | None = None,
        trailing_toolbar_widgets: list[QWidget] | None = None,
        compact_toolbar: bool = False,
        show_ground_toggle: bool = True,
        default_view_mode: str = "hybrid",
    ) -> None:
        super().__init__(parent)
        self._pal = palette or DARK_PALETTE
        self._lang = lang
        self._ru = lang == "ru"
        self.display_state = SurfaceDisplayState()
        self._topo: SurfaceVisualTopology | None = None
        self._view_mode: str = (
            default_view_mode
            if default_view_mode in ("hybrid", "3d", "xy", "xz", "yz", "all3")
            else "hybrid"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        # Top toolbar matching Wire Editor's vbar
        vbar = QHBoxLayout()
        vbar.setSpacing(5)
        self.mode_btns: dict[str, QPushButton] = {}
        mode_specs = (
            ("hybrid", "Гибрид 3D+2D" if self._ru else "Hybrid 3D+2D"),
            ("3d", "3D"),
            ("xy", "XY"),
            ("xz", "XZ"),
            ("yz", "YZ"),
            ("all3", "3D+3×2D"),
        )
        seg_frame = QFrame(self)
        seg_frame.setObjectName("SegTrack")
        seg_lay = QHBoxLayout(seg_frame)
        seg_lay.setContentsMargins(3, 2, 3, 2)
        seg_lay.setSpacing(2)
        for mkey, mlabel in mode_specs:
            b = QPushButton(mlabel, seg_frame)
            b.setObjectName("SegButton")
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, m=mkey: self.set_view_mode(m))
            seg_lay.addWidget(b)
            self.mode_btns[mkey] = b
        vbar.addWidget(seg_frame)

        self.fit_btn = QPushButton("1:1", self)
        self.fit_btn.setObjectName("ToolButton")
        self.fit_btn.setFixedSize(38, 26)
        self.fit_btn.setToolTip(
            "Сбросить камеры (1:1)" if self._ru else "Reset all views (1:1)"
        )
        self.fit_btn.clicked.connect(self.reset_all_views)
        vbar.addWidget(self.fit_btn)

        # Quick Display Layer checkboxes
        self.solid_cb = QCheckBox("Заливка" if self._ru else "Solid", self)
        self.solid_cb.setChecked(True)
        self.solid_cb.setToolTip(
            "Показать полупрозрачную 3D-поверхность"
            if self._ru
            else "Show shaded translucent 3D surface faces"
        )
        self.mesh_cb = QCheckBox("Каркас" if self._ru else "Mesh", self)
        self.mesh_cb.setChecked(True)
        self.mesh_cb.setToolTip(
            "Показать тонкие внутренние рёбра триангуляции"
            if self._ru
            else "Show fine interior triangle mesh edges"
        )
        self.ports_cb = QCheckBox("Порты" if self._ru else "Ports", self)
        self.ports_cb.setChecked(True)
        self.ports_cb.setToolTip(
            "Показать рёбра и маркеры RWG-портов питания"
            if self._ru
            else "Show RWG feed port edges and markers"
        )
        self.net_cb = QCheckBox("Сетка" if self._ru else "Net", self)
        self.net_cb.setChecked(True)
        self.net_cb.setToolTip(
            "Показать координатную сетку и масштабную линейку"
            if self._ru
            else "Show adaptive coordinate net and metric scale bar"
        )
        self.ground_cb = QCheckBox("Земля" if self._ru else "Ground", self)
        self.ground_cb.setChecked(bool(show_ground_toggle))
        self.ground_cb.setVisible(bool(show_ground_toggle))
        self.display_state.show_ground = bool(show_ground_toggle)
        self.ground_cb.setToolTip(
            "Показать плоскость земли z = 0"
            if self._ru
            else "Show z = 0 ground reference plane"
        )

        # Compact inline Alpha (opacity) control
        alpha_lbl = QLabel("α", self)
        alpha_lbl.setObjectName("MutedLabel")
        self.alpha_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.alpha_slider.setRange(15, 100)
        self.alpha_slider.setValue(72)
        self.alpha_slider.setFixedWidth(74)
        self.alpha_slider.setToolTip(
            "Непрозрачность 3D-поверхности (α)"
            if self._ru
            else "3D surface opacity (alpha)"
        )
        self.alpha_val_lbl = QLabel("72%", self)
        self.alpha_val_lbl.setObjectName("MutedLabel")
        self.alpha_val_lbl.setMinimumWidth(32)

        if compact_toolbar:
            if extra_toolbar_widgets:
                vbar.addSpacing(2)
                for w in extra_toolbar_widgets:
                    vbar.addWidget(w)
            vbar.addStretch(1)
            if trailing_toolbar_widgets:
                for w in trailing_toolbar_widgets:
                    vbar.addWidget(w)
            root.addLayout(vbar)

            vbar2 = QHBoxLayout()
            vbar2.setSpacing(8)
            for cb in (
                self.solid_cb,
                self.mesh_cb,
                self.ports_cb,
                self.net_cb,
                self.ground_cb,
            ):
                vbar2.addWidget(cb)
            vbar2.addSpacing(4)
            vbar2.addWidget(alpha_lbl)
            vbar2.addWidget(self.alpha_slider)
            vbar2.addWidget(self.alpha_val_lbl)
            vbar2.addStretch(1)
            root.addLayout(vbar2)
        else:
            for cb in (
                self.solid_cb,
                self.mesh_cb,
                self.ports_cb,
                self.net_cb,
                self.ground_cb,
            ):
                vbar.addWidget(cb)
            vbar.addWidget(alpha_lbl)
            vbar.addWidget(self.alpha_slider)
            vbar.addWidget(self.alpha_val_lbl)

            if extra_toolbar_widgets:
                vbar.addSpacing(2)
                for w in extra_toolbar_widgets:
                    vbar.addWidget(w)

            vbar.addStretch(1)
            if trailing_toolbar_widgets:
                for w in trailing_toolbar_widgets:
                    vbar.addWidget(w)
            root.addLayout(vbar)

        # 2×2 multi-viewport grid: 3D + XY / XZ / YZ
        vgrid = QWidget(self)
        g = QGridLayout(vgrid)
        g.setContentsMargins(0, 0, 0, 0)
        g.setSpacing(6)
        self.view3d = SurfaceCanvas3D(
            vgrid, state=self.display_state, palette=self._pal, lang=self._lang
        )
        self.canvas = self.view3d  # compatibility seam with ElementPreviewWidget
        self.views: dict[str, SurfaceCanvas2D] = {
            plane: SurfaceCanvas2D(
                plane, vgrid, state=self.display_state, palette=self._pal, lang=self._lang
            )
            for plane in ("xy", "xz", "yz")
        }
        g.addWidget(self.view3d, 0, 0)
        g.addWidget(self.views["xy"], 0, 1)
        g.addWidget(self.views["xz"], 1, 0)
        g.addWidget(self.views["yz"], 1, 1)
        root.addWidget(vgrid, 1)

        # Wire toolbar toggles
        self.solid_cb.toggled.connect(self._on_solid_toggled)
        self.mesh_cb.toggled.connect(self._on_mesh_toggled)
        self.ports_cb.toggled.connect(self._on_ports_toggled)
        self.net_cb.toggled.connect(self._on_net_toggled)
        self.ground_cb.toggled.connect(self._on_ground_toggled)
        self.alpha_slider.valueChanged.connect(self._on_alpha_changed)

        self.set_view_mode(self._view_mode)

    # -- public API --------------------------------------------------------

    @property
    def topology(self) -> SurfaceVisualTopology | None:
        return self._topo

    @property
    def view_mode(self) -> str:
        return self._view_mode

    def set_view_mode(self, mode: str) -> None:
        if mode not in self.mode_btns:
            return
        self._view_mode = mode
        for k, b in self.mode_btns.items():
            b.setChecked(k == mode)
        self.view3d.setVisible(mode in ("hybrid", "3d", "all3"))
        self.views["xy"].setVisible(mode in ("hybrid", "xy", "all3"))
        self.views["xz"].setVisible(mode in ("xz", "all3"))
        self.views["yz"].setVisible(mode in ("yz", "all3"))

    def reset_all_views(self) -> None:
        self.view3d.reset_view()
        for v in self.views.values():
            v.reset_view()

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self.view3d.set_palette(palette)
        for v in self.views.values():
            v.set_palette(palette)

    def set_lang(self, lang: str) -> None:
        self._lang = "ru" if lang == "ru" else "en"
        self._ru = self._lang == "ru"
        self.mode_btns["hybrid"].setText(
            "Гибрид 3D+2D" if self._ru else "Hybrid 3D+2D"
        )
        self.fit_btn.setToolTip(
            "Сбросить камеры (1:1)" if self._ru else "Reset all views (1:1)"
        )
        self.solid_cb.setText("Заливка" if self._ru else "Solid")
        self.solid_cb.setToolTip(
            "Показать полупрозрачную 3D-поверхность"
            if self._ru
            else "Show shaded translucent 3D surface faces"
        )
        self.mesh_cb.setText("Каркас" if self._ru else "Mesh")
        self.mesh_cb.setToolTip(
            "Показать тонкие внутренние рёбра триангуляции"
            if self._ru
            else "Show fine interior triangle mesh edges"
        )
        self.ports_cb.setText("Порты" if self._ru else "Ports")
        self.ports_cb.setToolTip(
            "Показать рёбра и маркеры RWG-портов питания"
            if self._ru
            else "Show RWG feed port edges and markers"
        )
        self.net_cb.setText("Сетка" if self._ru else "Net")
        self.net_cb.setToolTip(
            "Показать координатную сетку и масштабную линейку"
            if self._ru
            else "Show adaptive coordinate net and metric scale bar"
        )
        self.ground_cb.setText("Земля" if self._ru else "Ground")
        self.ground_cb.setToolTip(
            "Показать плоскость земли z = 0"
            if self._ru
            else "Show z = 0 ground reference plane"
        )
        self.alpha_slider.setToolTip(
            "Непрозрачность 3D-поверхности (α)"
            if self._ru
            else "3D surface opacity (alpha)"
        )
        self.view3d.set_lang(self._lang)
        for v in self.views.values():
            v.set_lang(self._lang)

    def repaint_all(self) -> None:
        self.view3d.update()
        for v in self.views.values():
            v.update()

    def set_alpha_percent(self, pct: int) -> None:
        val = max(15, min(100, int(pct)))
        if self.alpha_slider.value() != val:
            self.alpha_slider.setValue(val)
        else:
            self._on_alpha_changed(val)

    def set_explode_percent(self, pct: int) -> None:
        val = max(0, min(100, int(pct)))
        self.display_state.explode = float(val) / 100.0
        self.repaint_all()
        self.display_changed.emit()

    def set_edge_weight(self, weight: str) -> None:
        if weight in ("fine", "normal", "bold"):
            self.display_state.edge_weight = weight
            self.repaint_all()
            self.display_changed.emit()

    def set_outline_visible(self, visible: bool) -> None:
        self.display_state.show_outline = bool(visible)
        self.repaint_all()
        self.display_changed.emit()

    def set_layer_visible(self, layer_key: str, visible: bool) -> None:
        if visible:
            self.display_state.hidden_layers.discard(layer_key)
        else:
            self.display_state.hidden_layers.add(layer_key)
        self.repaint_all()
        self.display_changed.emit()

    def set_all_layers_visible(self) -> None:
        self.display_state.hidden_layers.clear()
        self.repaint_all()
        self.display_changed.emit()

    def set_surface_mesh(
        self,
        verts: np.ndarray | None,
        tris: np.ndarray | None,
        edges: list[Any] | None = None,
        feeds: list[tuple[int, complex]] | None = None,
        *,
        ground_mode: str = "free",
        info_text: str = "",
        error_text: str = "",
    ) -> SurfaceVisualTopology | None:
        if verts is None or tris is None or len(tris) == 0:
            self._topo = None
            self.view3d.set_topology(
                None,
                ground_mode=ground_mode,
                info_text=info_text,
                error_text=error_text,
            )
            for v in self.views.values():
                v.set_topology(None, ground_mode=ground_mode)
            return None

        topo = analyze_surface_topology(verts, tris, edges, feeds)
        self._topo = topo
        # Drop any hidden layer keys that don't belong to this mesh
        valid_keys = {lyr.key for lyr in topo.layers}
        self.display_state.hidden_layers &= valid_keys
        self.view3d.set_topology(
            topo,
            ground_mode=ground_mode,
            info_text=info_text,
            error_text=error_text,
        )
        for v in self.views.values():
            v.set_topology(topo, ground_mode=ground_mode)
        return topo

    # -- internal slots ----------------------------------------------------

    def _on_solid_toggled(self, checked: bool) -> None:
        self.display_state.show_solid = bool(checked)
        self.alpha_slider.setEnabled(bool(checked))
        self.repaint_all()
        self.display_changed.emit()

    def _on_mesh_toggled(self, checked: bool) -> None:
        self.display_state.show_mesh = bool(checked)
        self.repaint_all()
        self.display_changed.emit()

    def _on_ports_toggled(self, checked: bool) -> None:
        self.display_state.show_ports = bool(checked)
        self.repaint_all()
        self.display_changed.emit()

    def _on_net_toggled(self, checked: bool) -> None:
        self.display_state.show_net = bool(checked)
        self.repaint_all()
        self.display_changed.emit()

    def _on_ground_toggled(self, checked: bool) -> None:
        self.display_state.show_ground = bool(checked)
        self.repaint_all()
        self.display_changed.emit()

    def _on_alpha_changed(self, value: int) -> None:
        self.display_state.alpha = max(0.15, min(1.0, float(value) / 100.0))
        self.alpha_val_lbl.setText(f"{int(value)}%")
        self.repaint_all()
        self.display_changed.emit()


def layer_display_name(layer: SurfaceLayerInfo, *, ru: bool = False) -> str:
    return layer.label_ru if ru else layer.label_en
