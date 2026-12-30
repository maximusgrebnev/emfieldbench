"""Interactive live 3D / 2D QPainter element & antenna preview widget.

Used on the left side of the unified Add / Build Antenna Element wizard so the
user sees exactly what the new element or antenna looks like (in isolation or
in spatial context beside the existing antenna) on every parameter tweak, with
instant <1 ms redraws and zero OpenGL/VTK context overhead.
"""
from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt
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
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .theme import DARK_PALETTE

_TR: dict[str, dict[str, str]] = {
    "en": {
        "show_existing": "Show existing",
        "reset": "Reset",
        "legend_existing": "Existing",
        "legend_new": "New element",
        "legend_feed": "Feed",
        "hint_3d": "Drag: rotate · Scroll: zoom · 2×: reset",
        "hint_2d": "Scroll: zoom · 2×: reset",
        "empty": "Adjust parameters to preview geometry",
    },
    "ru": {
        "show_existing": "Текущая антенна",
        "reset": "Сброс",
        "legend_existing": "Текущая",
        "legend_new": "Новый элемент",
        "legend_feed": "Питание",
        "hint_3d": "Тянуть: вращ. · Колесо: зум · 2×: сброс",
        "hint_2d": "Колесо: зум · 2×: сброс",
        "empty": "Настройте параметры для предпросмотра",
    },
}


def _wire_endpoints(w: dict[str, Any]) -> tuple[
    tuple[float, float, float], tuple[float, float, float], float
]:
    p1 = w["p1"]
    p2 = w["p2"]
    return (
        (float(p1["x"]), float(p1["y"]), float(p1["z"])),
        (float(p2["x"]), float(p2["y"]), float(p2["z"])),
        abs(float(w.get("radius_mm", 1.0))),
    )


def feed_points_from_doc_dict(dd: dict[str, Any]) -> list[tuple[float, float, float]]:
    """Estimate 3D XYZ coordinates of feed sources from a document dict."""
    pts: list[tuple[float, float, float]] = []
    ants = dd.get("antennas") or []
    for ant in ants:
        wmap = {int(w["id"]): w for w in (ant.get("wires") or [])}
        for src in ant.get("sources") or []:
            w = wmap.get(int(src.get("wire", 0)))
            if w is None:
                continue
            p1, p2, _ = _wire_endpoints(w)
            pulse = str(src.get("pulse", "C0")).strip()
            seg = max(1, abs(int(w.get("seg", 15))) or 15)
            anc = pulse[:1] if pulse else "C"
            try:
                off = int(pulse[1:]) if len(pulse) > 1 else 0
            except ValueError:
                off = 0
            base = 0.5 if anc == "C" else (0.0 if anc == "B" else 1.0)
            t = max(0.0, min(1.0, base + off / max(float(seg), 1.0)))
            pts.append((
                p1[0] + t * (p2[0] - p1[0]),
                p1[1] + t * (p2[1] - p1[1]),
                p1[2] + t * (p2[2] - p1[2]),
            ))
    return pts


class _PreviewCanvas(QWidget):
    """Interactive orthographic 3D / 2D wire geometry preview canvas."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        palette: dict[str, Any] | None = None,
        lang: str = "en",
    ) -> None:
        super().__init__(parent)
        self._pal = palette or DARK_PALETTE
        self._lang = lang if lang in _TR else "en"
        self._view_mode: str = "3d"  # "3d" | "xy" | "xz" | "yz"
        self._az_deg: float = 35.0
        self._el_deg: float = 24.0
        self._zoom: float = 1.0
        self._drag_pos: QPointF | None = None

        self._new_wires: list[dict[str, Any]] = []
        self._existing_wires: list[dict[str, Any]] = []
        self._feed_points: list[tuple[float, float, float]] = []
        self._show_existing: bool = True
        self._ground_mode: str = "free"
        self._info_text: str = ""
        self._error_text: str = ""

        self.setMinimumSize(360, 340)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self.update()

    def set_view_mode(self, mode: str) -> None:
        if mode in ("3d", "xy", "xz", "yz"):
            self._view_mode = mode
            self.setCursor(
                Qt.CursorShape.OpenHandCursor
                if mode == "3d"
                else Qt.CursorShape.ArrowCursor
            )
            self.update()

    def reset_view(self) -> None:
        self._az_deg = 35.0
        self._el_deg = 24.0
        self._zoom = 1.0
        self.update()

    def set_show_existing(self, show: bool) -> None:
        self._show_existing = bool(show)
        self.update()

    def set_geometry(
        self,
        *,
        new_wires: list[dict[str, Any]],
        existing_wires: list[dict[str, Any]] | None = None,
        feed_points: list[tuple[float, float, float]] | None = None,
        ground_mode: str = "free",
        info_text: str = "",
        error_text: str = "",
    ) -> None:
        self._new_wires = list(new_wires or [])
        self._existing_wires = list(existing_wires or [])
        self._feed_points = list(feed_points or [])
        self._ground_mode = str(ground_mode or "free")
        self._info_text = str(info_text or "")
        self._error_text = str(error_text or "")
        self.update()

    # -- mouse interaction -------------------------------------------------

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if (
            self._view_mode == "3d"
            and event.button() == Qt.MouseButton.LeftButton
        ):
            self._drag_pos = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_pos is not None and self._view_mode == "3d":
            pos = event.position()
            dx = pos.x() - self._drag_pos.x()
            dy = pos.y() - self._drag_pos.y()
            self._drag_pos = pos
            self._az_deg = (self._az_deg - dx * 0.65) % 360.0
            self._el_deg = max(-89.0, min(89.0, self._el_deg + dy * 0.55))
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._drag_pos is not None:
            self._drag_pos = None
            self.setCursor(
                Qt.CursorShape.OpenHandCursor
                if self._view_mode == "3d"
                else Qt.CursorShape.ArrowCursor
            )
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
        self._zoom = max(0.25, min(8.0, self._zoom * math.exp(delta_log)))
        self.update()
        event.accept()

    # -- projection --------------------------------------------------------

    def _basis(self) -> tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]:
        """Return ``(right, up, forward_to_eye)`` orthonormal basis."""
        if self._view_mode == "xy":
            return (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
        if self._view_mode == "xz":
            return (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)
        if self._view_mode == "yz":
            return (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)
        az = math.radians(self._az_deg)
        el = math.radians(self._el_deg)
        ca, sa = math.cos(az), math.sin(az)
        ce, se = math.cos(el), math.sin(el)
        eye = (ce * ca, ce * sa, se)
        right = (-sa, ca, 0.0)
        up = (
            eye[1] * right[2] - eye[2] * right[1],
            eye[2] * right[0] - eye[0] * right[2],
            eye[0] * right[1] - eye[1] * right[0],
        )
        return right, up, eye

    @staticmethod
    def _dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    # -- painting ----------------------------------------------------------

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        is_dark = bool(self._pal.get("is_dark", True))
        inst = bool(self._pal.get("instrument_mode", False))

        if inst:
            bg = QColor(str(self._pal.get("plot_bg", "#070401")))
            border = QColor(str(self._pal.get("border", "#5A360B")))
            grid_col = QColor(255, 184, 28, 30)
            gnd_fill = QColor(186, 122, 34, 38)
            gnd_line = QColor(186, 122, 34, 105)
            exist_col = QColor("#8F5E1E")
            new_col = QColor("#FFCC33")
            ep_fill = QColor("#FFF5CC")
            feed_col = QColor("#FF5E1A")
            text_col = QColor(str(self._pal.get("text", "#FFB81C")))
            muted_col = QColor(str(self._pal.get("muted", "#9C6112")))
            pill_bg = QColor(17, 10, 2, 225)
            err_bg = QColor(68, 22, 4, 230)
            err_col = QColor(str(self._pal.get("err_color", "#FF5714")))
        else:
            bg = QColor("#14171F" if is_dark else "#FFFFFF")
            border = QColor("#2D3240" if is_dark else "#D6DBE4")
            grid_col = QColor(255, 255, 255, 22) if is_dark else QColor(20, 30, 50, 22)
            gnd_fill = QColor(186, 154, 118, 34) if is_dark else QColor(184, 150, 110, 42)
            gnd_line = QColor(186, 154, 118, 88) if is_dark else QColor(156, 122, 84, 96)
            exist_col = QColor("#7B8498" if is_dark else "#8E98AA")
            new_col = QColor("#38A1FF" if is_dark else "#0071E3")
            ep_fill = QColor("#FFFFFF")
            feed_col = QColor("#FF453A" if is_dark else "#E03131")
            text_col = QColor("#ECEFF5" if is_dark else "#1D2433")
            muted_col = QColor("#98A1B3" if is_dark else "#5E687B")
            pill_bg = QColor(20, 23, 31, 205) if is_dark else QColor(246, 248, 252, 225)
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

        vis_existing = self._existing_wires if self._show_existing else []
        all_pts: list[tuple[float, float, float]] = []
        for w in vis_existing:
            a, b, _ = _wire_endpoints(w)
            all_pts.extend((a, b))
        for w in self._new_wires:
            a, b, _ = _wire_endpoints(w)
            all_pts.extend((a, b))

        if not all_pts:
            p.setPen(err_col if self._error_text else muted_col)
            p.drawText(
                frame_r.adjusted(22.0, 20.0, -22.0, -20.0),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self._error_text or _TR[self._lang]["empty"],
            )
            p.end()
            return

        xs = [pt[0] for pt in all_pts]
        ys = [pt[1] for pt in all_pts]
        zs = [pt[2] for pt in all_pts]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        min_z, max_z = min(zs), max(zs)

        has_ground = self._ground_mode in ("perfect", "real")
        span_raw = max(max_x - min_x, max_y - min_y, max_z - min_z, 1e-3)
        # Include z = 0 in framing when ground is active and reasonably close
        z_lo_frame = (
            min(min_z, 0.0)
            if (has_ground and -0.1 <= min_z <= 3.0 * span_raw)
            else min_z
        )
        cx_w = 0.5 * (min_x + max_x)
        cy_w = 0.5 * (min_y + max_y)
        cz_w = 0.5 * (z_lo_frame + max_z)
        center = (cx_w, cy_w, cz_w)

        right, up, eye = self._basis()

        def _proj_uvd(pt: tuple[float, float, float]) -> tuple[float, float, float]:
            d = (pt[0] - center[0], pt[1] - center[1], pt[2] - center[2])
            return self._dot(d, right), self._dot(d, up), self._dot(d, eye)

        # Compute projected half-extents for crisp framing
        proj_pts = [_proj_uvd(pt) for pt in all_pts]
        if has_ground and z_lo_frame == 0.0:
            proj_pts.append(_proj_uvd((cx_w, cy_w, 0.0)))
        u_vals = [q[0] for q in proj_pts]
        v_vals = [q[1] for q in proj_pts]
        u_span = max(max(u_vals) - min(u_vals), 1e-3)
        v_span = max(max(v_vals) - min(v_vals), 1e-3)
        u_mid = 0.5 * (min(u_vals) + max(u_vals))
        v_mid = 0.5 * (min(v_vals) + max(v_vals))

        pad_x = 46.0
        pad_top = 42.0
        pad_bot = 36.0
        avail_w = max(40.0, w_px - 2.0 * pad_x)
        avail_h = max(40.0, h_px - pad_top - pad_bot)
        base_scale = min(avail_w / u_span, avail_h / v_span) * 0.84
        scale = base_scale * self._zoom
        scr_cx = w_px * 0.5
        scr_cy = pad_top + avail_h * 0.5

        def _to_screen(pt: tuple[float, float, float]) -> tuple[QPointF, float]:
            u, v, d = _proj_uvd(pt)
            return QPointF(
                scr_cx + (u - u_mid) * scale,
                scr_cy - (v - v_mid) * scale,
            ), d

        # 1. Subtle reference grid (ground plane z=0 if ground active, else faint plane)
        grid_half = max(0.65 * span_raw, 0.05)
        n_div = 4
        if has_ground:
            corners = [
                _to_screen((cx_w - grid_half, cy_w - grid_half, 0.0))[0],
                _to_screen((cx_w + grid_half, cy_w - grid_half, 0.0))[0],
                _to_screen((cx_w + grid_half, cy_w + grid_half, 0.0))[0],
                _to_screen((cx_w - grid_half, cy_w + grid_half, 0.0))[0],
            ]
            p.setPen(QPen(gnd_line, 1.0))
            p.setBrush(QBrush(gnd_fill))
            p.drawPolygon(QPolygonF(corners))
            p.setPen(QPen(gnd_line, 0.8))
            for k in range(-n_div, n_div + 1):
                t = k / n_div * grid_half
                a1, _ = _to_screen((cx_w + t, cy_w - grid_half, 0.0))
                a2, _ = _to_screen((cx_w + t, cy_w + grid_half, 0.0))
                b1, _ = _to_screen((cx_w - grid_half, cy_w + t, 0.0))
                b2, _ = _to_screen((cx_w + grid_half, cy_w + t, 0.0))
                p.drawLine(a1, a2)
                p.drawLine(b1, b2)
            # Dashed amber height drop line when elevated above z = 0
            if min_z > 1e-4:
                h_pen = QPen(QColor("#F59F00"), 1.3, Qt.PenStyle.DashLine)
                p.setPen(h_pen)
                top_pt, _ = _to_screen((cx_w, cy_w, min_z))
                bot_pt, _ = _to_screen((cx_w, cy_w, 0.0))
                p.drawLine(top_pt, bot_pt)
        else:
            p.setPen(QPen(grid_col, 1.0))
            g_z = cz_w if self._view_mode in ("3d", "xy") else 0.0
            for k in range(-n_div, n_div + 1):
                t = k / n_div * grid_half
                if self._view_mode in ("3d", "xy"):
                    a1, _ = _to_screen((cx_w + t, cy_w - grid_half, g_z))
                    a2, _ = _to_screen((cx_w + t, cy_w + grid_half, g_z))
                    b1, _ = _to_screen((cx_w - grid_half, cy_w + t, g_z))
                    b2, _ = _to_screen((cx_w + grid_half, cy_w + t, g_z))
                elif self._view_mode == "xz":
                    a1, _ = _to_screen((cx_w + t, cy_w, cz_w - grid_half))
                    a2, _ = _to_screen((cx_w + t, cy_w, cz_w + grid_half))
                    b1, _ = _to_screen((cx_w - grid_half, cy_w, cz_w + t))
                    b2, _ = _to_screen((cx_w + grid_half, cy_w, cz_w + t))
                else:  # yz
                    a1, _ = _to_screen((cx_w, cy_w + t, cz_w - grid_half))
                    a2, _ = _to_screen((cx_w, cy_w + t, cz_w + grid_half))
                    b1, _ = _to_screen((cx_w, cy_w - grid_half, cz_w + t))
                    b2, _ = _to_screen((cx_w, cy_w + grid_half, cz_w + t))
                p.drawLine(a1, a2)
                p.drawLine(b1, b2)

        # 2. Collect & depth-sort wires (existing behind new at equal depth)
        draw_items: list[tuple[float, int, QPointF, QPointF, float, bool]] = []
        radii_new = [abs(float(w.get("radius_mm", 1.0))) for w in self._new_wires]
        r_min = min(radii_new) if radii_new else 1.0
        r_max = max(radii_new) if radii_new else 1.0

        for is_new, wlist in ((False, vis_existing), (True, self._new_wires)):
            for w in wlist:
                a, b, rad = _wire_endpoints(w)
                sa, da = _to_screen(a)
                sb, db = _to_screen(b)
                if is_new:
                    if r_max > r_min * 1.08:
                        frac = (rad - r_min) / max(r_max - r_min, 1e-9)
                        lw = 2.2 + 3.0 * frac
                    else:
                        lw = 2.6
                else:
                    lw = 1.6
                draw_items.append((0.5 * (da + db), 1 if is_new else 0, sa, sb, lw, is_new))

        draw_items.sort(key=lambda item: (item[0], item[1]))

        # Draw wire segments + subtle endpoint dots
        new_endpoints: list[QPointF] = []
        for _depth, _prio, sa, sb, lw, is_new in draw_items:
            pen = QPen(new_col if is_new else exist_col, lw)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.drawLine(sa, sb)
            if is_new:
                new_endpoints.append(sa)
                new_endpoints.append(sb)

        # Draw crisp endpoint dots on new wires (skip clutter if >80 wires)
        if len(self._new_wires) <= 80:
            p.setPen(QPen(new_col, 1.3))
            p.setBrush(QBrush(ep_fill))
            r_dot = 2.7 if len(self._new_wires) <= 24 else 2.0
            for pt in new_endpoints:
                p.drawEllipse(pt, r_dot, r_dot)

        # 3. Draw feedpoint markers
        for fp in self._feed_points:
            sp, _ = _to_screen(fp)
            p.setPen(QPen(QColor("#FFF0A8" if inst else "#FFFFFF"), 1.5))
            p.setBrush(QBrush(feed_col))
            r_f = 4.6
            diamond = QPolygonF([
                QPointF(sp.x(), sp.y() - r_f),
                QPointF(sp.x() + r_f, sp.y()),
                QPointF(sp.x(), sp.y() + r_f),
                QPointF(sp.x() - r_f, sp.y()),
            ])
            p.drawPolygon(diamond)

        # 4. Bottom-left rotating 3D axis triad (X red, Y green, Z blue)
        ox, oy = 36.0, h_px - 32.0
        axis_len = 22.0
        triad_font = QFont(self.font())
        triad_font.setPointSize(9)
        triad_font.setBold(True)
        p.setFont(triad_font)
        triad = (
            [
                ((1.0, 0.0, 0.0), "X", QColor("#FF7722")),
                ((0.0, 1.0, 0.0), "Y", QColor("#FFCC33")),
                ((0.0, 0.0, 1.0), "Z", QColor("#FFF0A8")),
            ]
            if inst
            else [
                ((1.0, 0.0, 0.0), "X", QColor("#FF5C5C")),
                ((0.0, 1.0, 0.0), "Y", QColor("#34C759")),
                ((0.0, 0.0, 1.0), "Z", QColor("#3B82F6")),
            ]
        )
        triad_proj = []
        for vec, lbl, col in triad:
            u = self._dot(vec, right)
            v = self._dot(vec, up)
            d = self._dot(vec, eye)
            triad_proj.append((d, u, v, lbl, col))
        triad_proj.sort(key=lambda t: t[0])
        for _d, u, v, lbl, col in triad_proj:
            ex = ox + u * axis_len
            ey = oy - v * axis_len
            if math.hypot(ex - ox, ey - oy) < 2.0:
                continue
            p.setPen(QPen(col, 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(ox, oy), QPointF(ex, ey))
            p.drawText(
                QPointF(ox + u * (axis_len + 9.0) - 4.0,
                        oy - v * (axis_len + 9.0) + 3.5),
                lbl,
            )

        # 5. Top-left compact dimension / count HUD pill
        if self._info_text:
            hud_font = QFont(self.font())
            hud_font.setPointSize(10)
            p.setFont(hud_font)
            fm = QFontMetrics(hud_font)
            txt = fm.elidedText(
                self._info_text, Qt.TextElideMode.ElideRight, int(w_px - 28)
            )
            tw = fm.horizontalAdvance(txt)
            th = fm.height()
            pill = QRectF(10.0, 9.0, tw + 16.0, th + 8.0)
            p.setPen(QPen(border, 1.0))
            p.setBrush(QBrush(pill_bg))
            p.drawRoundedRect(pill, 6.0, 6.0)
            p.setPen(text_col)
            p.drawText(pill, Qt.AlignmentFlag.AlignCenter, txt)

        # 6. Bottom-right error pill if invalid parameters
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


class ElementPreviewWidget(QWidget):
    """Left-pane live 3D / 2D preview panel for the unified Add/Build wizard."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        palette: dict[str, Any] | None = None,
        lang: str = "en",
    ) -> None:
        super().__init__(parent)
        self._lang = lang if lang in _TR else "en"
        self._tr = _TR[self._lang]
        self._pal = palette or DARK_PALETTE
        self._view_btns: dict[str, QPushButton] = {}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        # Top toolbar: [3D | XY | XZ | YZ]   [Show existing] [Reset]
        bar = QHBoxLayout()
        bar.setSpacing(6)
        track = QFrame(self)
        track.setObjectName("SegTrack")
        track.setFixedHeight(28)
        tlay = QHBoxLayout(track)
        tlay.setContentsMargins(3, 2, 3, 2)
        tlay.setSpacing(2)
        for code, lbl in (("3d", "3D"), ("xy", "XY"), ("xz", "XZ"), ("yz", "YZ")):
            b = QPushButton(lbl, track)
            b.setObjectName("SegButton")
            b.setCheckable(True)
            b.setChecked(code == "3d")
            b.setMinimumWidth(34)
            b.clicked.connect(lambda _=False, c=code: self.set_view_mode(c))
            tlay.addWidget(b)
            self._view_btns[code] = b
        bar.addWidget(track)
        bar.addStretch(1)

        self.show_existing_chk = QCheckBox(self._tr["show_existing"], self)
        self.show_existing_chk.setChecked(True)
        bar.addWidget(self.show_existing_chk)

        self.reset_btn = QPushButton(self._tr["reset"], self)
        self.reset_btn.setObjectName("ToolButton")
        self.reset_btn.setFixedHeight(26)
        bar.addWidget(self.reset_btn)
        self._toolbar_layout = bar
        lay.addLayout(bar)

        self.canvas = _PreviewCanvas(self, palette=self._pal, lang=self._lang)
        lay.addWidget(self.canvas, 1)

        # Bottom compact legend + interaction hint
        foot = QHBoxLayout()
        foot.setSpacing(10)
        self._legend_lbl = QLabel("", self)
        self._legend_lbl.setObjectName("MutedLabel")
        self._hint_lbl = QLabel(self._tr["hint_3d"], self)
        self._hint_lbl.setObjectName("MutedLabel")
        foot.addWidget(self._legend_lbl)
        foot.addStretch(1)
        foot.addWidget(self._hint_lbl)
        lay.addLayout(foot)

        self.show_existing_chk.toggled.connect(self.canvas.set_show_existing)
        self.reset_btn.clicked.connect(self.canvas.reset_view)
        self._update_legend(show_existing=True, has_feeds=False)

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self.canvas.set_palette(palette)

    def set_view_mode(self, mode: str) -> None:
        for code, btn in self._view_btns.items():
            btn.setChecked(code == mode)
        self.canvas.set_view_mode(mode)
        self._hint_lbl.setText(
            self._tr["hint_3d"] if mode == "3d" else self._tr["hint_2d"]
        )

    def set_existing_toggle_visible(self, visible: bool) -> None:
        self.show_existing_chk.setVisible(bool(visible))

    def add_toolbar_widget(self, widget: QWidget) -> None:
        self._toolbar_layout.addWidget(widget)

    def _update_legend(self, *, show_existing: bool, has_feeds: bool) -> None:
        parts = [f"● {self._tr['legend_new']}"]
        if show_existing:
            parts.insert(0, f"◦ {self._tr['legend_existing']}")
        if has_feeds:
            parts.append(f"◆ {self._tr['legend_feed']}")
        self._legend_lbl.setText("  ·  ".join(parts))

    def update_preview(
        self,
        *,
        new_wires: list[dict[str, Any]],
        existing_wires: list[dict[str, Any]] | None = None,
        feed_points: list[tuple[float, float, float]] | None = None,
        ground_mode: str = "free",
        info_text: str = "",
        error_text: str = "",
    ) -> None:
        ex = list(existing_wires or [])
        fps = list(feed_points or [])
        self.canvas.set_geometry(
            new_wires=new_wires,
            existing_wires=ex,
            feed_points=fps,
            ground_mode=ground_mode,
            info_text=info_text,
            error_text=error_text,
        )
        self._update_legend(
            show_existing=bool(ex) and not self.show_existing_chk.isHidden(),
            has_feeds=bool(fps),
        )


__all__ = ["ElementPreviewWidget", "feed_points_from_doc_dict"]
