"""Hybrid 2D + 3D interactive wire & real-world element editor (M9f+).

Features:
- Interactive 3D perspective wire viewport + synchronized 2D orthographic
  projections (XY / XZ / YZ) with smooth 60 Hz damped wheel zoom, right-drag
  pan, and rock-steady framing (never zooms in/out when selecting or dragging
  a point!).
- Adaptive grid net ON by default (automatically scaled down to mm/cm for
  UHF/microwave and 0.25–1 m for HF) + magnetic auto-connect endpoint snap
  ON by default + snapping dragged points onto net intersections in both
  2D and 3D views.
- Wire ID badges (``#1``, ``#2``, …) drawn on every wire; clicking any wire
  selects it directly in the editor AND highlights its row in the workbench
  Geometry table.
- Compact right-hand inspector (~280 px) with element selector + Add/Remove
  controls, bidirectional real-world Length (m/cm/mm + λ) and outer Diameter
  Ø [mm], compact p1/p2 coordinates, Connect-to-nearest, and Split-into-N.

Commit semantics (pinned by tests/test_m9f_wire_editor.py):
- coordinate edits (fields or drags) are PENDING until Apply; refusal keeps
  the dialog open with the reason visible, nothing commits;
- connect-to-nearest, split-into-N, add-element, and remove-element commit
  through ``win.apply_candidate`` (guarded & undoable).
"""
from __future__ import annotations

import math
from typing import Any

from ..model.builders import C_M_PER_S
from ..model.elements import (
    LENGTH_UNIT_TO_M,
    altitude_from_m,
    antenna_altitude_m,
    antenna_ground_orientation,
    auto_grid_step_m,
    delete_wire_by_id,
    delete_wires_by_ids,
    merge_wires_into_one,
    parse_altitude_to_m,
    resize_wire_real_dims,
    scale_antenna_geometry,
    scale_surface_params,
    split_wires_into,
    update_wires_properties,
    wire_real_dimensions,
)
from .controls import (
    CleanComboBox,
    attach_dialog_fullscreen_button,
    disable_wheel_scroll,
    make_undo_icon,
)
from .i18n import CATALOG
from .theme import DARK_PALETTE, SODIUM_LAYER_COLORS, build_qss

PLANES = (("xy", 0, 1), ("xz", 0, 2), ("yz", 1, 2))
AXIS_NAMES = ("x", "y", "z")


def _point_to_seg_dist2(px: float, py: float, x1: float, y1: float,
                        x2: float, y2: float) -> float:
    """Squared 2D distance from point (px, py) to segment (x1, y1)-(x2, y2)."""
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return (px - x1) ** 2 + (py - y1) ** 2
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    qx, qy = x1 + t * dx, y1 + t * dy
    return (px - qx) ** 2 + (py - qy) ** 2


def _build_collapsible_card(
    title: str,
    *,
    expanded: bool = True,
    header_right=None,
    icon_color: str = "#7A8294",
):
    """Collapsible ``InfoCard`` container (lazy PySide6 imports for headless safety)."""
    from PySide6.QtCore import QSize, Qt
    from PySide6.QtWidgets import (
        QFrame,
        QHBoxLayout,
        QPushButton,
        QVBoxLayout,
        QWidget,
    )

    from .controls import make_disclosure_icon

    card = QFrame()
    card.setObjectName("InfoCard")
    outer = QVBoxLayout(card)
    outer.setContentsMargins(8, 6, 8, 6)
    outer.setSpacing(4)

    hdr_bar = QFrame(card)
    hdr_bar.setObjectName("SectionHeaderBar")
    hdr_bar.setFixedHeight(28)
    hdr = QHBoxLayout(hdr_bar)
    hdr.setContentsMargins(6, 1, 6, 1)
    hdr.setSpacing(4)
    toggle_btn = QPushButton(hdr_bar)
    toggle_btn.setObjectName("SectionToggle")
    toggle_btn.setFlat(True)
    toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    toggle_btn.setIconSize(QSize(16, 16))
    hdr.addWidget(toggle_btn)
    hdr.addStretch(1)
    if header_right is not None:
        hdr.addWidget(header_right)
    outer.addWidget(hdr_bar)

    body = QWidget()
    body.setObjectName("CardBody")
    body_layout = QVBoxLayout(body)
    body_layout.setContentsMargins(0, 2, 0, 0)
    body_layout.setSpacing(4)
    outer.addWidget(body)

    _st = {"title": str(title), "expanded": bool(expanded)}

    def _toggle_text() -> str:
        return _st["title"].replace("&", "&&")

    def set_expanded(val: bool) -> None:
        _st["expanded"] = bool(val)
        body.setVisible(_st["expanded"])
        toggle_btn.setIcon(
            make_disclosure_icon(_st["expanded"], color=icon_color, size=16)
        )
        toggle_btn.setText(_toggle_text())

    def is_expanded() -> bool:
        return bool(_st["expanded"])

    def set_title(new_title: str) -> None:
        _st["title"] = str(new_title)
        toggle_btn.setText(_toggle_text())

    toggle_btn.clicked.connect(lambda _=False: set_expanded(not _st["expanded"]))
    set_expanded(expanded)

    card.body = body
    card.body_layout = body_layout
    card.toggle_btn = toggle_btn
    card.set_expanded = set_expanded
    card.is_expanded = is_expanded
    card.set_title = set_title
    return card


def build_wire_editor_dialog(win, row: int, lang: str = "en"):
    """Hybrid 2D+3D modal editor for the wire at table ``row``. Returns the
    QDialog, or None if the row cannot be resolved (logged)."""
    from PySide6.QtCore import QLocale, QPointF, QRectF, QSize, Qt, QTimer
    from PySide6.QtGui import (
        QColor,
        QFont,
        QKeySequence,
        QPainter,
        QPainterPath,
        QPen,
        QShortcut,
    )
    from PySide6.QtWidgets import (
        QCheckBox,
        QDialog,
        QDoubleSpinBox,
        QFrame,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QListWidget,
        QListWidgetItem,
        QPushButton,
        QScrollArea,
        QSizePolicy,
        QVBoxLayout,
        QWidget,
    )

    active_lang = lang if lang in CATALOG else "en"
    tr = CATALOG[active_lang]
    ru = active_lang == "ru"

    wire = _resolve_wire(win, row)
    if wire is None:
        return None
    init_selected: set[int] = {int(wire[0])}
    sel_model = (
        win.wire_table.selectionModel()
        if hasattr(win, "wire_table") and win.wire_table is not None
        else None
    )
    if sel_model is not None:
        rows = sorted({idx.row() for idx in sel_model.selectedRows()})
        if len(rows) < 2:
            rows = sorted({idx.row() for idx in sel_model.selectedIndexes()})
        if len(rows) >= 2 and win.doc is not None:
            all_w = [
                w for a in win.doc.to_dict()["antennas"] for w in a["wires"]
            ]
            for r in rows:
                if 0 <= r < len(all_w):
                    init_selected.add(int(all_w[r]["id"]))
    state: dict[str, Any] = {
        "wire_id": int(wire[0]),
        "data": wire[1],
        "selected_ids": init_selected,
    }
    pal_init = getattr(win, "_pal", DARK_PALETTE)
    init_step = auto_grid_step_m(win.doc)

    def _freq_hz() -> float:
        if win.doc is None:
            return 14.05e6
        if hasattr(win, "_active_freq_hz"):
            return float(win._active_freq_hz())
        return float(win.doc.meta.freq_hz)

    def _lam_m() -> float:
        return C_M_PER_S / max(_freq_hz(), 1.0)

    class _View(QWidget):
        """Orthographic 2D projection ('xy'|'xz'|'yz') with full-viewport
        adaptive grid net, smooth continuous zoom, click-to-select wire,
        wire ID badges, and net/endpoint snapping (never auto-zooms on drag)."""

        def __init__(self, plane: str):
            super().__init__()
            self.plane = plane
            self.ia, self.ib = next((a, b) for n, a, b in PLANES
                                    if n == plane)
            self.ctx: list[list[dict]] = []
            self.ctx_ids: list[int] = []
            self.main: list[dict] = []
            self.main_id: int = state["wire_id"]
            self.selected_ids: set[int] = set()
            self.circuit_markers: list[dict[str, Any]] = []
            self._marker_hits: list[tuple[QRectF, dict[str, Any]]] = []
            self.show_sources: bool = True
            self.step: float = init_step
            self.net_label: str = _fmt_real_len(init_step)
            self.snap: bool = True
            self.auto_snap_ep: bool = True
            self.on_drag = None
            self.on_drag_begin = None
            self.on_select_wire = None
            self.on_toggle_wire = None
            self.on_marker_clicked = None
            self._drag_idx: int | None = None
            self._snap_ep_pt: dict | None = None
            self._snap_grid_pt: dict | None = None
            self._tf = (1.0, 0.0, 0.0)
            self._has_fit = False
            self._user_navigated = False
            self._zoom = 1.0
            self._zoom_target = 1.0
            self._pan_x = 0.0
            self._pan_y = 0.0
            self._panning = False
            self._pan_start = QPointF()
            self._zoom_timer = QTimer(self)
            self._zoom_timer.setInterval(16)
            self._zoom_timer.timeout.connect(self._step_zoom)
            self.setMinimumSize(180, 180)
            self.setSizePolicy(QSizePolicy.Expanding,
                               QSizePolicy.Expanding)

        def set_geometry(
            self,
            ctx,
            main,
            *,
            ctx_ids: list[int] | None = None,
            main_id: int | None = None,
            selected_ids: set[int] | list[int] | tuple[int, ...] | None = None,
            circuit_markers: list[dict[str, Any]] | None = None,
            refit: bool = True,
        ) -> None:
            self.ctx, self.main = ctx, main
            if ctx_ids is not None:
                self.ctx_ids = list(ctx_ids)
            if main_id is not None:
                self.main_id = int(main_id)
            if selected_ids is not None:
                self.selected_ids = {int(i) for i in selected_ids}
            if circuit_markers is not None:
                self.circuit_markers = list(circuit_markers)
            if refit or not self._has_fit:
                self._fit()
            self.update()

        def reset_view(self) -> None:
            self._zoom = 1.0
            self._zoom_target = 1.0
            self._pan_x = 0.0
            self._pan_y = 0.0
            self._user_navigated = False
            self._zoom_timer.stop()
            self._fit()
            self.update()

        def _step_zoom(self) -> None:
            diff = self._zoom_target - self._zoom
            if abs(diff) < 1e-3:
                self._zoom = self._zoom_target
                self._zoom_timer.stop()
            else:
                self._zoom += diff * 0.32
            self.update()

        def wheelEvent(self, event):  # noqa: N802
            px = event.pixelDelta().y()
            ang = event.angleDelta().y()
            if px != 0:
                delta_log = float(px) * 0.0014
            elif ang != 0:
                delta_log = float(ang) * 0.00042
            else:
                return
            delta_log = max(-0.16, min(0.16, delta_log))
            self._user_navigated = True
            self._zoom_target = max(
                0.25, min(18.0, self._zoom_target * math.exp(delta_log)))
            if not self._zoom_timer.isActive():
                self._zoom_timer.start()
            event.accept()

        def mouseDoubleClickEvent(self, event):  # noqa: N802
            self.reset_view()
            event.accept()

        # -- transforms (world point dicts <-> view pixels) ------------
        def _mk(self, a: float, b: float) -> dict:
            p = {"x": 0.0, "y": 0.0, "z": 0.0}
            p[AXIS_NAMES[self.ia]] = a
            p[AXIS_NAMES[self.ib]] = b
            return p

        def _fit(self) -> None:
            pts = [p for w in self.ctx for p in w] + list(self.main)
            if not pts:
                return
            ax = [p[AXIS_NAMES[self.ia]] for p in pts]
            ay = [p[AXIS_NAMES[self.ib]] for p in pts]
            span_a = max(max(ax) - min(ax), 1e-6)
            span_b = max(max(ay) - min(ay), 1e-6)
            w, h = max(self.width(), 1), max(self.height(), 1)
            span_eff_a = max(span_a, 0.25 * span_b, 1e-3)
            span_eff_b = max(span_b, 0.25 * span_a, 1e-3)
            s = 0.78 * min(w / span_eff_a, h / span_eff_b)
            self._tf = (s, w / 2 - s * (min(ax) + max(ax)) / 2,
                        h / 2 - s * (min(ay) + max(ay)) / 2)
            self._has_fit = True

        def _eff_tf(self) -> tuple[float, float, float]:
            s0, oa0, ob0 = self._tf
            cx, cy = self.width() / 2.0, self._h() / 2.0
            s = s0 * self._zoom
            oa = cx + (oa0 - cx) * self._zoom + self._pan_x
            ob = cy + (ob0 - cy) * self._zoom - self._pan_y
            return s, oa, ob

        def to_view(self, p: dict) -> tuple[float, float]:
            s, oa, ob = self._eff_tf()
            return (s * p[AXIS_NAMES[self.ia]] + oa,
                    self._h() - (s * p[AXIS_NAMES[self.ib]] + ob))

        def to_world(self, vx: float, vy: float) -> tuple[float, float]:
            s, oa, ob = self._eff_tf()
            return ((vx - oa) / s, (self._h() - vy - ob) / s)

        def _h(self) -> int:
            return max(self.height(), 1)

        def resizeEvent(self, event):  # noqa: N802
            if not self._user_navigated:
                self._fit()
            super().resizeEvent(event)

        # -- painting ---------------------------------------------------
        def paintEvent(self, event):  # noqa: N802
            pal = getattr(win, "_pal", DARK_PALETTE)
            is_dark = bool(pal.get("is_dark", True))
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing)
            frame_r = QRectF(
                0.5, 0.5, max(1.0, float(self.width()) - 1.0),
                max(1.0, float(self.height()) - 1.0),
            )
            clip_path = QPainterPath()
            clip_path.addRoundedRect(frame_r, 10.0, 10.0)
            p.save()
            p.setClipPath(clip_path)
            p.fillRect(self.rect(), QColor(pal["axes_bg"]))

            # Full-viewport adaptive grid net + subtle intersection dots
            if self.step > 0:
                wa0, wb0 = self.to_world(0.0, float(self._h()))
                wa1, wb1 = self.to_world(float(self.width()), 0.0)
                lo_a, hi_a = min(wa0, wa1), max(wa0, wa1)
                lo_b, hi_b = min(wb0, wb1), max(wb0, wb1)
                # Auto-coarsen drawn net lines if user zooms very far out
                draw_step = self.step
                while ((hi_a - lo_a) / draw_step > 120
                       or (hi_b - lo_b) / draw_step > 120):
                    draw_step *= 2.0
                k0a = int(math.floor(lo_a / draw_step))
                k1a = int(math.ceil(hi_a / draw_step))
                k0b = int(math.floor(lo_b / draw_step))
                k1b = int(math.ceil(hi_b / draw_step))
                grid_col = QColor(pal["grid"])
                p.setPen(QPen(grid_col, 0.85))
                xs_px: list[float] = []
                ys_px: list[float] = []
                for k in range(k0a, k1a + 1):
                    vx, _ = self.to_view(self._mk(k * draw_step, 0.0))
                    xs_px.append(vx)
                    p.drawLine(QPointF(vx, 0.0), QPointF(vx, float(self._h())))
                for k in range(k0b, k1b + 1):
                    _, vy = self.to_view(self._mk(0.0, k * draw_step))
                    ys_px.append(vy)
                    p.drawLine(QPointF(0.0, vy), QPointF(float(self.width()), vy))
                # Draw subtle net dots when cells are spacious enough (>= 18 px)
                if len(xs_px) >= 2 and abs(xs_px[1] - xs_px[0]) >= 18.0:
                    dot_col = QColor(pal["grid_major"])
                    dot_col.setAlpha(130)
                    p.setPen(QPen(dot_col, 2.2))
                    for vx in xs_px:
                        for vy in ys_px:
                            p.drawPoint(QPointF(vx, vy))

            # Origin crosshair axes (only when inside viewport)
            ox, oy = self.to_view({"x": 0.0, "y": 0.0, "z": 0.0})
            p.setPen(QPen(QColor(pal["grid_major"]), 1.0, Qt.DashLine))
            if -2.0 <= oy <= self.height() + 2.0:
                p.drawLine(QPointF(0.0, oy), QPointF(float(self.width()), oy))
            if -2.0 <= ox <= self.width() + 2.0:
                p.drawLine(QPointF(ox, 0.0), QPointF(ox, float(self.height())))

            # Ground plane z = 0 line + subtle below-ground band on XZ / YZ
            # (only applicable when ground mode is perfect or real)
            inst = bool(pal.get("instrument_mode", False))
            gmode_2d = (win.doc.ground.mode if win.doc is not None else "free")
            if (self.ib == 2 and gmode_2d != "free"
                    and getattr(self, "show_ground", True)):
                gmode = gmode_2d
                if inst:
                    if gmode == "real":
                        g_fill = QColor(156, 98, 28, 38)
                        g_line = QColor("#9E631B")
                    else:
                        g_fill = QColor(196, 128, 36, 32)
                        g_line = QColor("#B87822")
                elif gmode == "real":
                    g_fill = QColor(168, 128, 88, 34 if is_dark else 42)
                    g_line = QColor("#C49464" if is_dark else "#8C633B")
                else:
                    g_fill = QColor(78, 152, 200, 30 if is_dark else 38)
                    g_line = QColor("#5FA8D3" if is_dark else "#366D8F")
                h_view = float(self._h())
                if oy < h_view:
                    y_top = max(0.0, oy)
                    p.fillRect(
                        QRectF(0.0, y_top, float(self.width()),
                               max(0.0, h_view - y_top)),
                        g_fill,
                    )
                if -2.0 <= oy <= h_view + 2.0:
                    p.setPen(QPen(g_line, 1.5))
                    p.drawLine(QPointF(0.0, oy), QPointF(float(self.width()), oy))
                    gf = QFont(self.font())
                    gf.setPointSizeF(7.8)
                    p.setFont(gf)
                    p.setPen(g_line)
                    glbl = ("z=0 (земля)" if ru else "z=0 (ground)")
                    p.drawText(QPointF(6.0, max(12.0, oy - 3.0)), glbl)

            small = QFont(self.font())
            small.setPointSizeF(8.2)
            p.setFont(small)

            # Context wires + wire ID badges
            amber = QColor("#FF9F0A" if is_dark else "#D97706")
            amber_bg = "#FF9F0A" if is_dark else "#D97706"
            amber_fg = "#000000" if is_dark else "#FFFFFF"
            for idx, w in enumerate(self.ctx):
                x1, y1 = self.to_view(w[0])
                x2, y2 = self.to_view(w[1])
                wid_c = (
                    int(self.ctx_ids[idx]) if idx < len(self.ctx_ids) else None
                )
                is_sel = wid_c is not None and wid_c in self.selected_ids
                if is_sel:
                    p.setPen(QPen(amber, 2.6))
                    p.drawLine(QPointF(x1, y1), QPointF(x2, y2))
                    p.setBrush(amber)
                else:
                    p.setPen(QPen(QColor(pal["muted"]), 2.0))
                    p.drawLine(QPointF(x1, y1), QPointF(x2, y2))
                    p.setBrush(QColor(pal["muted"]))
                p.drawEllipse(QPointF(x1, y1), 2.8, 2.8)
                p.drawEllipse(QPointF(x2, y2), 2.8, 2.8)
                p.setBrush(Qt.NoBrush)
                if wid_c is not None:
                    if is_sel:
                        _draw_id_badge(
                            p, 0.5 * (x1 + x2), 0.5 * (y1 + y2),
                            f"#{wid_c}",
                            bg=amber_bg, fg=amber_fg, active=True,
                        )
                    else:
                        _draw_id_badge(
                            p, 0.5 * (x1 + x2), 0.5 * (y1 + y2),
                            f"#{wid_c}",
                            bg="#170D02" if inst else ("#22252E" if is_dark else "#ECEFF5"),
                            fg=pal["muted"], active=False,
                        )

            # Active wire + ID badge + draggable endpoint handles
            if len(self.main) == 2:
                x1, y1 = self.to_view(self.main[0])
                x2, y2 = self.to_view(self.main[1])
                p.setPen(QPen(QColor(pal.get("lobe_stroke", "#FF6B5B")), 3.0))
                p.drawLine(QPointF(x1, y1), QPointF(x2, y2))
                has_mid_mk = getattr(self, "show_sources", True) and any(
                    int(mk["wire_id"]) == int(self.main_id)
                    and 0.4 <= float(mk.get("t_frac", 0.5)) <= 0.6
                    for mk in self.circuit_markers
                )
                id_my = 0.5 * (y1 + y2) + (24.0 if has_mid_mk else 0.0)
                _draw_id_badge(
                    p, 0.5 * (x1 + x2), id_my,
                    f"#{self.main_id}",
                    bg=pal["accent"],
                    fg=pal.get("accent_fg", "#FFFFFF"),
                    active=True,
                )
                p.setBrush(QColor(pal["accent"]))
                p.setPen(QPen(QColor(pal["text"]), 1.3))
                for i in (0, 1):
                    x, y = self.to_view(self.main[i])
                    p.drawEllipse(QPointF(x, y), 5.2, 5.2)

            # Snap target highlight (green = endpoint junction, cyan = net point)
            self._marker_hits = []
            if getattr(self, "show_sources", True):
                for mk in self.circuit_markers:
                    xyz = mk["xyz"]
                    mp = {"x": float(xyz[0]), "y": float(xyz[1]), "z": float(xyz[2])}
                    mx, my = self.to_view(mp)
                    hr = _draw_circuit_marker_badge(
                        p, mx, my, mk, is_dark=is_dark, instrument_mode=inst
                    )
                    self._marker_hits.append((hr, mk))

            if self._snap_ep_pt is not None:
                sx, sy = self.to_view(self._snap_ep_pt)
                p.setPen(QPen(QColor("#FFE066" if inst else "#30D158"), 2.3))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(QPointF(sx, sy), 9.0, 9.0)
            elif self._snap_grid_pt is not None:
                sx, sy = self.to_view(self._snap_grid_pt)
                p.setPen(QPen(QColor("#FF9E1B" if inst else "#4CE0FF"), 1.8))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(QPointF(sx, sy), 7.5, 7.5)

            # Plane caption + real-world scale bar
            p.setFont(small)
            p.setPen(QColor(pal["muted"]))
            lbl = (f"{self.plane.upper()} "
                   f"({AXIS_NAMES[self.ia].upper()}/{AXIS_NAMES[self.ib].upper()})")
            if self.step > 0:
                lbl += f" · net {self.net_label or _fmt_real_len(self.step)}"
            p.drawText(8, 15, lbl)
            s_eff, _, _ = self._eff_tf()
            if s_eff > 1e-6:
                bar_world = _nice_scale_length(64.0 / s_eff)
                bar_px = bar_world * s_eff
                bx = self.width() - bar_px - 10
                by = self.height() - 12
                p.setPen(QPen(QColor(pal["muted"]), 1.5))
                p.drawLine(QPointF(bx, by), QPointF(bx + bar_px, by))
                p.drawLine(QPointF(bx, by - 3), QPointF(bx, by + 3))
                p.drawLine(QPointF(bx + bar_px, by - 3),
                           QPointF(bx + bar_px, by + 3))
                p.drawText(QPointF(bx, by - 5), _fmt_real_len(bar_world))
            p.restore()
            p.setPen(QPen(QColor(pal["hairline"]), 1.0))
            p.setBrush(Qt.NoBrush)
            p.drawPath(clip_path)
            p.end()

        # -- dragging, clicking to select wire, and panning --------------
        def mousePressEvent(self, event):  # noqa: N802
            pos = event.position()
            if event.button() in (Qt.MouseButton.RightButton,
                                  Qt.MouseButton.MiddleButton):
                self._panning = True
                self._user_navigated = True
                self._pan_start = pos
                self.setCursor(Qt.ClosedHandCursor)
                event.accept()
                return
            if event.button() != Qt.MouseButton.LeftButton:
                event.ignore()
                return
            is_multi = bool(
                event.modifiers()
                & (
                    Qt.KeyboardModifier.ShiftModifier
                    | Qt.KeyboardModifier.ControlModifier
                    | Qt.KeyboardModifier.MetaModifier
                )
            )
            if is_multi and self.on_toggle_wire is not None:
                best_d2, best_wid = 100.0, None  # 10 px hit corridor
                if len(self.main) == 2:
                    x1, y1 = self.to_view(self.main[0])
                    x2, y2 = self.to_view(self.main[1])
                    d2 = _point_to_seg_dist2(pos.x(), pos.y(), x1, y1, x2, y2)
                    if d2 <= best_d2:
                        best_d2, best_wid = d2, int(self.main_id)
                for idx, w in enumerate(self.ctx):
                    if idx >= len(self.ctx_ids):
                        break
                    x1, y1 = self.to_view(w[0])
                    x2, y2 = self.to_view(w[1])
                    d2 = _point_to_seg_dist2(pos.x(), pos.y(), x1, y1, x2, y2)
                    if d2 <= best_d2:
                        best_d2, best_wid = d2, int(self.ctx_ids[idx])
                if best_wid is not None:
                    self._user_navigated = True
                    self.on_toggle_wire(best_wid)
                    event.accept()
                    return
            # 1. Check active wire's endpoint handles first (12 px pickup)
            if len(self.main) == 2 and self.on_drag is not None:
                best, bi = 1e18, None
                for i in (0, 1):
                    vx, vy = self.to_view(self.main[i])
                    d2 = (vx - pos.x()) ** 2 + (vy - pos.y()) ** 2
                    if d2 < best:
                        best, bi = d2, i
                if best <= 144:
                    if self.on_drag_begin is not None:
                        self.on_drag_begin()
                    self._drag_idx = bi
                    self._user_navigated = True
                    event.accept()
                    return
            # 1b. Check connected feed/load circuit markers (click to edit)
            if self.on_marker_clicked is not None:
                for hr, mk in reversed(self._marker_hits):
                    if hr.contains(pos):
                        self.on_marker_clicked(mk)
                        event.accept()
                        return
            # 2. Check clicking on any context wire -> select that element!
            if self.on_select_wire is not None and self.ctx_ids:
                best_d2, best_wid = 100.0, None  # 10 px hit corridor
                for idx, w in enumerate(self.ctx):
                    if idx >= len(self.ctx_ids):
                        break
                    x1, y1 = self.to_view(w[0])
                    x2, y2 = self.to_view(w[1])
                    d2 = _point_to_seg_dist2(pos.x(), pos.y(), x1, y1, x2, y2)
                    if d2 <= best_d2:
                        best_d2, best_wid = d2, self.ctx_ids[idx]
                if best_wid is not None:
                    self._user_navigated = True
                    self.on_select_wire(best_wid)
                    event.accept()
                    return
            # 3. Not dragging a point or selecting a wire -> shift/pan diagram!
            self._panning = True
            self._user_navigated = True
            self._pan_start = pos
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()

        def mouseMoveEvent(self, event):  # noqa: N802
            pos = event.position()
            if self._panning:
                dp = pos - self._pan_start
                self._pan_start = pos
                self._pan_x += dp.x()
                self._pan_y += dp.y()
                self.update()
                event.accept()
                return
            if self._drag_idx is None:
                return
            a, b = self.to_world(pos.x(), pos.y())
            self._snap_ep_pt = None
            self._snap_grid_pt = None

            # 1. Magnetic auto-connect onto OTHER wires' exact endpoints
            if self.auto_snap_ep and self.ctx:
                best_d2 = 169.0  # 13 px snap radius
                snap_pt = None
                for w in self.ctx:
                    for ep in w:
                        ex, ey = self.to_view(ep)
                        d2 = (ex - pos.x()) ** 2 + (ey - pos.y()) ** 2
                        if d2 <= best_d2:
                            best_d2, snap_pt = d2, ep
                if snap_pt is not None:
                    self._snap_ep_pt = snap_pt
                    self.on_drag(
                        self.plane, self._drag_idx,
                        float(snap_pt[AXIS_NAMES[self.ia]]),
                        float(snap_pt[AXIS_NAMES[self.ib]]),
                        snap_full=snap_pt,
                    )
                    self.update()
                    event.accept()
                    return

            # 2. Snap to grid net intersection point when net snap is ON
            if self.step > 0 and self.snap:
                a = round(a / self.step) * self.step
                b = round(b / self.step) * self.step
                self._snap_grid_pt = self._mk(a, b)
            self.on_drag(self.plane, self._drag_idx, a, b)
            event.accept()

        def mouseReleaseEvent(self, event):  # noqa: N802
            if self._panning:
                self._panning = False
                self.unsetCursor()
                event.accept()
                return
            self._drag_idx = None
            self._snap_ep_pt = None
            self._snap_grid_pt = None
            self.update()
            event.accept()

    class _View3DHybrid(QWidget):
        """Pure-QPainter interactive 3D wire viewport: 60fps orbit, smooth
        zoom, adaptive 3D reference net plane, wire ID badges, click-to-select
        wire, and direct 3D endpoint dragging with net + endpoint snap."""

        def __init__(self):
            super().__init__()
            self.ctx: list[list[dict]] = []
            self.ctx_ids: list[int] = []
            self.main: list[dict] = []
            self.main_id: int = state["wire_id"]
            self.selected_ids: set[int] = set()
            self.circuit_markers: list[dict[str, Any]] = []
            self._marker_hits: list[tuple[QRectF, dict[str, Any]]] = []
            self.show_sources: bool = True
            self.step: float = init_step
            self.net_label: str = _fmt_real_len(init_step)
            self.snap: bool = True
            self.axis_lock: str = "free"
            self.auto_snap_ep: bool = True
            self.on_drag_3d = None
            self.on_drag_begin = None
            self.on_select_wire = None
            self.on_toggle_wire = None
            self.on_marker_clicked = None
            self._press_mods = Qt.KeyboardModifier.NoModifier
            self._yaw = math.radians(38.0)
            self._pitch = math.radians(24.0)
            self._zoom = 1.0
            self._zoom_target = 1.0
            self._pan_x = 0.0
            self._pan_y = 0.0
            self._center = (0.0, 0.0, 0.0)
            self._scale = 40.0
            self._has_fit = False
            self._user_navigated = False
            self._orbiting = False
            self._panning = False
            self._press_pos = QPointF()
            self._last_pos = QPointF()
            self._drag_idx: int | None = None
            self._drag_anchor: tuple[float, float, float] | None = None
            self._drag_px0 = QPointF()
            self._snap_ep_pt: dict | None = None
            self._snap_grid_xyz: tuple[float, float, float] | None = None
            self._zoom_timer = QTimer(self)
            self._zoom_timer.setInterval(16)
            self._zoom_timer.timeout.connect(self._step_zoom)
            self.setMinimumSize(250, 240)
            self.setSizePolicy(QSizePolicy.Expanding,
                               QSizePolicy.Expanding)

        def set_geometry(
            self,
            ctx,
            main,
            *,
            ctx_ids: list[int] | None = None,
            main_id: int | None = None,
            selected_ids: set[int] | list[int] | tuple[int, ...] | None = None,
            circuit_markers: list[dict[str, Any]] | None = None,
            refit: bool = True,
        ) -> None:
            self.ctx, self.main = ctx, main
            if ctx_ids is not None:
                self.ctx_ids = list(ctx_ids)
            if main_id is not None:
                self.main_id = int(main_id)
            if selected_ids is not None:
                self.selected_ids = {int(i) for i in selected_ids}
            if circuit_markers is not None:
                self.circuit_markers = list(circuit_markers)
            if refit or not self._has_fit:
                self._fit()
            self.update()

        def reset_view(self) -> None:
            self._yaw = math.radians(38.0)
            self._pitch = math.radians(24.0)
            self._zoom = 1.0
            self._zoom_target = 1.0
            self._pan_x = 0.0
            self._pan_y = 0.0
            self._user_navigated = False
            self._zoom_timer.stop()
            self._fit()
            self.update()

        def _fit(self) -> None:
            pts = [p for w in self.ctx for p in w] + list(self.main)
            if not pts:
                return
            xs = [p["x"] for p in pts]
            ys = [p["y"] for p in pts]
            zs = [p["z"] for p in pts]
            cx = 0.5 * (min(xs) + max(xs))
            cy = 0.5 * (min(ys) + max(ys))
            cz = 0.5 * (min(zs) + max(zs))
            self._center = (cx, cy, cz)
            rad = max(
                math.sqrt((p["x"] - cx) ** 2 + (p["y"] - cy) ** 2
                          + (p["z"] - cz) ** 2)
                for p in pts
            )
            rad = max(rad, 0.05)
            side = max(min(self.width(), self.height()), 120)
            self._scale = 0.36 * side / rad
            self._has_fit = True

        def _basis(self):
            cy, sy = math.cos(self._yaw), math.sin(self._yaw)
            cp, sp = math.cos(self._pitch), math.sin(self._pitch)
            right = (-sy, cy, 0.0)
            up = (-sp * cy, -sp * sy, cp)
            fwd = (cp * cy, cp * sy, sp)
            return right, up, fwd

        def _proj(self, xyz: tuple[float, float, float]) -> tuple[float, float]:
            right, up, _fwd = self._basis()
            dx = xyz[0] - self._center[0]
            dy = xyz[1] - self._center[1]
            dz = xyz[2] - self._center[2]
            rx = dx * right[0] + dy * right[1] + dz * right[2]
            ry = dx * up[0] + dy * up[1] + dz * up[2]
            s = self._scale * self._zoom
            sx = self.width() / 2.0 + self._pan_x + rx * s
            sy = self.height() / 2.0 + self._pan_y - ry * s
            return sx, sy

        def _step_zoom(self) -> None:
            diff = self._zoom_target - self._zoom
            if abs(diff) < 1e-3:
                self._zoom = self._zoom_target
                self._zoom_timer.stop()
            else:
                self._zoom += diff * 0.32
            self.update()

        def wheelEvent(self, event):  # noqa: N802
            px = event.pixelDelta().y()
            ang = event.angleDelta().y()
            if px != 0:
                delta_log = float(px) * 0.0014
            elif ang != 0:
                delta_log = float(ang) * 0.00042
            else:
                return
            delta_log = max(-0.16, min(0.16, delta_log))
            self._user_navigated = True
            self._zoom_target = max(
                0.25, min(18.0, self._zoom_target * math.exp(delta_log)))
            if not self._zoom_timer.isActive():
                self._zoom_timer.start()
            event.accept()

        def mouseDoubleClickEvent(self, event):  # noqa: N802
            self.reset_view()
            event.accept()

        def resizeEvent(self, event):  # noqa: N802
            if not self._user_navigated:
                self._fit()
            super().resizeEvent(event)

        def paintEvent(self, event):  # noqa: N802
            pal = getattr(win, "_pal", DARK_PALETTE)
            is_dark = bool(pal.get("is_dark", True))
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing)
            frame_r = QRectF(
                0.5, 0.5, max(1.0, float(self.width()) - 1.0),
                max(1.0, float(self.height()) - 1.0),
            )
            clip_path = QPainterPath()
            clip_path.addRoundedRect(frame_r, 10.0, 10.0)
            p.save()
            p.setClipPath(clip_path)
            p.fillRect(self.rect(), QColor(pal["axes_bg"]))

            # Volumetric 3D Grid Net (camera-aware back XY/XZ/YZ planes +
            # 3D lattice points for complex multi-axis antennas)
            back_planes: tuple[float, float, float] | None = None
            if self.step > 0:
                pts_all = [pt for w in self.ctx for pt in w] + list(self.main)
                if pts_all:
                    xs_a = [pt["x"] for pt in pts_all]
                    ys_a = [pt["y"] for pt in pts_all]
                    zs_a = [pt["z"] for pt in pts_all]
                    min_x, max_x = min(xs_a), max(xs_a)
                    min_y, max_y = min(ys_a), max(ys_a)
                    min_z, max_z = min(zs_a), max(zs_a)
                else:
                    cx0, cy0, cz0 = self._center
                    min_x = max_x = cx0
                    min_y = max_y = cy0
                    min_z = max_z = cz0

                max_span = max(max_x - min_x, max_y - min_y, max_z - min_z,
                               self.step * 4.0)
                step_vis = self.step
                while max_span / step_vis > 6.5:
                    step_vis *= 2.0

                def _grid_ticks(lo: float, hi: float, pad: int = 1):
                    k0 = int(math.floor(lo / step_vis)) - pad
                    k1 = int(math.ceil(hi / step_vis)) + pad
                    if k1 - k0 < 2:
                        mid = (k0 + k1) // 2
                        k0, k1 = mid - 1, mid + 1
                    return [k * step_vis for k in range(k0, k1 + 1)]

                gx = _grid_ticks(min_x, max_x, pad=1)
                gy = _grid_ticks(min_y, max_y, pad=1)
                has_3d_z = (max_z - min_z) > 1e-4
                gz = (_grid_ticks(min_z, max_z, pad=1)
                      if has_3d_z
                      else [round(min_z / step_vis) * step_vis,
                            round(min_z / step_vis) * step_vis + step_vis])

                _right, _up, fwd = self._basis()
                x_back = gx[0] if fwd[0] >= 0.0 else gx[-1]
                y_back = gy[0] if fwd[1] >= 0.0 else gy[-1]
                z_back = gz[0] if fwd[2] >= 0.0 else gz[-1]
                back_planes = (x_back, y_back, z_back)

                # Plane lines: XY floor (stronger), XZ & YZ back walls (subtle)
                gcol_xy = QColor(pal["grid"])
                gcol_xy.setAlpha(180 if is_dark else 200)
                p.setPen(QPen(gcol_xy, 0.85))
                for xv in gx:
                    p.drawLine(QPointF(*self._proj((xv, gy[0], z_back))),
                               QPointF(*self._proj((xv, gy[-1], z_back))))
                for yv in gy:
                    p.drawLine(QPointF(*self._proj((gx[0], yv, z_back))),
                               QPointF(*self._proj((gx[-1], yv, z_back))))

                gcol_wall = QColor(pal["grid"])
                gcol_wall.setAlpha(105 if has_3d_z else 65)
                p.setPen(QPen(gcol_wall, 0.75))
                # Back XZ wall (at y = y_back)
                for xv in gx:
                    p.drawLine(QPointF(*self._proj((xv, y_back, gz[0]))),
                               QPointF(*self._proj((xv, y_back, gz[-1]))))
                for zv in gz:
                    p.drawLine(QPointF(*self._proj((gx[0], y_back, zv))),
                               QPointF(*self._proj((gx[-1], y_back, zv))))
                # Back YZ wall (at x = x_back)
                for yv in gy:
                    p.drawLine(QPointF(*self._proj((x_back, yv, gz[0]))),
                               QPointF(*self._proj((x_back, yv, gz[-1]))))
                for zv in gz:
                    p.drawLine(QPointF(*self._proj((x_back, gy[0], zv))),
                               QPointF(*self._proj((x_back, gy[-1], zv))))

                # 3D grid lattice points (plane nodes + interior 3D nodes)
                dot_plane = QColor(pal["grid_major"])
                dot_plane.setAlpha(165 if is_dark else 190)
                p.setPen(QPen(dot_plane, 2.3))
                for xv in gx:
                    for yv in gy:
                        p.drawPoint(QPointF(*self._proj((xv, yv, z_back))))
                if has_3d_z:
                    dot_3d = QColor(pal["accent"])
                    dot_3d.setAlpha(115 if is_dark else 135)
                    p.setPen(QPen(dot_3d, 2.5))
                    for zv in gz:
                        if abs(zv - z_back) < 1e-12:
                            continue
                        for xv in gx:
                            for yv in gy:
                                p.drawPoint(QPointF(*self._proj((xv, yv, zv))))
                else:
                    dot_z = QColor(pal["grid_major"])
                    dot_z.setAlpha(110)
                    p.setPen(QPen(dot_z, 2.0))
                    for zv in gz:
                        if abs(zv - z_back) < 1e-12:
                            continue
                        for xv in gx:
                            p.drawPoint(QPointF(*self._proj((xv, y_back, zv))))
                        for yv in gy:
                            p.drawPoint(QPointF(*self._proj((x_back, yv, zv))))

            # Translucent z = 0 ground sheet in 3D hybrid view (only when ground active)
            inst = bool(pal.get("instrument_mode", False))
            gmode_3d = (win.doc.ground.mode if win.doc is not None else "free")
            if gmode_3d != "free" and getattr(self, "show_ground", True):
                gmode = gmode_3d
                if inst:
                    if gmode == "real":
                        g_fill = QColor(156, 98, 28, 42)
                        g_edge = QColor("#9E631B")
                    else:
                        g_fill = QColor(196, 128, 36, 36)
                        g_edge = QColor("#B87822")
                elif gmode == "real":
                    g_fill = QColor(168, 128, 88, 36 if is_dark else 42)
                    g_edge = QColor("#B88B5A" if is_dark else "#8C633B")
                else:
                    g_fill = QColor(78, 152, 200, 32 if is_dark else 38)
                    g_edge = QColor("#5FA8D3" if is_dark else "#366D8F")
                all_p = [w[0] for w in self.ctx] + [w[1] for w in self.ctx] + list(self.main)
                if all_p:
                    xs_g = [pt["x"] for pt in all_p]
                    ys_g = [pt["y"] for pt in all_p]
                    zs_g = [pt["z"] for pt in all_p]
                    cx_g = 0.5 * (min(xs_g) + max(xs_g))
                    cy_g = 0.5 * (min(ys_g) + max(ys_g))
                    span_xy_g = max(max(xs_g) - min(xs_g), max(ys_g) - min(ys_g))
                    span_3d_g = max(span_xy_g, max(zs_g) - min(zs_g), 0.25)
                    half_g = min(
                        max(0.75 * span_xy_g,
                            0.35 * max(abs(z) for z in zs_g),
                            0.25),
                        max(3.5 * span_3d_g, 6.0),
                    )
                else:
                    cx_g = cy_g = 0.0
                    half_g = 1.0
                corners = [
                    QPointF(*self._proj((cx_g - half_g, cy_g - half_g, 0.0))),
                    QPointF(*self._proj((cx_g + half_g, cy_g - half_g, 0.0))),
                    QPointF(*self._proj((cx_g + half_g, cy_g + half_g, 0.0))),
                    QPointF(*self._proj((cx_g - half_g, cy_g + half_g, 0.0))),
                ]
                gpath = QPainterPath()
                gpath.moveTo(corners[0])
                for c_pt in corners[1:]:
                    gpath.lineTo(c_pt)
                gpath.closeSubpath()
                p.fillPath(gpath, g_fill)
                p.setPen(QPen(g_edge, 1.1, Qt.DashLine))
                p.drawPath(gpath)
                # Projected wire shadow on z = 0 ground sheet
                sh_col = QColor("#FFD60A" if is_dark else "#4A3219")
                sh_col.setAlpha(155 if is_dark else 145)
                p.setPen(QPen(sh_col, 1.6))
                for seg_pts in [*self.ctx, self.main]:
                    if len(seg_pts) >= 2:
                        s1 = QPointF(*self._proj((seg_pts[0]["x"], seg_pts[0]["y"], 0.0)))
                        s2 = QPointF(*self._proj((seg_pts[1]["x"], seg_pts[1]["y"], 0.0)))
                        p.drawLine(s1, s2)

            # Color-coded world axes
            ax_len = max(0.22 * min(self.width(), self.height())
                         / max(self._scale, 1e-6), 1e-6)
            ox, oy = self._proj((0.0, 0.0, 0.0))
            small = QFont(self.font())
            small.setPointSizeF(8.2)
            p.setFont(small)
            ax_specs_3d = (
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
            for vec, col, name in ax_specs_3d:
                ex, ey = self._proj(vec)
                p.setPen(QPen(QColor(col), 1.6))
                p.drawLine(QPointF(ox, oy), QPointF(ex, ey))
                p.drawText(QPointF(ex + 3, ey + 3), name)

            # Context wires + ID badges
            amber = QColor("#FF9F0A" if is_dark else "#D97706")
            amber_bg = "#FF9F0A" if is_dark else "#D97706"
            amber_fg = "#000000" if is_dark else "#FFFFFF"
            for idx, w in enumerate(self.ctx):
                a = self._proj((w[0]["x"], w[0]["y"], w[0]["z"]))
                b = self._proj((w[1]["x"], w[1]["y"], w[1]["z"]))
                wid_c = (
                    int(self.ctx_ids[idx]) if idx < len(self.ctx_ids) else None
                )
                is_sel = wid_c is not None and wid_c in self.selected_ids
                if is_sel:
                    p.setPen(QPen(amber, 2.6))
                    p.drawLine(QPointF(*a), QPointF(*b))
                    p.setBrush(amber)
                else:
                    p.setPen(QPen(QColor(pal["muted"]), 2.0))
                    p.drawLine(QPointF(*a), QPointF(*b))
                    p.setBrush(QColor(pal["muted"]))
                p.drawEllipse(QPointF(*a), 3.0, 3.0)
                p.drawEllipse(QPointF(*b), 3.0, 3.0)
                p.setBrush(Qt.NoBrush)
                if wid_c is not None:
                    if is_sel:
                        _draw_id_badge(
                            p, 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]),
                            f"#{wid_c}",
                            bg=amber_bg, fg=amber_fg, active=True,
                        )
                    else:
                        _draw_id_badge(
                            p, 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]),
                            f"#{wid_c}",
                            bg="#170D02" if inst else ("#22252E" if is_dark else "#ECEFF5"),
                            fg=pal["muted"], active=False,
                        )

            # Active wire + ID badge + handles
            if len(self.main) == 2:
                a = self._proj((self.main[0]["x"], self.main[0]["y"],
                                self.main[0]["z"]))
                b = self._proj((self.main[1]["x"], self.main[1]["y"],
                                self.main[1]["z"]))
                p.setPen(QPen(QColor(pal.get("lobe_stroke", "#FF6B5B")), 3.2))
                p.drawLine(QPointF(*a), QPointF(*b))
                has_mid_mk = getattr(self, "show_sources", True) and any(
                    int(mk["wire_id"]) == int(self.main_id)
                    and 0.4 <= float(mk.get("t_frac", 0.5)) <= 0.6
                    for mk in self.circuit_markers
                )
                id_my = 0.5 * (a[1] + b[1]) + (24.0 if has_mid_mk else 0.0)
                _draw_id_badge(
                    p, 0.5 * (a[0] + b[0]), id_my,
                    f"#{self.main_id}",
                    bg=pal["accent"],
                    fg=pal.get("accent_fg", "#FFFFFF"),
                    active=True,
                )
                p.setBrush(QColor(pal["accent"]))
                p.setPen(QPen(QColor(pal["text"]), 1.4))
                for idx, pt in enumerate((a, b)):
                    p.drawEllipse(QPointF(*pt), 5.6, 5.6)
                    p.drawText(QPointF(pt[0] + 7, pt[1] - 4),
                               "p1" if idx == 0 else "p2")

            self._marker_hits = []
            if getattr(self, "show_sources", True):
                for mk in self.circuit_markers:
                    xyz = mk["xyz"]
                    mx, my = self._proj((float(xyz[0]), float(xyz[1]), float(xyz[2])))
                    hr = _draw_circuit_marker_badge(
                        p, mx, my, mk, is_dark=is_dark, instrument_mode=inst
                    )
                    self._marker_hits.append((hr, mk))

            # Snap highlight
            if self._snap_ep_pt is not None:
                sp = self._proj((self._snap_ep_pt["x"],
                                 self._snap_ep_pt["y"],
                                 self._snap_ep_pt["z"]))
                p.setPen(QPen(QColor("#FFE066" if inst else "#30D158"), 2.4))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(QPointF(*sp), 10.0, 10.0)
            elif self._snap_grid_xyz is not None:
                sx3, sy3, sz3 = self._snap_grid_xyz
                sp = self._proj((sx3, sy3, sz3))
                snap_g_col = QColor("#FF9E1B" if inst else "#4CE0FF")
                if back_planes is not None:
                    xb, yb, zb = back_planes
                    p.setPen(QPen(snap_g_col, 1.0, Qt.DashLine))
                    for tgt in ((sx3, sy3, zb), (sx3, yb, sz3), (xb, sy3, sz3)):
                        p.drawLine(QPointF(*sp), QPointF(*self._proj(tgt)))
                p.setPen(QPen(snap_g_col, 1.9))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(QPointF(*sp), 8.0, 8.0)

            p.setPen(QColor(pal["muted"]))
            lock_s = ("" if self.axis_lock == "free"
                      else f" · {self.axis_lock.upper()}")
            net_s = (f" · net {self.net_label}"
                     if (self.step > 0 and self.net_label) else "")
            hint = ("3D (вращ · Shift=сдвиг · клик=выб)"
                    if ru else "3D (orbit · Shift=pan · click=select)")
            p.drawText(8, 15, hint + lock_s + net_s)
            p.restore()
            p.setPen(QPen(QColor(pal["hairline"]), 1.0))
            p.setBrush(Qt.NoBrush)
            p.drawPath(clip_path)
            p.end()

        def mousePressEvent(self, event):  # noqa: N802
            pos = event.position()
            self._press_pos = pos
            self._press_mods = event.modifiers()
            is_shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            if (event.button() in (Qt.MouseButton.RightButton,
                                   Qt.MouseButton.MiddleButton)
                    or (event.button() == Qt.MouseButton.LeftButton and is_shift)):
                self._panning = True
                self._user_navigated = True
                self._last_pos = pos
                self.setCursor(Qt.ClosedHandCursor)
                event.accept()
                return
            if event.button() == Qt.MouseButton.LeftButton:
                # 1. Endpoint handle grab
                if len(self.main) == 2 and self.on_drag_3d is not None:
                    best, bi = 196.0, None
                    for i in (0, 1):
                        pt = self.main[i]
                        px, py = self._proj((pt["x"], pt["y"], pt["z"]))
                        d2 = (px - pos.x()) ** 2 + (py - pos.y()) ** 2
                        if d2 <= best:
                            best, bi = d2, i
                    if bi is not None:
                        if self.on_drag_begin is not None:
                            self.on_drag_begin()
                        self._drag_idx = bi
                        self._user_navigated = True
                        pt = self.main[bi]
                        self._drag_anchor = (pt["x"], pt["y"], pt["z"])
                        self._drag_px0 = pos
                        event.accept()
                        return
                self._orbiting = True
                self._last_pos = pos
                event.accept()

        def mouseMoveEvent(self, event):  # noqa: N802
            pos = event.position()
            if self._panning:
                dp = pos - self._last_pos
                self._last_pos = pos
                self._pan_x += dp.x()
                self._pan_y += dp.y()
                self.update()
                event.accept()
                return
            if self._drag_idx is not None and self._drag_anchor is not None:
                self._snap_ep_pt = None
                self._snap_grid_xyz = None
                # 1. Magnetic endpoint snap onto OTHER wires
                if self.auto_snap_ep and self.ctx:
                    best_d2 = 169.0
                    snap_pt = None
                    for w in self.ctx:
                        for ep in w:
                            ex, ey = self._proj((ep["x"], ep["y"], ep["z"]))
                            d2 = (ex - pos.x()) ** 2 + (ey - pos.y()) ** 2
                            if d2 <= best_d2:
                                best_d2, snap_pt = d2, ep
                    if snap_pt is not None:
                        self._snap_ep_pt = snap_pt
                        self.on_drag_3d(
                            self._drag_idx,
                            float(snap_pt["x"]),
                            float(snap_pt["y"]),
                            float(snap_pt["z"]),
                        )
                        self.update()
                        event.accept()
                        return
                right, up, _ = self._basis()
                s = max(self._scale * self._zoom, 1e-6)
                dx = (pos.x() - self._drag_px0.x()) / s
                dy = -(pos.y() - self._drag_px0.y()) / s
                dv = [dx * right[k] + dy * up[k] for k in range(3)]
                if self.axis_lock == "x":
                    dv = [dv[0], 0.0, 0.0]
                elif self.axis_lock == "y":
                    dv = [0.0, dv[1], 0.0]
                elif self.axis_lock == "z":
                    dv = [0.0, 0.0, dv[2]]
                ax = self._drag_anchor[0] + dv[0]
                ay = self._drag_anchor[1] + dv[1]
                az = self._drag_anchor[2] + dv[2]
                # 2. Snap to 3D net point when grid net is ON
                if self.step > 0 and self.snap:
                    ax = round(ax / self.step) * self.step
                    ay = round(ay / self.step) * self.step
                    az = round(az / self.step) * self.step
                    self._snap_grid_xyz = (ax, ay, az)
                self.on_drag_3d(self._drag_idx, ax, ay, az)
                self.update()
                event.accept()
                return
            if self._orbiting:
                dp = pos - self._last_pos
                self._last_pos = pos
                if abs(dp.x()) + abs(dp.y()) > 0.5:
                    self._user_navigated = True
                self._yaw -= dp.x() * 0.0085
                self._pitch = max(
                    -1.48, min(1.48, self._pitch + dp.y() * 0.0085))
                self.update()
                event.accept()

        def mouseReleaseEvent(self, event):  # noqa: N802
            pos = event.position()
            was_click = (
                (self._orbiting or self._panning)
                and (pos - self._press_pos).manhattanLength() <= 5.0
            )
            self._orbiting = False
            self._panning = False
            self.unsetCursor()
            self._drag_idx = None
            self._drag_anchor = None
            self._snap_ep_pt = None
            self._snap_grid_xyz = None
            if was_click:
                if self.on_marker_clicked is not None:
                    hit_mk = None
                    for hr, mk in reversed(self._marker_hits):
                        if hr.contains(pos):
                            hit_mk = mk
                            break
                    if hit_mk is not None:
                        self.on_marker_clicked(hit_mk)
                        event.accept()
                        return
                is_multi = bool(
                    self._press_mods
                    & (
                        Qt.KeyboardModifier.ShiftModifier
                        | Qt.KeyboardModifier.ControlModifier
                        | Qt.KeyboardModifier.MetaModifier
                    )
                )
                if is_multi and self.on_toggle_wire is not None:
                    best_d2, best_wid = 100.0, None
                    if len(self.main) == 2:
                        a = self._proj((self.main[0]["x"], self.main[0]["y"],
                                        self.main[0]["z"]))
                        b = self._proj((self.main[1]["x"], self.main[1]["y"],
                                        self.main[1]["z"]))
                        d2 = _point_to_seg_dist2(
                            pos.x(), pos.y(), a[0], a[1], b[0], b[1])
                        if d2 <= best_d2:
                            best_d2, best_wid = d2, int(self.main_id)
                    for idx, w in enumerate(self.ctx):
                        if idx >= len(self.ctx_ids):
                            break
                        a = self._proj((w[0]["x"], w[0]["y"], w[0]["z"]))
                        b = self._proj((w[1]["x"], w[1]["y"], w[1]["z"]))
                        d2 = _point_to_seg_dist2(
                            pos.x(), pos.y(), a[0], a[1], b[0], b[1])
                        if d2 <= best_d2:
                            best_d2, best_wid = d2, int(self.ctx_ids[idx])
                    if best_wid is not None:
                        self.on_toggle_wire(best_wid)
                elif self.on_select_wire is not None and self.ctx_ids:
                    best_d2, best_wid = 100.0, None
                    for idx, w in enumerate(self.ctx):
                        if idx >= len(self.ctx_ids):
                            break
                        a = self._proj((w[0]["x"], w[0]["y"], w[0]["z"]))
                        b = self._proj((w[1]["x"], w[1]["y"], w[1]["z"]))
                        d2 = _point_to_seg_dist2(
                            pos.x(), pos.y(), a[0], a[1], b[0], b[1])
                        if d2 <= best_d2:
                            best_d2, best_wid = d2, self.ctx_ids[idx]
                    if best_wid is not None:
                        self.on_select_wire(best_wid)
            self.update()
            event.accept()

    def _draw_id_badge(p: QPainter, mx: float, my: float, text: str, *,
                       bg: str, fg: str, active: bool) -> None:
        bw = 24.0 if len(text) <= 2 else 30.0
        bh = 15.0
        rect = QRectF(mx - bw / 2.0, my - bh / 2.0 - 9.0, bw, bh)
        cbg = QColor(bg)
        cbg.setAlpha(230 if active else 195)
        p.setPen(Qt.NoPen)
        p.setBrush(cbg)
        p.drawRoundedRect(rect, 4.0, 4.0)
        p.setBrush(Qt.NoBrush)
        p.setPen(QColor(fg))
        p.drawText(rect, Qt.AlignCenter, text)

    def _draw_circuit_marker_badge(
        p: QPainter,
        mx: float,
        my: float,
        mk: dict[str, Any],
        *,
        is_dark: bool,
        instrument_mode: bool = False,
    ) -> QRectF:
        is_src = mk.get("element_type") == "source"
        if instrument_mode:
            src_hex = "#FF5E1A"
            ld_hex = "#FFD166"
            bg = QColor("#0B0702")
            pill_fg = QColor("#070401")
        else:
            src_hex = "#FF375F" if is_dark else "#E11D48"
            ld_hex = "#30D158" if is_dark else "#059669"
            bg = QColor("#151821" if is_dark else "#FFFFFF")
            pill_fg = QColor("#FFFFFF")
        col = QColor(src_hex if is_src else ld_hex)
        p.save()
        if is_src:
            r = 6.5
            p.setBrush(bg)
            p.setPen(QPen(col, 2.0))
            p.drawEllipse(QPointF(mx, my), r, r)
            pts = [
                QPointF(mx - 4.0 + i * 1.6, my - 2.6 * math.sin(i * math.pi * 0.4))
                for i in range(6)
            ]
            p.setPen(QPen(col, 1.4))
            for i in range(len(pts) - 1):
                p.drawLine(pts[i], pts[i + 1])
        else:
            r = 5.5
            p.setBrush(col)
            p.setPen(QPen(bg, 1.2))
            p.drawRoundedRect(QRectF(mx - r, my - r, 2.0 * r, 2.0 * r), 2.5, 2.5)
        lbl = str(mk.get("short_label", mk.get("refdes", "")))
        f = QFont(p.font())
        f.setPointSizeF(7.8)
        f.setBold(True)
        p.setFont(f)
        tw = max(32.0, float(p.fontMetrics().horizontalAdvance(lbl)) + 10.0)
        th = 15.0
        by = (my - r - th - 4.0) if is_src else (my + r + 4.0)
        pill = QRectF(mx - tw * 0.5, by, tw, th)
        cbg = QColor(col)
        cbg.setAlpha(235)
        p.setPen(Qt.NoPen)
        p.setBrush(cbg)
        p.drawRoundedRect(pill, 4.0, 4.0)
        p.setPen(pill_fg)
        p.drawText(pill, Qt.AlignCenter, lbl)
        p.restore()
        return QRectF(mx - 9.0, my - 9.0, 18.0, 18.0).united(pill)

    # -- dialog assembly ------------------------------------------------
    dlg = QDialog(win)
    dlg.setWindowTitle(tr["we_title"].format(wire=state["wire_id"]))
    ic_col = pal_init.get("text", "#F5F5F7")
    fullscreen_btn, toggle_fill_screen = attach_dialog_fullscreen_button(
        dlg, parent=win, target_w=1440, target_h=960, color=ic_col, ru=ru
    )
    dlg.setStyleSheet(build_qss(pal_init))
    lay = QHBoxLayout(dlg)
    lay.setContentsMargins(10, 10, 10, 10)
    lay.setSpacing(10)

    # Left (~74% width): Hybrid 3D + 2D projection area
    left_box = QWidget()
    llay = QVBoxLayout(left_box)
    llay.setContentsMargins(0, 0, 0, 0)
    llay.setSpacing(6)

    vbar = QHBoxLayout()
    vbar.setSpacing(5)
    mode_btns: dict[str, QPushButton] = {}
    mode_specs = (
        ("hybrid", "Hybrid 3D+2D" if not ru else "Гибрид 3D+2D"),
        ("3d", "3D"),
        ("xy", "XY"),
        ("xz", "XZ"),
        ("yz", "YZ"),
        ("all3", "3D+3×2D"),
    )
    seg_frame = QFrame()
    seg_frame.setObjectName("SegTrack")
    seg_lay = QHBoxLayout(seg_frame)
    seg_lay.setContentsMargins(3, 2, 3, 2)
    seg_lay.setSpacing(2)
    for mkey, mlabel in mode_specs:
        b = QPushButton(mlabel)
        b.setObjectName("SegButton")
        b.setCheckable(True)
        seg_lay.addWidget(b)
        mode_btns[mkey] = b
    vbar.addWidget(seg_frame)

    vbar.addSpacing(4)
    vbar.addWidget(QLabel("Ось:" if ru else "Axis:"))
    axis_combo = CleanComboBox()
    axis_combo.setObjectName("CompactCombo")
    for code, lbl in (("free", "Своб." if ru else "Free"),
                      ("x", "X"), ("y", "Y"), ("z", "Z")):
        axis_combo.addItem(lbl, code)
    vbar.addWidget(axis_combo)

    fit_btn = QPushButton("1:1")
    fit_btn.setObjectName("ToolButton")
    fit_btn.setFixedSize(38, 26)
    vbar.addWidget(fit_btn)

    ground_cb = QCheckBox("Земля" if ru else "Ground")
    ground_cb.setChecked(True)
    vbar.addWidget(ground_cb)

    sources_cb = QCheckBox(tr["v3d_chk_sources"].replace("&", "&&"))
    sources_cb.setChecked(True)
    sources_cb.setToolTip(
        "Показать или скрыть слой источников и нагрузок"
        if ru else "Show or hide feed sources and loads layer"
    )
    vbar.addWidget(sources_cb)

    undo_btn = QPushButton("")
    undo_btn.setObjectName("ToolButton")
    undo_btn.setFixedSize(28, 26)
    undo_btn.setIcon(make_undo_icon(ic_col, 14))
    undo_btn.setIconSize(QSize(14, 14))
    undo_btn.setToolTip(
        "Отменить (Ctrl+Z)" if ru else "Undo (Ctrl+Z)")
    undo_btn.setEnabled(False)
    redo_btn = QPushButton("")
    redo_btn.setObjectName("ToolButton")
    redo_btn.setFixedSize(28, 26)
    redo_btn.setIcon(make_undo_icon(ic_col, 14, redo=True))
    redo_btn.setIconSize(QSize(14, 14))
    redo_btn.setToolTip(
        "Повторить (Ctrl+Shift+Z)" if ru else "Redo (Ctrl+Shift+Z)")
    redo_btn.setEnabled(False)
    vbar.addWidget(undo_btn)
    vbar.addWidget(redo_btn)
    vbar.addStretch(1)
    vbar.addWidget(fullscreen_btn)
    llay.addLayout(vbar)

    vgrid = QWidget()
    g = QGridLayout(vgrid)
    g.setContentsMargins(0, 0, 0, 0)
    g.setSpacing(6)
    view3d = _View3DHybrid()
    views: dict[str, _View] = {}
    for plane, _ia, _ib in PLANES:
        views[plane] = _View(plane)
    g.addWidget(view3d, 0, 0)
    g.addWidget(views["xy"], 0, 1)
    g.addWidget(views["xz"], 1, 0)
    g.addWidget(views["yz"], 1, 1)
    llay.addWidget(vgrid, 1)
    lay.addWidget(left_box, 1)

    def _set_view_mode(mode: str) -> None:
        for k, b in mode_btns.items():
            b.setChecked(k == mode)
        view3d.setVisible(mode in ("hybrid", "3d", "all3"))
        views["xy"].setVisible(mode in ("hybrid", "xy", "all3"))
        views["xz"].setVisible(mode in ("xz", "all3"))
        views["yz"].setVisible(mode in ("yz", "all3"))

    for mk, mb in mode_btns.items():
        mb.clicked.connect(lambda _=False, m=mk: _set_view_mode(m))
    axis_combo.currentIndexChanged.connect(
        lambda _i: setattr(view3d, "axis_lock",
                           str(axis_combo.currentData() or "free")))

    def _reset_all_views() -> None:
        view3d.reset_view()
        for v in views.values():
            v.reset_view()

    fit_btn.clicked.connect(_reset_all_views)

    # Right (compact fixed-range inspector with frameless vertical scroll area)
    side = QWidget()
    side.setMinimumWidth(292)
    side.setMaximumWidth(326)
    slay = QVBoxLayout(side)
    slay.setContentsMargins(0, 0, 0, 0)
    slay.setSpacing(6)

    _insp_scroll = QScrollArea()
    _insp_scroll.setWidgetResizable(True)
    _insp_scroll.setFrameShape(QFrame.Shape.NoFrame)
    _insp_scroll.setHorizontalScrollBarPolicy(
        Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    )
    _insp_host = QWidget()
    _insp_host.setObjectName("TransparentBox")
    _insp_scroll.viewport().setObjectName("TransparentBox")
    _insp_lay = QVBoxLayout(_insp_host)
    _insp_lay.setContentsMargins(0, 0, 0, 0)
    _insp_lay.setSpacing(6)

    # Element selector + Add (+) / Remove (−) right inside modal editor!
    el_row = QHBoxLayout()
    el_row.setSpacing(4)
    wire_combo = CleanComboBox()
    wire_combo.setObjectName("CompactCombo")
    add_el_btn = QPushButton("+")
    add_el_btn.setObjectName("PresetActionButton")
    add_el_btn.setFixedSize(26, 26)
    add_el_btn.setToolTip(
        "Добавить элемент…" if ru else "Add new element…")
    del_el_btn = QPushButton("−")
    del_el_btn.setObjectName("PresetActionButton")
    del_el_btn.setFixedSize(26, 26)
    del_el_btn.setToolTip(
        "Удалить выбранный провод" if ru else "Remove selected wire")
    el_row.addWidget(wire_combo, 1)
    el_row.addWidget(add_el_btn)
    el_row.addWidget(del_el_btn)
    _insp_lay.addLayout(el_row)

    # Multi-selection strip + collapsible checkable wire picker
    sel_strip = QWidget()
    sel_strip.setObjectName("TransparentBox")
    sel_row = QHBoxLayout(sel_strip)
    sel_row.setContentsMargins(0, 0, 0, 0)
    sel_row.setSpacing(4)
    sel_lbl = QLabel("")
    sel_lbl.setObjectName("MutedLabel")
    pick_btn = QPushButton("Выбор" if ru else "Pick")
    pick_btn.setObjectName("ChipBtn")
    pick_btn.setCheckable(True)
    pick_btn.setFixedHeight(22)
    sel_all_btn = QPushButton("Все" if ru else "All")
    sel_all_btn.setObjectName("ChipBtn")
    sel_all_btn.setFixedHeight(22)
    sel_one_btn = QPushButton("1")
    sel_one_btn.setObjectName("ChipBtn")
    sel_one_btn.setFixedHeight(22)
    sel_one_btn.setToolTip("Только активный" if ru else "Active wire only")
    sel_row.addWidget(sel_lbl, 1)
    sel_row.addWidget(pick_btn)
    sel_row.addWidget(sel_all_btn)
    sel_row.addWidget(sel_one_btn)
    _insp_lay.addWidget(sel_strip)

    pick_list = QListWidget()
    pick_list.setMaximumHeight(110)
    pick_list.setVisible(False)
    pick_btn.toggled.connect(pick_list.setVisible)
    _insp_lay.addWidget(pick_list)
    _sel_sync = {"busy": False}

    # Card 0: Batch Edit (visible only when >= 2 wires are selected)
    n_sel0 = len(state["selected_ids"])
    sec_batch = _build_collapsible_card(
        f"Пакетная правка ({n_sel0})" if ru else f"Batch Edit ({n_sel0} wires)",
        expanded=True,
    )
    bgrid = QGridLayout()
    bgrid.setSpacing(4)
    bgrid.addWidget(QLabel("Ø [мм]" if ru else "Ø [mm]"), 0, 0)
    batch_diam_ed = QLineEdit()
    batch_diam_ed.setPlaceholderText("без изм." if ru else "keep")
    bgrid.addWidget(batch_diam_ed, 0, 1)
    bgrid.addWidget(QLabel(tr["hdr_seg"]), 0, 2)
    batch_seg_ed = QLineEdit()
    batch_seg_ed.setPlaceholderText("без изм." if ru else "keep")
    bgrid.addWidget(batch_seg_ed, 0, 3)
    batch_shift_row = QHBoxLayout()
    batch_shift_row.setSpacing(4)
    batch_shift_row.addWidget(QLabel("dx"))
    batch_dx = QLineEdit("0")
    batch_shift_row.addWidget(batch_dx)
    batch_shift_row.addWidget(QLabel("dy"))
    batch_dy = QLineEdit("0")
    batch_shift_row.addWidget(batch_dy)
    batch_shift_row.addWidget(QLabel("dz"))
    batch_dz = QLineEdit("0")
    batch_shift_row.addWidget(batch_dz)
    bgrid.addLayout(batch_shift_row, 1, 0, 1, 4)
    sec_batch.body_layout.addLayout(bgrid)
    batch_apply_btn = QPushButton(
        f"Применить к {n_sel0}" if ru else f"Apply to {n_sel0} selected"
    )
    batch_apply_btn.setObjectName("ToolButton")
    batch_apply_btn.setFixedHeight(26)
    sec_batch.body_layout.addWidget(batch_apply_btn)
    sec_batch.setVisible(n_sel0 > 1)
    _insp_lay.addWidget(sec_batch)

    # Card 1: Compact Real-World Dimensions Card
    sec_dims = _build_collapsible_card(
        "Размеры элемента" if ru else "Real Dimensions",
        expanded=True,
    )
    dgrid = QGridLayout()
    dgrid.setSpacing(4)
    len_ed = QLineEdit()
    len_unit = CleanComboBox()
    len_unit.setObjectName("CompactCombo")
    for u in ("m", "cm", "mm"):
        len_unit.addItem(u, u)
    # Pick natural real-world unit for this wire on open!
    init_info = wire_real_dimensions(
        state["data"],
        unit_mode=str(win.doc.meta.unit_mode) if win.doc else "m",
        freq_hz=float(win.doc.meta.freq_hz) if win.doc else 14.05e6,
    )
    nat_u = ("mm" if init_info["length_m"] < 0.08
             else ("cm" if init_info["length_m"] < 1.5 else "m"))
    len_unit.setCurrentIndex(max(len_unit.findData(nat_u), 0))
    diam_ed = QLineEdit()
    dgrid.addWidget(QLabel("L"), 0, 0)
    dgrid.addWidget(len_ed, 0, 1)
    dgrid.addWidget(len_unit, 0, 2)
    dgrid.addWidget(QLabel("Ø [мм]" if ru else "Ø [mm]"), 1, 0)
    dgrid.addWidget(diam_ed, 1, 1, 1, 2)
    sec_dims.body_layout.addLayout(dgrid)

    real_info_lbl = QLabel("")
    real_info_lbl.setObjectName("MutedLabel")
    real_info_lbl.setWordWrap(True)
    sec_dims.body_layout.addWidget(real_info_lbl)
    _insp_lay.addWidget(sec_dims)

    # Card 2: Compact 2-column p1 / p2 coordinates + r / seg
    sec_coords = _build_collapsible_card(
        "Координаты" if ru else "Coordinates",
        expanded=True,
    )
    cgrid = QGridLayout()
    cgrid.setContentsMargins(0, 0, 0, 0)
    cgrid.setSpacing(4)
    eds: dict[tuple[str, str], QLineEdit] = {}
    _syncing = {"busy": False}

    for r_idx, ax in enumerate(AXIS_NAMES):
        for c_idx, pt in enumerate(("p1", "p2")):
            e = QLineEdit(_fmt(state["data"][pt][ax]))
            eds[(pt, ax)] = e
            cgrid.addWidget(QLabel(tr[f"we_{pt}{ax}"]), r_idx, c_idx * 2)
            cgrid.addWidget(e, r_idx, c_idx * 2 + 1)
    r_ed = QLineEdit(_fmt(state["data"]["radius_mm"]))
    seg_ed = QLineEdit(str(state["data"]["seg"]))
    cgrid.addWidget(QLabel(tr["hdr_r"]), 3, 0)
    cgrid.addWidget(r_ed, 3, 1)
    cgrid.addWidget(QLabel(tr["hdr_seg"]), 3, 2)
    cgrid.addWidget(seg_ed, 3, 3)
    sec_coords.body_layout.addLayout(cgrid)
    _insp_lay.addWidget(sec_coords)

    # Card 3: Compact Proportional / Per-Dimension Scale card
    scale_mode_combo = CleanComboBox()
    scale_mode_combo.setObjectName("CompactCombo")
    scale_mode_combo.setFixedWidth(64)
    scale_mode_combo.addItem("%", "pct")
    scale_mode_combo.addItem("×", "mul")
    sec_scale = _build_collapsible_card(
        "Масштаб размеров" if ru else "Scale Sizes",
        expanded=True,
        header_right=scale_mode_combo,
    )

    sc_scope = QHBoxLayout()
    sc_scope.setSpacing(4)
    sc_scope.addWidget(QLabel("Область" if ru else "Scope"))
    scale_scope_combo = CleanComboBox()
    scale_scope_combo.setObjectName("CompactCombo")
    scale_scope_combo.addItem("Все провода" if ru else "All wires", "all")
    scale_scope_combo.addItem(
        f"Выбранные ({n_sel0})" if ru else f"Selected ({n_sel0})",
        "selected",
    )
    scale_scope_combo.setCurrentIndex(1 if n_sel0 > 1 else 0)
    sc_scope.addWidget(scale_scope_combo, 1)
    sec_scale.body_layout.addLayout(sc_scope)

    sc_r2 = QHBoxLayout()
    sc_r2.setSpacing(12)
    scale_keep_cb = QCheckBox("Пропорц." if ru else "Keep proportions")
    scale_keep_cb.setChecked(True)
    scale_diam_cb = QCheckBox("Вкл. Ø" if ru else "Incl. Ø")
    scale_diam_cb.setChecked(True)
    sc_r2.addWidget(scale_keep_cb)
    sc_r2.addWidget(scale_diam_cb)
    sc_r2.addStretch(1)
    sec_scale.body_layout.addLayout(sc_r2)

    scale_uni_w = QWidget()
    scale_uni_w.setObjectName("CardBody")
    sc_uni = QHBoxLayout(scale_uni_w)
    sc_uni.setContentsMargins(0, 0, 0, 0)
    sc_uni.setSpacing(4)
    sc_uni.addWidget(QLabel("Все" if ru else "All"))
    scale_uni_sp = QDoubleSpinBox()
    scale_uni_sp.setLocale(QLocale.c())
    disable_wheel_scroll(scale_uni_sp)
    sc_uni.addWidget(scale_uni_sp, 1)
    sec_scale.body_layout.addWidget(scale_uni_w)

    scale_dim_w = QWidget()
    scale_dim_w.setObjectName("CardBody")
    sc_dim = QGridLayout(scale_dim_w)
    sc_dim.setContentsMargins(0, 0, 0, 0)
    sc_dim.setSpacing(4)
    scale_spins: dict[str, QDoubleSpinBox] = {}
    for _i, (_key, _lbl) in enumerate((("x", "X"), ("y", "Y"), ("z", "Z"), ("diam", "Ø"))):
        _r, _c = divmod(_i, 2)
        sc_dim.addWidget(QLabel(_lbl), _r, 2 * _c)
        _sp = QDoubleSpinBox()
        _sp.setLocale(QLocale.c())
        disable_wheel_scroll(_sp)
        scale_spins[_key] = _sp
        sc_dim.addWidget(_sp, _r, 2 * _c + 1)
    sec_scale.body_layout.addWidget(scale_dim_w)
    scale_dim_w.setVisible(False)

    scale_btn = QPushButton("Масштабировать" if ru else "Scale")
    scale_btn.setObjectName("ToolButton")
    scale_btn.setFixedHeight(26)
    sec_scale.body_layout.addWidget(scale_btn)
    _insp_lay.addWidget(sec_scale)

    # Card 4: Compact Grid Net + Auto-Snap card (collapsed by default)
    sec_net = _build_collapsible_card(
        "Сетка и привязка" if ru else "Net & Snap",
        expanded=False,
    )
    nrow1 = QHBoxLayout()
    nrow1.setSpacing(4)
    nrow1.addWidget(QLabel("Сетка" if ru else "Net"))
    net_mode_combo = CleanComboBox()
    net_mode_combo.setObjectName("CompactCombo")
    net_mode_combo.addItem("m", "m")
    net_mode_combo.addItem("λ", "lambda")
    net_mode_combo.setFixedWidth(64)
    nrow1.addWidget(net_mode_combo)
    step_sp = QDoubleSpinBox()
    step_sp.setLocale(QLocale.c())
    step_sp.setDecimals(4)
    step_sp.setRange(0.0, 1e6)
    step_sp.setSingleStep(max(init_step / 2.0, 0.001))
    step_sp.setValue(init_step)
    disable_wheel_scroll(step_sp)
    nrow1.addWidget(step_sp, 1)
    sec_net.body_layout.addLayout(nrow1)

    nrow2 = QHBoxLayout()
    nrow2.setSpacing(8)
    snap_cb = QCheckBox(tr["we_snap"])
    snap_cb.setChecked(True)
    auto_ep_cb = QCheckBox("Автостык" if ru else "Auto-connect")
    auto_ep_cb.setChecked(True)
    nrow2.addWidget(snap_cb)
    nrow2.addWidget(auto_ep_cb)
    sec_net.body_layout.addLayout(nrow2)
    _insp_lay.addWidget(sec_net)

    # Card 5: Compact 1-action Ground & Altitude card (collapsed by default)
    sec_gnd = _build_collapsible_card(
        "Земля и ориентация" if ru else "Ground & Orient",
        expanded=False,
    )
    grow1 = QHBoxLayout()
    grow1.setSpacing(4)
    grow1.addWidget(QLabel("Земля" if ru else "Ground"))
    gnd_combo = CleanComboBox()
    gnd_combo.setObjectName("CompactCombo")
    gnd_combo.view().setMinimumWidth(195)
    _gnd_model = gnd_combo.model()
    for _ri, (code, lbl) in enumerate((
        ("free", "Свободное пространство" if ru else "Free space"),
        ("perfect", "Идеальная (PEC)" if ru else "Perfect (PEC)"),
        ("real", "Реальная (Френель)" if ru else "Real (Fresnel)"),
    )):
        gnd_combo.addItem(lbl, code)
        if hasattr(_gnd_model, "item"):
            _it = _gnd_model.item(_ri)
            if _it is not None:
                _it.setToolTip(tr[f"gnd_tip_{code}"])
    grow1.addWidget(gnd_combo, 1)
    sec_gnd.body_layout.addLayout(grow1)

    grow2 = QHBoxLayout()
    grow2.setSpacing(4)
    alt_lbl = QLabel("h")
    grow2.addWidget(alt_lbl)
    alt_ed = QLineEdit("0")
    alt_ed.setMinimumWidth(74)
    grow2.addWidget(alt_ed, 1)
    alt_unit_combo = CleanComboBox()
    alt_unit_combo.setObjectName("CompactCombo")
    alt_unit_combo.setMinimumWidth(58)
    alt_unit_combo.setMaximumWidth(64)
    alt_unit_combo.addItem("м" if ru else "m", "m")
    alt_unit_combo.addItem("λ", "lambda")
    init_alt_u = getattr(win, "_alt_unit", "m")
    alt_unit_combo.setCurrentIndex(max(alt_unit_combo.findData(init_alt_u), 0))
    grow2.addWidget(alt_unit_combo)
    alt_set_btn = QPushButton("OK" if ru else "Set")
    alt_set_btn.setObjectName("ToolButton")
    alt_set_btn.setFixedHeight(24)
    grow2.addWidget(alt_set_btn)
    sec_gnd.body_layout.addLayout(grow2)

    grow3 = QHBoxLayout()
    grow3.setSpacing(4)
    grow3.addWidget(QLabel("Ориент." if ru else "Orient"))
    orient_combo = CleanComboBox()
    orient_combo.setObjectName("CompactCombo")
    for code, lbl in (
        ("parallel", "Паралл. (∥)" if ru else "Parallel (∥)"),
        ("perpendicular", "Перпенд. (⊥)" if ru else "Perpendicular (⊥)"),
        ("slant_45", "Наклон 45° (∠)" if ru else "Slant 45° (∠)"),
        ("tilt_90", "Наклон +90° (Y)" if ru else "Tilt +90° (Y)"),
        ("roll_90", "Крен +90° (X)" if ru else "Roll +90° (X)"),
        ("turn_90", "Поворот +90° (Z)" if ru else "Turn +90° (Z)"),
    ):
        orient_combo.addItem(lbl, code)
    grow3.addWidget(orient_combo, 1)
    sec_gnd.body_layout.addLayout(grow3)
    _insp_lay.addWidget(sec_gnd)

    # Card 6: Connected Feed Sources & Lumped Loads on active wire
    sec_circuit = _build_collapsible_card(
        "Питание и нагрузки" if ru else "Feed & Loads",
        expanded=True,
    )
    circuit_sum_lbl = QLabel("")
    circuit_sum_lbl.setObjectName("MutedLabel")
    circuit_sum_lbl.setWordWrap(True)
    sec_circuit.body_layout.addWidget(circuit_sum_lbl)
    circuit_list = QListWidget()
    circuit_list.setMaximumHeight(92)
    sec_circuit.body_layout.addWidget(circuit_list)
    crow = QHBoxLayout()
    crow.setSpacing(4)
    c_add_src_btn = QPushButton("+ Ист." if ru else "+ Feed")
    c_add_src_btn.setObjectName("ToolButton")
    c_add_src_btn.setFixedHeight(24)
    c_add_ld_btn = QPushButton("+ Нагр." if ru else "+ Load")
    c_add_ld_btn.setObjectName("ToolButton")
    c_add_ld_btn.setFixedHeight(24)
    c_del_btn = QPushButton("−")
    c_del_btn.setObjectName("PresetActionButton")
    c_del_btn.setFixedSize(26, 24)
    c_del_btn.setToolTip("Удалить выбранный элемент" if ru else "Remove selected")
    crow.addWidget(c_add_src_btn, 1)
    crow.addWidget(c_add_ld_btn, 1)
    crow.addWidget(c_del_btn)
    sec_circuit.body_layout.addLayout(crow)
    _insp_lay.addWidget(sec_circuit)

    # Structural actions (always pinned below the scrollable cards)
    _insp_lay.addStretch(1)
    _insp_scroll.setWidget(_insp_host)
    slay.addWidget(_insp_scroll, 1)

    brow2 = QHBoxLayout()
    brow2.setSpacing(4)
    connect_btn = QPushButton(tr["we_connect"])
    connect_btn.setObjectName("ToolButton")
    split_btn = QPushButton(tr["we_split"])
    split_btn.setObjectName("ToolButton")
    brow2.addWidget(connect_btn, 1)
    brow2.addWidget(split_btn, 1)
    slay.addLayout(brow2)

    brow2b = QHBoxLayout()
    brow2b.setSpacing(4)
    merge_btn = QPushButton("Объединить в 1" if ru else "Merge → 1")
    merge_btn.setObjectName("ToolButton")
    merge_btn.setFixedHeight(26)
    merge_btn.setEnabled(n_sel0 >= 2)
    brow2b.addWidget(merge_btn, 1)
    slay.addLayout(brow2b)

    msg = QLabel("")
    msg.setWordWrap(True)
    msg.setObjectName("MutedLabel")
    msg.setTextInteractionFlags(Qt.TextSelectableByMouse)
    slay.addWidget(msg)

    brow3 = QHBoxLayout()
    brow3.setSpacing(5)
    reset_btn = QPushButton("Сброс" if ru else "Reset")
    reset_btn.setObjectName("ToolButton")
    reset_btn.setFixedHeight(28)
    reset_btn.setToolTip(
        "Сбросить все правки и настройки редактора по умолчанию"
        if ru else "Reset unsaved edits, net, axis lock, and views to defaults")
    cancel_btn = QPushButton(tr["we_cancel"])
    cancel_btn.setObjectName("ToolButton")
    cancel_btn.setFixedHeight(28)
    ok_btn = QPushButton(tr["we_apply"])
    ok_btn.setObjectName("PrimaryButton")
    ok_btn.setFixedHeight(28)
    brow3.addWidget(reset_btn)
    brow3.addWidget(cancel_btn)
    brow3.addWidget(ok_btn, 1)
    slay.addLayout(brow3)
    lay.addWidget(side, 0)

    # -- model plumbing --------------------------------------------------
    def all_wires() -> list[dict[str, Any]]:
        if win.doc is None:
            return []
        return [w for a in win.doc.to_dict()["antennas"] for w in a["wires"]]

    def ctx_wires_and_ids() -> tuple[list[list[dict]], list[int]]:
        pts_out: list[list[dict]] = []
        ids_out: list[int] = []
        wid = state["wire_id"]
        for w in all_wires():
            if int(w["id"]) != int(wid):
                pts_out.append([w["p1"], w["p2"]])
                ids_out.append(int(w["id"]))
        return pts_out, ids_out

    def current_model():
        return {pt: {ax: _parse(eds[(pt, ax)].text())
                     for ax in AXIS_NAMES}
                for pt in ("p1", "p2")}

    def _refresh_circuit_card() -> list[dict[str, Any]]:
        from ..model.circuit import circuit_summary_text, compute_circuit_markers

        if win.doc is None:
            circuit_sum_lbl.setText("")
            circuit_list.clear()
            return []
        dd = win.doc.to_dict()
        freq_hz = float(
            win._active_freq_hz()
            if hasattr(win, "_active_freq_hz")
            else dd["meta"]["freq_hz"]
        )
        circuit_sum_lbl.setText(
            circuit_summary_text(dd, freq_hz=freq_hz, lang=win.lang)
        )
        m_cur = current_model()
        live_ov = None
        if all(m_cur[pt][ax] is not None for pt in ("p1", "p2") for ax in AXIS_NAMES):
            live_ov = (int(state["wire_id"]), m_cur["p1"], m_cur["p2"])
        markers = compute_circuit_markers(
            dd, freq_hz=freq_hz, lang=win.lang, live_wire_override=live_ov
        )
        cur_row = circuit_list.currentRow()
        circuit_list.blockSignals(True)
        circuit_list.clear()
        for mk in markers:
            if int(mk["wire_id"]) != int(state["wire_id"]):
                continue
            it = QListWidgetItem(
                f"{mk['refdes']} · {mk['value_str']}  ({mk['pos_human']})"
            )
            it.setData(Qt.ItemDataRole.UserRole, mk)
            circuit_list.addItem(it)
        if 0 <= cur_row < circuit_list.count():
            circuit_list.setCurrentRow(cur_row)
        circuit_list.blockSignals(False)
        return markers

    def draw_all(model, *, refit: bool = False) -> None:
        from ..model.circuit import compute_circuit_markers

        cw, cids = ctx_wires_and_ids()
        mw = [model["p1"], model["p2"]]
        wid = state["wire_id"]
        sel = set(state["selected_ids"])
        mks: list[dict[str, Any]] = []
        if win.doc is not None:
            dd = win.doc.to_dict()
            freq_hz = float(
                win._active_freq_hz()
                if hasattr(win, "_active_freq_hz")
                else dd["meta"]["freq_hz"]
            )
            mks = compute_circuit_markers(
                dd,
                freq_hz=freq_hz,
                lang=win.lang,
                live_wire_override=(int(wid), model["p1"], model["p2"]),
            )
        view3d.set_geometry(
            cw, mw, ctx_ids=cids, main_id=wid, selected_ids=sel,
            circuit_markers=mks, refit=refit,
        )
        for v in views.values():
            v.set_geometry(
                cw, mw, ctx_ids=cids, main_id=wid, selected_ids=sel,
                circuit_markers=mks, refit=refit,
            )

    def _refresh_wire_combo() -> None:
        wires = all_wires()
        umode = str(win.doc.meta.unit_mode) if win.doc else "m"
        freq_hz = float(win.doc.meta.freq_hz) if win.doc else 14.05e6
        wire_combo.blockSignals(True)
        wire_combo.clear()
        sel_idx = 0
        for idx, w in enumerate(wires):
            wid = int(w["id"])
            inf = wire_real_dimensions(w, unit_mode=umode, freq_hz=freq_hz)
            lbl = (f"#{wid}  ({_fmt_real_len(inf['length_m'])}, "
                   f"Ø{inf['diameter_mm']:g})")
            wire_combo.addItem(lbl, wid)
            if wid == state["wire_id"]:
                sel_idx = idx
        if wire_combo.count():
            wire_combo.setCurrentIndex(sel_idx)
        wire_combo.blockSignals(False)

    def _refresh_real_dims_from_fields(model: dict[str, Any]) -> None:
        if _syncing["busy"]:
            return
        _syncing["busy"] = True
        try:
            rv = _parse(r_ed.text())
            if rv is None or rv <= 0:
                rv = float(state["data"]["radius_mm"])
            seg_p = _parse(seg_ed.text())
            segv = int(seg_p) if seg_p is not None else int(state["data"]["seg"])
            w_tmp = {
                "p1": model["p1"], "p2": model["p2"],
                "radius_mm": rv, "seg": segv,
            }
            freq_hz = float(win.doc.meta.freq_hz) if win.doc else 14.05e6
            umode = str(win.doc.meta.unit_mode) if win.doc else "m"
            info = wire_real_dimensions(w_tmp, unit_mode=umode, freq_hz=freq_hz)
            mult = LENGTH_UNIT_TO_M.get(len_unit.currentData() or "m", 1.0)
            len_ed.setText(_fmt(info["length_m"] / mult))
            diam_ed.setText(_fmt(info["diameter_mm"]))
            real_info_lbl.setText(
                f"{info['length_m']:.4g} m ({info['length_lambda']:.3f} λ) · "
                f"Z={info['center_m'][2]:.3g} m · Δ/a={info['thin_wire_ratio']:.0f}"
            )
        finally:
            _syncing["busy"] = False

    def _sync_from_fields() -> None:
        if _syncing["busy"]:
            return
        model = current_model()
        if all(model[pt][ax] is not None
               for pt in ("p1", "p2") for ax in AXIS_NAMES):
            # NEVER refit/zoom when dragging a point or typing coordinates!
            draw_all(model, refit=False)
            _refresh_real_dims_from_fields(model)

    # -- editor undo / redo history (local pending edits + structural commits)
    _ed_undo: list[dict[str, Any]] = []
    _ed_redo: list[dict[str, Any]] = []
    _last_local: dict[str, Any] = {"snap": None}

    def _snapshot_local() -> dict[str, Any] | None:
        m = current_model()
        if any(m[pt][ax] is None for pt in ("p1", "p2") for ax in AXIS_NAMES):
            return None
        return {
            "kind": "local",
            "wire_id": int(state["wire_id"]),
            "p1": dict(m["p1"]),
            "p2": dict(m["p2"]),
            "r": r_ed.text(),
            "seg": seg_ed.text(),
        }

    def _update_ed_history_ui() -> None:
        undo_btn.setEnabled(bool(_ed_undo))
        redo_btn.setEnabled(bool(_ed_redo))

    def _push_local_snap(snap: dict[str, Any] | None = None) -> None:
        s = snap if snap is not None else _snapshot_local()
        if s is None:
            return
        if _ed_undo and _ed_undo[-1] == s:
            return
        _ed_undo.append(s)
        if len(_ed_undo) > 80:
            del _ed_undo[0]
        _ed_redo.clear()
        _update_ed_history_ui()

    def _push_doc_step(prev_wid: int) -> None:
        _ed_undo.append({"kind": "doc", "wire_id": int(prev_wid)})
        if len(_ed_undo) > 80:
            del _ed_undo[0]
        _ed_redo.clear()
        _update_ed_history_ui()

    def _commit_field_edit() -> None:
        if _syncing["busy"]:
            return
        cur = _snapshot_local()
        prev = _last_local["snap"]
        if cur is not None and prev is not None and cur != prev:
            _push_local_snap(prev)
            _last_local["snap"] = cur

    def _restore_local(snap: dict[str, Any]) -> None:
        target_wid = int(snap["wire_id"])
        if target_wid != int(state["wire_id"]):
            wdata = _resolve_wire_by_id(win, target_wid)
            if wdata is not None:
                state["wire_id"] = target_wid
                state["data"] = wdata
                dlg.setWindowTitle(tr["we_title"].format(wire=target_wid))
                _refresh_wire_combo()
        _syncing["busy"] = True
        try:
            for pt in ("p1", "p2"):
                for ax in AXIS_NAMES:
                    eds[(pt, ax)].setText(_fmt(snap[pt][ax]))
            r_ed.setText(str(snap["r"]))
            seg_ed.setText(str(snap["seg"]))
        finally:
            _syncing["busy"] = False
        _last_local["snap"] = _snapshot_local()
        _sync_from_fields()

    def editor_undo() -> bool:
        if not _ed_undo:
            return False
        entry = _ed_undo.pop()
        if entry["kind"] == "local":
            cur = _snapshot_local()
            if cur is not None:
                _ed_redo.append(cur)
            _restore_local(entry)
        else:
            cur_wid = int(state["wire_id"])
            if win.undo():
                _ed_redo.append({"kind": "doc", "wire_id": cur_wid})
                target_wid = int(entry["wire_id"])
                if _resolve_wire_by_id(win, target_wid) is None:
                    rem = all_wires()
                    if rem:
                        target_wid = int(rem[0]["id"])
                _clean_selected_ids()
                if len(state["selected_ids"]) > 1 and target_wid in state["selected_ids"]:
                    select_wire(target_wid, refit=False, preserve_multi=True)
                else:
                    select_wire(target_wid, refit=False)
                _refresh_editor_ground_ui()
                _sync_ground_vis()
            else:
                _ed_undo.append(entry)
                _update_ed_history_ui()
                return False
        _update_ed_history_ui()
        return True

    def editor_redo() -> bool:
        if not _ed_redo:
            return False
        entry = _ed_redo.pop()
        if entry["kind"] == "local":
            cur = _snapshot_local()
            if cur is not None:
                _ed_undo.append(cur)
            _restore_local(entry)
        else:
            cur_wid = int(state["wire_id"])
            if win.redo():
                _ed_undo.append({"kind": "doc", "wire_id": cur_wid})
                target_wid = int(entry["wire_id"])
                if _resolve_wire_by_id(win, target_wid) is None:
                    rem = all_wires()
                    if rem:
                        target_wid = int(rem[0]["id"])
                _clean_selected_ids()
                if len(state["selected_ids"]) > 1 and target_wid in state["selected_ids"]:
                    select_wire(target_wid, refit=False, preserve_multi=True)
                else:
                    select_wire(target_wid, refit=False)
                _refresh_editor_ground_ui()
                _sync_ground_vis()
            else:
                _ed_redo.append(entry)
                _update_ed_history_ui()
                return False
        _update_ed_history_ui()
        return True

    for e in eds.values():
        e.textChanged.connect(lambda _=None: _sync_from_fields())
        e.editingFinished.connect(_commit_field_edit)
    r_ed.textChanged.connect(lambda _=None: _sync_from_fields())
    r_ed.editingFinished.connect(_commit_field_edit)
    seg_ed.textChanged.connect(lambda _=None: _sync_from_fields())
    seg_ed.editingFinished.connect(_commit_field_edit)

    def _on_real_dim_edited() -> None:
        if _syncing["busy"]:
            return
        lm_raw = _parse(len_ed.text())
        dm_raw = _parse(diam_ed.text())
        model = current_model()
        if (lm_raw is None or lm_raw <= 0 or dm_raw is None or dm_raw <= 0
                or any(model[pt][ax] is None
                       for pt in ("p1", "p2") for ax in AXIS_NAMES)):
            return
        _push_local_snap()
        mult = LENGTH_UNIT_TO_M.get(len_unit.currentData() or "m", 1.0)
        freq_hz = float(win.doc.meta.freq_hz) if win.doc else 14.05e6
        umode = str(win.doc.meta.unit_mode) if win.doc else "m"
        resized = resize_wire_real_dims(
            {"p1": model["p1"], "p2": model["p2"],
             "radius_mm": dm_raw / 2.0, "seg": state["data"]["seg"]},
            length_m=lm_raw * mult,
            diameter_mm=dm_raw,
            unit_mode=umode,
            freq_hz=freq_hz,
            anchor="center",
        )
        _syncing["busy"] = True
        try:
            for pt in ("p1", "p2"):
                for ax in AXIS_NAMES:
                    eds[(pt, ax)].setText(_fmt(resized[pt][ax]))
            r_ed.setText(_fmt(resized["radius_mm"]))
        finally:
            _syncing["busy"] = False
        _last_local["snap"] = _snapshot_local()
        _sync_from_fields()

    len_ed.editingFinished.connect(_on_real_dim_edited)
    diam_ed.editingFinished.connect(_on_real_dim_edited)
    len_unit.currentIndexChanged.connect(lambda _i: _sync_from_fields())

    _net_state = {"mode": "m"}

    def _effective_step_m() -> float:
        raw = float(step_sp.value())
        if raw <= 0.0:
            return 0.0
        if str(net_mode_combo.currentData() or "m") == "lambda":
            return raw * _lam_m()
        return raw

    def _net_caption() -> str:
        eff = _effective_step_m()
        if eff <= 0.0:
            return ""
        if str(net_mode_combo.currentData() or "m") == "lambda":
            return f"{step_sp.value():g} λ ({_fmt_real_len(eff)})"
        return _fmt_real_len(eff)

    def _apply_grid() -> None:
        st = _effective_step_m()
        nlbl = _net_caption()
        sn = snap_cb.isChecked()
        ae = auto_ep_cb.isChecked()
        for v in views.values():
            v.step = st
            v.net_label = nlbl
            v.snap = sn
            v.auto_snap_ep = ae
            v.update()
        view3d.step = st
        view3d.net_label = nlbl
        view3d.snap = sn
        view3d.auto_snap_ep = ae
        view3d.update()

    def _on_net_mode_changed() -> None:
        new_mode = str(net_mode_combo.currentData() or "m")
        old_mode = _net_state["mode"]
        if new_mode == old_mode:
            return
        lam = _lam_m()
        val = float(step_sp.value())
        _net_state["mode"] = new_mode
        step_sp.blockSignals(True)
        if new_mode == "lambda":
            # Convert current metric step into a clean λ fraction
            raw_lam = (val / lam) if val > 0.0 else (auto_grid_step_m(win.doc) / lam)
            step_sp.setSingleStep(0.01)
            step_sp.setValue(_nice_lambda_step(raw_lam))
        else:
            step_m = val * lam if val > 0.0 else auto_grid_step_m(win.doc)
            step_sp.setSingleStep(max(step_m / 2.0, 0.001))
            step_sp.setValue(round(step_m, 4))
        step_sp.blockSignals(False)
        _apply_grid()

    net_mode_combo.currentIndexChanged.connect(lambda _i: _on_net_mode_changed())
    step_sp.valueChanged.connect(lambda _=None: _apply_grid())
    snap_cb.stateChanged.connect(lambda _=None: _apply_grid())
    auto_ep_cb.stateChanged.connect(lambda _=None: _apply_grid())

    def _sync_ground_vis() -> None:
        show_g = bool(ground_cb.isChecked())
        view3d.show_ground = show_g
        for v in views.values():
            v.show_ground = show_g
        view3d.update()
        for v in views.values():
            v.update()

    ground_cb.toggled.connect(lambda _=False: _sync_ground_vis())

    def _sync_sources_vis() -> None:
        show_s = bool(sources_cb.isChecked())
        view3d.show_sources = show_s
        for v in views.values():
            v.show_sources = show_s
        view3d.update()
        for v in views.values():
            v.update()

    sources_cb.toggled.connect(lambda _=False: _sync_sources_vis())
    dlg._sources_cb = sources_cb
    dlg._view3d = view3d
    dlg._views = views

    def _refresh_editor_ground_ui() -> None:
        if win.doc is None:
            return
        gmode = str(win.doc.ground.mode)
        has_gnd = gmode != "free"
        idx_g = gnd_combo.findData(gmode)
        gnd_combo.blockSignals(True)
        if idx_g >= 0:
            gnd_combo.setCurrentIndex(idx_g)
        gnd_combo.blockSignals(False)
        gnd_combo.setToolTip(
            tr.get(f"gnd_tip_{gmode}", tr.get("gnd_tip_free", ""))
        )
        z_min_m, _z_max_m = antenna_altitude_m(win.doc)
        u = str(alt_unit_combo.currentData() or "m")
        f_hz = win._active_freq_hz()
        disp = altitude_from_m(z_min_m, u, win.doc, freq_hz=f_hz)
        if abs(disp) < 1e-9:
            disp = 0.0
        alt_ed.setText(_fmt(disp))
        alt_ed.setCursorPosition(0)
        lam = _lam_m()
        z_lam = (z_min_m / lam) if lam > 0.0 else 0.0
        alt_ed.setToolTip(
            f"Высота над z = 0: {z_min_m:.4g} м ({z_lam:.4g} λ)"
            if ru else f"Height above z = 0: {z_min_m:.4g} m ({z_lam:.4g} λ)"
        )
        ground_cb.setEnabled(has_gnd)
        alt_lbl.setEnabled(has_gnd)
        alt_ed.setEnabled(has_gnd)
        alt_unit_combo.setEnabled(has_gnd)
        alt_set_btn.setEnabled(has_gnd)
        oinf = antenna_ground_orientation(win.doc)
        ost = oinf["state"]
        oang = float(oinf["angle_deg"])
        opick = ost if ost in ("parallel", "perpendicular", "slant_45") else "slant_45"
        idx_o = orient_combo.findData(opick)
        orient_combo.blockSignals(True)
        if idx_o >= 0:
            orient_combo.setCurrentIndex(idx_o)
        orient_combo.blockSignals(False)
        orient_combo.setToolTip(
            f"Угол к земле: {oang:.0f}°" if ru else f"Angle to ground: {oang:.0f}°"
        )

    def _on_editor_alt_unit_changed() -> None:
        u = str(alt_unit_combo.currentData() or "m")
        if hasattr(win, "set_altitude_unit"):
            win.set_altitude_unit(u)
        _refresh_editor_ground_ui()

    alt_unit_combo.currentIndexChanged.connect(
        lambda _i: _on_editor_alt_unit_changed())

    def apply_orientation(code: str | None = None) -> bool:
        if win.doc is None:
            return False
        ori = str(code or orient_combo.currentData() or "parallel")
        prev_wid = int(state["wire_id"])
        ok = win.set_antenna_orientation_action(ori, auto_solve=False)
        if ok:
            _push_doc_step(prev_wid)
            _refresh_editor_ground_ui()
            select_wire(prev_wid, refit=True)
            _sync_ground_vis()
            oinf = antenna_ground_orientation(win.doc)
            msg.setText(
                f"Ориентация: {oinf['angle_deg']:.0f}° к земле"
                if ru else f"Orientation: {oinf['angle_deg']:.0f}° to ground"
            )
        else:
            _refresh_editor_ground_ui()
            msg.setText(tr["we_err_refused"].format(reason=_last_error(win)))
        return ok

    orient_combo.activated.connect(lambda _i: apply_orientation())

    def apply_ground_alt(*, mode_only: bool = False) -> bool:
        if win.doc is None:
            return False
        mode = str(gnd_combo.currentData() or "free")
        alt_arg: float | None = None
        if not mode_only:
            u = str(alt_unit_combo.currentData() or "m")
            try:
                alt_arg = parse_altitude_to_m(
                    alt_ed.text(), u, win.doc, freq_hz=win._active_freq_hz())
            except ValueError:
                msg.setText(tr["we_err_fields"])
                return False
        prev_wid = int(state["wire_id"])
        ok = win.set_ground_and_altitude(
            mode, altitude_m=alt_arg, auto_lift=mode_only, auto_solve=False)
        if ok:
            _push_doc_step(prev_wid)
            _refresh_editor_ground_ui()
            select_wire(prev_wid, refit=True)
            _sync_ground_vis()
            z_now_m, _ = antenna_altitude_m(win.doc)
            lam = _lam_m()
            z_now_lam = (z_now_m / lam) if lam > 0.0 else 0.0
            msg.setText(
                f"Земля: {mode}, h = {z_now_m:.4g} м ({z_now_lam:.4g} λ)"
                if ru else f"Ground: {mode}, h = {z_now_m:.4g} m ({z_now_lam:.4g} λ)"
            )
        else:
            _refresh_editor_ground_ui()
            msg.setText(tr["we_err_refused"].format(reason=_last_error(win)))
        return ok

    gnd_combo.activated.connect(lambda _i: apply_ground_alt(mode_only=True))
    alt_ed.returnPressed.connect(lambda: apply_ground_alt(mode_only=False))
    alt_set_btn.clicked.connect(lambda _=False: apply_ground_alt(mode_only=False))

    def _set_auto_scale_scope() -> None:
        code = "selected" if len(state["selected_ids"]) > 1 else "all"
        idx = scale_scope_combo.findData(code)
        if idx >= 0:
            scale_scope_combo.setCurrentIndex(idx)

    def _clean_selected_ids() -> None:
        wires = all_wires()
        valid_ids = {int(w["id"]) for w in wires}
        sel = {int(i) for i in state["selected_ids"]} & valid_ids
        wid = int(state["wire_id"])
        if wid in valid_ids:
            sel.add(wid)
        elif sel:
            wid = min(sel)
        elif wires:
            wid = int(wires[0]["id"])
            sel = {wid}
        state["wire_id"] = wid
        state["selected_ids"] = sel

    def _sync_selection_ui() -> None:
        wires = all_wires()
        valid_ids = {int(w["id"]) for w in wires}
        sel_ids = sorted(int(i) for i in state["selected_ids"] if int(i) in valid_ids)
        n = len(sel_ids)
        if n <= 5:
            id_str = ", ".join(f"#{i}" for i in sel_ids)
        else:
            id_str = ", ".join(f"#{i}" for i in sel_ids[:5]) + ", …"
        prefix = "Выбрано" if ru else "Selected"
        sel_lbl.setText(f"{prefix}: {n} ({id_str})")

        umode = str(win.doc.meta.unit_mode) if win.doc else "m"
        freq_hz = float(win.doc.meta.freq_hz) if win.doc else 14.05e6
        _sel_sync["busy"] = True
        try:
            pick_list.clear()
            for w in wires:
                wid_w = int(w["id"])
                inf = wire_real_dimensions(w, unit_mode=umode, freq_hz=freq_hz)
                item = QListWidgetItem(
                    f"#{wid_w}  ({_fmt_real_len(inf['length_m'])}, "
                    f"Ø{inf['diameter_mm']:g})"
                )
                item.setFlags(
                    Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
                )
                item.setData(Qt.ItemDataRole.UserRole, wid_w)
                item.setCheckState(
                    Qt.CheckState.Checked
                    if wid_w in state["selected_ids"]
                    else Qt.CheckState.Unchecked
                )
                pick_list.addItem(item)
        finally:
            _sel_sync["busy"] = False

        multi = n > 1
        sec_batch.setVisible(multi)
        sec_batch.set_title(
            f"Пакетная правка ({n})" if ru else f"Batch Edit ({n} wires)"
        )
        batch_apply_btn.setText(
            f"Применить к {n}" if ru else f"Apply to {n} selected"
        )
        merge_btn.setEnabled(n >= 2)
        idx_sel = scale_scope_combo.findData("selected")
        if idx_sel >= 0:
            scale_scope_combo.setItemText(
                idx_sel, f"Выбранные ({n})" if ru else f"Selected ({n})"
            )

        sel_snap = set(sel_ids)
        view3d.selected_ids = set(sel_snap)
        for v in views.values():
            v.selected_ids = set(sel_snap)

    def _on_pick_item_changed(item: QListWidgetItem) -> None:
        if _sel_sync["busy"]:
            return
        wid_t = int(item.data(Qt.ItemDataRole.UserRole))
        checked: list[int] = []
        for i in range(pick_list.count()):
            it = pick_list.item(i)
            if it.checkState() == Qt.CheckState.Checked:
                checked.append(int(it.data(Qt.ItemDataRole.UserRole)))
        if not checked:
            _sel_sync["busy"] = True
            item.setCheckState(Qt.CheckState.Checked)
            _sel_sync["busy"] = False
            checked = [wid_t]
        set_selected_wires(checked)

    pick_list.itemChanged.connect(_on_pick_item_changed)

    def set_selected_wires(ids, *, active_wid: int | None = None) -> None:
        valid_ids = {int(w["id"]) for w in all_wires()}
        valid = sorted({int(i) for i in ids} & valid_ids)
        if not valid:
            return
        state["selected_ids"] = set(valid)
        _set_auto_scale_scope()
        cur_wid = int(state["wire_id"])
        if active_wid is not None and int(active_wid) in valid:
            new_wid = int(active_wid)
        elif cur_wid in valid:
            new_wid = cur_wid
        else:
            new_wid = valid[0]
        select_wire(new_wid, refit=False, preserve_multi=True)

    def toggle_wire_selection(wid: int) -> None:
        wid = int(wid)
        valid_ids = {int(w["id"]) for w in all_wires()}
        if wid not in valid_ids:
            return
        if wid in state["selected_ids"]:
            if len(state["selected_ids"]) == 1:
                return
            state["selected_ids"].discard(wid)
            target_wid = (
                int(state["wire_id"])
                if int(state["wire_id"]) in state["selected_ids"]
                else min(state["selected_ids"])
            )
        else:
            state["selected_ids"].add(wid)
            target_wid = wid
        _set_auto_scale_scope()
        select_wire(target_wid, refit=False, preserve_multi=True)

    def select_all_wires() -> None:
        valid = sorted({int(w["id"]) for w in all_wires()})
        if not valid:
            return
        set_selected_wires(valid)

    def clear_multi_selection() -> None:
        cur_wid = int(state["wire_id"])
        state["selected_ids"] = {cur_wid}
        _set_auto_scale_scope()
        select_wire(cur_wid, refit=False, preserve_multi=True)

    def select_wire(
        new_wid: int, *, refit: bool = False, preserve_multi: bool = False
    ) -> None:
        """Switch active wire inside the editor & sync workbench grid row,
        without zooming in/out."""
        wdata = _resolve_wire_by_id(win, new_wid)
        if wdata is None:
            return
        new_wid = int(new_wid)
        if not preserve_multi:
            state["selected_ids"] = {new_wid}
            _set_auto_scale_scope()
        else:
            state["selected_ids"].add(new_wid)
            _clean_selected_ids()
        state["wire_id"] = new_wid
        state["data"] = wdata
        dlg.setWindowTitle(tr["we_title"].format(wire=state["wire_id"]))
        _syncing["busy"] = True
        try:
            for pt in ("p1", "p2"):
                for ax in AXIS_NAMES:
                    eds[(pt, ax)].setText(_fmt(wdata[pt][ax]))
            r_ed.setText(_fmt(wdata["radius_mm"]))
            seg_ed.setText(str(wdata["seg"]))
        finally:
            _syncing["busy"] = False
        _refresh_wire_combo()
        _sync_selection_ui()
        if not refit:
            view3d._user_navigated = True
            for v in views.values():
                v._user_navigated = True
        m = {"p1": dict(wdata["p1"]), "p2": dict(wdata["p2"])}
        draw_all(m, refit=refit)
        _refresh_circuit_card()
        _refresh_real_dims_from_fields(m)
        _last_local["snap"] = _snapshot_local()
        # Auto-select matching row in the workbench Geometry grid!
        if hasattr(win, "select_wire_by_id"):
            win.select_wire_by_id(int(new_wid))

    wire_combo.activated.connect(
        lambda i: select_wire(int(wire_combo.itemData(i)))
        if wire_combo.itemData(i) is not None else None)

    def on_drag(plane, idx, a, b, snap_full=None) -> None:
        pt = "p1" if idx == 0 else "p2"
        if snap_full is not None:
            for ax in AXIS_NAMES:
                eds[(pt, ax)].setText(_fmt(snap_full[ax]))
            return
        ia, ib = next((x, y) for n, x, y in PLANES if n == plane)
        eds[(pt, AXIS_NAMES[ia])].setText(_fmt(a))
        eds[(pt, AXIS_NAMES[ib])].setText(_fmt(b))

    def on_drag_3d(idx, x, y, z) -> None:
        pt = "p1" if idx == 0 else "p2"
        eds[(pt, "x")].setText(_fmt(x))
        eds[(pt, "y")].setText(_fmt(y))
        eds[(pt, "z")].setText(_fmt(z))

    def _on_drag_begin() -> None:
        _push_local_snap()

    def _on_circuit_marker_clicked(mk: dict[str, Any]) -> None:
        if mk.get("element_type") == "source":
            win.open_edit_source_dialog(int(mk["index"]))
        else:
            win.open_edit_load_dialog(int(mk["index"]))
        _refresh_circuit_card()
        m_now = current_model()
        if all(m_now[pt][ax] is not None for pt in ("p1", "p2") for ax in AXIS_NAMES):
            draw_all(m_now, refit=False)

    def _on_circuit_add(kind_s: str) -> None:
        wid = int(state["wire_id"])
        if kind_s == "source":
            win.open_add_source_dialog(wire_id=wid, pulse="C0")
        else:
            win.open_add_load_dialog(wire_id=wid, pulse="C0")
        _refresh_circuit_card()
        m_now = current_model()
        if all(m_now[pt][ax] is not None for pt in ("p1", "p2") for ax in AXIS_NAMES):
            draw_all(m_now, refit=False)

    def _on_circuit_remove() -> None:
        it = circuit_list.currentItem()
        if it is None:
            return
        mk = it.data(Qt.ItemDataRole.UserRole)
        if not mk:
            return
        if mk.get("element_type") == "source":
            win.delete_source_by_index(int(mk["index"]))
        else:
            win.delete_load_by_index(int(mk["index"]))
        _refresh_circuit_card()
        m_now = current_model()
        if all(m_now[pt][ax] is not None for pt in ("p1", "p2") for ax in AXIS_NAMES):
            draw_all(m_now, refit=False)

    c_add_src_btn.clicked.connect(lambda _=False: _on_circuit_add("source"))
    c_add_ld_btn.clicked.connect(lambda _=False: _on_circuit_add("load"))
    c_del_btn.clicked.connect(lambda _=False: _on_circuit_remove())
    circuit_list.itemDoubleClicked.connect(
        lambda it: _on_circuit_marker_clicked(it.data(Qt.ItemDataRole.UserRole))
        if it is not None and it.data(Qt.ItemDataRole.UserRole)
        else None
    )

    view3d.on_drag_3d = on_drag_3d
    view3d.on_drag_begin = _on_drag_begin
    view3d.on_select_wire = select_wire
    view3d.on_toggle_wire = toggle_wire_selection
    view3d.on_marker_clicked = _on_circuit_marker_clicked
    for v in views.values():
        v.on_drag = on_drag
        v.on_drag_begin = _on_drag_begin
        v.on_select_wire = select_wire
        v.on_toggle_wire = toggle_wire_selection
        v.on_marker_clicked = _on_circuit_marker_clicked

    def fields_valid(model) -> bool:
        if any(model[pt][ax] is None or not math.isfinite(model[pt][ax])
               for pt in ("p1", "p2") for ax in AXIS_NAMES):
            return False
        try:
            rv = float(r_ed.text())
            int(seg_ed.text())
        except ValueError:
            return False
        return math.isfinite(rv)

    def build_dd(model) -> dict:
        dd = win.doc.to_dict()
        wid = state["wire_id"]
        for a in dd["antennas"]:
            for w in a["wires"]:
                if int(w["id"]) == int(wid):
                    for ax in AXIS_NAMES:
                        w["p1"][ax] = model["p1"][ax]
                        w["p2"][ax] = model["p2"][ax]
                    w["radius_mm"] = float(r_ed.text())
                    w["seg"] = int(seg_ed.text())
        return dd

    # -- actions -----------------------------------------------------------
    def apply_coords() -> None:
        model = current_model()
        if not fields_valid(model):
            msg.setText(tr["we_err_fields"])
            return
        wid = int(state["wire_id"])
        if win.apply_candidate(build_dd(model),
                               f"wire {wid} edited (hybrid)"):
            _push_doc_step(wid)
            wdata = _resolve_wire_by_id(win, wid)
            if wdata is not None:
                state["data"] = wdata
            _refresh_wire_combo()
            _refresh_editor_ground_ui()
            draw_all(model, refit=False)
            _refresh_real_dims_from_fields(model)
            _last_local["snap"] = _snapshot_local()
            msg.setText(tr["we_committed"])
        else:
            msg.setText(
                tr["we_err_refused"].format(reason=_last_error(win)))

    def connect_nearest() -> None:
        """Operates on the SAVED model (pending field edits excluded)."""
        wid = state["wire_id"]
        sd = _resolve_wire_by_id(win, wid)
        if sd is None:
            return
        target = None
        best = 1e18
        cw, _ = ctx_wires_and_ids()
        for other in cw:
            for op in other:
                for pt in ("p1", "p2"):
                    d = _dist3(sd[pt], op)
                    if d < best:
                        best, target = d, (pt, op)
        if target is None:
            msg.setText(tr["we_err_noother"])
            return
        pt, op = target
        if all(abs(sd[pt][ax] - float(op[ax])) == 0.0
               for ax in AXIS_NAMES):
            msg.setText(tr["we_already"])
            return
        dd = win.doc.to_dict()
        for a in dd["antennas"]:
            for w in a["wires"]:
                if int(w["id"]) == int(wid):
                    for ax in AXIS_NAMES:
                        w[pt][ax] = float(op[ax])
        if win.apply_candidate(
                dd, f"wire {wid} connected to nearest (exact-XYZ junction)"):
            _push_doc_step(wid)
            for ax in AXIS_NAMES:
                eds[(pt, ax)].setText(_fmt(op[ax]))
            _last_local["snap"] = _snapshot_local()
            msg.setText(tr["we_committed"])
        else:
            msg.setText(
                tr["we_err_refused"].format(reason=_last_error(win)))

    def apply_batch_edit() -> bool:
        if win.doc is None:
            return False
        dtxt = batch_diam_ed.text().strip()
        diam_val: float | None = None
        if dtxt:
            try:
                diam_val = float(dtxt.replace(",", "."))
            except ValueError:
                msg.setText(tr["we_err_fields"])
                return False
            if not math.isfinite(diam_val) or diam_val < 0.0:
                msg.setText(tr["we_err_fields"])
                return False
        stxt = batch_seg_ed.text().strip()
        seg_val: int | None = None
        if stxt:
            try:
                seg_val = int(stxt)
            except ValueError:
                msg.setText(tr["we_err_fields"])
                return False
            if seg_val < -3:
                msg.setText(tr["we_err_fields"])
                return False
        shifts: dict[str, float] = {}
        for key, edit in (("dx", batch_dx), ("dy", batch_dy), ("dz", batch_dz)):
            raw = edit.text().strip()
            if not raw:
                shifts[key] = 0.0
                continue
            try:
                val = float(raw.replace(",", "."))
            except ValueError:
                msg.setText(tr["we_err_fields"])
                return False
            if not math.isfinite(val):
                msg.setText(tr["we_err_fields"])
                return False
            shifts[key] = val
        dx_v, dy_v, dz_v = shifts["dx"], shifts["dy"], shifts["dz"]
        if (
            diam_val is None
            and seg_val is None
            and dx_v == 0.0
            and dy_v == 0.0
            and dz_v == 0.0
        ):
            msg.setText(
                "Пакетная правка: без изменений"
                if ru
                else "Batch edit: no change"
            )
            return False
        prev_wid = int(state["wire_id"])
        targets = set(state["selected_ids"])
        try:
            dd = update_wires_properties(
                win.doc.to_dict(),
                targets,
                diameter_mm=diam_val,
                seg=seg_val,
                dx=dx_v,
                dy=dy_v,
                dz=dz_v,
            )
        except ValueError as exc:
            msg.setText(str(exc))
            return False
        if not win.apply_candidate(dd, f"batch edit {len(targets)} wires"):
            msg.setText(tr["we_err_refused"].format(reason=_last_error(win)))
            return False
        _push_doc_step(prev_wid)
        batch_diam_ed.clear()
        batch_seg_ed.clear()
        batch_dx.setText("0")
        batch_dy.setText("0")
        batch_dz.setText("0")
        select_wire(prev_wid, refit=False, preserve_multi=True)
        _refresh_editor_ground_ui()
        msg.setText(tr["we_committed"])
        return True

    def split_into(n: int, wire_ids=None) -> None:
        if n < 2:
            msg.setText(tr["we_err_split"])
            return
        targets = {
            int(x)
            for x in (
                wire_ids if wire_ids is not None else state["selected_ids"]
            )
        }
        prev_wid = int(state["wire_id"])
        try:
            dd, new_ids = split_wires_into(win.doc.to_dict(), targets, int(n))
        except ValueError as exc:
            msg.setText(tr["we_err_refused"].format(reason=str(exc)))
            return
        desc = (
            f"wire {next(iter(targets))} split into {n}"
            if len(targets) == 1
            else f"{len(targets)} wires split into {n}"
        )
        if win.apply_candidate(dd, desc):
            _push_doc_step(prev_wid)
            state["selected_ids"] = {int(i) for i in new_ids}
            active = (
                prev_wid
                if prev_wid in state["selected_ids"]
                else int(new_ids[0])
            )
            _set_auto_scale_scope()
            select_wire(active, refit=False, preserve_multi=True)
            _refresh_editor_ground_ui()
            msg.setText(tr["we_committed"])
        else:
            msg.setText(
                tr["we_err_refused"].format(reason=_last_error(win)))

    def merge_selected() -> bool:
        try:
            dd, kept_id = merge_wires_into_one(
                win.doc.to_dict(), state["selected_ids"]
            )
        except ValueError as exc:
            msg.setText(tr["we_err_refused"].format(reason=str(exc)))
            return False
        prev_wid = int(state["wire_id"])
        n_src = len(state["selected_ids"])
        if not win.apply_candidate(
            dd, f"merge {n_src} wires -> #{kept_id}"
        ):
            msg.setText(tr["we_err_refused"].format(reason=_last_error(win)))
            return False
        _push_doc_step(prev_wid)
        state["selected_ids"] = {int(kept_id)}
        _set_auto_scale_scope()
        select_wire(int(kept_id), refit=False, preserve_multi=True)
        _refresh_editor_ground_ui()
        msg.setText(tr["we_committed"])
        return True

    def split_n() -> None:
        from PySide6.QtWidgets import QInputDialog

        n, ok = QInputDialog.getInt(dlg, tr["we_split"],
                                    tr["we_split_n"], 3, 2, 64, 1)
        if ok:
            split_into(n)

    def add_element_modal() -> None:
        from .element_dialog import AddElementDialog

        prev_wid = int(state["wire_id"])
        edlg = AddElementDialog(win, lang=active_lang, palette=pal_init)
        if edlg.exec():
            _push_doc_step(prev_wid)
            target_id = (edlg.added_ids[0] if edlg.added_ids
                         else state["wire_id"])
            select_wire(target_id, refit=False)
            _refresh_editor_ground_ui()
            msg.setText(tr["we_committed"])

    def remove_element_modal() -> bool:
        wid = int(state["wire_id"])
        if len(state["selected_ids"]) > 1:
            try:
                dd = delete_wires_by_ids(
                    win.doc.to_dict(), state["selected_ids"]
                )
            except ValueError as exc:
                msg.setText(tr["we_err_refused"].format(reason=str(exc)))
                return False
            desc = f"{len(state['selected_ids'])} wires deleted (hybrid)"
        else:
            dd = delete_wire_by_id(win.doc.to_dict(), wid)
            desc = f"wire {wid} deleted (hybrid)"
        if win.apply_candidate(dd, desc):
            _push_doc_step(wid)
            remaining = all_wires()
            if remaining:
                rem0 = int(remaining[0]["id"])
                state["selected_ids"] = {rem0}
                _set_auto_scale_scope()
                select_wire(rem0, refit=False, preserve_multi=True)
            msg.setText(tr["we_committed"])
            return True
        msg.setText(tr["we_err_refused"].format(reason=_last_error(win)))
        return False

    _scale_state = {"mode": "pct"}
    _scale_syncing = {"busy": False}

    def _scale_spins_all() -> list[QDoubleSpinBox]:
        return [scale_uni_sp, *scale_spins.values()]

    def _configure_scale_spins(mode: str) -> None:
        if mode == "pct":
            for sp in _scale_spins_all():
                sp.setRange(1.0, 10000.0)
                sp.setDecimals(1)
                sp.setSingleStep(5.0)
        else:
            for sp in _scale_spins_all():
                sp.setRange(0.01, 100.0)
                sp.setDecimals(4)
                sp.setSingleStep(0.1)

    def _sync_scale_mode_ui() -> None:
        keep = scale_keep_cb.isChecked()
        scale_diam_cb.setVisible(keep)
        scale_uni_w.setVisible(keep)
        scale_dim_w.setVisible(not keep)

    def _on_scale_mode_changed(_idx: int) -> None:
        if _scale_syncing["busy"]:
            return
        new_mode = str(scale_mode_combo.currentData() or "pct")
        old_mode = _scale_state["mode"]
        if new_mode == old_mode:
            return
        _scale_syncing["busy"] = True
        try:
            _scale_state["mode"] = new_mode
            old_vals = [float(sp.value()) for sp in _scale_spins_all()]
            _configure_scale_spins(new_mode)
            for sp, v in zip(_scale_spins_all(), old_vals, strict=True):
                sp.setValue(v / 100.0 if old_mode == "pct" else v * 100.0)
        finally:
            _scale_syncing["busy"] = False

    def _reset_scale_spins() -> None:
        _scale_syncing["busy"] = True
        try:
            for sp in _scale_spins_all():
                sp.setValue(100.0 if _scale_state["mode"] == "pct" else 1.0)
        finally:
            _scale_syncing["busy"] = False

    def _reset_scale_defaults() -> None:
        _scale_syncing["busy"] = True
        try:
            _scale_state["mode"] = "pct"
            idx = scale_mode_combo.findData("pct")
            if idx >= 0:
                scale_mode_combo.setCurrentIndex(idx)
            _configure_scale_spins("pct")
            for sp in _scale_spins_all():
                sp.setValue(100.0)
            scale_keep_cb.setChecked(True)
            scale_diam_cb.setChecked(True)
            _sync_scale_mode_ui()
        finally:
            _scale_syncing["busy"] = False

    def _to_mul(v: float) -> float:
        return float(v) / 100.0 if _scale_state["mode"] == "pct" else float(v)

    def apply_scale() -> bool:
        if win.doc is None:
            return False
        if scale_keep_cb.isChecked():
            f = _to_mul(scale_uni_sp.value())
            sx = sy = sz = f
            sd = f if scale_diam_cb.isChecked() else 1.0
        else:
            sx, sy, sz, sd = (
                _to_mul(scale_spins[k].value()) for k in ("x", "y", "z", "diam")
            )
        if all(abs(v - 1.0) <= 1e-9 for v in (sx, sy, sz, sd)):
            msg.setText(
                "Масштаб 100% / ×1 — без изменений"
                if ru
                else "Scale is 100% / ×1 — no change"
            )
            return False
        scope_ids = (
            set(state["selected_ids"])
            if scale_scope_combo.currentData() == "selected"
            else None
        )
        try:
            dd = scale_antenna_geometry(
                win.doc.to_dict(),
                scale_x=sx,
                scale_y=sy,
                scale_z=sz,
                scale_diameter=sd,
                preserve_altitude=True,
                wire_ids=scope_ids,
            )
        except ValueError as exc:
            msg.setText(str(exc))
            return False
        if not win.apply_candidate(
            dd, f"scale antenna ({sx:g},{sy:g},{sz:g},Ø×{sd:g})"
        ):
            msg.setText(tr["we_err_refused"].format(reason=_last_error(win)))
            return False
        wid = int(state["wire_id"])
        _push_doc_step(wid)
        select_wire(wid, refit=False, preserve_multi=True)
        _refresh_editor_ground_ui()
        _reset_scale_spins()
        msg.setText(
            f"Масштаб применён ({sx:g}, {sy:g}, {sz:g}, Ø×{sd:g})"
            if ru
            else f"Scaled ({sx:g}, {sy:g}, {sz:g}, Ø×{sd:g})"
        )
        return True

    def reset_defaults() -> None:
        """Reset unsaved edits of the active wire, axis lock, net mode/step,
        snap/auto-connect toggles, and 2D/3D camera framing back to defaults."""
        _push_local_snap()
        wdata = _resolve_wire_by_id(win, state["wire_id"])
        if wdata is not None:
            state["data"] = wdata
            _syncing["busy"] = True
            try:
                for pt in ("p1", "p2"):
                    for ax in AXIS_NAMES:
                        eds[(pt, ax)].setText(_fmt(wdata[pt][ax]))
                r_ed.setText(_fmt(wdata["radius_mm"]))
                seg_ed.setText(str(wdata["seg"]))
            finally:
                _syncing["busy"] = False
        axis_combo.setCurrentIndex(0)
        view3d.axis_lock = "free"
        def_step = auto_grid_step_m(win.doc)
        _net_state["mode"] = "m"
        net_mode_combo.blockSignals(True)
        net_mode_combo.setCurrentIndex(0)
        net_mode_combo.blockSignals(False)
        step_sp.blockSignals(True)
        step_sp.setSingleStep(max(def_step / 2.0, 0.001))
        step_sp.setValue(def_step)
        step_sp.blockSignals(False)
        snap_cb.setChecked(True)
        auto_ep_cb.setChecked(True)
        ground_cb.setChecked(True)
        _reset_scale_defaults()
        batch_diam_ed.clear()
        batch_seg_ed.clear()
        batch_dx.setText("0")
        batch_dy.setText("0")
        batch_dz.setText("0")
        _set_auto_scale_scope()
        _refresh_editor_ground_ui()
        _sync_ground_vis()
        _apply_grid()
        m = current_model()
        if all(m[pt][ax] is not None
               for pt in ("p1", "p2") for ax in AXIS_NAMES):
            draw_all(m, refit=True)
            _refresh_real_dims_from_fields(m)
        _reset_all_views()
        _last_local["snap"] = _snapshot_local()
        msg.setText("Сброшено по умолчанию" if ru else "Reset to defaults")

    ok_btn.clicked.connect(apply_coords)
    reset_btn.clicked.connect(reset_defaults)
    cancel_btn.clicked.connect(dlg.reject)
    connect_btn.clicked.connect(connect_nearest)
    split_btn.clicked.connect(split_n)
    merge_btn.clicked.connect(lambda _=False: merge_selected())
    batch_apply_btn.clicked.connect(lambda _=False: apply_batch_edit())
    sel_all_btn.clicked.connect(lambda _=False: select_all_wires())
    sel_one_btn.clicked.connect(lambda _=False: clear_multi_selection())
    add_el_btn.clicked.connect(add_element_modal)
    del_el_btn.clicked.connect(remove_element_modal)
    scale_keep_cb.toggled.connect(lambda _c: _sync_scale_mode_ui())
    scale_mode_combo.currentIndexChanged.connect(_on_scale_mode_changed)
    scale_btn.clicked.connect(lambda _c=False: apply_scale())
    _reset_scale_defaults()
    undo_btn.clicked.connect(lambda _=False: editor_undo())
    redo_btn.clicked.connect(lambda _=False: editor_redo())
    QShortcut(QKeySequence("Ctrl+Z"), dlg).activated.connect(editor_undo)
    QShortcut(QKeySequence("Ctrl+Shift+Z"), dlg).activated.connect(editor_redo)

    # Test & programmatic seams (M9f + Hybrid extensions)
    dlg.split_into = split_into
    dlg.select_wire = select_wire
    dlg.reset_defaults = reset_defaults
    dlg.reset_btn = reset_btn
    dlg.undo_btn = undo_btn
    dlg.redo_btn = redo_btn
    dlg.editor_undo = editor_undo
    dlg.editor_redo = editor_redo
    dlg.net_mode_combo = net_mode_combo
    dlg.effective_grid_step_m = _effective_step_m
    dlg.add_element_btn = add_el_btn
    dlg.remove_element_btn = del_el_btn
    dlg.remove_element = remove_element_modal
    dlg.wire_combo = wire_combo
    dlg.fields = eds
    dlg.views = views
    dlg.view3d = view3d
    dlg.len_edit = len_ed
    dlg.diam_edit = diam_ed
    dlg.msg_lbl = msg
    dlg.apply_btn = ok_btn
    dlg.cancel_btn = cancel_btn
    dlg.connect_btn = connect_btn
    dlg.split_btn = split_btn
    dlg.step_spin = step_sp
    dlg.snap_check = snap_cb
    dlg.auto_snap_check = auto_ep_cb
    dlg.ground_check = ground_cb
    dlg.ground_combo = gnd_combo
    dlg.alt_edit = alt_ed
    dlg.alt_unit_combo = alt_unit_combo
    dlg.orient_combo = orient_combo
    dlg.apply_ground_alt = apply_ground_alt
    dlg.apply_orientation = apply_orientation
    dlg.scale_mode_combo = scale_mode_combo
    dlg.scale_keep_check = scale_keep_cb
    dlg.scale_diam_check = scale_diam_cb
    dlg.scale_uni_spin = scale_uni_sp
    dlg.scale_dim_spins = scale_spins
    dlg.scale_btn = scale_btn
    dlg.apply_scale = apply_scale
    dlg.set_view_mode = _set_view_mode
    dlg.selected_wire_ids = lambda: set(state["selected_ids"])
    dlg.set_selected_wires = set_selected_wires
    dlg.toggle_wire_selection = toggle_wire_selection
    dlg.select_all_wires = select_all_wires
    dlg.clear_multi_selection = clear_multi_selection
    dlg.batch_diam_edit = batch_diam_ed
    dlg.batch_seg_edit = batch_seg_ed
    dlg.batch_shift_edits = {"dx": batch_dx, "dy": batch_dy, "dz": batch_dz}
    dlg.batch_apply_btn = batch_apply_btn
    dlg.apply_batch_edit = apply_batch_edit
    dlg.scale_scope_combo = scale_scope_combo
    dlg.merge_btn = merge_btn
    dlg.merge_selected = merge_selected
    dlg.pick_btn = pick_btn
    dlg.pick_list = pick_list
    dlg.circuit_card = sec_circuit
    dlg.circuit_list = circuit_list
    dlg.circuit_summary_lbl = circuit_sum_lbl
    dlg.sections = {
        "batch": sec_batch,
        "dims": sec_dims,
        "coords": sec_coords,
        "scale": sec_scale,
        "net": sec_net,
        "ground": sec_gnd,
        "circuit": sec_circuit,
    }

    _set_view_mode("hybrid")
    _refresh_wire_combo()
    _sync_selection_ui()
    _refresh_editor_ground_ui()
    _sync_ground_vis()
    init_m = {"p1": dict(state["data"]["p1"]), "p2": dict(state["data"]["p2"])}
    draw_all(init_m, refit=True)
    _refresh_circuit_card()
    _refresh_real_dims_from_fields(init_m)
    _last_local["snap"] = _snapshot_local()
    dlg.fullscreen_btn = fullscreen_btn
    dlg.toggle_fill_screen = toggle_fill_screen
    disable_wheel_scroll(dlg)
    return dlg


# -- helpers ----------------------------------------------------------------

def _nice_lambda_step(raw_lam: float) -> float:
    """Snap a raw wavelength fraction to a clean λ step (λ/200 .. λ/2)."""
    if not math.isfinite(raw_lam) or raw_lam <= 0.0:
        return 0.05
    choices = (0.005, 0.01, 0.02, 0.025, 0.05, 0.1, 0.125, 0.25, 0.5)
    return min(choices, key=lambda c: abs(math.log(c / raw_lam)))


def _nice_scale_length(target: float) -> float:
    if target <= 0 or not math.isfinite(target):
        return 1.0
    exp = math.floor(math.log10(target))
    base = 10.0 ** exp
    frac = target / base
    if frac < 1.5:
        return 1.0 * base
    if frac < 3.5:
        return 2.0 * base
    if frac < 7.5:
        return 5.0 * base
    return 10.0 * base


def _fmt_real_len(val_m: float) -> str:
    if val_m >= 1.0:
        return f"{val_m:.3g} m"
    if val_m >= 0.01:
        return f"{val_m * 100.0:.3g} cm"
    return f"{val_m * 1000.0:.3g} mm"


def _fmt(v: float) -> str:
    return f"{v:.6g}"


def _parse(s: str):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _resolve_wire_by_id(win, wire_id: int):
    if win.doc is None:
        return None
    dd = win.doc.to_dict()
    for a in dd["antennas"]:
        for w in a["wires"]:
            if int(w["id"]) == int(wire_id):
                return w
    return None


def _dist3(a, b) -> float:
    return sum((a[ax] - b[ax]) ** 2 for ax in ("x", "y", "z")) ** 0.5


def _resolve_wire(win, row: int):
    if win.doc is None or row < 0:
        win.log("error: select a wire row first")
        return None
    dd = win.doc.to_dict()
    wires = [w for a in dd["antennas"] for w in a["wires"]]
    if row >= len(wires):
        win.log("error: wire row out of range")
        return None
    return wires[row]["id"], wires[row]


def _last_error(win) -> str:
    for line in reversed(win.log_view.toPlainText().splitlines()):
        if line.startswith("error:"):
            return line[len("error:"):].split(" — document")[0].strip()
    return "?"


def build_surface_editor_dialog(win, *, lang: str = "en"):
    """Modal editor for solid 3D metallic surface antennas (RWG MoM).

    Mirrors ``build_wire_editor_dialog`` semantics:
    - All template, dimension, transform, ground, and orientation edits are
      LOCAL/PENDING until **Apply** (with live 3D/2D mesh preview and local
      Undo/Redo stack).
    - **Apply** commits through ``win.apply_candidate(...)`` (guarded &
      undoable), stays open for continued editing, and marks the banner
      pending (not synced) until Solve.
    - **Cancel** leaves ``win.doc`` untouched.
    - **Reset** restores the initial snapshot captured when the Editor opened
      and resets the preview camera.
    """
    import copy

    from PySide6.QtCore import QLocale, QSize, Qt
    from PySide6.QtGui import QKeySequence, QShortcut
    from PySide6.QtWidgets import (
        QCheckBox,
        QDialog,
        QDoubleSpinBox,
        QFormLayout,
        QFrame,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QPushButton,
        QScrollArea,
        QSlider,
        QVBoxLayout,
        QWidget,
    )

    from ..formulation.rwg_meshes import (
        SURFACE_PARAM_SPECS,
        SURFACE_TEMPLATES,
        build_surface_mesh_from_spec,
        default_surface_params,
    )
    from ..io.cad_mesh import scale_imported_mesh_surface
    from ..model.document import SurfaceSpec
    from ..model.elements import (
        apply_ground_and_altitude,
        set_antenna_orientation,
    )
    from .surface_viewport import SurfaceEditorViewport, layer_display_name

    if win.doc is None or win.doc.primary_surface is None:
        win.log("error: no 3D surface active")
        return None

    active_lang = lang if lang in CATALOG else "en"
    tr = CATALOG[active_lang]
    ru = active_lang == "ru"
    pal_init = getattr(win, "_pal", DARK_PALETTE)
    spec0 = win.doc.primary_surface
    is_imported0 = spec0.template == "imported_mesh"
    freq_hz = (
        float(win._active_freq_hz())
        if hasattr(win, "_active_freq_hz")
        else float(win.doc.meta.freq_hz)
    )
    base_dd = win.doc.to_dict()
    base_imported_surface: dict[str, Any] | None = None
    if is_imported0:
        for _ant in base_dd.get("antennas", []):
            if isinstance(_ant.get("surface"), dict):
                base_imported_surface = copy.deepcopy(_ant["surface"])
                break
    defaults0 = (
        {}
        if is_imported0
        else default_surface_params(spec0.template, freq_hz)
    )

    def _make_snap(
        template: str,
        params: dict[str, float],
        offset_m: tuple[float, float, float],
        rotation_deg: tuple[float, float, float],
        ground: dict[str, Any],
        *,
        imported_scale: float = 1.0,
    ) -> dict[str, Any]:
        return {
            "template": str(template),
            "params": {k: float(v) for k, v in params.items()},
            "offset_m": (
                float(offset_m[0]),
                float(offset_m[1]),
                float(offset_m[2]),
            ),
            "rotation_deg": (
                float(rotation_deg[0]),
                float(rotation_deg[1]),
                float(rotation_deg[2]),
            ),
            "ground": copy.deepcopy(ground),
            "imported_scale": float(imported_scale),
        }

    init_snap = _make_snap(
        spec0.template,
        {**defaults0, **spec0.params},
        tuple(spec0.offset_m),
        tuple(spec0.rotation_deg),
        base_dd.get("ground", {"mode": "free"}),
        imported_scale=1.0,
    )

    state: dict[str, Any] = {
        "template": init_snap["template"],
        "ground": copy.deepcopy(init_snap["ground"]),
        "imported_scale": 1.0,
    }
    _syncing = {"busy": False}
    _undo_stack: list[dict[str, Any]] = []
    _redo_stack: list[dict[str, Any]] = []
    _last_snap: dict[str, Any] = {"val": None}

    dlg = QDialog(win)
    dlg.setObjectName("SurfaceEditorDialog")
    dlg.setWindowTitle(tr["btn_edit_wire"])
    ic_col = pal_init.get("text", "#F5F5F7")
    fullscreen_btn, toggle_fill_screen = attach_dialog_fullscreen_button(
        dlg, parent=win, target_w=1440, target_h=960, color=ic_col, ru=ru
    )
    dlg.setStyleSheet(build_qss(pal_init))
    dlg._is_surface_editor = True

    lay = QHBoxLayout(dlg)
    lay.setContentsMargins(10, 10, 10, 10)
    lay.setSpacing(10)

    undo_btn = QPushButton("")
    undo_btn.setObjectName("ToolButton")
    undo_btn.setFixedSize(28, 26)
    undo_btn.setIcon(make_undo_icon(ic_col, 14))
    undo_btn.setIconSize(QSize(14, 14))
    undo_btn.setToolTip("Отменить (Ctrl+Z)" if ru else "Undo (Ctrl+Z)")
    undo_btn.setEnabled(False)
    redo_btn = QPushButton("")
    redo_btn.setObjectName("ToolButton")
    redo_btn.setFixedSize(28, 26)
    redo_btn.setIcon(make_undo_icon(ic_col, 14, redo=True))
    redo_btn.setIconSize(QSize(14, 14))
    redo_btn.setToolTip(
        "Повторить (Ctrl+Shift+Z)" if ru else "Redo (Ctrl+Shift+Z)"
    )
    redo_btn.setEnabled(False)

    # Left pane (~74% width): CAD Hybrid 3D+2D viewport matching Wire Editor
    preview_widget = SurfaceEditorViewport(
        dlg,
        palette=pal_init,
        lang=active_lang,
        extra_toolbar_widgets=[undo_btn, redo_btn],
        trailing_toolbar_widgets=[fullscreen_btn],
    )
    lay.addWidget(preview_widget, 1)

    # Right compact inspector (~320-350 px)
    side = QWidget(dlg)
    side.setMinimumWidth(316)
    side.setMaximumWidth(352)
    slay = QVBoxLayout(side)
    slay.setContentsMargins(0, 0, 0, 0)
    slay.setSpacing(6)

    # Top row: Template label + Reset λ Defaults
    top_row = QHBoxLayout()
    top_row.setSpacing(4)
    tpl_lbl = QLabel(tr["s3d_lbl_template"])
    tpl_lbl.setObjectName("PaneCaption")
    defaults_btn = QPushButton(tr["s3d_btn_defaults"])
    defaults_btn.setObjectName("ToolButton")
    defaults_btn.setFixedHeight(26)
    top_row.addWidget(tpl_lbl)
    top_row.addStretch(1)
    top_row.addWidget(defaults_btn)
    slay.addLayout(top_row)

    # 3D Surface Template selector card
    tpl_card = QFrame()
    tpl_card.setObjectName("InfoCard")
    tlay = QVBoxLayout(tpl_card)
    tlay.setContentsMargins(8, 6, 8, 6)
    tlay.setSpacing(4)
    tpl_combo = CleanComboBox()
    tpl_combo.setObjectName("CompactCombo")
    if is_imported0:
        tpl_combo.addItem(tr["s3d_tpl_imported_mesh"], "imported_mesh")
        tpl_combo.setEnabled(False)
        defaults_btn.setVisible(False)
    for tpl in SURFACE_TEMPLATES:
        tpl_combo.addItem(tr[f"s3d_tpl_{tpl}"], tpl)
    idx_tpl = tpl_combo.findData(init_snap["template"])
    tpl_combo.setCurrentIndex(idx_tpl if idx_tpl >= 0 else 0)
    tlay.addWidget(tpl_combo)
    slay.addWidget(tpl_card)

    # Dynamic typed parameters card inside frameless scroll area
    params_card = QFrame()
    params_card.setObjectName("InfoCard")
    param_form = QFormLayout(params_card)
    param_form.setContentsMargins(10, 8, 10, 8)
    param_form.setSpacing(6)
    param_form.setFormAlignment(
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
    )
    param_form.setLabelAlignment(
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
    )
    params_scroll = QScrollArea()
    params_scroll.setWidgetResizable(True)
    params_scroll.setFrameShape(QFrame.Shape.NoFrame)
    params_scroll.viewport().setObjectName("TransparentBox")
    params_scroll.setWidget(params_card)
    slay.addWidget(params_scroll, 1)

    param_spins: dict[str, QDoubleSpinBox] = {}

    # Display & Structural Layers card (edge thickness, outline, per-part layer toggles)
    layers_all_btn = QPushButton("Все" if ru else "All")
    layers_all_btn.setObjectName("ToolButton")
    layers_all_btn.setFixedHeight(22)
    layers_all_btn.setToolTip(
        "Показать все структурные слои" if ru else "Show all structural layers"
    )
    sec_layers = _build_collapsible_card(
        "Вид и слои" if ru else "Display & Layers",
        expanded=True,
        header_right=layers_all_btn,
    )

    # Row 1: Outline/Crease toggle + Edge Weight selector
    edge_row = QHBoxLayout()
    edge_row.setSpacing(6)
    outline_cb = QCheckBox("Контуры" if ru else "Outlines")
    outline_cb.setChecked(True)
    outline_cb.setToolTip(
        "Выделять внешние границы и рёбра перегиба толщиной"
        if ru
        else "Highlight open boundaries and sharp creases with heavier strokes"
    )
    edge_row.addWidget(outline_cb)
    edge_row.addStretch(1)
    ew_lbl = QLabel("Толщина:" if ru else "Edges:")
    ew_lbl.setObjectName("MutedLabel")
    edge_weight_combo = CleanComboBox()
    edge_weight_combo.setObjectName("CompactCombo")
    edge_weight_combo.setMinimumWidth(86)
    for ecode, elbl in (
        ("fine", "Тонкие" if ru else "Fine"),
        ("normal", "Норм." if ru else "Normal"),
        ("bold", "Жирные" if ru else "Bold"),
    ):
        edge_weight_combo.addItem(elbl, ecode)
    edge_weight_combo.setCurrentIndex(1)
    edge_row.addWidget(ew_lbl)
    edge_row.addWidget(edge_weight_combo)
    sec_layers.body_layout.addLayout(edge_row)

    # Row 2: Explode vertical layer separation slider (0–100%)
    explode_row = QHBoxLayout()
    explode_row.setSpacing(6)
    explode_lbl = QLabel("Разнести:" if ru else "Explode:")
    explode_lbl.setObjectName("MutedLabel")
    explode_slider = QSlider(Qt.Orientation.Horizontal)
    explode_slider.setRange(0, 100)
    explode_slider.setValue(0)
    explode_slider.setToolTip(
        "Разнести структурные слои по вертикали (Z) для осмотра"
        if ru
        else "Separate structural layers vertically along Z for inspection"
    )
    explode_val_lbl = QLabel("0%")
    explode_val_lbl.setObjectName("MutedLabel")
    explode_val_lbl.setMinimumWidth(34)
    explode_val_lbl.setAlignment(
        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
    )
    explode_row.addWidget(explode_lbl)
    explode_row.addWidget(explode_slider, 1)
    explode_row.addWidget(explode_val_lbl)
    sec_layers.body_layout.addLayout(explode_row)

    def _on_explode_changed(val: int) -> None:
        explode_val_lbl.setText(f"{int(val)}%")
        preview_widget.set_explode_percent(int(val))

    explode_slider.valueChanged.connect(_on_explode_changed)

    # Structural layer checkboxes host (auto-populated per 3D shape)
    layers_host = QWidget()
    layers_host_lay = QVBoxLayout(layers_host)
    layers_host_lay.setContentsMargins(0, 2, 0, 0)
    layers_host_lay.setSpacing(3)
    sec_layers.body_layout.addWidget(layers_host)
    slay.addWidget(sec_layers)

    layer_checks: dict[str, QCheckBox] = {}
    _last_layer_sig: list[tuple[str, int]] = []

    def _sync_layers_panel(topo) -> None:
        nonlocal _last_layer_sig
        is_dark = bool(pal_init.get("is_dark", True))
        if topo is None or not topo.layers:
            sig: list[tuple[str, int]] = []
        else:
            sig = [(lyr.key, int(lyr.tri_count)) for lyr in topo.layers]
        if sig == _last_layer_sig:
            return
        _last_layer_sig = sig
        while layers_host_lay.count():
            it = layers_host_lay.takeAt(0)
            w = it.widget()
            if w is not None:
                w.deleteLater()
        layer_checks.clear()
        if topo is None or not topo.layers:
            explode_slider.setEnabled(False)
            if explode_slider.value() != 0:
                explode_slider.setValue(0)
            return
        multi = len(topo.layers) > 1
        explode_slider.setEnabled(multi)
        if not multi and explode_slider.value() != 0:
            explode_slider.setValue(0)
        hidden = preview_widget.display_state.hidden_layers
        for lyr in topo.layers:
            row_w = QWidget(layers_host)
            rlay = QHBoxLayout(row_w)
            rlay.setContentsMargins(0, 0, 0, 0)
            rlay.setSpacing(6)
            swatch = QFrame(row_w)
            swatch.setFixedSize(10, 10)
            col_hex = (
                SODIUM_LAYER_COLORS.get(lyr.key, "#F5A623")
                if bool(pal_init.get("instrument_mode", False))
                else (lyr.color_dark if is_dark else lyr.color_light)
            )
            swatch.setStyleSheet(
                f"background: {col_hex}; border-radius: 3px; border: none;"
            )
            cb = QCheckBox(layer_display_name(lyr, ru=ru), row_w)
            cb.setChecked(lyr.key not in hidden)
            cb.toggled.connect(
                lambda checked, k=lyr.key: preview_widget.set_layer_visible(k, checked)
            )
            cnt_lbl = QLabel(f"{lyr.tri_count} Δ", row_w)
            cnt_lbl.setObjectName("MutedLabel")
            rlay.addWidget(swatch)
            rlay.addWidget(cb, 1)
            rlay.addWidget(cnt_lbl)
            layers_host_lay.addWidget(row_w)
            layer_checks[lyr.key] = cb

    def _on_show_all_layers() -> None:
        preview_widget.set_all_layers_visible()
        for cb in layer_checks.values():
            cb.blockSignals(True)
            cb.setChecked(True)
            cb.blockSignals(False)

    layers_all_btn.clicked.connect(_on_show_all_layers)
    outline_cb.toggled.connect(preview_widget.set_outline_visible)
    edge_weight_combo.currentIndexChanged.connect(
        lambda _i: preview_widget.set_edge_weight(
            str(edge_weight_combo.currentData() or "normal")
        )
    )

    # Compact Proportional / Single-Dimension Scale card (local/pending until Apply)
    s_mode_combo = CleanComboBox()
    s_mode_combo.setObjectName("CompactCombo")
    s_mode_combo.setFixedWidth(64)
    s_mode_combo.addItem("%", "pct")
    s_mode_combo.addItem("×", "mul")
    sec_s_scale = _build_collapsible_card(
        "Масштаб размеров" if ru else "Scale Sizes",
        expanded=True,
        header_right=s_mode_combo,
    )

    ss_r2 = QHBoxLayout()
    ss_r2.setSpacing(6)
    s_keep_cb = QCheckBox("Пропорц." if ru else "Keep proportions")
    s_keep_cb.setChecked(True)
    ss_r2.addWidget(s_keep_cb)
    s_dim_combo = CleanComboBox()
    s_dim_combo.setObjectName("CompactCombo")
    ss_r2.addWidget(s_dim_combo, 1)
    sec_s_scale.body_layout.addLayout(ss_r2)

    ss_r3 = QHBoxLayout()
    ss_r3.setSpacing(4)
    s_val_sp = QDoubleSpinBox()
    s_val_sp.setLocale(QLocale.c())
    disable_wheel_scroll(s_val_sp)
    ss_r3.addWidget(s_val_sp, 1)
    s_scale_btn = QPushButton("Масштабировать" if ru else "Scale")
    s_scale_btn.setObjectName("ToolButton")
    s_scale_btn.setFixedHeight(26)
    ss_r3.addWidget(s_scale_btn)
    sec_s_scale.body_layout.addLayout(ss_r3)
    slay.addWidget(sec_s_scale)

    # Compact Offset / Rotation / Ground / Orient card (collapsed by default)
    sec_xform = _build_collapsible_card(
        "Позиция, земля и ориент." if ru else "Position, Ground & Orient",
        expanded=False,
    )

    off_hdr = QLabel("Смещение [м]" if ru else "Offset [m]")
    off_hdr.setObjectName("PaneCaption")
    sec_xform.body_layout.addWidget(off_hdr)
    off_grid = QGridLayout()
    off_grid.setSpacing(4)
    offset_spins: dict[str, QDoubleSpinBox] = {}
    for col, ax in enumerate(AXIS_NAMES):
        sp = QDoubleSpinBox()
        sp.setLocale(QLocale.c())
        sp.setRange(-1e4, 1e4)
        sp.setDecimals(4)
        sp.setSingleStep(0.01)
        sp.setMinimumWidth(68)
        disable_wheel_scroll(sp)
        off_grid.addWidget(QLabel(f"d{ax}"), 0, col * 2)
        off_grid.addWidget(sp, 0, col * 2 + 1)
        offset_spins[ax] = sp
    sec_xform.body_layout.addLayout(off_grid)

    rot_hdr = QLabel("Поворот [°]" if ru else "Rotation [°]")
    rot_hdr.setObjectName("PaneCaption")
    sec_xform.body_layout.addWidget(rot_hdr)
    rot_grid = QGridLayout()
    rot_grid.setSpacing(4)
    rot_spins: dict[str, QDoubleSpinBox] = {}
    for col, ax in enumerate(AXIS_NAMES):
        sp = QDoubleSpinBox()
        sp.setLocale(QLocale.c())
        sp.setRange(-360.0, 360.0)
        sp.setDecimals(1)
        sp.setSingleStep(5.0)
        sp.setMinimumWidth(68)
        disable_wheel_scroll(sp)
        rot_grid.addWidget(QLabel(f"r{ax}"), 0, col * 2)
        rot_grid.addWidget(sp, 0, col * 2 + 1)
        rot_spins[ax] = sp
    sec_xform.body_layout.addLayout(rot_grid)

    gnd_row = QHBoxLayout()
    gnd_row.setSpacing(4)
    gnd_lbl = QLabel(tr["lbl_ground"])
    gnd_combo = CleanComboBox()
    gnd_combo.setObjectName("CompactCombo")
    gnd_combo.view().setMinimumWidth(195)
    _sgnd_model = gnd_combo.model()
    for _ri, (code, lbl) in enumerate((
        ("free", tr["gnd_free"]),
        ("perfect", tr["gnd_perfect"]),
        ("real", tr["gnd_real"]),
    )):
        gnd_combo.addItem(lbl, code)
        if hasattr(_sgnd_model, "item"):
            _it = _sgnd_model.item(_ri)
            if _it is not None:
                _it.setToolTip(tr[f"gnd_tip_{code}"])
    gnd_row.addWidget(gnd_lbl)
    gnd_row.addWidget(gnd_combo, 1)
    sec_xform.body_layout.addLayout(gnd_row)

    alt_row = QHBoxLayout()
    alt_row.setSpacing(4)
    alt_lbl = QLabel(tr["lbl_gnd_z"])
    alt_ed = QLineEdit("0")
    alt_ed.setMinimumWidth(68)
    alt_unit_combo = CleanComboBox()
    alt_unit_combo.setObjectName("CompactCombo")
    alt_unit_combo.setMinimumWidth(56)
    alt_unit_combo.setMaximumWidth(64)
    alt_unit_combo.addItem(tr["unit_m"], "m")
    alt_unit_combo.addItem(tr["unit_lambda"], "lambda")
    init_alt_u = getattr(win, "_alt_unit", "m")
    alt_unit_combo.setCurrentIndex(max(alt_unit_combo.findData(init_alt_u), 0))
    alt_row.addWidget(alt_lbl)
    alt_row.addWidget(alt_ed, 1)
    alt_row.addWidget(alt_unit_combo)
    sec_xform.body_layout.addLayout(alt_row)

    ori_row = QHBoxLayout()
    ori_row.setSpacing(4)
    ori_lbl = QLabel(tr["v3d_lbl_orient"])
    orient_combo = CleanComboBox()
    orient_combo.setObjectName("CompactCombo")
    for code, lkey in (
        ("parallel", "orient_parallel"),
        ("perpendicular", "orient_perpendicular"),
        ("slant_45", "orient_slant45"),
        ("tilt_90", "orient_tilt90"),
        ("roll_90", "orient_roll90"),
        ("turn_90", "orient_turn90"),
    ):
        orient_combo.addItem(tr[lkey], code)
    ori_row.addWidget(ori_lbl)
    ori_row.addWidget(orient_combo, 1)
    sec_xform.body_layout.addLayout(ori_row)
    slay.addWidget(sec_xform)

    # Status / error label
    msg_lbl = QLabel("")
    msg_lbl.setWordWrap(True)
    msg_lbl.setObjectName("MutedLabel")
    msg_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
    slay.addWidget(msg_lbl)

    # Footer: [Reset] [Cancel] [Apply]
    foot = QHBoxLayout()
    foot.setSpacing(5)
    reset_btn = QPushButton("Сброс" if ru else "Reset")
    reset_btn.setObjectName("ToolButton")
    reset_btn.setFixedHeight(28)
    reset_btn.setToolTip(
        "Сбросить несохранённые изменения и ракурс"
        if ru
        else "Restore initial snapshot and reset preview camera"
    )
    cancel_btn = QPushButton(tr["we_cancel"])
    cancel_btn.setObjectName("ToolButton")
    cancel_btn.setFixedHeight(28)
    apply_btn = QPushButton(tr["we_apply"])
    apply_btn.setObjectName("PrimaryButton")
    apply_btn.setFixedHeight(28)
    foot.addWidget(reset_btn)
    foot.addWidget(cancel_btn)
    foot.addWidget(apply_btn, 1)
    slay.addLayout(foot)
    lay.addWidget(side, 0)

    # -- helpers -----------------------------------------------------------

    def _read_params() -> dict[str, float]:
        out: dict[str, float] = {}
        tpl = state["template"]
        for key, _lk, unit_kind, _lo, _hi, dec, _st, _fn in (
            SURFACE_PARAM_SPECS.get(tpl, [])
        ):
            sp = param_spins.get(key)
            if sp is None:
                continue
            v = float(sp.value())
            si = v * 1e-3 if unit_kind == "mm" else v
            out[key] = round(si, dec + (3 if unit_kind == "mm" else 0))
        return out

    def _read_offset() -> tuple[float, float, float]:
        return (
            float(offset_spins["x"].value()),
            float(offset_spins["y"].value()),
            float(offset_spins["z"].value()),
        )

    def _read_rot() -> tuple[float, float, float]:
        return (
            float(rot_spins["x"].value()),
            float(rot_spins["y"].value()),
            float(rot_spins["z"].value()),
        )

    def _current_snap() -> dict[str, Any]:
        return _make_snap(
            state["template"],
            _read_params(),
            _read_offset(),
            _read_rot(),
            state["ground"],
            imported_scale=float(state.get("imported_scale", 1.0)),
        )

    def _build_surface_dict() -> dict[str, Any]:
        off = _read_offset()
        rot = _read_rot()
        if state["template"] == "imported_mesh" and base_imported_surface is not None:
            sc = float(state.get("imported_scale", 1.0))
            surf_d = (
                scale_imported_mesh_surface(base_imported_surface, sc)
                if abs(sc - 1.0) > 1e-12
                else copy.deepcopy(base_imported_surface)
            )
            surf_d["offset_m"] = [off[0], off[1], off[2]]
            surf_d["rotation_deg"] = [rot[0], rot[1], rot[2]]
            return surf_d
        return {
            "template": state["template"],
            "params": _read_params(),
            "offset_m": [off[0], off[1], off[2]],
            "rotation_deg": [rot[0], rot[1], rot[2]],
        }

    def _build_candidate_dict() -> dict[str, Any]:
        dd = win.doc.to_dict() if win.doc is not None else copy.deepcopy(base_dd)
        dd["meta"]["freq_hz"] = float(freq_hz)
        dd["ground"] = copy.deepcopy(state["ground"])
        surf_d = _build_surface_dict()
        for ant in dd.get("antennas", []):
            if ant.get("surface") is not None:
                ant["surface"] = surf_d
                break
        return dd

    def _update_history_ui() -> None:
        undo_btn.setEnabled(bool(_undo_stack))
        redo_btn.setEnabled(bool(_redo_stack))

    def _push_undo(snap: dict[str, Any]) -> None:
        if _undo_stack and _undo_stack[-1] == snap:
            return
        _undo_stack.append(copy.deepcopy(snap))
        if len(_undo_stack) > 80:
            del _undo_stack[0]
        _redo_stack.clear()
        _update_history_ui()

    def _commit_local_edit() -> None:
        if _syncing["busy"]:
            return
        cur = _current_snap()
        prev = _last_snap["val"]
        if prev is not None and cur != prev:
            _push_undo(prev)
            _last_snap["val"] = cur

    def _refresh_ground_ui() -> None:
        gmode = str(state["ground"].get("mode", "free"))
        has_gnd = gmode != "free"
        g_idx = gnd_combo.findData(gmode)
        gnd_combo.blockSignals(True)
        gnd_combo.setCurrentIndex(g_idx if g_idx >= 0 else 0)
        gnd_combo.blockSignals(False)
        gnd_combo.setToolTip(
            tr.get(f"gnd_tip_{gmode}", tr.get("gnd_tip_free", ""))
        )

        dd_cand = _build_candidate_dict()
        z_min_m, _z_max_m = antenna_altitude_m(dd_cand)
        u = str(alt_unit_combo.currentData() or "m")
        disp = altitude_from_m(z_min_m, u, dd_cand, freq_hz=freq_hz)
        if abs(disp) < 1e-9:
            disp = 0.0
        alt_ed.setText(_fmt(disp))
        alt_ed.setCursorPosition(0)
        lam = C_M_PER_S / max(freq_hz, 1.0)
        z_lam = z_min_m / lam if lam > 0.0 else 0.0
        alt_ed.setToolTip(
            f"Высота над z = 0: {z_min_m:.4g} м ({z_lam:.4g} λ)"
            if ru
            else f"Height above z = 0: {z_min_m:.4g} m ({z_lam:.4g} λ)"
        )
        alt_lbl.setEnabled(has_gnd)
        alt_ed.setEnabled(has_gnd)
        alt_unit_combo.setEnabled(has_gnd)

        oinf = antenna_ground_orientation(dd_cand)
        ost = oinf["state"]
        opick = ost if ost in ("parallel", "perpendicular", "slant_45") else "slant_45"
        o_idx = orient_combo.findData(opick)
        orient_combo.blockSignals(True)
        if o_idx >= 0:
            orient_combo.setCurrentIndex(o_idx)
        orient_combo.blockSignals(False)
        orient_combo.setToolTip(
            f"Угол к земле: {float(oinf['angle_deg']):.0f}°"
            if ru
            else f"Angle to ground: {float(oinf['angle_deg']):.0f}°"
        )

    def _update_preview() -> None:
        if _syncing["busy"]:
            return
        try:
            spec = SurfaceSpec.from_dict("surface", _build_surface_dict())
            verts, tris, edges, feeds, _meta = build_surface_mesh_from_spec(
                spec, freq_hz
            )
            span = verts.max(axis=0) - verts.min(axis=0)
            if float(span.max()) < 0.5:
                sz = (
                    f"{span[0] * 1e3:.1f}×{span[1] * 1e3:.1f}×"
                    f"{span[2] * 1e3:.1f} {'мм' if ru else 'mm'}"
                )
            else:
                sz = (
                    f"{span[0]:.2f}×{span[1]:.2f}×{span[2]:.2f} "
                    f"{'м' if ru else 'm'}"
                )
            n_f = len(feeds)
            info = (
                f"{len(tris)} треуг. · {len(edges)} RWG · {n_f} порт. · {sz}"
                if ru
                else f"{len(tris)} tri · {len(edges)} RWG · {n_f} ports · {sz}"
            )
            gnd_mode = str(state["ground"].get("mode", "free"))
            topo = preview_widget.set_surface_mesh(
                verts,
                tris,
                edges,
                feeds,
                ground_mode=gnd_mode,
                info_text=info,
            )
            _sync_layers_panel(topo)
        except Exception as exc:  # noqa: BLE001 — live preview
            preview_widget.set_surface_mesh(
                None,
                None,
                ground_mode=str(state["ground"].get("mode", "free")),
                error_text=str(exc),
            )
            _sync_layers_panel(None)

    def _rebuild_param_rows(template: str) -> None:
        while param_form.rowCount() > 0:
            param_form.removeRow(0)
        param_spins.clear()
        if template == "imported_mesh" and base_imported_surface is not None:
            fmt = str(base_imported_surface.get("source_format") or "CAD").upper()
            feeds_list = base_imported_surface.get("feeds") or []
            sc_now = float(state.get("imported_scale", 1.0))
            for lk, val_s in (
                ("s3d_imp_fmt", fmt),
                ("s3d_imp_feeds", str(len(feeds_list))),
            ):
                lbl = QLabel(tr.get(lk, lk))
                val_lbl = QLabel(val_s)
                val_lbl.setObjectName("MutedLabel")
                param_form.addRow(lbl, val_lbl)
            sc_lbl = QLabel("Масштаб" if ru else "Scale")
            sc_val = QLabel(f"×{sc_now:.4g}")
            sc_val.setObjectName("MutedLabel")
            param_form.addRow(sc_lbl, sc_val)
            if hasattr(win, "import_cad_mesh_dialog"):
                reimp_btn = QPushButton(tr.get("s3d_imp_reimport", "Re-Import / Change Feed…"))
                reimp_btn.setObjectName("ToolButton")
                reimp_btn.setFixedHeight(26)

                def _open_reimport(_=False) -> None:
                    dlg.reject()
                    win.import_cad_mesh_dialog()

                reimp_btn.clicked.connect(_open_reimport)
                param_form.addRow("", reimp_btn)
            _populate_scale_dims(template)
            return
        for key, lbl_key, _uk, lo_d, hi_d, dec, step_d, _fn in (
            SURFACE_PARAM_SPECS.get(template, [])
        ):
            lbl = QLabel(tr[lbl_key])
            sp = QDoubleSpinBox()
            sp.setLocale(QLocale.c())
            sp.setRange(float(lo_d), float(hi_d))
            sp.setDecimals(int(dec))
            sp.setSingleStep(float(step_d))
            sp.setMinimumWidth(110)
            sp.setMaximumWidth(160)
            disable_wheel_scroll(sp)
            sp.valueChanged.connect(lambda _v: _on_spin_changed())
            sp.editingFinished.connect(_commit_local_edit)
            param_form.addRow(lbl, sp)
            param_spins[key] = sp
        _populate_scale_dims(template)

    def _apply_snap_to_ui(snap: dict[str, Any], *, rebuild_rows: bool = True) -> None:
        _syncing["busy"] = True
        try:
            tpl = str(snap["template"])
            state["template"] = tpl
            state["ground"] = copy.deepcopy(snap["ground"])
            state["imported_scale"] = float(snap.get("imported_scale", 1.0))
            idx = tpl_combo.findData(tpl)
            tpl_combo.blockSignals(True)
            if idx >= 0:
                tpl_combo.setCurrentIndex(idx)
            tpl_combo.blockSignals(False)
            if rebuild_rows or tpl == "imported_mesh":
                _rebuild_param_rows(tpl)
            defaults = (
                {}
                if tpl == "imported_mesh"
                else default_surface_params(tpl, freq_hz)
            )
            merged = {**defaults, **snap.get("params", {})}
            for key, _lk, unit_kind, _lo, _hi, _dec, _st, _fn in (
                SURFACE_PARAM_SPECS.get(tpl, [])
            ):
                sp = param_spins.get(key)
                if sp is None:
                    continue
                si_val = float(merged[key])
                disp_val = si_val * 1e3 if unit_kind == "mm" else si_val
                sp.blockSignals(True)
                sp.setValue(disp_val)
                sp.blockSignals(False)
            off = snap.get("offset_m", (0.0, 0.0, 0.0))
            rot = snap.get("rotation_deg", (0.0, 0.0, 0.0))
            for i, ax in enumerate(AXIS_NAMES):
                offset_spins[ax].blockSignals(True)
                offset_spins[ax].setValue(float(off[i]))
                offset_spins[ax].blockSignals(False)
                rot_spins[ax].blockSignals(True)
                rot_spins[ax].setValue(float(rot[i]))
                rot_spins[ax].blockSignals(False)
        finally:
            _syncing["busy"] = False
        _refresh_ground_ui()
        _update_preview()
        _last_snap["val"] = _current_snap()

    def _on_spin_changed() -> None:
        if _syncing["busy"]:
            return
        _refresh_ground_ui()
        _update_preview()

    for sp in (*offset_spins.values(), *rot_spins.values()):
        sp.valueChanged.connect(lambda _v: _on_spin_changed())
        sp.editingFinished.connect(_commit_local_edit)

    def _on_template_changed(idx: int) -> None:
        if _syncing["busy"]:
            return
        new_tpl = str(tpl_combo.itemData(idx) or "")
        if not new_tpl or new_tpl == state["template"]:
            return
        if _last_snap["val"] is not None:
            _push_undo(_last_snap["val"])
        new_snap = _make_snap(
            new_tpl,
            default_surface_params(new_tpl, freq_hz),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            state["ground"],
        )
        _apply_snap_to_ui(new_snap, rebuild_rows=True)
        msg_lbl.setText("")

    tpl_combo.activated.connect(_on_template_changed)

    def _on_defaults_clicked() -> None:
        if _last_snap["val"] is not None:
            _push_undo(_last_snap["val"])
        tpl = state["template"]
        new_snap = _make_snap(
            tpl,
            default_surface_params(tpl, freq_hz),
            _read_offset(),
            _read_rot(),
            state["ground"],
        )
        _apply_snap_to_ui(new_snap, rebuild_rows=False)
        msg_lbl.setText(
            "Размеры сброшены по λ" if ru else "Dimensions reset to λ defaults"
        )

    def _on_ground_mode_changed() -> None:
        if _syncing["busy"]:
            return
        mode = str(gnd_combo.currentData() or "free")
        if _last_snap["val"] is not None:
            _push_undo(_last_snap["val"])
        dd_cand = _build_candidate_dict()
        g_cur = state["ground"]
        layers = g_cur.get("layers") or []
        def_eps = float(layers[0]["eps"]) if layers else 13.0
        def_sig = float(layers[0]["sigma_ms_per_m"]) if layers else 5.0
        try:
            new_dd, _new_h = apply_ground_and_altitude(
                dd_cand,
                mode,
                altitude_m=None,
                eps=def_eps,
                sigma_ms_per_m=def_sig,
                auto_lift=True,
            )
        except (ValueError, TypeError) as exc:
            msg_lbl.setText(tr["we_err_refused"].format(reason=str(exc)))
            _refresh_ground_ui()
            return
        surf_d = next(
            (a["surface"] for a in new_dd["antennas"] if a.get("surface") is not None),
            None,
        )
        new_off = tuple(surf_d.get("offset_m", (0.0, 0.0, 0.0))) if surf_d else _read_offset()
        new_rot = tuple(surf_d.get("rotation_deg", (0.0, 0.0, 0.0))) if surf_d else _read_rot()
        _apply_snap_to_ui(
            _make_snap(
                state["template"],
                _read_params(),
                new_off,
                new_rot,
                new_dd["ground"],
                imported_scale=float(state.get("imported_scale", 1.0)),
            ),
            rebuild_rows=False,
        )
        msg_lbl.setText("")

    def _on_alt_committed() -> None:
        if _syncing["busy"]:
            return
        mode = str(state["ground"].get("mode", "free"))
        if mode == "free":
            return
        u = str(alt_unit_combo.currentData() or "m")
        dd_cand = _build_candidate_dict()
        try:
            alt_m = parse_altitude_to_m(alt_ed.text(), u, dd_cand, freq_hz=freq_hz)
        except ValueError:
            msg_lbl.setText(tr["we_err_fields"])
            _refresh_ground_ui()
            return
        if _last_snap["val"] is not None:
            _push_undo(_last_snap["val"])
        layers = state["ground"].get("layers") or []
        def_eps = float(layers[0]["eps"]) if layers else 13.0
        def_sig = float(layers[0]["sigma_ms_per_m"]) if layers else 5.0
        try:
            new_dd, _new_h = apply_ground_and_altitude(
                dd_cand,
                mode,
                altitude_m=alt_m,
                eps=def_eps,
                sigma_ms_per_m=def_sig,
                auto_lift=False,
            )
        except (ValueError, TypeError) as exc:
            msg_lbl.setText(tr["we_err_refused"].format(reason=str(exc)))
            _refresh_ground_ui()
            return
        surf_d = next(
            (a["surface"] for a in new_dd["antennas"] if a.get("surface") is not None),
            None,
        )
        new_off = tuple(surf_d.get("offset_m", (0.0, 0.0, 0.0))) if surf_d else _read_offset()
        new_rot = tuple(surf_d.get("rotation_deg", (0.0, 0.0, 0.0))) if surf_d else _read_rot()
        _apply_snap_to_ui(
            _make_snap(
                state["template"],
                _read_params(),
                new_off,
                new_rot,
                new_dd["ground"],
                imported_scale=float(state.get("imported_scale", 1.0)),
            ),
            rebuild_rows=False,
        )
        msg_lbl.setText("")

    def _on_alt_unit_changed() -> None:
        u = str(alt_unit_combo.currentData() or "m")
        if hasattr(win, "set_altitude_unit"):
            win.set_altitude_unit(u)
        _refresh_ground_ui()

    def _on_orient_selected() -> None:
        if _syncing["busy"]:
            return
        code = str(orient_combo.currentData() or "parallel")
        if _last_snap["val"] is not None:
            _push_undo(_last_snap["val"])
        dd_cand = _build_candidate_dict()
        try:
            new_dd = set_antenna_orientation(dd_cand, code, preserve_altitude=True)
        except (ValueError, TypeError) as exc:
            msg_lbl.setText(tr["we_err_refused"].format(reason=str(exc)))
            _refresh_ground_ui()
            return
        surf_d = next(
            (a["surface"] for a in new_dd["antennas"] if a.get("surface") is not None),
            None,
        )
        new_off = tuple(surf_d.get("offset_m", (0.0, 0.0, 0.0))) if surf_d else _read_offset()
        new_rot = tuple(surf_d.get("rotation_deg", (0.0, 0.0, 0.0))) if surf_d else _read_rot()
        _apply_snap_to_ui(
            _make_snap(
                state["template"],
                _read_params(),
                new_off,
                new_rot,
                new_dd["ground"],
                imported_scale=float(state.get("imported_scale", 1.0)),
            ),
            rebuild_rows=False,
        )
        msg_lbl.setText("")

    def editor_undo() -> bool:
        if not _undo_stack:
            return False
        cur = _current_snap()
        prev = _undo_stack.pop()
        _redo_stack.append(copy.deepcopy(cur))
        _apply_snap_to_ui(prev, rebuild_rows=(prev["template"] != state["template"]))
        _update_history_ui()
        return True

    def editor_redo() -> bool:
        if not _redo_stack:
            return False
        cur = _current_snap()
        nxt = _redo_stack.pop()
        _undo_stack.append(copy.deepcopy(cur))
        _apply_snap_to_ui(nxt, rebuild_rows=(nxt["template"] != state["template"]))
        _update_history_ui()
        return True

    _s_scale_state = {"mode": "pct"}
    _s_scale_syncing = {"busy": False}

    def _configure_s_spin(mode: str) -> None:
        if mode == "pct":
            s_val_sp.setRange(1.0, 10000.0)
            s_val_sp.setDecimals(1)
            s_val_sp.setSingleStep(5.0)
        else:
            s_val_sp.setRange(0.01, 100.0)
            s_val_sp.setDecimals(4)
            s_val_sp.setSingleStep(0.1)

    def _sync_s_scale_ui() -> None:
        is_imp = state["template"] == "imported_mesh"
        if is_imp and not s_keep_cb.isChecked():
            s_keep_cb.blockSignals(True)
            s_keep_cb.setChecked(True)
            s_keep_cb.blockSignals(False)
        s_keep_cb.setEnabled(not is_imp)
        keep = s_keep_cb.isChecked() or is_imp
        s_dim_combo.setVisible(not keep)
        s_dim_combo.setEnabled(not keep)

    def _populate_scale_dims(template: str) -> None:
        _s_scale_syncing["busy"] = True
        try:
            cur = s_dim_combo.currentData()
            s_dim_combo.blockSignals(True)
            s_dim_combo.clear()
            for key, lbl_key, unit_kind, *_rest in SURFACE_PARAM_SPECS.get(
                template, []
            ):
                if unit_kind == "mm":
                    s_dim_combo.addItem(tr[lbl_key], key)
            if cur is not None:
                idx = s_dim_combo.findData(cur)
                if idx >= 0:
                    s_dim_combo.setCurrentIndex(idx)
            s_dim_combo.blockSignals(False)
        finally:
            _s_scale_syncing["busy"] = False

    def _on_s_mode_changed(_idx: int) -> None:
        if _s_scale_syncing["busy"]:
            return
        new_mode = str(s_mode_combo.currentData() or "pct")
        old_mode = _s_scale_state["mode"]
        if new_mode == old_mode:
            return
        _s_scale_syncing["busy"] = True
        try:
            _s_scale_state["mode"] = new_mode
            old_val = float(s_val_sp.value())
            _configure_s_spin(new_mode)
            s_val_sp.setValue(
                old_val / 100.0 if old_mode == "pct" else old_val * 100.0
            )
        finally:
            _s_scale_syncing["busy"] = False

    def _reset_s_scale_defaults() -> None:
        _s_scale_syncing["busy"] = True
        try:
            _s_scale_state["mode"] = "pct"
            idx = s_mode_combo.findData("pct")
            if idx >= 0:
                s_mode_combo.setCurrentIndex(idx)
            _configure_s_spin("pct")
            s_val_sp.setValue(100.0)
            s_keep_cb.setChecked(True)
            _sync_s_scale_ui()
        finally:
            _s_scale_syncing["busy"] = False

    def apply_surface_scale() -> bool:
        f = (
            float(s_val_sp.value()) / 100.0
            if _s_scale_state["mode"] == "pct"
            else float(s_val_sp.value())
        )
        if abs(f - 1.0) <= 1e-9:
            msg_lbl.setText(
                "Масштаб 100% / ×1 — без изменений"
                if ru
                else "Scale is 100% / ×1 — no change"
            )
            return False
        if state["template"] == "imported_mesh":
            if not (math.isfinite(f) and f > 0.0):
                msg_lbl.setText(
                    "Коэффициент масштаба должен быть > 0"
                    if ru
                    else "Scale factor must be > 0"
                )
                return False
            if _last_snap["val"] is not None:
                _push_undo(_last_snap["val"])
            new_sc = float(state.get("imported_scale", 1.0)) * f
            _apply_snap_to_ui(
                _make_snap(
                    state["template"],
                    {},
                    _read_offset(),
                    _read_rot(),
                    state["ground"],
                    imported_scale=new_sc,
                ),
                rebuild_rows=True,
            )
            _s_scale_syncing["busy"] = True
            try:
                s_val_sp.setValue(
                    100.0 if _s_scale_state["mode"] == "pct" else 1.0
                )
            finally:
                _s_scale_syncing["busy"] = False
            msg_lbl.setText(
                f"Масштаб ×{f:g} применён" if ru else f"Scaled ×{f:g}"
            )
            return True
        target_key = (
            None
            if s_keep_cb.isChecked()
            else str(s_dim_combo.currentData() or "")
        )
        try:
            new_params = scale_surface_params(
                state["template"],
                _read_params(),
                f,
                param_key=target_key or None,
            )
        except ValueError as exc:
            msg_lbl.setText(str(exc))
            return False
        if _last_snap["val"] is not None:
            _push_undo(_last_snap["val"])
        _apply_snap_to_ui(
            _make_snap(
                state["template"],
                new_params,
                _read_offset(),
                _read_rot(),
                state["ground"],
            ),
            rebuild_rows=False,
        )
        _s_scale_syncing["busy"] = True
        try:
            s_val_sp.setValue(
                100.0 if _s_scale_state["mode"] == "pct" else 1.0
            )
        finally:
            _s_scale_syncing["busy"] = False
        msg_lbl.setText(
            f"Масштаб ×{f:g} применён" if ru else f"Scaled ×{f:g}"
        )
        return True

    def reset_defaults() -> None:
        cur = _current_snap()
        if cur != init_snap:
            _push_undo(cur)
        _apply_snap_to_ui(init_snap, rebuild_rows=(init_snap["template"] != state["template"]))
        _reset_s_scale_defaults()
        preview_widget.solid_cb.setChecked(True)
        preview_widget.mesh_cb.setChecked(True)
        preview_widget.ports_cb.setChecked(True)
        preview_widget.net_cb.setChecked(True)
        preview_widget.ground_cb.setChecked(True)
        preview_widget.set_alpha_percent(72)
        explode_slider.setValue(0)
        outline_cb.setChecked(True)
        edge_weight_combo.setCurrentIndex(1)
        _on_show_all_layers()
        preview_widget.reset_all_views()
        msg_lbl.setText("Сброшено к исходным значениям" if ru else "Reset to initial state")

    def apply_surface() -> bool:
        cur_tpl = state["template"]
        dd = _build_candidate_dict()
        ok = win.apply_candidate(dd, f"3d surface edited ({cur_tpl})")
        if ok:
            snap_now = copy.deepcopy(_current_snap())
            init_snap.clear()
            init_snap.update(snap_now)
            _last_snap["val"] = snap_now
            msg_lbl.setText(tr["we_committed"])
            return True
        msg_lbl.setText(tr["we_err_refused"].format(reason=_last_error(win)))
        return False

    gnd_combo.activated.connect(lambda _i: _on_ground_mode_changed())
    alt_ed.returnPressed.connect(_on_alt_committed)
    alt_ed.editingFinished.connect(_on_alt_committed)
    alt_unit_combo.currentIndexChanged.connect(lambda _i: _on_alt_unit_changed())
    orient_combo.activated.connect(lambda _i: _on_orient_selected())
    defaults_btn.clicked.connect(_on_defaults_clicked)
    s_keep_cb.toggled.connect(lambda _c: _sync_s_scale_ui())
    s_mode_combo.currentIndexChanged.connect(_on_s_mode_changed)
    s_scale_btn.clicked.connect(lambda _c=False: apply_surface_scale())
    _reset_s_scale_defaults()
    undo_btn.clicked.connect(lambda _=False: editor_undo())
    redo_btn.clicked.connect(lambda _=False: editor_redo())
    reset_btn.clicked.connect(reset_defaults)
    cancel_btn.clicked.connect(dlg.reject)
    apply_btn.clicked.connect(apply_surface)
    QShortcut(QKeySequence("Ctrl+Z"), dlg).activated.connect(editor_undo)
    QShortcut(QKeySequence("Ctrl+Shift+Z"), dlg).activated.connect(editor_redo)

    # Programmatic / test seams
    dlg.tpl_combo = tpl_combo
    dlg.param_spins = param_spins
    dlg.preview_widget = preview_widget
    dlg.viewport = preview_widget
    dlg.defaults_btn = defaults_btn
    dlg.offset_spins = offset_spins
    dlg.rot_spins = rot_spins
    dlg.ground_combo = gnd_combo
    dlg.alt_edit = alt_ed
    dlg.alt_unit_combo = alt_unit_combo
    dlg.orient_combo = orient_combo
    dlg.undo_btn = undo_btn
    dlg.redo_btn = redo_btn
    dlg.reset_btn = reset_btn
    dlg.cancel_btn = cancel_btn
    dlg.apply_btn = apply_btn
    dlg.msg_lbl = msg_lbl
    dlg.editor_undo = editor_undo
    dlg.editor_redo = editor_redo
    dlg.reset_defaults = reset_defaults
    dlg.apply_surface = apply_surface
    dlg.scale_mode_combo = s_mode_combo
    dlg.scale_keep_check = s_keep_cb
    dlg.scale_dim_combo = s_dim_combo
    dlg.scale_val_spin = s_val_sp
    dlg.scale_btn = s_scale_btn
    dlg.apply_scale = apply_surface_scale
    dlg.layer_checks = layer_checks
    dlg.outline_check = outline_cb
    dlg.edge_weight_combo = edge_weight_combo
    dlg.alpha_slider = preview_widget.alpha_slider
    dlg.explode_slider = explode_slider
    dlg.explode_val_lbl = explode_val_lbl
    dlg.view_mode_btns = preview_widget.mode_btns
    dlg.sections = {"layers": sec_layers, "scale": sec_s_scale, "xform": sec_xform}

    _apply_snap_to_ui(init_snap, rebuild_rows=True)
    _update_history_ui()
    dlg.fullscreen_btn = fullscreen_btn
    dlg.toggle_fill_screen = toggle_fill_screen
    disable_wheel_scroll(dlg)
    return dlg
