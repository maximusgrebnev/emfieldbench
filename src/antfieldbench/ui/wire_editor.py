"""Hybrid 2D + 3D interactive wire & real-world element editor (M9f+).

Combines:
- Interactive 3D perspective wire viewport (pure QPainter — silky 60fps
  trackball orbit, smooth continuous damped wheel zoom, right-drag pan,
  direct 3D endpoint dragging with axis lock Free/X/Y/Z and magnetic
  auto-connect snap, works identically on OpenGL and headless/offscreen).
- Synchronized 2D orthographic projections (XY / XZ / YZ) with smooth
  continuous wheel zoom, right-drag pan, real-world metre/cm ruler scale,
  optional grid + snap-to-grid, and magnetic endpoint snap.
- Real-world physical dimension controls (Length in m/cm/mm + λ, tube
  diameter Ø [mm] synced bidirectionally with r [mm], height, thin-wire
  Δ/a health indicator) alongside compact p1/p2 coordinates.
- Structural guarded undoable actions: Connect to nearest (exact-XYZ
  junction), Split into N, and direct "+ Add Stepped / Element…" launch.

Commit semantics (documented, pinned by tests/test_m9f_wire_editor.py):
- coordinate edits (fields or drags) are PENDING until Apply; refusal
  keeps the dialog open with the reason visible, nothing commits;
- connect-to-nearest and split-into-N are structural actions that commit
  immediately through ``win.apply_candidate`` (undoable);
- "connect" writes exact floating-point coordinate equality (MMANA rule).
"""
from __future__ import annotations

import math
from typing import Any

from ..model.elements import (
    LENGTH_UNIT_TO_M,
    resize_wire_real_dims,
    wire_real_dimensions,
)
from .controls import CleanComboBox, disable_wheel_scroll
from .i18n import CATALOG
from .theme import DARK_PALETTE, build_qss

PLANES = (("xy", 0, 1), ("xz", 0, 2), ("yz", 1, 2))
AXIS_NAMES = ("x", "y", "z")


def build_wire_editor_dialog(win, row: int, lang: str = "en"):
    """Hybrid 2D+3D modal editor for the wire at table ``row``. Returns the
    QDialog, or None if the row cannot be resolved (logged)."""
    from PySide6.QtCore import QLocale, QPointF, Qt, QTimer
    from PySide6.QtGui import QColor, QFont, QPainter, QPen
    from PySide6.QtWidgets import (
        QCheckBox,
        QDialog,
        QDoubleSpinBox,
        QFrame,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QPushButton,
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
    wire_id, data = wire
    pal_init = getattr(win, "_pal", DARK_PALETTE)

    class _View(QWidget):
        """Orthographic 2D projection ('xy'|'xz'|'yz') with smooth continuous
        wheel zoom, right-drag pan, real-world ruler & magnetic snap."""

        def __init__(self, plane: str):
            super().__init__()
            self.plane = plane
            self.ia, self.ib = next((a, b) for n, a, b in PLANES
                                    if n == plane)
            self.ctx: list[list[dict]] = []
            self.main: list[dict] = []
            self.step = 0.0
            self.snap = False
            self.auto_snap_ep = True
            self.on_drag = None
            self._drag_idx: int | None = None
            self._snap_highlight: dict | None = None
            self._tf = (1.0, 0.0, 0.0)  # base fit (scale, oa, ob)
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

        def set_geometry(self, ctx, main) -> None:
            self.ctx, self.main = ctx, main
            self._fit()
            self.update()

        def reset_view(self) -> None:
            self._zoom = 1.0
            self._zoom_target = 1.0
            self._pan_x = 0.0
            self._pan_y = 0.0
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
            delta_log = (float(px) * 0.0032 if px != 0
                         else float(ang) * 0.00085)
            if delta_log == 0.0:
                return
            self._zoom_target = max(
                0.35, min(12.0, self._zoom_target * math.exp(delta_log)))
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
            # Keep flat single-axis views from exploding scale to 1e11
            span_eff_a = max(span_a, 0.25 * span_b, 1e-3)
            span_eff_b = max(span_b, 0.25 * span_a, 1e-3)
            s = 0.78 * min(w / span_eff_a, h / span_eff_b)
            self._tf = (s, w / 2 - s * (min(ax) + max(ax)) / 2,
                        h / 2 - s * (min(ay) + max(ay)) / 2)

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
            self._fit()
            super().resizeEvent(event)

        # -- painting ---------------------------------------------------
        def paintEvent(self, event):  # noqa: N802
            pal = getattr(win, "_pal", DARK_PALETTE)
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing)
            p.fillRect(self.rect(), QColor(pal["axes_bg"]))
            p.setPen(QPen(QColor(pal["hairline"]), 1))
            p.drawRect(self.rect().adjusted(0, 0, -1, -1))
            pts = [q for w in self.ctx for q in w] + list(self.main)

            # Origin crosshair axes (only when visible inside viewport)
            ox, oy = self.to_view({"x": 0.0, "y": 0.0, "z": 0.0})
            p.setPen(QPen(QColor(pal["grid_major"]), 0.9, Qt.DashLine))
            if -2.0 <= oy <= self.height() + 2.0:
                p.drawLine(QPointF(0.0, oy), QPointF(float(self.width()), oy))
            if -2.0 <= ox <= self.width() + 2.0:
                p.drawLine(QPointF(ox, 0.0), QPointF(ox, float(self.height())))

            # Optional grid
            if pts and self.step > 0:
                p.setPen(QPen(QColor(pal["grid"]), 1))
                da = [q[AXIS_NAMES[self.ia]] for q in pts]
                db = [q[AXIS_NAMES[self.ib]] for q in pts]
                lo_a, hi_a = min(da), max(da)
                lo_b, hi_b = min(db), max(db)
                k0a = max(int(math.floor(lo_a / self.step)) - 2, -200)
                k1a = min(int(math.ceil(hi_a / self.step)) + 3, 200)
                k0b = max(int(math.floor(lo_b / self.step)) - 2, -200)
                k1b = min(int(math.ceil(hi_b / self.step)) + 3, 200)
                for k in range(k0a, k1a):
                    a = k * self.step
                    x1, y1 = self.to_view(self._mk(a, lo_b))
                    x2, y2 = self.to_view(self._mk(a, hi_b))
                    p.drawLine(int(x1), int(y1), int(x2), int(y2))
                for k in range(k0b, k1b):
                    b = k * self.step
                    x1, y1 = self.to_view(self._mk(lo_a, b))
                    x2, y2 = self.to_view(self._mk(hi_a, b))
                    p.drawLine(int(x1), int(y1), int(x2), int(y2))

            # Context wires + junction dots
            p.setPen(QPen(QColor(pal["muted"]), 2))
            for w in self.ctx:
                x1, y1 = self.to_view(w[0])
                x2, y2 = self.to_view(w[1])
                p.drawLine(int(x1), int(y1), int(x2), int(y2))
                p.setBrush(QColor(pal["muted"]))
                p.drawEllipse(QPointF(x1, y1), 2.8, 2.8)
                p.drawEllipse(QPointF(x2, y2), 2.8, 2.8)
                p.setBrush(Qt.NoBrush)

            # Active wire + draggable endpoint handles
            if len(self.main) == 2:
                p.setPen(QPen(QColor(pal.get("lobe_stroke", "#FF6B5B")), 3))
                x1, y1 = self.to_view(self.main[0])
                x2, y2 = self.to_view(self.main[1])
                p.drawLine(int(x1), int(y1), int(x2), int(y2))
                p.setBrush(QColor(pal["accent"]))
                p.setPen(QPen(QColor(pal["text"]), 1.3))
                for i in (0, 1):
                    x, y = self.to_view(self.main[i])
                    p.drawEllipse(int(x) - 5, int(y) - 5, 10, 10)

            # Magnetic snap target highlight
            if self._snap_highlight is not None:
                sx, sy = self.to_view(self._snap_highlight)
                p.setPen(QPen(QColor("#30D158"), 2.2))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(QPointF(sx, sy), 9.0, 9.0)

            # Plane caption + real-world scale bar
            small = QFont(self.font())
            small.setPointSizeF(8.5)
            p.setFont(small)
            p.setPen(QColor(pal["muted"]))
            lbl = (f"{self.plane.upper()} "
                   f"({AXIS_NAMES[self.ia].upper()}/{AXIS_NAMES[self.ib].upper()})")
            p.drawText(8, 16, lbl)
            s_eff, _, _ = self._eff_tf()
            if s_eff > 1e-6:
                bar_world = _nice_scale_length(68.0 / s_eff)
                bar_px = bar_world * s_eff
                bx = self.width() - bar_px - 10
                by = self.height() - 12
                p.setPen(QPen(QColor(pal["muted"]), 1.5))
                p.drawLine(QPointF(bx, by), QPointF(bx + bar_px, by))
                p.drawLine(QPointF(bx, by - 3), QPointF(bx, by + 3))
                p.drawLine(QPointF(bx + bar_px, by - 3),
                           QPointF(bx + bar_px, by + 3))
                u_str = _fmt_real_len(bar_world)
                p.drawText(QPointF(bx, by - 5), u_str)
            p.end()

        # -- dragging & panning -----------------------------------------
        def mousePressEvent(self, event):  # noqa: N802
            if event.button() in (Qt.MouseButton.RightButton,
                                  Qt.MouseButton.MiddleButton):
                self._panning = True
                self._pan_start = event.position()
                event.accept()
                return
            if len(self.main) != 2 or self.on_drag is None:
                return
            pos = event.position()
            best, bi = 1e18, None
            for i in (0, 1):
                vx, vy = self.to_view(self.main[i])
                d2 = (vx - pos.x()) ** 2 + (vy - pos.y()) ** 2
                if d2 < best:
                    best, bi = d2, i
            if best <= 144:  # 12 px pickup radius
                self._drag_idx = bi
                event.accept()
            else:
                event.ignore()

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
            self._snap_highlight = None
            # Magnetic auto-snap onto nearby context wire endpoints
            if self.auto_snap_ep and not self.snap:
                best_d2 = 196.0  # 14 px snap radius
                snap_pt = None
                for w in self.ctx:
                    for ep in w:
                        ex, ey = self.to_view(ep)
                        d2 = (ex - pos.x()) ** 2 + (ey - pos.y()) ** 2
                        if d2 <= best_d2:
                            best_d2, snap_pt = d2, ep
                if snap_pt is not None:
                    self._snap_highlight = snap_pt
                    self.on_drag(
                        self.plane, self._drag_idx,
                        float(snap_pt[AXIS_NAMES[self.ia]]),
                        float(snap_pt[AXIS_NAMES[self.ib]]),
                        snap_full=snap_pt,
                    )
                    self.update()
                    event.accept()
                    return
            if self.step > 0 and self.snap:
                a = round(a / self.step) * self.step
                b = round(b / self.step) * self.step
            self.on_drag(self.plane, self._drag_idx, a, b)
            event.accept()

        def mouseReleaseEvent(self, event):  # noqa: N802
            if self._panning:
                self._panning = False
                event.accept()
                return
            self._drag_idx = None
            self._snap_highlight = None
            self.update()
            event.accept()

    class _View3DHybrid(QWidget):
        """Pure-QPainter interactive 3D wire viewport (60fps orbit, smooth
        damped zoom, direct 3D endpoint dragging with axis-lock & magnetic
        auto-connect snap — works identically on OpenGL and offscreen)."""

        def __init__(self):
            super().__init__()
            self.ctx: list[list[dict]] = []
            self.main: list[dict] = []
            self.axis_lock: str = "free"
            self.auto_snap_ep: bool = True
            self.on_drag_3d = None
            self._yaw = math.radians(38.0)
            self._pitch = math.radians(24.0)
            self._zoom = 1.0
            self._zoom_target = 1.0
            self._pan_x = 0.0
            self._pan_y = 0.0
            self._center = (0.0, 0.0, 0.0)
            self._scale = 40.0
            self._orbiting = False
            self._panning = False
            self._last_pos = QPointF()
            self._drag_idx: int | None = None
            self._drag_anchor: tuple[float, float, float] | None = None
            self._drag_px0 = QPointF()
            self._snap_highlight: dict | None = None
            self._zoom_timer = QTimer(self)
            self._zoom_timer.setInterval(16)
            self._zoom_timer.timeout.connect(self._step_zoom)
            self.setMinimumSize(260, 240)
            self.setSizePolicy(QSizePolicy.Expanding,
                               QSizePolicy.Expanding)

        def set_geometry(self, ctx, main) -> None:
            self.ctx, self.main = ctx, main
            self._fit()
            self.update()

        def reset_view(self) -> None:
            self._yaw = math.radians(38.0)
            self._pitch = math.radians(24.0)
            self._zoom = 1.0
            self._zoom_target = 1.0
            self._pan_x = 0.0
            self._pan_y = 0.0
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
            rad = max(rad, 0.25)
            side = max(min(self.width(), self.height()), 120)
            self._scale = 0.36 * side / rad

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
            delta_log = (float(px) * 0.0032 if px != 0
                         else float(ang) * 0.00085)
            if delta_log == 0.0:
                return
            self._zoom_target = max(
                0.25, min(14.0, self._zoom_target * math.exp(delta_log)))
            if not self._zoom_timer.isActive():
                self._zoom_timer.start()
            event.accept()

        def mouseDoubleClickEvent(self, event):  # noqa: N802
            self.reset_view()
            event.accept()

        def resizeEvent(self, event):  # noqa: N802
            self._fit()
            super().resizeEvent(event)

        def paintEvent(self, event):  # noqa: N802
            pal = getattr(win, "_pal", DARK_PALETTE)
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing)
            p.fillRect(self.rect(), QColor(pal["axes_bg"]))
            p.setPen(QPen(QColor(pal["hairline"]), 1))
            p.drawRect(self.rect().adjusted(0, 0, -1, -1))

            # Color-coded world axes from center
            ax_len = max(0.35 * min(self.width(), self.height())
                         / max(self._scale, 1e-6), 0.25) * 0.45
            ox, oy = self._proj((0.0, 0.0, 0.0))
            small = QFont(self.font())
            small.setPointSizeF(8.5)
            p.setFont(small)
            for vec, col, name in (
                ((ax_len, 0.0, 0.0), "#FF5A5F", "+X"),
                ((0.0, ax_len, 0.0), "#30D158", "+Y"),
                ((0.0, 0.0, ax_len), "#5E9EFF", "+Z"),
            ):
                ex, ey = self._proj(vec)
                p.setPen(QPen(QColor(col), 1.6))
                p.drawLine(QPointF(ox, oy), QPointF(ex, ey))
                p.drawText(QPointF(ex + 3, ey + 3), name)

            # Context wires
            p.setPen(QPen(QColor(pal["muted"]), 2.0))
            for w in self.ctx:
                a = self._proj((w[0]["x"], w[0]["y"], w[0]["z"]))
                b = self._proj((w[1]["x"], w[1]["y"], w[1]["z"]))
                p.drawLine(QPointF(*a), QPointF(*b))
                p.setBrush(QColor(pal["muted"]))
                p.drawEllipse(QPointF(*a), 3.0, 3.0)
                p.drawEllipse(QPointF(*b), 3.0, 3.0)
                p.setBrush(Qt.NoBrush)

            # Active wire
            if len(self.main) == 2:
                a = self._proj((self.main[0]["x"], self.main[0]["y"],
                                self.main[0]["z"]))
                b = self._proj((self.main[1]["x"], self.main[1]["y"],
                                self.main[1]["z"]))
                p.setPen(QPen(QColor(pal.get("lobe_stroke", "#FF6B5B")), 3.2))
                p.drawLine(QPointF(*a), QPointF(*b))
                p.setBrush(QColor(pal["accent"]))
                p.setPen(QPen(QColor(pal["text"]), 1.4))
                for idx, pt in enumerate((a, b)):
                    p.drawEllipse(QPointF(*pt), 5.8, 5.8)
                    p.drawText(QPointF(pt[0] + 7, pt[1] - 4),
                               "p1" if idx == 0 else "p2")

            # Magnetic snap target ring
            if self._snap_highlight is not None:
                sp = self._proj((self._snap_highlight["x"],
                                 self._snap_highlight["y"],
                                 self._snap_highlight["z"]))
                p.setPen(QPen(QColor("#30D158"), 2.4))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(QPointF(*sp), 10.0, 10.0)

            p.setPen(QColor(pal["muted"]))
            lock_s = ("" if self.axis_lock == "free"
                      else f" · lock {self.axis_lock.upper()}")
            hint = ("3D (вращ. ЛКМ · зум колесо · прав. панор.)"
                    if ru else "3D (drag orbit · smooth wheel · RMB pan)")
            p.drawText(8, 16, hint + lock_s)
            p.end()

        def mousePressEvent(self, event):  # noqa: N802
            pos = event.position()
            if event.button() in (Qt.MouseButton.RightButton,
                                  Qt.MouseButton.MiddleButton):
                self._panning = True
                self._last_pos = pos
                event.accept()
                return
            if event.button() == Qt.MouseButton.LeftButton:
                if len(self.main) == 2 and self.on_drag_3d is not None:
                    best, bi = 196.0, None
                    for i in (0, 1):
                        pt = self.main[i]
                        px, py = self._proj((pt["x"], pt["y"], pt["z"]))
                        d2 = (px - pos.x()) ** 2 + (py - pos.y()) ** 2
                        if d2 <= best:
                            best, bi = d2, i
                    if bi is not None:
                        self._drag_idx = bi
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
                self._snap_highlight = None
                if self.auto_snap_ep:
                    best_d2 = 196.0
                    snap_pt = None
                    for w in self.ctx:
                        for ep in w:
                            ex, ey = self._proj((ep["x"], ep["y"], ep["z"]))
                            d2 = (ex - pos.x()) ** 2 + (ey - pos.y()) ** 2
                            if d2 <= best_d2:
                                best_d2, snap_pt = d2, ep
                    if snap_pt is not None:
                        self._snap_highlight = snap_pt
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
                ax, ay, az = (
                    self._drag_anchor[0] + dv[0],
                    self._drag_anchor[1] + dv[1],
                    self._drag_anchor[2] + dv[2],
                )
                self.on_drag_3d(self._drag_idx, ax, ay, az)
                self.update()
                event.accept()
                return
            if self._orbiting:
                dp = pos - self._last_pos
                self._last_pos = pos
                self._yaw -= dp.x() * 0.0085
                self._pitch = max(
                    -1.48, min(1.48, self._pitch + dp.y() * 0.0085))
                self.update()
                event.accept()

        def mouseReleaseEvent(self, event):  # noqa: N802
            self._orbiting = False
            self._panning = False
            self._drag_idx = None
            self._drag_anchor = None
            self._snap_highlight = None
            self.update()
            event.accept()

    # -- dialog assembly ------------------------------------------------
    dlg = QDialog(win)
    dlg.setWindowTitle(tr["we_title"].format(wire=wire_id))
    dlg.resize(1020, 560)
    dlg.setStyleSheet(build_qss(pal_init))
    lay = QHBoxLayout(dlg)
    lay.setContentsMargins(12, 12, 12, 12)
    lay.setSpacing(10)

    # Left: Hybrid 3D + 2D projection area with view mode switcher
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
        ("all3", "3×2D"),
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

    vbar.addSpacing(6)
    vbar.addWidget(QLabel("Ось:" if ru else "Axis:"))
    axis_combo = CleanComboBox()
    axis_combo.setObjectName("CompactCombo")
    for code, lbl in (("free", "Своб." if ru else "Free"),
                      ("x", "X"), ("y", "Y"), ("z", "Z")):
        axis_combo.addItem(lbl, code)
    vbar.addWidget(axis_combo)

    fit_btn = QPushButton("Сброс 1:1" if ru else "Reset 1:1")
    fit_btn.setObjectName("ToolButton")
    vbar.addWidget(fit_btn)
    vbar.addStretch(1)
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
    lay.addWidget(left_box, 3)

    def _set_view_mode(mode: str) -> None:
        for k, b in mode_btns.items():
            b.setChecked(k == mode)
        view3d.setVisible(mode in ("hybrid", "3d"))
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

    # Right: Real-World Element Inspector + Compact Coordinates
    side = QWidget()
    slay = QVBoxLayout(side)
    slay.setContentsMargins(0, 0, 0, 0)
    slay.setSpacing(8)

    # Real-World Dimensions Card (bidirectionally synced with p1/p2/r!)
    dim_card = QFrame()
    dim_card.setObjectName("InfoCard")
    dlay = QVBoxLayout(dim_card)
    dlay.setContentsMargins(10, 8, 10, 8)
    dlay.setSpacing(6)
    dim_hdr = QLabel("Реальные размеры элемента" if ru
                     else "Real-World Element Dimensions")
    dim_hdr.setObjectName("PaneCaption")
    dlay.addWidget(dim_hdr)

    dgrid = QGridLayout()
    dgrid.setSpacing(6)
    len_ed = QLineEdit()
    len_unit = CleanComboBox()
    len_unit.setObjectName("CompactCombo")
    for u in ("m", "cm", "mm"):
        len_unit.addItem(u, u)
    diam_ed = QLineEdit()
    dgrid.addWidget(QLabel("Длина" if ru else "Length"), 0, 0)
    dgrid.addWidget(len_ed, 0, 1)
    dgrid.addWidget(len_unit, 0, 2)
    dgrid.addWidget(QLabel("Диаметр Ø [мм]" if ru else "Diameter Ø [mm]"),
                    1, 0)
    dgrid.addWidget(diam_ed, 1, 1, 1, 2)
    dlay.addLayout(dgrid)

    real_info_lbl = QLabel("")
    real_info_lbl.setObjectName("MutedLabel")
    real_info_lbl.setWordWrap(True)
    dlay.addWidget(real_info_lbl)
    slay.addWidget(dim_card)

    # Compact 2-column p1 / p2 coordinates + r / seg
    coord_card = QFrame()
    coord_card.setObjectName("InfoCard")
    cgrid = QGridLayout(coord_card)
    cgrid.setContentsMargins(10, 8, 10, 8)
    cgrid.setSpacing(5)
    eds: dict[tuple[str, str], QLineEdit] = {}
    _syncing = {"busy": False}

    def _refresh_real_dims_from_fields(model: dict[str, Any]) -> None:
        if _syncing["busy"]:
            return
        _syncing["busy"] = True
        try:
            rv = _parse(r_ed.text())
            if rv is None or rv <= 0:
                rv = float(data["radius_mm"])
            seg_p = _parse(seg_ed.text())
            segv = int(seg_p) if seg_p is not None else int(data["seg"])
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
                f"L = {info['length_m']:.4g} m ({info['length_lambda']:.3f} λ) · "
                f"Z = {info['center_m'][2]:.3g} m · "
                f"Δ/a = {info['thin_wire_ratio']:.1f}"
            )
        finally:
            _syncing["busy"] = False

    def _sync_from_fields() -> None:
        model = current_model()
        if all(model[pt][ax] is not None
               for pt in ("p1", "p2") for ax in AXIS_NAMES):
            draw_all(model)
            _refresh_real_dims_from_fields(model)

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
        mult = LENGTH_UNIT_TO_M.get(len_unit.currentData() or "m", 1.0)
        freq_hz = float(win.doc.meta.freq_hz) if win.doc else 14.05e6
        umode = str(win.doc.meta.unit_mode) if win.doc else "m"
        resized = resize_wire_real_dims(
            {"p1": model["p1"], "p2": model["p2"],
             "radius_mm": dm_raw / 2.0, "seg": data["seg"]},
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
        _sync_from_fields()

    len_ed.editingFinished.connect(_on_real_dim_edited)
    diam_ed.editingFinished.connect(_on_real_dim_edited)
    len_unit.currentIndexChanged.connect(lambda _i: _sync_from_fields())

    for r_idx, ax in enumerate(AXIS_NAMES):
        for c_idx, pt in enumerate(("p1", "p2")):
            e = QLineEdit(_fmt(data[pt][ax]))
            e.textChanged.connect(lambda _=None: _sync_from_fields())
            eds[(pt, ax)] = e
            cgrid.addWidget(QLabel(tr[f"we_{pt}{ax}"]), r_idx, c_idx * 2)
            cgrid.addWidget(e, r_idx, c_idx * 2 + 1)
    r_ed = QLineEdit(_fmt(data["radius_mm"]))
    r_ed.textChanged.connect(lambda _=None: _sync_from_fields())
    seg_ed = QLineEdit(str(data["seg"]))
    seg_ed.textChanged.connect(lambda _=None: _sync_from_fields())
    cgrid.addWidget(QLabel(tr["hdr_r"]), 3, 0)
    cgrid.addWidget(r_ed, 3, 1)
    cgrid.addWidget(QLabel(tr["hdr_seg"]), 3, 2)
    cgrid.addWidget(seg_ed, 3, 3)
    slay.addWidget(coord_card)

    # Grid + Snap controls
    brow = QHBoxLayout()
    brow.setSpacing(6)
    brow.addWidget(_lbl_grid(tr))
    step_sp = QDoubleSpinBox()
    step_sp.setLocale(QLocale.c())
    step_sp.setDecimals(4)
    step_sp.setRange(0.0, 1e6)
    step_sp.setValue(0.0)
    snap_cb = QCheckBox(tr["we_snap"])
    auto_ep_cb = QCheckBox("Автостык" if ru else "Auto-snap")
    auto_ep_cb.setChecked(True)

    def _apply_grid() -> None:
        for v in views.values():
            v.step = float(step_sp.value())
            v.snap = snap_cb.isChecked()
            v.auto_snap_ep = auto_ep_cb.isChecked()
            v.update()
        view3d.auto_snap_ep = auto_ep_cb.isChecked()

    step_sp.valueChanged.connect(lambda _=None: _apply_grid())
    snap_cb.stateChanged.connect(lambda _=None: _apply_grid())
    auto_ep_cb.stateChanged.connect(lambda _=None: _apply_grid())
    brow.addWidget(step_sp)
    brow.addWidget(snap_cb)
    brow.addWidget(auto_ep_cb)
    slay.addLayout(brow)

    msg = QLabel("")
    msg.setWordWrap(True)
    msg.setTextInteractionFlags(Qt.TextSelectableByMouse)
    slay.addWidget(msg)

    brow2 = QHBoxLayout()
    brow2.setSpacing(6)
    connect_btn = QPushButton(tr["we_connect"])
    connect_btn.setObjectName("ToolButton")
    split_btn = QPushButton(tr["we_split"])
    split_btn.setObjectName("ToolButton")
    add_el_btn = QPushButton("+ Ступень/Элем…" if ru else "+ Element…")
    add_el_btn.setObjectName("ToolButton")
    brow2.addWidget(connect_btn)
    brow2.addWidget(split_btn)
    brow2.addWidget(add_el_btn)
    slay.addLayout(brow2)

    slay.addStretch(1)

    brow3 = QHBoxLayout()
    brow3.setSpacing(6)
    ok_btn = QPushButton(tr["we_apply"])
    ok_btn.setObjectName("PrimaryButton")
    cancel_btn = QPushButton(tr["we_cancel"])
    cancel_btn.setObjectName("ToolButton")
    brow3.addWidget(ok_btn, 1)
    brow3.addWidget(cancel_btn)
    slay.addLayout(brow3)
    lay.addWidget(side, 2)

    # -- model plumbing --------------------------------------------------
    def ctx_wires():
        out = []
        for a in win.doc.to_dict()["antennas"]:
            for w in a["wires"]:
                if w["id"] != wire_id:
                    out.append([w["p1"], w["p2"]])
        return out

    def current_model():
        return {pt: {ax: _parse(eds[(pt, ax)].text())
                     for ax in AXIS_NAMES}
                for pt in ("p1", "p2")}

    def draw_all(model) -> None:
        cw = ctx_wires()
        mw = [model["p1"], model["p2"]]
        view3d.set_geometry(cw, mw)
        for v in views.values():
            v.set_geometry(cw, mw)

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

    view3d.on_drag_3d = on_drag_3d
    for v in views.values():
        v.on_drag = on_drag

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
        for a in dd["antennas"]:
            for w in a["wires"]:
                if w["id"] == wire_id:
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
        if win.apply_candidate(build_dd(model),
                               f"wire {wire_id} edited (hybrid)"):
            dlg.close()
        else:
            msg.setText(
                tr["we_err_refused"].format(reason=_last_error(win)))

    def connect_nearest() -> None:
        """Operates on the SAVED model (pending field edits excluded)."""
        sd = _resolve_wire_by_id(win, wire_id)
        if sd is None:
            return
        target = None
        best = 1e18
        for other in ctx_wires():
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
                if w["id"] == wire_id:
                    for ax in AXIS_NAMES:
                        w[pt][ax] = float(op[ax])
        if win.apply_candidate(
                dd, f"wire {wire_id} connected to nearest "
                    f"(exact-XYZ junction)"):
            for ax in AXIS_NAMES:
                eds[(pt, ax)].setText(_fmt(op[ax]))
            msg.setText(tr["we_committed"])
        else:
            msg.setText(
                tr["we_err_refused"].format(reason=_last_error(win)))

    def split_into(n: int) -> None:
        if n < 2:
            msg.setText(tr["we_err_split"])
            return
        dd = win.doc.to_dict()
        found = False
        for a in dd["antennas"]:
            wires = a["wires"]
            w = next((x for x in wires if x["id"] == wire_id), None)
            if w is None:
                continue
            found = True
            base = max(x["id"] for x in wires)
            pts = [{ax: w["p1"][ax] + (w["p2"][ax] - w["p1"][ax]) * t
                    for ax in AXIS_NAMES} for t in
                   [i / n for i in range(n + 1)]]
            sub_ids = [wire_id] + [base + i for i in range(1, n)]
            centre_pulse = any(
                s["wire"] == wire_id and str(s.get("pulse", "C0")
                                             ).upper().startswith("C")
                for s in a.get("sources", []))
            q0 = (max(1, int(round(w["seg"] / n)))
                  if w["seg"] > 0 else w["seg"])
            if centre_pulse and w["seg"] > 0 and q0 % 2 == 0:
                q0 += 1
            qrest = (max(1, int(round(w["seg"] / n)))
                     if w["seg"] > 0 else w["seg"])
            subs = [{
                "id": sub_ids[i],
                "p1": pts[i], "p2": pts[i + 1],
                "radius_mm": w["radius_mm"],
                "seg": q0 if (i == 0 and w["seg"] > 0) else qrest,
            } for i in range(n)]
            a["wires"] = [x for x in wires if x["id"] != wire_id] + subs
            break
        if not found:
            msg.setText(tr["we_err_refused"].format(
                reason=f"wire {wire_id} not found"))
            return
        if win.apply_candidate(dd, f"wire {wire_id} split into {n}"):
            msg.setText(tr["we_committed"])
            dlg.close()
        else:
            msg.setText(
                tr["we_err_refused"].format(reason=_last_error(win)))

    def split_n() -> None:
        from PySide6.QtWidgets import QInputDialog

        n, ok = QInputDialog.getInt(dlg, tr["we_split"],
                                    tr["we_split_n"], 3, 2, 64, 1)
        if ok:
            split_into(n)

    def _open_add_el() -> None:
        from .element_dialog import AddElementDialog

        edlg = AddElementDialog(win, lang=active_lang, palette=pal_init)
        if edlg.exec():
            draw_all(current_model())
            msg.setText(tr["we_committed"])

    ok_btn.clicked.connect(apply_coords)
    cancel_btn.clicked.connect(dlg.reject)
    connect_btn.clicked.connect(connect_nearest)
    split_btn.clicked.connect(split_n)
    add_el_btn.clicked.connect(_open_add_el)

    # Test & programmatic seams (M9f + Hybrid extensions)
    dlg.split_into = split_into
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
    dlg.set_view_mode = _set_view_mode

    _set_view_mode("hybrid")
    init_m = {"p1": dict(data["p1"]), "p2": dict(data["p2"])}
    draw_all(init_m)
    _refresh_real_dims_from_fields(init_m)
    disable_wheel_scroll(dlg)
    return dlg


# -- helpers ----------------------------------------------------------------

def _lbl_grid(tr):
    from PySide6.QtWidgets import QLabel

    return QLabel(tr["we_grid_step"])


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
        return f"{val_m:g} m"
    if val_m >= 0.01:
        return f"{val_m * 100.0:g} cm"
    return f"{val_m * 1000.0:g} mm"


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
            if w["id"] == wire_id:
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
