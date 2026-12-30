"""M9l Smith chart (QPainter — no new dependencies, same doctrine as
pattern_view): the plotted points ARE the engine sweep dataset, so
gates can pin plotted values against the solver directly.

Chart math is exact and gated: Gamma = (z - zref) / (z + zref),
normalized to the reference the workbench already uses. Passive
solutions (Re z >= 0) always land in |Gamma| <= 1; any point that
mathematically exceeds it is still drawn at its exact Gamma but
counted in the footnote — no silent clipping, no silent lying.

Interactive FilterBench-inspired features:
- Smooth 4-way shift/pan (left-drag, right-drag, middle-drag, arrow keys) and
  cursor-centered smooth wheel zoom (double-click / R / 0 resets).
- Curve- & obstacle-aware non-overlapping description plates (``FreeSpacePlacer``)
  for best-SWR point, frequency endpoints, matched candidate point, and
  user-clicked pinned points along the sweep trace.
- Trace-snapped hover callout + click-on-trace to pin/unpin selected points.
- Click in empty disc space (or Shift+drag / dragging the target crosshair)
  activates the 3-phase verified matching target scrub.
"""
from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget

from .chart_plates import FreeSpacePlacer, draw_qpainter_plate, fmt_freq_mhz
from .theme import DARK_PALETTE

R_ARCS = (0.25, 0.5, 1.0, 2.0, 4.0)
X_ARCS = (0.5, 1.0, 2.0)


def smith_gamma(z_ohm: complex, zref_ohm: float) -> complex:
    """Exact reflection coefficient. Raises ZeroDivisionError ONLY at
    z = -zref (active, non-physical for our passive models)."""
    return (z_ohm - zref_ohm) / (z_ohm + zref_ohm)


def smith_z_from_gamma(gamma: complex, zref_ohm: float) -> complex:
    """Exact inverse: z = zref (1 + G) / (1 - G). Raises
    ZeroDivisionError at G = 1 (z = infinity)."""
    return zref_ohm * (1.0 + gamma) / (1.0 - gamma)


class SmithPlot(QWidget):
    pins_changed = Signal(int)

    def __init__(self, parent=None, *,
                 palette: dict[str, Any] | None = None) -> None:
        super().__init__(parent)
        self._pal: dict[str, Any] = palette or DARK_PALETTE
        self._gammas: list[complex] = []
        self._freqs_hz: list[float] = []
        self._match_gammas: list[complex] = []
        self._match_idx = -1
        self._compare_gammas: list[complex] = []
        self._vna_gammas: list[complex] = []
        self._scrub_gammas: list[complex | None] = []
        self._scrub_idx = -1
        self._on_alt_wheel = None
        self._target: complex | None = None
        self._on_target = None
        self._cb_press = None
        self._cb_propose = None
        self._cb_commit = None
        self._scrubbing = False
        self._outside = 0
        self._zref = 0.0
        self._title = "no sweep data"
        self._none_text = "no sweep data — run a sweep first"
        self._foot = ""
        self._zoom: float = 1.0
        self._zoom_target: float = 1.0
        self._zoom_anchor: QPointF | None = None
        self._pan_x: float = 0.0
        self._pan_y: float = 0.0
        self._panning = False
        self._left_pending = False
        self._drag_moved = False
        self._press_pos = QPointF()
        self._pan_start = QPointF()
        self._hover_gamma: complex | None = None
        self._hover_trace_idx: int | None = None
        self._pinned_indices: list[int] = []
        self._last_plate_rects: list[QRectF] = []
        self._on_hover = None
        self._scrub_enabled: bool = True
        self._zoom_timer = QTimer(self)
        self._zoom_timer.setInterval(16)
        self._zoom_timer.timeout.connect(self._step_zoom)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setMinimumSize(360, 360)

    def set_hover_callback(self, callback) -> None:
        """Optional live cursor-impedance callback ``fn(gamma | None)``."""
        self._on_hover = callback

    def reset_view(self) -> None:
        self._zoom = 1.0
        self._zoom_target = 1.0
        self._zoom_anchor = None
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._zoom_timer.stop()
        self.update()

    def clear_pins(self) -> None:
        if self._pinned_indices:
            self._pinned_indices.clear()
            self.update()
            self.pins_changed.emit(0)

    @property
    def pinned_indices(self) -> list[int]:
        return list(self._pinned_indices)

    @property
    def plate_rects(self) -> list[QRectF]:
        """Rendered description plate bounds (test seam for zero overlap)."""
        return list(self._last_plate_rects)

    @property
    def zoom_factor(self) -> float:
        return self._zoom

    @property
    def pan_offset(self) -> tuple[float, float]:
        return (self._pan_x, self._pan_y)

    def _step_zoom(self) -> None:
        old_z = self._zoom
        diff = self._zoom_target - old_z
        if abs(diff) < 1e-3:
            new_z = self._zoom_target
            self._zoom_timer.stop()
        else:
            new_z = old_z + diff * 0.32
        if self._zoom_anchor is not None and old_z > 1e-6:
            bx, by = self.width() / 2.0, self.height() / 2.0
            cx, cy = bx + self._pan_x, by + self._pan_y
            ratio = new_z / old_z
            ax, ay = self._zoom_anchor.x(), self._zoom_anchor.y()
            self._pan_x = (ax - (ax - cx) * ratio) - bx
            self._pan_y = (ay - (ay - cy) * ratio) - by
        self._zoom = new_z
        self.update()

    def wheelEvent(self, event) -> None:  # noqa: N802
        if (
            self._on_alt_wheel is not None
            and (event.modifiers() & Qt.KeyboardModifier.AltModifier)
        ):
            pd = event.pixelDelta().y()
            ad = event.angleDelta().y()
            raw = pd if pd != 0 else ad
            if raw != 0:
                self._on_alt_wheel(1 if raw > 0 else -1)
                event.accept()
                return
        px = event.pixelDelta().y()
        ang = event.angleDelta().y()
        if px != 0:
            delta_log = float(px) * 0.0014
        elif ang != 0:
            delta_log = float(ang) * 0.00042
        else:
            return
        delta_log = max(-0.16, min(0.16, delta_log))
        self._zoom_anchor = event.position()
        self._zoom_target = max(
            0.65, min(8.0, self._zoom_target * math.exp(delta_log)))
        if not self._zoom_timer.isActive():
            self._zoom_timer.start()
        event.accept()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        step = 32.0
        if key == Qt.Key.Key_Left:
            self._pan_x += step
        elif key == Qt.Key.Key_Right:
            self._pan_x -= step
        elif key == Qt.Key.Key_Up:
            self._pan_y += step
        elif key == Qt.Key.Key_Down:
            self._pan_y -= step
        elif key in (Qt.Key.Key_R, Qt.Key.Key_0):
            self.reset_view()
            event.accept()
            return
        elif key == Qt.Key.Key_Escape:
            self.clear_pins()
            event.accept()
            return
        else:
            super().keyPressEvent(event)
            return
        self.update()
        event.accept()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        self._panning = False
        self._left_pending = False
        self._drag_moved = False
        self.reset_view()
        event.accept()

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self.update()

    # -- data / text seams (test + i18n hooks) -------------------------
    def set_points(self, gammas, zref_ohm: float, title: str,
                   none_text: str, foot: str, *,
                   freqs_hz=None) -> None:
        self._gammas = [complex(g) for g in gammas]
        self._freqs_hz = (
            [float(f) for f in freqs_hz]
            if freqs_hz is not None and len(freqs_hz) == len(self._gammas)
            else []
        )
        self._zref = float(zref_ohm)
        self._outside = sum(1 for g in self._gammas
                            if abs(g) > 1.0 + 1e-12)
        self._title = title
        self._none_text = none_text
        self._foot = foot
        self._hover_trace_idx = None
        n = len(self._gammas)
        self._pinned_indices = [i for i in self._pinned_indices if 0 <= i < n]
        self.update()
        self.pins_changed.emit(len(self._pinned_indices))

    def data(self) -> tuple[list[complex], float, int]:
        """(gammas as plotted, zref, count outside |Gamma|<=1)."""
        return list(self._gammas), self._zref, self._outside

    def set_match_trace(self, gammas, design_idx: int) -> None:
        """Second trace: the ADVISOR CANDIDATE document re-swept by
        the SAME engine on the SAME grid — never interpolated, never
        drawn in place. design_idx marks the matched point."""
        self._match_gammas = [complex(g) for g in gammas]
        self._match_idx = int(design_idx)
        self.update()

    def match_data(self) -> tuple[list[complex], int]:
        return list(self._match_gammas), self._match_idx

    def set_compare_trace(self, gammas) -> None:
        """Dashed reference trace for AFB-01 pinned revision compare overlay."""
        self._compare_gammas = [] if gammas is None else [complex(g) for g in gammas]
        self.update()

    def set_vna_trace(self, gammas) -> None:
        """Set or clear a measured NanoVNA .s1p Γ overlay trace (AFB-09)."""
        self._vna_gammas = [] if gammas is None else [complex(g) for g in gammas]
        self.update()

    def set_scrub_locus(self, gammas, active_idx: int = -1) -> None:
        """Set parametric scrub locus (thin curve + live frame marker, AFB-04)."""
        out: list[complex | None] = []
        for g in (gammas or []):
            if g is None:
                out.append(None)
            else:
                cg = complex(g)
                out.append(
                    cg
                    if math.isfinite(cg.real) and math.isfinite(cg.imag)
                    else None
                )
        self._scrub_gammas = out
        self._scrub_idx = int(active_idx)
        self.update()

    def set_scrub_active_index(self, active_idx: int) -> None:
        """Move the active scrub marker along the cached locus without rebuilding."""
        if self._scrub_idx != int(active_idx):
            self._scrub_idx = int(active_idx)
            self.update()

    # -- click/drag-to-target (M9n click, M9o scrub redesign) ----------
    def enable_target(self, callback) -> None:
        """Compat: click only (press==commit). M9o code uses
        enable_scrub for the three-phase flow."""
        self.enable_scrub(callback, None, callback)

    def enable_scrub(self, on_press, on_propose, on_commit) -> None:
        """Three-phase scrub: press captures (1 solve for the base
        Zin, done by the caller), move shows an UNVERIFIED live
        proposal (pure circuit math, ZERO solver calls), release
        commits (the caller re-solves to verify before arming).
        Releasing OUTSIDE the disc aborts: never a half-truth."""
        self._cb_press = on_press
        self._cb_propose = on_propose
        self._cb_commit = on_commit
        self._on_target = on_commit
        self._scrubbing = False

    def gamma_at(self, px: float, py: float) -> complex:
        """EXACT inverse of the _to_px mapping (gated: round-trip)."""
        cx, cy, rr = self._geom()
        return complex((px - cx) / rr, (cy - py) / rr)

    def set_target(self, gamma: complex | None) -> None:
        self._target = None if gamma is None else complex(gamma)
        self.update()

    def set_scrub_enabled(self, enabled: bool) -> None:
        """Enable or disable interactive click/drag matching-target scrub."""
        self._scrub_enabled = bool(enabled)
        if not self._scrub_enabled:
            self._scrubbing = False
            if self._target is not None:
                self._target = None
                self.update()

    def is_scrub_enabled(self) -> bool:
        return bool(self._scrub_enabled)

    # public scrub entry points (mouse handlers AND tests/keyboard)
    def scrub_press(self, g: complex) -> None:
        if not self._scrub_enabled or self._cb_press is None or abs(g) > 1.0:
            return
        self._scrubbing = True
        self.set_target(g)
        self._cb_press(g)

    def scrub_move(self, g: complex) -> None:
        if not self._scrubbing:
            return
        if abs(g) > 1.0:
            self.set_target(None)  # live: outside = no proposal
            return
        self.set_target(g)
        if self._cb_propose is not None:
            self._cb_propose(g)

    def scrub_release(self, g: complex) -> None:
        if not self._scrubbing:
            return
        self._scrubbing = False
        if abs(g) > 1.0:
            self.set_target(None)  # aborted release: no commit
            return
        self.set_target(g)
        if self._cb_commit is not None:
            self._cb_commit(g)

    def _nearest_trace_index(
        self, pos: QPointF, *, max_px: float = 16.0
    ) -> int | None:
        if not self._gammas:
            return None
        cx, cy, rr = self._geom()
        best_d2 = max_px * max_px
        best_i: int | None = None
        for i, g in enumerate(self._gammas):
            pt = self._to_px(cx, cy, rr, g)
            d2 = (pt.x() - pos.x()) ** 2 + (pt.y() - pos.y()) ** 2
            if d2 <= best_d2:
                best_d2 = d2
                best_i = i
        return best_i

    def _near_target_handle(self, pos: QPointF, *, max_px: float = 14.0) -> bool:
        if self._target is None:
            return False
        cx, cy, rr = self._geom()
        tp = self._to_px(cx, cy, rr, self._target)
        return math.hypot(tp.x() - pos.x(), tp.y() - pos.y()) <= max_px

    def toggle_pin_index(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._gammas):
            return
        if idx in self._pinned_indices:
            self._pinned_indices.remove(idx)
        else:
            if len(self._pinned_indices) >= 6:
                self._pinned_indices.pop(0)
            self._pinned_indices.append(idx)
        self.update()
        self.pins_changed.emit(len(self._pinned_indices))

    def mousePressEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        if event.button() in (Qt.MouseButton.RightButton,
                              Qt.MouseButton.MiddleButton):
            self._panning = True
            self._drag_moved = False
            self._press_pos = pos
            self._pan_start = pos
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            mods = event.modifiers()
            # Shift+LeftDrag or grabbing the existing target crosshair scrubs
            if (mods & Qt.KeyboardModifier.ShiftModifier) or self._near_target_handle(pos):
                g = self.gamma_at(pos.x(), pos.y())
                self.scrub_press(g)
                event.accept()
                return
            # Plain left-button: drag (>5 px) shifts/pans the chart in 4 directions;
            # click (<=5 px) pins a trace point or sets a matching target.
            self._left_pending = True
            self._drag_moved = False
            self._press_pos = pos
            self._pan_start = pos
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        if self._panning or self._left_pending:
            if (not self._drag_moved
                    and math.hypot(pos.x() - self._press_pos.x(),
                                   pos.y() - self._press_pos.y()) > 5.0):
                self._drag_moved = True
                self.setCursor(Qt.ClosedHandCursor)
            if self._drag_moved:
                dp = pos - self._pan_start
                self._pan_start = pos
                self._pan_x += dp.x()
                self._pan_y += dp.y()
                self.update()
            event.accept()
            return
        g = self.gamma_at(pos.x(), pos.y())
        if self._scrubbing:
            self.scrub_move(g)
        else:
            ti = self._nearest_trace_index(pos, max_px=18.0)
            hg = g if abs(g) <= 1.0 else None
            if ti != self._hover_trace_idx or hg != self._hover_gamma:
                self._hover_trace_idx = ti
                self._hover_gamma = hg
                if self._on_hover is not None:
                    self._on_hover(
                        self._gammas[ti] if ti is not None else hg
                    )
                self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        if self._panning and event.button() in (Qt.MouseButton.RightButton,
                                                Qt.MouseButton.MiddleButton):
            was_drag = self._drag_moved
            self._panning = False
            self._drag_moved = False
            self.unsetCursor()
            if not was_drag and event.button() == Qt.MouseButton.RightButton:
                self.clear_pins()
            event.accept()
            return
        if self._left_pending and event.button() == Qt.MouseButton.LeftButton:
            was_drag = self._drag_moved
            self._left_pending = False
            self._drag_moved = False
            self.unsetCursor()
            if not was_drag:
                ti = self._nearest_trace_index(pos, max_px=14.0)
                if ti is not None:
                    self.toggle_pin_index(ti)
                else:
                    g = self.gamma_at(pos.x(), pos.y())
                    if abs(g) <= 1.0 and self._cb_press is not None:
                        self.scrub_press(g)
                        self.scrub_release(g)
            event.accept()
            return
        if self._scrubbing and event.button() == Qt.MouseButton.LeftButton:
            g = self.gamma_at(pos.x(), pos.y())
            self.scrub_release(g)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self._hover_gamma is not None or self._hover_trace_idx is not None:
            self._hover_gamma = None
            self._hover_trace_idx = None
            if self._on_hover is not None:
                self._on_hover(None)
            self.update()
        super().leaveEvent(event)

    def texts(self) -> tuple[str, str, str]:
        return self._title, self._none_text, self._foot

    # -- painting -------------------------------------------------------
    def _geom(self) -> tuple[float, float, float]:
        w, h = self.width(), self.height()
        r = max(min(w, h) / 2.0 - 38.0, 10.0) * self._zoom
        return w / 2.0 + self._pan_x, h / 2.0 + self._pan_y, r

    def _to_px(self, cx: float, cy: float, rr: float,
               g: complex) -> QPointF:
        return QPointF(cx + g.real * rr, cy - g.imag * rr)

    def _point_plate_text(self, idx: int, tag: str) -> str:
        g = self._gammas[idx]
        ga = abs(g)
        swr = (1.0 + ga) / max(1.0 - ga, 1e-6)
        f_txt = (
            f" @ {fmt_freq_mhz(self._freqs_hz[idx])}"
            if idx < len(self._freqs_hz) else ""
        )
        try:
            z = smith_z_from_gamma(g, self._zref) if self._zref > 0 else complex(0.0)
            z_txt = f"{z.real:.1f}{z.imag:+.1f}j Ω · SWR {min(swr, 99.9):.2f}"
        except ZeroDivisionError:
            z_txt = f"∞ Ω · SWR {min(swr, 99.9):.2f}"
        return f"{tag}{f_txt}\n{z_txt}"

    def paintEvent(self, event) -> None:  # noqa: N802
        pal = self._pal
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = float(self.width()), float(self.height())
        from PySide6.QtGui import QPainterPath

        frame_r = QRectF(0.5, 0.5, max(1.0, w - 1.0), max(1.0, h - 1.0))
        clip_path = QPainterPath()
        clip_path.addRoundedRect(frame_r, 10.0, 10.0)
        p.save()
        p.setClipPath(clip_path)
        p.fillRect(self.rect(), QColor(pal["plot_bg"]))
        self._last_plate_rects = []
        cx, cy, rr = self._geom()

        # Fill Smith disc background subtly distinct from plot frame
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(pal["axes_bg"]))
        p.drawEllipse(QPointF(cx, cy), rr, rr)
        p.setBrush(Qt.NoBrush)

        # Horizontal pure-resistance real axis (Im(Gamma) = 0)
        axis_pen = QPen(QColor(pal["grid_major"]), 0.9)
        p.setPen(axis_pen)
        p.drawLine(QPointF(cx - rr, cy), QPointF(cx + rr, cy))

        # Constant-R circles and constant-|X| arcs, clipped to |Gamma| <= 1
        thin = QPen(QColor(pal["grid"]), 0.85)
        r1_pen = QPen(QColor(pal["grid_major"]), 1.0)
        for rv in R_ARCS:
            cen = complex(rv / (1.0 + rv), 0.0)
            rad = 1.0 / (1.0 + rv)
            self._draw_clipped_circle(
                p, r1_pen if rv == 1.0 else thin, cx, cy, rr, cen, rad)
        for xv in X_ARCS:
            for sign in (1.0, -1.0):
                cen = complex(1.0, sign / xv)
                rad = 1.0 / xv
                self._draw_clipped_circle(p, thin, cx, cy, rr, cen, rad)

        # Outer |Gamma| = 1 boundary
        p.setPen(QPen(QColor(pal["spine"]), 1.35))
        p.drawEllipse(QPointF(cx, cy), rr, rr)

        # Axis and grid labels (small, crisp muted font)
        small = QFont(self.font())
        small.setPointSizeF(8.5)
        p.setFont(small)
        p.setPen(QPen(QColor(pal["muted"])))
        p.drawText(QPointF(cx - rr - 14, cy + 4), "0")
        p.drawText(QPointF(cx + rr + 4, cy + 4), "∞")
        for rv in R_ARCS:
            g_r = complex((rv - 1.0) / (rv + 1.0), 0.0)
            pt = self._to_px(cx, cy, rr, g_r)
            p.drawText(QPointF(pt.x() + 2, cy - 4), f"{rv:g}")
        for xv in X_ARCS:
            for sign in (1.0, -1.0):
                g_x = smith_gamma(complex(0.0, sign * xv), 1.0)
                pt = self._to_px(cx, cy, rr, g_x * 1.08)
                lbl = f"{'+' if sign > 0 else '-'}j{xv:g}"
                p.drawText(QPointF(pt.x() - 10, pt.y() + 4), lbl)

        pts: list[QPointF] = []
        # Sweep trace: engine dataset verbatim
        if self._gammas:
            trace_col = QColor(pal.get("smith_trace", "#5E9EFF"))
            pts = [self._to_px(cx, cy, rr, g) for g in self._gammas]
            if pal.get("instrument_mode", False):
                glow_col = QColor(trace_col)
                glow_col.setAlpha(46)
                p.setPen(QPen(glow_col, 6.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                for a, b in zip(pts, pts[1:], strict=False):
                    p.drawLine(a, b)
            p.setPen(QPen(trace_col, 2.0, Qt.SolidLine,
                          Qt.RoundCap, Qt.RoundJoin))
            for a, b in zip(pts, pts[1:], strict=False):
                p.drawLine(a, b)
            mark_col = QColor(pal.get("smith_high", "#FF6B5B"))
            p.setPen(QPen(mark_col, 1.15))
            for pt in pts:
                p.drawLine(pt - QPointF(3, 3), pt + QPointF(3, 3))
                p.drawLine(pt - QPointF(3, -3), pt + QPointF(3, -3))
            if pts:
                p.setPen(QPen(QColor(pal.get("smith_low", "#30D158")), 2.0))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(pts[0], 5.5, 5.5)   # low-f start
                p.setPen(QPen(QColor(pal.get("smith_target", "#BF5AF2")), 2.0))
                p.drawEllipse(pts[-1], 5.5, 5.5)  # high-f end
        elif not self._scrub_gammas:
            p.setFont(self.font())
            p.setPen(QPen(QColor(pal["muted"])))
            p.drawText(self.rect(), Qt.AlignCenter, self._none_text)

        # AFB-04 parametric scrub locus: thin accent curve + active frame dot
        if self._scrub_gammas:
            s_col = QColor(pal.get("accent", "#0A84FF"))
            p.setPen(QPen(s_col, 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            prev_pt: QPointF | None = None
            s_pts: list[QPointF | None] = []
            for g in self._scrub_gammas:
                if g is None:
                    prev_pt = None
                    s_pts.append(None)
                    continue
                cur_pt = self._to_px(cx, cy, rr, g)
                s_pts.append(cur_pt)
                if prev_pt is not None:
                    p.drawLine(prev_pt, cur_pt)
                prev_pt = cur_pt
            if 0 <= self._scrub_idx < len(s_pts) and s_pts[self._scrub_idx] is not None:
                sp = s_pts[self._scrub_idx]
                p.setPen(QPen(QColor(pal["text"]), 1.6))
                p.setBrush(QColor(pal.get("smith_gold", "#FFD60A")))
                p.drawEllipse(sp, 6.0, 6.0)
                p.setBrush(Qt.NoBrush)

        # AFB-01 pinned compare revision trace: dashed reference curve
        if self._compare_gammas:
            p.setPen(QPen(QColor(pal.get("smith_target", "#BF5AF2")),
                          1.6, Qt.DashLine))
            cpts = [self._to_px(cx, cy, rr, g) for g in self._compare_gammas]
            for a, b in zip(cpts, cpts[1:], strict=False):
                p.drawLine(a, b)

        # AFB-09 live NanoVNA measured .s1p overlay trace
        if self._vna_gammas:
            vna_col = QColor("#FF375F" if pal.get("is_dark", True) else "#D6336C")
            p.setPen(QPen(vna_col, 2.0, Qt.DashDotLine))
            vpts = [self._to_px(cx, cy, rr, g) for g in self._vna_gammas]
            for a, b in zip(vpts, vpts[1:], strict=False):
                p.drawLine(a, b)
            p.setPen(QPen(QColor(pal["text"]), 1.1))
            p.setBrush(vna_col)
            for pt in (vpts[0], vpts[-1]):
                p.drawEllipse(pt, 3.6, 3.6)
            p.setBrush(Qt.NoBrush)

        # Advisor candidate trace: dashed orange + gold design point
        mpts: list[QPointF] = []
        if self._match_gammas:
            p.setPen(QPen(QColor(pal.get("smith_match", "#FF9F0A")),
                          1.8, Qt.DashLine))
            mpts = [self._to_px(cx, cy, rr, g) for g in self._match_gammas]
            for a, b in zip(mpts, mpts[1:], strict=False):
                p.drawLine(a, b)
            if 0 <= self._match_idx < len(mpts):
                mp = mpts[self._match_idx]
                p.setPen(QPen(QColor(pal["text"]), 1.5))
                p.setBrush(QColor(pal.get("smith_gold", "#FFD60A")))
                p.drawEllipse(mp, 5.5, 5.5)
                p.setBrush(Qt.NoBrush)

        # ---- FilterBench Non-Overlapping Line Description Plates ----
        plate_font = QFont(self.font())
        plate_font.setPointSizeF(7.6)
        plate_font.setBold(True)
        if pts and self._zref > 0:
            placer = FreeSpacePlacer(
                (0.0, max(w, 1.0)), (0.0, max(h, 1.0)),
                ax_w_pt=max(w * 0.75, 160.0), ax_h_pt=max(h * 0.75, 160.0),
            )
            placer.reserve_rect(0.0, 0.0, 1.0, 28.0 / max(h, 1.0))
            placer.reserve_rect(0.0, 1.0 - 26.0 / max(h, 1.0), 1.0, 1.0)
            placer.add_curve(
                [pt.x() for pt in pts], [pt.y() for pt in pts], weight=1.0)
            if len(mpts) >= 2:
                placer.add_curve(
                    [pt.x() for pt in mpts], [pt.y() for pt in mpts], weight=0.8)

            # Collect special & user-pinned points: (QPointF, text, border_hex, draw_dot)
            plate_items: list[tuple[QPointF, str, str, bool]] = []
            best_i = min(range(len(self._gammas)), key=lambda i: abs(self._gammas[i]))
            plate_items.append((
                pts[best_i],
                self._point_plate_text(best_i, "Best SWR"),
                pal.get("smith_gold", "#FFD60A"),
                True,
            ))
            # Add start/end plates if visually separated from Best SWR
            if len(pts) >= 2:
                if best_i != 0 and math.hypot(
                        pts[0].x() - pts[best_i].x(),
                        pts[0].y() - pts[best_i].y()) > 16.0:
                    f_s = (fmt_freq_mhz(self._freqs_hz[0])
                           if self._freqs_hz else "f_min")
                    plate_items.append((
                        pts[0],
                        f"Start {f_s}",
                        pal.get("smith_low", "#30D158"),
                        False,
                    ))
                last_i = len(pts) - 1
                if best_i != last_i and math.hypot(
                        pts[last_i].x() - pts[best_i].x(),
                        pts[last_i].y() - pts[best_i].y()) > 16.0:
                    f_e = (fmt_freq_mhz(self._freqs_hz[last_i])
                           if last_i < len(self._freqs_hz) else "f_max")
                    plate_items.append((
                        pts[last_i],
                        f"Stop {f_e}",
                        pal.get("smith_target", "#BF5AF2"),
                        False,
                    ))
            if 0 <= self._match_idx < len(mpts):
                mg = self._match_gammas[self._match_idx]
                mga = abs(mg)
                mswr = (1.0 + mga) / max(1.0 - mga, 1e-6)
                try:
                    mz = smith_z_from_gamma(mg, self._zref)
                    mtxt = f"Matched\n{mz.real:.1f}{mz.imag:+.1f}j Ω · SWR {min(mswr, 99.9):.2f}"
                except ZeroDivisionError:
                    mtxt = "Matched"
                plate_items.append((
                    mpts[self._match_idx], mtxt,
                    pal.get("smith_match", "#FF9F0A"), False,
                ))
            for pin_n, pi in enumerate(self._pinned_indices, start=1):
                if 0 <= pi < len(pts):
                    plate_items.append((
                        pts[pi],
                        self._point_plate_text(pi, f"P{pin_n}"),
                        pal.get("accent", "#5E9EFF"),
                        True,
                    ))

            for apt, _txt, _col, _dot in plate_items:
                placer.add_marker(apt.x(), apt.y())

            for apt, txt, col_hex, draw_dot in plate_items:
                if draw_dot:
                    p.setPen(QPen(QColor(pal["plot_bg"]), 1.4))
                    p.setBrush(QColor(col_hex))
                    p.drawEllipse(apt, 4.8, 4.8)
                    p.setBrush(Qt.NoBrush)
                if -20.0 <= apt.x() <= w + 20.0 and -20.0 <= apt.y() <= h + 20.0:
                    (u_c, v_c), _ = placer.allocate(
                        apt.x(), apt.y(), txt,
                        fontsize=7.8,
                        prefer_dx=apt.x() - cx,
                        prefer_dy=apt.y() - cy,
                        u_bounds=(0.02, 0.98),
                        v_bounds=(28.0 / max(h, 1.0), 1.0 - 26.0 / max(h, 1.0)),
                    )
                    rect = draw_qpainter_plate(
                        p, apt, QPointF(u_c * w, v_c * h), txt,
                        border_color=col_hex,
                        bg_color=pal["card_bg"],
                        text_color=pal["text"],
                        font=plate_font,
                        instrument_mode=bool(pal.get("instrument_mode", False)),
                    )
                    self._last_plate_rects.append(rect)

        # Target crosshair (M9n click-to-design / M9o scrub)
        if self._target is not None:
            tp = self._to_px(cx, cy, rr, self._target)
            p.setPen(QPen(QColor(pal.get("smith_target", "#BF5AF2")), 2.0))
            p.drawLine(tp - QPointF(8, 0), tp + QPointF(8, 0))
            p.drawLine(tp - QPointF(0, 8), tp + QPointF(0, 8))
            p.drawEllipse(tp, 6, 6)

        # ---- Snapped Hover Marker + Floating Callout on Trace ----
        if (self._hover_trace_idx is not None
                and 0 <= self._hover_trace_idx < len(pts)
                and self._zref > 0):
            ti = self._hover_trace_idx
            hpt = pts[ti]
            g = self._gammas[ti]
            ga = abs(g)
            rl_db = 20.0 * math.log10(max(ga, 1e-12))
            htxt = self._point_plate_text(ti, "Trace") + f"\nRL {rl_db:.1f} dB"
            p.setPen(QPen(QColor(pal["text"]), 1.6))
            p.setBrush(QColor(pal["accent"]))
            p.drawEllipse(hpt, 5.5, 5.5)
            p.setBrush(Qt.NoBrush)
            hx_off = -86.0 if hpt.x() > 0.58 * w else 86.0
            hy_off = -34.0 if hpt.y() > 0.62 * h else 34.0
            hc_pt = QPointF(
                max(92.0, min(w - 92.0, hpt.x() + hx_off)),
                max(48.0, min(h - 44.0, hpt.y() + hy_off)),
            )
            draw_qpainter_plate(
                p, hpt, hc_pt, htxt,
                border_color=pal["accent"],
                bg_color=pal["card_bg"],
                text_color=pal["text"],
                font=plate_font,
                alpha=245,
                instrument_mode=bool(pal.get("instrument_mode", False)),
            )

        # Title + footnote + live hover / zoom readout
        title_font = QFont(self.font())
        title_font.setBold(True)
        p.setFont(title_font)
        p.setPen(QPen(QColor(pal["text"])))
        p.drawText(10, 17, self._title)
        if abs(self._zoom - 1.0) > 0.02 or abs(self._pan_x) > 1 or abs(self._pan_y) > 1:
            p.setFont(small)
            p.setPen(QPen(QColor(pal["muted"])))
            p.drawText(int(w - 88), 17, f"zoom {self._zoom:.2f}×")
        if self._hover_gamma is not None and self._zref > 0:
            try:
                g_disp = (
                    self._gammas[self._hover_trace_idx]
                    if (self._hover_trace_idx is not None
                        and self._hover_trace_idx < len(self._gammas))
                    else self._hover_gamma
                )
                zh = smith_z_from_gamma(g_disp, self._zref)
                ga = abs(g_disp)
                swr_h = (1.0 + ga) / max(1.0 - ga, 1e-6)
                htxt = f"{zh.real:.1f}{zh.imag:+.1f}j Ω · SWR {min(swr_h, 99.9):.2f}"
                p.setFont(small)
                p.setPen(QPen(QColor(pal["accent"])))
                p.drawText(int(w - 195), int(h - 8), htxt)
            except ZeroDivisionError:
                pass
        if self._foot:
            p.setFont(small)
            p.setPen(QPen(QColor(pal["muted"])))
            p.drawText(10, int(h - 8), self._foot)
        p.restore()
        p.end()

    def _draw_clipped_circle(self, p: QPainter, pen: QPen,
                             cx: float, cy: float, rr: float,
                             cen: complex, rad: float) -> None:
        """Sample the grid circle, keep the runs inside |Gamma|<=1."""
        p.setPen(pen)
        prev_ok = False
        prev_pt = None
        for k in range(361):
            th = 2.0 * math.pi * k / 360.0
            g = cen + rad * complex(math.cos(th), math.sin(th))
            ok = abs(g) <= 1.0 + 1e-9
            if ok:
                pt = self._to_px(cx, cy, rr, g)
                if prev_ok and prev_pt is not None:
                    p.drawLine(prev_pt, pt)
                prev_pt, prev_ok = pt, True
            else:
                prev_ok = False

    def has_data(self) -> bool:
        """Return True when at least one impedance point is plotted."""
        return bool(self._gammas)

    def save_png(self, path: str) -> bool:
        """Render the Smith chart widget to a crisp PNG file."""
        if not self.has_data():
            return False
        pm = self.grab()
        if pm.isNull():
            return False
        return bool(pm.save(str(path), "PNG"))
