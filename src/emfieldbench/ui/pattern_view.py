"""2D polar far-field pattern plot (QPainter — no VTK/PyVista).

Built from exactly the canonical ``FieldDataset`` the CLI consumes —
GUI and CLI share one pattern source, so "field visualization checks"
can pin the plotted values against the engine dataset directly.

Interactive FilterBench-inspired features:
- Smooth 4-way shift/pan (left/right/middle drag + arrow keys) and smooth
  cursor-centered wheel zoom (double-click / R / 0 resets).
- Curve- & obstacle-aware non-overlapping description plates (``FreeSpacePlacer``)
  for Main Peak, top secondary sidelobes, and user-selected points on the curve.
- Live hover crosshair ray + snapped dot + floating gain/angle readout.
- Click-to-pin/unpin selected points directly along the pattern line.
"""
from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from .chart_plates import FreeSpacePlacer, draw_qpainter_plate
from .theme import DARK_PALETTE

FLOOR_DB = -30.0


class PatternPlot(QWidget):
    """Polar plot of one gain cut: (angle_deg, gain_dbi) samples."""

    pins_changed = Signal(int)
    hover_readout_changed = Signal(object)

    def __init__(self, parent=None, *,
                 palette: dict[str, Any] | None = None) -> None:
        super().__init__(parent)
        self._pal: dict[str, Any] = palette or DARK_PALETTE
        self._angles: list[float] = []
        self._gain: list[float] = []
        self._unit: str = "dBi"
        self._overlays: list[dict[str, Any]] = []
        self._compare_overlay: dict[str, Any] | None = None
        self._trace_vis: dict[str, bool] = {
            "unmatched": True,
            "mask": True,
            "matched": True,
            "reference": True,
        }
        self._ar_mode: bool = False
        self._pol_badge: str = ""
        self._title = "no pattern computed"
        self._none_text = "no data"
        self._foot_fmt = "normalized to {gmax:.2f} dBi, floor {floor:.0f} dB"
        self._zoom: float = 1.0
        self._zoom_target: float = 1.0
        self._zoom_anchor: QPointF | None = None
        self._pan_x: float = 0.0
        self._pan_y: float = 0.0
        self._panning = False
        self._drag_moved = False
        self._press_pos = QPointF()
        self._pan_start = QPointF()
        self._hover_idx: int | None = None
        self._pinned_indices: list[int] = []
        self._last_plate_rects: list[QRectF] = []
        self._zoom_timer = QTimer(self)
        self._zoom_timer.setInterval(16)
        self._zoom_timer.timeout.connect(self._step_zoom)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setMinimumSize(360, 360)

    def reset_view(self) -> None:
        self._zoom = 1.0
        self._zoom_target = 1.0
        self._zoom_anchor = None
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._zoom_timer.stop()
        self.update()

    def set_trace_visibility(self, vis: dict[str, bool]) -> None:
        """Toggle main/overlay/reference curve visibility (AFB-08 §3.1)."""
        for k in ("unmatched", "mask", "matched", "reference"):
            if k in vis:
                self._trace_vis[k] = bool(vis[k])
        self.update()

    def design_readout_text(self) -> str:
        """Peak gain summary shown on legend strip when crosshair is idle."""
        finite = [
            (a, g) for a, g in zip(self._angles, self._gain, strict=False)
            if math.isfinite(g)
        ]
        if not finite:
            return "—"
        if self._ar_mode:
            best_a, best_g = min(finite, key=lambda p: p[1])
            return f"min AR: {best_g:.2f} {self._unit} @ {best_a:.0f}°"
        best_a, best_g = max(finite, key=lambda p: p[1])
        return f"Gmax: {best_g:+.2f} {self._unit} @ {best_a:.0f}°"

    def set_compare_curve(
        self, angles_deg, values_db, *, label: str = ""
    ) -> None:
        """Pin/clear a dashed reference polar curve (AFB-01 compare overlay)."""
        if angles_deg is None or values_db is None or len(values_db) == 0:
            self._compare_overlay = None
        else:
            self._compare_overlay = {
                "angles": [float(a) for a in angles_deg],
                "values": [float(v) for v in values_db],
                "label": str(label),
            }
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

    def _base_geom(self) -> tuple[float, float, float]:
        side = min(self.width() - 68, self.height() - 92)
        base_r = max(side / 2.0, 24.0)
        return self.width() / 2.0, self.height() / 2.0 + 4.0, base_r

    def _geom(self) -> tuple[float, float, float]:
        bx, by, br = self._base_geom()
        return bx + self._pan_x, by + self._pan_y, br * self._zoom

    def _step_zoom(self) -> None:
        old_z = self._zoom
        diff = self._zoom_target - old_z
        if abs(diff) < 1e-3:
            new_z = self._zoom_target
            self._zoom_timer.stop()
        else:
            new_z = old_z + diff * 0.32
        if self._zoom_anchor is not None and old_z > 1e-6:
            # Keep the point under the cursor fixed while zooming smoothly
            bx, by, _br = self._base_geom()
            cx = bx + self._pan_x
            cy = by + self._pan_y
            ratio = new_z / old_z
            ax, ay = self._zoom_anchor.x(), self._zoom_anchor.y()
            self._pan_x = (ax - (ax - cx) * ratio) - bx
            self._pan_y = (ay - (ay - cy) * ratio) - by
        self._zoom = new_z
        self.update()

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
        self._zoom_anchor = event.position()
        self._zoom_target = max(
            0.65, min(6.0, self._zoom_target * math.exp(delta_log)))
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

    def _sample_points_px(self) -> tuple[float, list[tuple[int, float, float, QPointF]]]:
        """Return ``(ref_val, [(idx, ang_deg, val, QPointF), ...])``."""
        finite = [g for g in self._gain if math.isfinite(g)]
        if len(finite) < 2:
            return float("nan"), []
        cx, cy, r0 = self._geom()
        out: list[tuple[int, float, float, QPointF]] = []
        if self._ar_mode:
            ar_max = 30.0
            ref = min(finite)
            for i, (ang, v) in enumerate(zip(self._angles, self._gain, strict=True)):
                if not math.isfinite(v):
                    continue
                clamped = max(0.0, min(v, ar_max))
                r = r0 * (ar_max - clamped) / ar_max
                x, y = self._point(cx, cy, r, ang)
                out.append((i, ang, v, QPointF(x, y)))
            return ref, out
        gmax = max(finite)
        for i, (ang, g) in enumerate(zip(self._angles, self._gain, strict=True)):
            if not math.isfinite(g):
                continue
            db = max(g - gmax, FLOOR_DB)
            r = r0 * (db - FLOOR_DB) / (0.0 - FLOOR_DB)
            x, y = self._point(cx, cy, r, ang)
            out.append((i, ang, g, QPointF(x, y)))
        return gmax, out

    def _nearest_sample_index(
        self, pos: QPointF, *, max_px: float = 28.0
    ) -> int | None:
        _gmax, pts = self._sample_points_px()
        if not pts:
            return None
        best_d2 = max_px * max_px
        best_i: int | None = None
        for idx, _ang, _g, pt in pts:
            d2 = (pt.x() - pos.x()) ** 2 + (pt.y() - pos.y()) ** 2
            if d2 <= best_d2:
                best_d2 = d2
                best_i = idx
        return best_i

    def toggle_pin_index(self, idx: int) -> None:
        """Pin or unpin a curve sample index (also testable headless)."""
        if idx < 0 or idx >= len(self._gain) or not math.isfinite(self._gain[idx]):
            return
        if idx in self._pinned_indices:
            self._pinned_indices.remove(idx)
        else:
            # Replace if another pin is within 6 degrees so pins stay tidy
            ang_new = self._angles[idx]
            near = [
                p for p in self._pinned_indices
                if min(abs(self._angles[p] - ang_new),
                       360.0 - abs(self._angles[p] - ang_new)) < 6.0
            ]
            if near:
                for p in near:
                    self._pinned_indices.remove(p)
            else:
                if len(self._pinned_indices) >= 6:
                    self._pinned_indices.pop(0)
                self._pinned_indices.append(idx)
        self.update()
        self.pins_changed.emit(len(self._pinned_indices))

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() in (Qt.MouseButton.RightButton,
                              Qt.MouseButton.MiddleButton,
                              Qt.MouseButton.LeftButton):
            self._panning = True
            self._drag_moved = False
            self._press_pos = event.position()
            self._pan_start = event.position()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        if self._panning:
            if (not self._drag_moved
                    and math.hypot(pos.x() - self._press_pos.x(),
                                   pos.y() - self._press_pos.y()) > 4.0):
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
        idx = self._nearest_sample_index(pos, max_px=34.0)
        if idx != self._hover_idx:
            self._hover_idx = idx
            if idx is not None and 0 <= idx < len(self._angles) and idx < len(self._gain):
                self.hover_readout_changed.emit({
                    "angle_deg": float(self._angles[idx]),
                    "gain_dbi": float(self._gain[idx]),
                    "unit": self._unit,
                    "ar_mode": bool(self._ar_mode),
                })
            else:
                self.hover_readout_changed.emit(None)
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._panning:
            was_drag = self._drag_moved
            self._panning = False
            self._drag_moved = False
            self.unsetCursor()
            if not was_drag:
                if event.button() == Qt.MouseButton.LeftButton:
                    idx = self._nearest_sample_index(
                        event.position(), max_px=28.0)
                    if idx is not None:
                        self.toggle_pin_index(idx)
                elif event.button() == Qt.MouseButton.RightButton:
                    self.clear_pins()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self._hover_idx is not None:
            self._hover_idx = None
            self.hover_readout_changed.emit(None)
            self.update()
        super().leaveEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        self._panning = False
        self._drag_moved = False
        self.reset_view()
        event.accept()

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self.update()

    def set_texts(self, none_text: str, foot_fmt: str) -> None:
        """Canvas prose follows the workbench language (M9c); titles are
        supplied per-cut by the caller."""
        self._none_text = none_text
        self._foot_fmt = foot_fmt
        self.update()

    # -- data ----------------------------------------------------------
    def set_cut(
        self,
        angles_deg,
        gain_dbi,
        title: str,
        *,
        unit: str = "dBi",
        overlays: list[dict[str, Any]] | None = None,
        ar_mode: bool = False,
        pol_badge: str = "",
    ) -> None:
        """Replace the plotted cut. ``gain_dbi`` may contain NaN (masked)."""
        self._angles = [float(a) for a in angles_deg]
        self._gain = [float(g) for g in gain_dbi]
        self._title = title
        self._unit = str(unit or "dBi")
        self._overlays = list(overlays) if overlays else []
        self._ar_mode = bool(ar_mode)
        self._pol_badge = str(pol_badge or "")
        self._hover_idx = None
        # Keep valid pinned indices if cut length unchanged
        n = len(self._gain)
        self._pinned_indices = [
            i for i in self._pinned_indices
            if 0 <= i < n and math.isfinite(self._gain[i])
        ]
        self.update()
        self.pins_changed.emit(len(self._pinned_indices))

    def clear(self, title: str = "") -> None:
        self._angles = []
        self._gain = []
        self._overlays = []
        self._ar_mode = False
        self._pol_badge = ""
        self._hover_idx = None
        self._pinned_indices.clear()
        self._last_plate_rects.clear()
        if title:
            self._title = title
        self.update()
        self.pins_changed.emit(0)

    def data(self) -> tuple[list[float], list[float]]:
        """The plotted values (test seam: pin against the engine dataset)."""
        return list(self._angles), list(self._gain)

    def texts(self) -> tuple[str, str, str]:
        """(title, no-data text, footnote template) — test seam for the
        i18n canvas gate (M9c)."""
        return self._title, self._none_text, self._foot_fmt

    def _find_special_indices(self, full_circle: bool) -> tuple[int | None, list[int]]:
        """Find main peak index and up to 2 distinct secondary sidelobe indices.

        Uses 1D prominence and co-primary main-lobe exclusion matching the 3D
        viewport so main-lobe shoulders, omni-circle ripples, and symmetric
        twin main beams are never labeled as ``SL1`` / ``SL2``.
        """
        n = len(self._gain)
        finite_idx = [i for i in range(n) if math.isfinite(self._gain[i])]
        if not finite_idx:
            return None, []
        best_i = max(finite_idx, key=lambda i: self._gain[i])
        gmax = self._gain[best_i]
        peak_ang = self._angles[best_i]

        def _has_1d_prominence(
            idx: int, accepted: set[int], min_prom_db: float
        ) -> bool:
            g0 = self._gain[idx]
            thresh = g0 - min_prom_db
            hi_cut = g0 + 0.05
            for step in (-1, 1):
                cur = idx
                steps_taken = 0
                while steps_taken < n:
                    nxt = (cur + step) % n if full_circle else cur + step
                    if nxt < 0 or nxt >= n:
                        break
                    steps_taken += 1
                    if nxt == idx:
                        return False
                    gv = self._gain[nxt]
                    if not math.isfinite(gv) or gv < thresh:
                        break
                    if gv > hi_cut or nxt in accepted:
                        return False
                    cur = nxt
            return True

        cands: list[tuple[float, int]] = []
        for i in finite_idx:
            g = self._gain[i]
            if g <= gmax + FLOOR_DB + 3.0:
                continue
            prev_i = (i - 1) % n if full_circle else i - 1
            next_i = (i + 1) % n if full_circle else i + 1
            if prev_i < 0 or next_i >= n:
                continue
            gp, gn = self._gain[prev_i], self._gain[next_i]
            if (
                math.isfinite(gp)
                and math.isfinite(gn)
                and g >= gp - 1e-9
                and g >= gn - 1e-9
                and (g > gp + 1e-4 or g > gn + 1e-4)
            ):
                cands.append((g, i))
        cands.sort(key=lambda x: x[0], reverse=True)

        main_angs = [peak_ang]
        lobe_angs: list[float] = []
        accepted_idx: set[int] = {best_i}
        sidelobes: list[int] = []
        for g_val, idx in cands:
            a = self._angles[idx]
            if any(
                min(abs(a - prev), 360.0 - abs(a - prev)) < 22.0
                for prev in main_angs
            ):
                continue
            if any(
                min(abs(a - prev), 360.0 - abs(a - prev)) < 28.0
                for prev in lobe_angs
            ):
                continue
            if g_val >= gmax - 0.75:
                if _has_1d_prominence(idx, accepted_idx, 1.0):
                    main_angs.append(a)
                    accepted_idx.add(idx)
                continue
            req_prom = 2.0 if g_val >= gmax - 2.0 else 1.0
            if not _has_1d_prominence(idx, accepted_idx, req_prom):
                continue
            accepted_idx.add(idx)
            lobe_angs.append(a)
            sidelobes.append(idx)
            if len(sidelobes) >= 2:
                break
        return best_i, sidelobes

    # -- painting ------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802 (Qt naming)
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

        cx, cy, r0 = self._geom()

        # Polar disc fill
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(pal["axes_bg"]))
        p.drawEllipse(QPointF(cx, cy), r0, r0)
        p.setBrush(Qt.NoBrush)

        # Concentric dB rings & 30-deg spokes
        grid_pen = QPen(QColor(pal["grid"]), 0.85)
        outer_pen = QPen(QColor(pal["spine"]), 1.2)
        for deg in range(0, 360, 30):
            x, y = self._point(cx, cy, r0, deg)
            p.setPen(QPen(QColor(pal["grid_major"]), 0.9)
                     if deg % 90 == 0 else grid_pen)
            p.drawLine(QPointF(cx, cy), QPointF(x, y))
        for db in (0.0, -10.0, -20.0, -30.0):
            r = r0 * (db - FLOOR_DB) / (0.0 - FLOOR_DB)
            p.setPen(outer_pen if db == 0.0 else grid_pen)
            if r > 0:
                p.drawEllipse(QPointF(cx, cy), r, r)
        if self._ar_mode:
            # Highlighted 3 dB CP quality ring (r = 0.90 * r0)
            r3 = r0 * (30.0 - 3.0) / 30.0
            p.setPen(QPen(QColor(pal.get("swr_trace", "#30D158")), 1.25, Qt.DashLine))
            p.drawEllipse(QPointF(cx, cy), r3, r3)

        # Ring & angle labels
        small = QFont(self.font())
        small.setPointSizeF(8.5)
        p.setFont(small)
        p.setPen(QPen(QColor(pal["muted"])))
        for deg in range(0, 360, 30):
            lx, ly = self._point(cx, cy, r0 + 14.0, deg)
            p.drawText(QPointF(lx - 11, ly + 4), f"{deg}°")
        if self._ar_mode:
            for ar_v in (0.0, 10.0, 20.0):
                r = r0 * (30.0 - ar_v) / 30.0
                p.drawText(QPointF(cx + 4, cy - r + 12), f"{int(ar_v)} dB")
            r3 = r0 * 27.0 / 30.0
            p.setPen(QPen(QColor(pal.get("swr_trace", "#30D158"))))
            p.drawText(QPointF(cx + 4, cy - r3 + 12), "3 dB CP")
        else:
            for db in (0.0, -10.0, -20.0):
                r = r0 * (db - FLOOR_DB) / (0.0 - FLOOR_DB)
                p.drawText(QPointF(cx + 4, cy - r + 12), f"{int(db)} dB")

        finite = [g for g in self._gain if math.isfinite(g)]
        if len(finite) < 2:
            p.setFont(self.font())
            p.setPen(QColor(pal["muted"]))
            p.drawText(self.rect(), Qt.AlignCenter, self._none_text)
            p.restore()
            p.end()
            return

        # Compute shared outer reference across main curve + overlays so
        # cross-pol curves (e.g. RHCP vs LHCP or V vs H) stay on one exact scale!
        all_fin = list(finite)
        if not self._ar_mode:
            for ov in self._overlays:
                all_fin.extend(
                    float(v) for v in ov.get("values", ()) if math.isfinite(float(v))
                )
        gmax = max(all_fin) if not self._ar_mode else min(finite)

        def _val_to_r(val: float) -> float:
            if self._ar_mode:
                clamped = max(0.0, min(val, 30.0))
                return r0 * (30.0 - clamped) / 30.0
            db = max(val - gmax, FLOOR_DB)
            return r0 * (db - FLOOR_DB) / (0.0 - FLOOR_DB)

        # Split into contiguous finite runs so NaN gaps never draw bogus chords
        runs: list[list[tuple[int, float, float, QPointF]]] = []
        cur: list[tuple[int, float, float, QPointF]] = []
        idx_to_pt: dict[int, QPointF] = {}
        for idx, (ang, g) in enumerate(zip(self._angles, self._gain, strict=True)):
            if not math.isfinite(g):
                if cur:
                    runs.append(cur)
                    cur = []
                continue
            r = _val_to_r(g)
            x, y = self._point(cx, cy, r, ang)
            pt = QPointF(x, y)
            idx_to_pt[idx] = pt
            cur.append((idx, ang, g, pt))
        if cur:
            runs.append(cur)

        full_circle = (
            len(runs) == 1
            and len(runs[0]) == len(self._angles)
            and len(runs[0]) >= 3
            and (max(self._angles) - min(self._angles)) > 300.0
        )

        stroke_col = QColor(pal.get("lobe_stroke", "#FF6B5B"))
        fill_col = QColor(pal.get("lobe_fill", "#FF6B5B"))
        fill_col.setAlpha(44 if pal.get("is_dark", True) else 34)
        pen = QPen(stroke_col, 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)

        if self._trace_vis.get("unmatched", True):
            for run in runs:
                if len(run) < 2:
                    continue
                poly = QPolygonF([pt for _, _, _, pt in run])
                if full_circle:
                    poly.append(run[0][3])
                    p.setPen(Qt.NoPen)
                    p.setBrush(fill_col)
                    p.drawPolygon(poly)
                else:
                    fill_poly = QPolygonF(poly)
                    fill_poly.append(QPointF(cx, cy))
                    p.setPen(Qt.NoPen)
                    p.setBrush(fill_col)
                    p.drawPolygon(fill_poly)
                p.setBrush(Qt.NoBrush)
                if pal.get("instrument_mode", False):
                    glow_col = QColor(pen.color())
                    glow_col.setAlpha(46)
                    p.setPen(QPen(glow_col, 6.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                    p.drawPolyline(poly)
                p.setPen(pen)
                p.drawPolyline(poly)

        # Optional secondary polarization overlay traces (e.g. V / H or LHCP)
        if self._overlays and not self._ar_mode and self._trace_vis.get("matched", True):
            for ov in self._overlays:
                vals = ov.get("values") or []
                if len(vals) != len(self._angles):
                    continue
                ov_col = QColor(ov.get("color", "#5E9EFF"))
                ov_style = (Qt.DashLine if ov.get("style", "dash") == "dash"
                            else Qt.DotLine)
                ov_pen = QPen(ov_col, 1.65, ov_style, Qt.RoundCap, Qt.RoundJoin)
                ov_runs: list[list[QPointF]] = []
                ov_cur: list[QPointF] = []
                for ang, v in zip(self._angles, vals, strict=True):
                    vf = float(v)
                    if not math.isfinite(vf):
                        if ov_cur:
                            ov_runs.append(ov_cur)
                            ov_cur = []
                        continue
                    x, y = self._point(cx, cy, _val_to_r(vf), ang)
                    ov_cur.append(QPointF(x, y))
                if ov_cur:
                    ov_runs.append(ov_cur)
                p.setPen(ov_pen)
                for orun in ov_runs:
                    if len(orun) < 2:
                        continue
                    opoly = QPolygonF(orun)
                    if full_circle and len(orun) == len(self._angles):
                        opoly.append(orun[0])
                    p.drawPolyline(opoly)

        # AFB-01 pinned compare revision curve: dashed reference lobe
        if (self._compare_overlay and not self._ar_mode
                and self._trace_vis.get("reference", True)):
            c_angs = self._compare_overlay.get("angles") or []
            c_vals = self._compare_overlay.get("values") or []
            if len(c_angs) == len(c_vals) and len(c_vals) >= 2:
                c_col = QColor(pal.get("smith_target", "#BF5AF2"))
                p.setPen(QPen(c_col, 1.7, Qt.DashLine, Qt.RoundCap, Qt.RoundJoin))
                c_runs: list[list[QPointF]] = []
                c_cur: list[QPointF] = []
                for ang, v in zip(c_angs, c_vals, strict=True):
                    vf = float(v)
                    if not math.isfinite(vf):
                        if c_cur:
                            c_runs.append(c_cur)
                            c_cur = []
                        continue
                    x, y = self._point(cx, cy, _val_to_r(vf), ang)
                    c_cur.append(QPointF(x, y))
                if c_cur:
                    c_runs.append(c_cur)
                c_full = (
                    len(c_runs) == 1
                    and len(c_runs[0]) == len(c_angs)
                    and len(c_runs[0]) >= 3
                    and (max(c_angs) - min(c_angs)) > 300.0
                )
                for crun in c_runs:
                    if len(crun) < 2:
                        continue
                    cpoly = QPolygonF(crun)
                    if c_full:
                        cpoly.append(crun[0])
                    p.drawPolyline(cpoly)

        # ---- FilterBench-style Non-Overlapping Description Plates ----
        placer = FreeSpacePlacer(
            (0.0, max(w, 1.0)), (0.0, max(h, 1.0)),
            ax_w_pt=max(w * 0.75, 160.0), ax_h_pt=max(h * 0.75, 160.0),
        )
        # Reserve top title strip, bottom footnote strip, and overlay legend
        placer.reserve_rect(0.0, 0.0, 1.0, 28.0 / max(h, 1.0))
        placer.reserve_rect(0.0, 1.0 - 24.0 / max(h, 1.0), 1.0, 1.0)
        if self._overlays and not self._ar_mode:
            leg_h = 18.0 * (len(self._overlays) + 1) + 12.0
            placer.reserve_rect(
                max(0.0, 1.0 - 135.0 / max(w, 1.0)),
                26.0 / max(h, 1.0),
                1.0,
                min(1.0, (26.0 + leg_h) / max(h, 1.0)),
            )
        for run in runs:
            if len(run) >= 2:
                placer.add_curve(
                    [pt.x() for _, _, _, pt in run],
                    [pt.y() for _, _, _, pt in run],
                    weight=1.0,
                )

        unit = self._unit
        plate_specs: list[tuple[int, str, str, float]] = []
        if self._ar_mode:
            fin_i = [i for i, v in enumerate(self._gain) if math.isfinite(v)]
            if fin_i:
                best_ar = min(fin_i, key=lambda i: self._gain[i])
                if best_ar in idx_to_pt:
                    plate_specs.append((
                        best_ar,
                        f"Min AR {self._gain[best_ar]:.2f} dB @ "
                        f"{self._angles[best_ar]:.0f}°",
                        pal.get("swr_trace", "#30D158"),
                        5.0,
                    ))
        else:
            best_i, sidelobes = self._find_special_indices(full_circle)
            if best_i is not None and best_i in idx_to_pt:
                ang_b, g_b = self._angles[best_i], self._gain[best_i]
                plate_specs.append((
                    best_i,
                    f"Max {g_b:+.2f} {unit} @ {ang_b:.0f}°",
                    pal.get("smith_gold", "#FFD60A"),
                    5.0,
                ))
            for k, si in enumerate(sidelobes, start=1):
                if si in idx_to_pt:
                    plate_specs.append((
                        si,
                        f"SL{k} {self._gain[si]:+.1f} {unit} @ "
                        f"{self._angles[si]:.0f}°",
                        pal.get("swr_trace", "#30D158"),
                        4.2,
                    ))
        for pin_n, pi in enumerate(self._pinned_indices, start=1):
            if pi in idx_to_pt:
                g_p = self._gain[pi]
                a_p = self._angles[pi]
                p_txt = (
                    f"P{pin_n}: AR {g_p:.2f} dB\n@ {a_p:.1f}°"
                    if self._ar_mode else
                    f"P{pin_n}: {g_p:+.2f} {unit} ({g_p - gmax:+.1f} dB)\n"
                    f"@ {a_p:.1f}°"
                )
                plate_specs.append((
                    pi,
                    p_txt,
                    pal.get("accent", "#5E9EFF"),
                    4.8,
                ))

        for idx_m, _txt, _col, _rad in plate_specs:
            pt = idx_to_pt[idx_m]
            placer.add_marker(pt.x(), pt.y())

        plate_font = QFont(self.font())
        plate_font.setPointSizeF(7.8)
        plate_font.setBold(True)
        for idx_m, txt, col_hex, rad in plate_specs:
            pt = idx_to_pt[idx_m]
            # Draw marker dot on the curve
            p.setPen(QPen(QColor(pal["plot_bg"]), 1.4))
            p.setBrush(QColor(col_hex))
            p.drawEllipse(pt, rad, rad)
            p.setBrush(Qt.NoBrush)
            # Only draw plate when anchor is visible inside canvas bounds
            if -20.0 <= pt.x() <= w + 20.0 and -20.0 <= pt.y() <= h + 20.0:
                dx_pref = pt.x() - cx
                dy_pref = pt.y() - cy
                (u_c, v_c), _ = placer.allocate(
                    pt.x(), pt.y(), txt,
                    fontsize=8.0,
                    prefer_dx=dx_pref,
                    prefer_dy=dy_pref,
                    u_bounds=(0.02, 0.98),
                    v_bounds=(28.0 / max(h, 1.0), 1.0 - 24.0 / max(h, 1.0)),
                )
                c_pt = QPointF(u_c * w, v_c * h)
                rect = draw_qpainter_plate(
                    p, pt, c_pt, txt,
                    border_color=col_hex,
                    bg_color=pal["card_bg"],
                    text_color=pal["text"],
                    font=plate_font,
                    instrument_mode=bool(pal.get("instrument_mode", False)),
                )
                self._last_plate_rects.append(rect)

        # ---- Live Hover Ray + Snapped Point + Floating Callout ----
        if self._hover_idx is not None and self._hover_idx in idx_to_pt:
            hpt = idx_to_pt[self._hover_idx]
            ha = self._angles[self._hover_idx]
            hg = self._gain[self._hover_idx]
            acc_col = QColor(pal["accent"])
            ray_pen = QPen(acc_col, 1.0, Qt.DotLine)
            p.setPen(ray_pen)
            p.drawLine(QPointF(cx, cy), hpt)
            p.setPen(QPen(QColor(pal["text"]), 1.5))
            p.setBrush(acc_col)
            p.drawEllipse(hpt, 5.2, 5.2)
            p.setBrush(Qt.NoBrush)
            htxt = (
                f"{ha:.1f}° · AR {hg:.2f} dB"
                if self._ar_mode else
                f"{ha:.1f}° · {hg:+.2f} {unit} ({hg - gmax:+.1f} dB)"
            )
            hx_off = -78.0 if hpt.x() > 0.62 * w else 78.0
            hy_off = -24.0 if hpt.y() > 0.65 * h else 24.0
            hc_pt = QPointF(
                max(82.0, min(w - 82.0, hpt.x() + hx_off)),
                max(42.0, min(h - 38.0, hpt.y() + hy_off)),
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

        # Overlay legend card (top-right) when comparing V/H or RHCP/LHCP
        if self._overlays and not self._ar_mode:
            leg_entries = [
                (self._overlays[0].get("main_label", "Total"),
                 pal.get("lobe_stroke", "#FF6B5B"), Qt.SolidLine),
            ]
            for ov in self._overlays:
                leg_entries.append((
                    str(ov.get("label", "")),
                    str(ov.get("color", "#5E9EFF")),
                    Qt.DashLine if ov.get("style", "dash") == "dash" else Qt.DotLine,
                ))
            lx0 = w - 122.0
            ly0 = 28.0
            lh = 16.0 * len(leg_entries) + 8.0
            lbg = QColor(pal["card_bg"])
            lbg.setAlpha(215)
            p.setPen(QPen(QColor(pal["border"]), 0.9))
            p.setBrush(lbg)
            p.drawRoundedRect(QRectF(lx0, ly0, 112.0, lh), 6.0, 6.0)
            p.setBrush(Qt.NoBrush)
            p.setFont(small)
            for li, (llbl, lcol, lst) in enumerate(leg_entries):
                yy = ly0 + 13.0 + li * 16.0
                p.setPen(QPen(QColor(lcol), 2.0, lst))
                p.drawLine(QPointF(lx0 + 8.0, yy - 3.0), QPointF(lx0 + 26.0, yy - 3.0))
                p.setPen(QColor(pal["text"]))
                p.drawText(QPointF(lx0 + 32.0, yy + 1.0), llbl)

        # Title, zoom badge, polarization readout, and footnote
        title_font = QFont(self.font())
        title_font.setBold(True)
        p.setFont(title_font)
        p.setPen(QColor(pal["text"]))
        p.drawText(10, 17, self._title)
        p.setFont(small)
        p.setPen(QColor(pal["muted"]))
        if abs(self._zoom - 1.0) > 0.02 or abs(self._pan_x) > 1 or abs(self._pan_y) > 1:
            p.drawText(int(w - 88), 17, f"zoom {self._zoom:.2f}×")
        if self._ar_mode:
            foot = (f"Axial Ratio: 0 dB (outer, pure CP) .. 30 dB (center, linear) "
                    f"· min {gmax:.2f} dB")
        else:
            foot = self._foot_fmt.format(gmax=gmax, floor=FLOOR_DB)
            if unit != "dBi":
                foot = foot.replace("dBi", unit).replace("дБи", unit)
        p.drawText(10, int(h - 8), foot)
        if self._pol_badge:
            fm = p.fontMetrics()
            bw = fm.horizontalAdvance(self._pol_badge)
            p.setPen(QColor(pal.get("accent", "#5E9EFF")))
            p.drawText(int(w - bw - 12), int(h - 8), self._pol_badge)
        p.restore()
        p.end()

    @staticmethod
    def _point(cx: float, cy: float, r: float, angle_deg: float):
        # azimuth: 0° up (north), clockwise — MMANA azimuth convention
        a = math.radians(angle_deg)
        return cx + r * math.sin(a), cy - r * math.cos(a)

    def has_data(self) -> bool:
        """Return True when a 2D polar radiation cut is loaded."""
        return bool(self._angles and self._gain)

    def save_png(self, path: str) -> bool:
        """Render the 2D polar pattern widget to a crisp PNG file."""
        if not self.has_data():
            return False
        pm = self.grab()
        if pm.isNull():
            return False
        return bool(pm.save(str(path), "PNG"))

    def save_cut_csv(self, path: str) -> bool:
        """Export the active 2D polar cut angles and gain/AR values to CSV."""
        if not self.has_data():
            return False
        from ..io.exports import write_pattern_cut_csv

        write_pattern_cut_csv(
            self._angles,
            self._gain,
            path,
            unit=self._unit,
            title=self._title,
        )
        return True
