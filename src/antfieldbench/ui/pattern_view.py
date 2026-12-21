"""2D polar far-field pattern plot (QPainter — no VTK/PyVista).

Built from exactly the canonical ``FieldDataset`` the CLI consumes —
GUI and CLI share one pattern source, so "field visualization checks"
can pin the plotted values against the engine dataset directly.

Convention (MMANA-class): gain in dBi, normalized to the cut's maximum,
drawn on dB rings toward a fixed floor (``floor_db``); an all-NaN or
empty cut draws an explicit "no data" note instead of an empty circle.
"""
from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from .theme import DARK_PALETTE

FLOOR_DB = -30.0


class PatternPlot(QWidget):
    """Polar plot of one gain cut: (angle_deg, gain_dbi) samples."""

    def __init__(self, parent=None, *,
                 palette: dict[str, Any] | None = None) -> None:
        super().__init__(parent)
        self._pal: dict[str, Any] = palette or DARK_PALETTE
        self._angles: list[float] = []
        self._gain: list[float] = []
        self._title = "no pattern computed"
        self._none_text = "no data"
        self._foot_fmt = "normalized to {gmax:.2f} dBi, floor {floor:.0f} dB"
        self._zoom: float = 1.0
        self._zoom_target: float = 1.0
        self._pan_x: float = 0.0
        self._pan_y: float = 0.0
        self._panning = False
        self._pan_start = QPointF()
        self._zoom_timer = QTimer(self)
        self._zoom_timer.setInterval(16)
        self._zoom_timer.timeout.connect(self._step_zoom)
        self.setMinimumSize(360, 360)

    def reset_view(self) -> None:
        self._zoom = 1.0
        self._zoom_target = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._zoom_timer.stop()
        self.update()

    @property
    def zoom_factor(self) -> float:
        return self._zoom

    def _step_zoom(self) -> None:
        diff = self._zoom_target - self._zoom
        if abs(diff) < 1e-3:
            self._zoom = self._zoom_target
            self._zoom_timer.stop()
        else:
            self._zoom += diff * 0.32
        self.update()

    def wheelEvent(self, event) -> None:  # noqa: N802
        px = event.pixelDelta().y()
        ang = event.angleDelta().y()
        delta_log = (float(px) * 0.0032 if px != 0
                     else float(ang) * 0.00085)
        if delta_log == 0.0:
            return
        self._zoom_target = max(
            0.65, min(5.0, self._zoom_target * math.exp(delta_log)))
        if not self._zoom_timer.isActive():
            self._zoom_timer.start()
        event.accept()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() in (Qt.MouseButton.RightButton,
                              Qt.MouseButton.MiddleButton,
                              Qt.MouseButton.LeftButton):
            self._panning = True
            self._pan_start = event.position()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._panning:
            dp = event.position() - self._pan_start
            self._pan_start = event.position()
            self._pan_x += dp.x()
            self._pan_y += dp.y()
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._panning:
            self._panning = False
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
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
    def set_cut(self, angles_deg, gain_dbi, title: str) -> None:
        """Replace the plotted cut. ``gain_dbi`` may contain NaN (masked)."""
        self._angles = [float(a) for a in angles_deg]
        self._gain = [float(g) for g in gain_dbi]
        self._title = title
        self.update()

    def clear(self, title: str = "") -> None:
        self._angles = []
        self._gain = []
        if title:
            self._title = title
        self.update()

    def data(self) -> tuple[list[float], list[float]]:
        """The plotted values (test seam: pin against the engine dataset)."""
        return list(self._angles), list(self._gain)

    def texts(self) -> tuple[str, str, str]:
        """(title, no-data text, footnote template) — test seam for the
        i18n canvas gate (M9c)."""
        return self._title, self._none_text, self._foot_fmt

    # -- painting ------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        pal = self._pal
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(pal["plot_bg"]))

        side = min(self.width() - 68, self.height() - 92)
        cx = self.width() / 2.0 + self._pan_x
        cy = self.height() / 2.0 + 4.0 + self._pan_y
        r0 = max(side / 2.0, 24.0) * self._zoom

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

        # Ring & angle labels
        small = QFont(self.font())
        small.setPointSizeF(8.5)
        p.setFont(small)
        p.setPen(QPen(QColor(pal["muted"])))
        for deg in range(0, 360, 30):
            lx, ly = self._point(cx, cy, r0 + 14.0, deg)
            p.drawText(QPointF(lx - 11, ly + 4), f"{deg}°")
        for db in (0.0, -10.0, -20.0):
            r = r0 * (db - FLOOR_DB) / (0.0 - FLOOR_DB)
            p.drawText(QPointF(cx + 4, cy - r + 12), f"{int(db)} dB")

        finite = [g for g in self._gain if math.isfinite(g)]
        if len(finite) < 2:
            p.setFont(self.font())
            p.setPen(QColor(pal["muted"]))
            p.drawText(self.rect(), Qt.AlignCenter, self._none_text)
            p.end()
            return

        gmax = max(finite)
        # Split into contiguous finite runs so NaN gaps (e.g. below-ground
        # masked elevation samples) never draw bogus chords across the chart.
        runs: list[list[tuple[float, float, QPointF]]] = []
        cur: list[tuple[float, float, QPointF]] = []
        for ang, g in zip(self._angles, self._gain, strict=True):
            if not math.isfinite(g):
                if cur:
                    runs.append(cur)
                    cur = []
                continue
            db = max(g - gmax, FLOOR_DB)
            r = r0 * (db - FLOOR_DB) / (0.0 - FLOOR_DB)
            x, y = self._point(cx, cy, r, ang)
            cur.append((ang, g, QPointF(x, y)))
        if cur:
            runs.append(cur)

        # Only close the polygon if a single unbroken cut spans a full circle
        # (e.g. 0..355 deg azimuth cut), NOT an open 0..180 deg elevation cut.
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

        best_pt: QPointF | None = None
        best_val = -math.inf
        for run in runs:
            if len(run) < 2:
                continue
            poly = QPolygonF([pt for _, _, pt in run])
            if full_circle:
                poly.append(run[0][2])
                p.setPen(Qt.NoPen)
                p.setBrush(fill_col)
                p.drawPolygon(poly)
            else:
                # Subtle sector fill anchored at origin for open cuts
                fill_poly = QPolygonF(poly)
                fill_poly.append(QPointF(cx, cy))
                p.setPen(Qt.NoPen)
                p.setBrush(fill_col)
                p.drawPolygon(fill_poly)
            p.setBrush(Qt.NoBrush)
            p.setPen(pen)
            p.drawPolyline(poly)
            for _a, g, pt in run:
                if g > best_val:
                    best_val = g
                    best_pt = pt

        if best_pt is not None:
            p.setPen(QPen(QColor(pal["text"]), 1.4))
            p.setBrush(QColor(pal.get("smith_gold", "#FFD60A")))
            p.drawEllipse(best_pt, 4.5, 4.5)
            p.setBrush(Qt.NoBrush)

        title_font = QFont(self.font())
        title_font.setBold(True)
        p.setFont(title_font)
        p.setPen(QColor(pal["text"]))
        p.drawText(10, 17, self._title)
        p.setFont(small)
        p.setPen(QColor(pal["muted"]))
        if abs(self._zoom - 1.0) > 0.02 or abs(self._pan_x) > 1 or abs(self._pan_y) > 1:
            p.drawText(self.width() - 88, 17, f"zoom {self._zoom:.2f}×")
        p.drawText(10, self.height() - 8,
                   self._foot_fmt.format(gmax=gmax, floor=FLOOR_DB))
        p.end()

    @staticmethod
    def _point(cx: float, cy: float, r: float, angle_deg: float):
        # azimuth: 0° up (north), clockwise — MMANA azimuth convention
        a = math.radians(angle_deg)
        return cx + r * math.sin(a), cy - r * math.cos(a)
