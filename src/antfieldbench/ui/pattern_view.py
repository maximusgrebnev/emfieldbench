"""2D polar far-field pattern plot (QPainter — no VTK/PyVista).

The PRO-parity 3D viewport (PyVista + VTK + PyVistaQt, PLAN §9 decision)
is DEFERRED until those wheels are pinned and gated; until then the
GUI's field visualization is this 2D cut plot, built from exactly the
canonical ``FieldDataset`` the CLI consumes — GUI and CLI share one
pattern source, so "field visualization checks" can pin the plotted
values against the engine dataset directly.

Convention (MMANA-class): gain in dBi, normalized to the cut's maximum,
drawn on dB rings toward a fixed floor (``floor_db``); an all-NaN or
empty cut draws an explicit "no data" note instead of an empty circle.
"""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

FLOOR_DB = -30.0


class PatternPlot(QWidget):
    """Polar plot of one gain cut: (angle_deg, gain_dbi) samples."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._angles: list[float] = []
        self._gain: list[float] = []
        self._title = "no pattern computed"
        self._none_text = "no data"
        self._foot_fmt = "normalized to {gmax:.2f} dBi, floor {floor:.0f} dB"
        self.setMinimumSize(360, 360)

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

    def data(self) -> tuple[list[float], list[float]]:
        """The plotted values (test seam: pin against the engine dataset)."""
        return list(self._angles), list(self._gain)

    def texts(self) -> tuple[str, str, str]:
        """(title, no-data text, footnote template) — test seam for the
        i18n canvas gate (M9c)."""
        return self._title, self._none_text, self._foot_fmt

    # -- painting ------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        side = min(self.width(), self.height()) - 24
        cx, cy = self.width() / 2.0, self.height() / 2.0
        r0 = side / 2.0

        p.setPen(QPen(QColor(160, 160, 160)))
        for db in (0.0, -10.0, -20.0, -30.0):
            r = r0 * (db - FLOOR_DB) / (0.0 - FLOOR_DB)
            p.drawEllipse(QPointF(cx, cy), r, r)
        for deg in range(0, 360, 30):
            x, y = self._point(cx, cy, r0, deg)
            p.drawLine(QPointF(cx, cy), QPointF(x, y))

        finite = [g for g in self._gain if math.isfinite(g)]
        if len(finite) < 2:
            p.drawText(self.rect(), Qt.AlignCenter, self._none_text)
            return
        gmax = max(finite)
        pen = QPen(QColor(190, 40, 40))
        pen.setWidthF(1.8)
        p.setPen(pen)
        poly = QPolygonF()
        for ang, g in zip(self._angles, self._gain, strict=True):
            if not math.isfinite(g):
                continue
            db = max(g - gmax, FLOOR_DB)
            r = r0 * (db - FLOOR_DB) / (0.0 - FLOOR_DB)
            x, y = self._point(cx, cy, r, ang)
            poly.append(QPointF(x, y))
        poly.append(poly.at(0))
        p.drawPolyline(poly)

        p.setPen(QColor(60, 60, 60))
        p.drawText(8, 16, self._title)
        p.drawText(8, self.height() - 8,
                   self._foot_fmt.format(gmax=gmax, floor=FLOOR_DB))

    @staticmethod
    def _point(cx: float, cy: float, r: float, angle_deg: float):
        # azimuth: 0° up (north), clockwise — MMANA azimuth convention
        a = math.radians(angle_deg)
        return cx + r * math.sin(a), cy - r * math.cos(a)
