"""M9l Smith chart (QPainter — no new dependencies, same doctrine as
pattern_view): the plotted points ARE the engine sweep dataset, so
gates can pin plotted values against the solver directly.

Chart math is exact and gated: Gamma = (z - zref) / (z + zref),
normalized to the reference the workbench already uses. Passive
solutions (Re z >= 0) always land in |Gamma| <= 1; any point that
mathematically exceeds it is still drawn at its exact Gamma but
counted in the footnote — no silent clipping, no silent lying.
"""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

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
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._gammas: list[complex] = []
        self._match_gammas: list[complex] = []
        self._match_idx = -1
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
        self.setMinimumSize(360, 360)

    # -- data / text seams (test + i18n hooks) -------------------------
    def set_points(self, gammas, zref_ohm: float, title: str,
                   none_text: str, foot: str) -> None:
        self._gammas = [complex(g) for g in gammas]
        self._zref = float(zref_ohm)
        self._outside = sum(1 for g in self._gammas
                            if abs(g) > 1.0 + 1e-12)
        self._title = title
        self._none_text = none_text
        self._foot = foot
        self.update()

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

    # public scrub entry points (mouse handlers AND tests/keyboard)
    def scrub_press(self, g: complex) -> None:
        if self._cb_press is None or abs(g) > 1.0:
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

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            g = self.gamma_at(event.position().x(),
                              event.position().y())
            self.scrub_press(g)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._scrubbing:
            g = self.gamma_at(event.position().x(),
                              event.position().y())
            self.scrub_move(g)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._scrubbing and event.button() \
                == Qt.MouseButton.LeftButton:
            g = self.gamma_at(event.position().x(),
                              event.position().y())
            self.scrub_release(g)
        super().mouseReleaseEvent(event)

    def texts(self) -> tuple[str, str, str]:
        return self._title, self._none_text, self._foot

    # -- painting -------------------------------------------------------
    def _geom(self) -> tuple[float, float, float]:
        w, h = self.width(), self.height()
        r = min(w, h) / 2.0 - 24.0
        return w / 2.0, h / 2.0, max(r, 10.0)

    def _to_px(self, cx: float, cy: float, rr: float,
               g: complex) -> QPointF:
        return QPointF(cx + g.real * rr, cy - g.imag * rr)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        cx, cy, rr = self._geom()

        # grid: |Gamma| = 1 boundary
        p.setPen(QPen(QColor(120, 120, 120), 1.2))
        p.drawEllipse(QPointF(cx, cy), rr, rr)
        # constant-R circles and constant-|X| arcs, clipped to the disc
        thin = QPen(QColor(190, 190, 190), 0.7)
        for rv in R_ARCS:
            cen = complex(rv / (1.0 + rv), 0.0)
            rad = 1.0 / (1.0 + rv)
            self._draw_clipped_circle(p, thin, cx, cy, rr, cen, rad)
        for xv in X_ARCS:
            for sign in (1.0, -1.0):
                cen = complex(0.0, sign / xv)
                rad = 1.0 / xv
                self._draw_clipped_circle(p, thin, cx, cy, rr, cen, rad)

        # axis labels at the two classic points
        p.setPen(QPen(QColor(90, 90, 90)))
        p.drawText(QPointF(cx - 4, cy + rr + 16), "0")
        p.drawText(QPointF(cx + rr - 2, cy + 14), "∞")
        p.drawText(QPointF(cx - 3, cy - 10), "1")

        # the sweep trace: engine dataset, exact
        if self._gammas:
            p.setPen(QPen(QColor(20, 90, 200), 1.6))
            pts = [self._to_px(cx, cy, rr, g) for g in self._gammas]
            for a, b in zip(pts, pts[1:], strict=False):  # pairwise
                p.drawLine(a, b)
            p.setPen(QPen(QColor(200, 30, 30), 1.0))
            for pt in pts:
                p.drawLine(pt - QPointF(3, 3), pt + QPointF(3, 3))
                p.drawLine(pt - QPointF(3, -3), pt + QPointF(3, 3))
            if pts:
                p.setPen(QPen(QColor(0, 120, 0), 2.0))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(pts[0], 5, 5)      # low-f end
                p.setPen(QPen(QColor(140, 0, 140), 2.0))
                p.drawEllipse(pts[-1], 5, 5)     # high-f end
        else:
            p.setPen(QPen(QColor(160, 40, 40)))
            p.drawText(self.rect(), Qt.AlignCenter, self._none_text)

        # advisor candidate trace: dashed orange + gold design point
        if self._match_gammas:
            p.setPen(QPen(QColor(230, 120, 20), 1.6, Qt.DashLine))
            mpts = [self._to_px(cx, cy, rr, g) for g in self._match_gammas]
            for a, b in zip(mpts, mpts[1:], strict=False):  # pairwise
                p.drawLine(a, b)
            if 0 <= self._match_idx < len(mpts):
                mp = mpts[self._match_idx]
                p.setPen(QPen(QColor(200, 160, 0), 2.0))
                p.setBrush(QColor(255, 215, 0))
                p.drawEllipse(mp, 6, 6)
                p.setBrush(Qt.NoBrush)

        # target crosshair (M9n click-to-design)
        if self._target is not None:
            tp = self._to_px(cx, cy, rr, self._target)
            p.setPen(QPen(QColor(200, 30, 160), 2.0))
            p.drawLine(tp - QPointF(8, 0), tp + QPointF(8, 0))
            p.drawLine(tp - QPointF(0, 8), tp + QPointF(0, 8))
            p.drawEllipse(tp, 6, 6)

        # title + footnote
        p.setPen(QPen(QColor(30, 30, 30)))
        p.drawText(10, 16, self._title)
        if self._foot:
            p.drawText(10, self.height() - 8, self._foot)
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
