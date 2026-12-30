"""FilterBench-style curve- & obstacle-aware non-overlapping chart plate allocator.

Provides:
- ``FreeSpacePlacer``: vectorized 2D collision-free callout plate placement in
  normalized axes/canvas coordinates ``(u, v) in [0, 1]^2``. Avoids plotted
  curves, markers, legends, reference lines, previously placed plates, and
  crossed leader lines. Used by both Matplotlib (``SweepPlotCanvas``) and
  QPainter (``PatternPlot``, ``SmithPlot``) 2D charts.
- ``draw_qpainter_plate``: crisp themed rounded description plate with leader
  line for QPainter-based charts.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

__all__ = [
    "FreeSpacePlacer",
    "draw_qpainter_plate",
    "fmt_freq_mhz",
]


def fmt_freq_mhz(freq_hz: float) -> str:
    """Format frequency compactly in MHz/GHz/kHz."""
    if not math.isfinite(freq_hz) or freq_hz <= 0.0:
        return "0 Hz"
    if freq_hz >= 1e9:
        return f"{freq_hz / 1e9:.4g} GHz"
    if freq_hz >= 1e6:
        return f"{freq_hz / 1e6:.4g} MHz"
    if freq_hz >= 1e3:
        return f"{freq_hz / 1e3:.4g} kHz"
    return f"{freq_hz:.4g} Hz"


def _clip_segments_to_box(
    u0: np.ndarray,
    v0: np.ndarray,
    u1: np.ndarray,
    v1: np.ndarray,
    lo: float = -0.05,
    hi: float = 1.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Liang-Barsky clip of 2D segments against [lo, hi]^2."""
    du = u1 - u0
    dv = v1 - v0
    t0 = np.zeros_like(u0, dtype=float)
    t1 = np.ones_like(u0, dtype=float)
    valid = np.ones(len(u0), dtype=bool)
    for p, q in (
        (-du, u0 - lo),
        (du, hi - u0),
        (-dv, v0 - lo),
        (dv, hi - v0),
    ):
        par = np.abs(p) < 1e-12
        valid &= ~(par & (q < 0.0))
        safe_p = np.where(par, 1.0, p)
        r = q / safe_p
        neg = (~par) & (p < 0.0)
        pos = (~par) & (p > 0.0)
        t0 = np.where(neg, np.maximum(t0, r), t0)
        t1 = np.where(pos, np.minimum(t1, r), t1)
    valid &= t0 <= t1
    if not np.any(valid):
        empty = np.empty(0, dtype=float)
        return empty, empty, empty, empty
    idx = np.where(valid)[0]
    ta, tb = t0[idx], t1[idx]
    return (
        u0[idx] + ta * du[idx],
        v0[idx] + ta * dv[idx],
        u0[idx] + tb * du[idx],
        v0[idx] + tb * dv[idx],
    )


def _segments_intersect(
    ax: float,
    ay: float,
    bx: np.ndarray,
    by: np.ndarray,
    cx: float,
    cy: float,
    dx: float,
    dy: float,
) -> np.ndarray:
    """Vectorized proper segment intersection test between (A -> B[m]) and (C -> D)."""
    abx = bx - ax
    aby = by - ay
    cdx = dx - cx
    cdy = dy - cy
    denom = abx * cdy - aby * cdx
    acx = cx - ax
    acy = cy - ay
    safe_d = np.where(np.abs(denom) > 1e-12, denom, 1.0)
    t = (acx * cdy - acy * cdx) / safe_d
    u = (acx * aby - acy * abx) / safe_d
    return (
        (np.abs(denom) > 1e-12)
        & (t > 0.04)
        & (t < 0.96)
        & (u > 0.04)
        & (u < 0.96)
    )


class FreeSpacePlacer:
    """Curve- and obstacle-aware callout plate allocator in normalized coords (u, v).

    Places rectangular annotation plates inside curve-free pockets while
    avoiding plotted traces, legends, markers, reference lines, previously
    placed plates, and crossed leader lines.
    """

    def __init__(
        self,
        xlim: tuple[float, float],
        ylim: tuple[float, float],
        *,
        log_x: bool = False,
        ax_w_pt: float = 420.0,
        ax_h_pt: float = 200.0,
    ) -> None:
        self.x0 = float(xlim[0])
        self.x1 = float(xlim[1])
        self.y0 = float(ylim[0])
        self.y1 = float(ylim[1])
        self.log_x = bool(log_x and self.x0 > 0.0 and self.x1 > self.x0)
        if self.log_x:
            self._lx0 = math.log10(self.x0)
            self._lx_span = max(1e-12, math.log10(self.x1) - self._lx0)
        else:
            self._lx0 = 0.0
            self._lx_span = 1.0
        self._x_span = max(1e-12, self.x1 - self.x0)
        self._y_span = max(1e-12, self.y1 - self.y0)
        self.ax_w_pt = max(140.0, float(ax_w_pt))
        self.ax_h_pt = max(60.0, float(ax_h_pt))
        self._curve_u: list[np.ndarray] = []
        self._curve_v: list[np.ndarray] = []
        self._curve_w: list[np.ndarray] = []
        self._cu_all: np.ndarray | None = None
        self._cv_all: np.ndarray | None = None
        self._cw_all: np.ndarray | None = None
        self._dirty: bool = False
        self.occupied: list[tuple[float, float, float, float]] = []
        self.markers: list[tuple[float, float]] = []
        self.vlines: list[float] = []
        self.hlines: list[float] = []
        self.leaders: list[tuple[float, float, float, float]] = []

    def to_uv(self, x: float, y: float) -> tuple[float, float]:
        if self.log_x and x > 0.0:
            u = (math.log10(float(x)) - self._lx0) / self._lx_span
        else:
            u = (float(x) - self.x0) / self._x_span
        v = (float(y) - self.y0) / self._y_span
        return u, v

    def add_curve(self, x: Any, y: Any, *, weight: float = 1.0) -> None:
        """Register a plotted curve, clipping and subdividing visible segments."""
        if x is None or y is None:
            return
        xa = np.asarray(x, dtype=float)
        ya = np.asarray(y, dtype=float)
        n = min(xa.size, ya.size)
        if n == 0:
            return
        xa, ya = xa[:n], ya[:n]
        fin = np.isfinite(xa) & np.isfinite(ya)
        if self.log_x:
            fin &= xa > 0.0
        if not np.any(fin):
            return
        u = np.full(n, np.nan, dtype=float)
        v = np.full(n, np.nan, dtype=float)
        if self.log_x:
            u[fin] = (np.log10(xa[fin]) - self._lx0) / self._lx_span
        else:
            u[fin] = (xa[fin] - self.x0) / self._x_span
        v[fin] = (ya[fin] - self.y0) / self._y_span

        if n == 1:
            if -0.05 <= u[0] <= 1.05 and -0.05 <= v[0] <= 1.05:
                self._curve_u.append(u[:1].copy())
                self._curve_v.append(v[:1].copy())
                self._curve_w.append(np.full(1, float(weight), dtype=float))
                self._dirty = True
            return

        seg_ok = fin[:-1] & fin[1:]
        if not np.any(seg_ok):
            return
        au, av, bu, bv = _clip_segments_to_box(
            u[:-1][seg_ok], v[:-1][seg_ok], u[1:][seg_ok], v[1:][seg_ok]
        )
        if au.size == 0:
            return

        seg_len = np.hypot(bu - au, bv - av)
        stride = max(1, au.size // 320)
        keep_idx = np.zeros(au.size, dtype=bool)
        keep_idx[::stride] = True
        keep_idx[-1] = True
        steep = seg_len > 0.016
        keep_idx |= steep

        pts_u: list[np.ndarray] = [au[keep_idx], bu[keep_idx]]
        pts_v: list[np.ndarray] = [av[keep_idx], bv[keep_idx]]

        steep_ids = np.where(steep)[0]
        if steep_ids.size:
            sub_u: list[np.ndarray] = []
            sub_v: list[np.ndarray] = []
            for idx in steep_ids:
                k = min(28, int(math.ceil(float(seg_len[idx]) / 0.014)))
                if k > 1:
                    ts = np.linspace(0.0, 1.0, k + 1, dtype=float)[1:-1]
                    sub_u.append(au[idx] + ts * (bu[idx] - au[idx]))
                    sub_v.append(av[idx] + ts * (bv[idx] - av[idx]))
            if sub_u:
                pts_u.append(np.concatenate(sub_u))
                pts_v.append(np.concatenate(sub_v))

        cu = np.concatenate(pts_u)
        cv = np.concatenate(pts_v)
        self._curve_u.append(cu)
        self._curve_v.append(cv)
        self._curve_w.append(np.full(cu.size, float(weight), dtype=float))
        self._dirty = True

    def add_marker(self, x: float, y: float) -> None:
        if math.isfinite(x) and math.isfinite(y) and (not self.log_x or x > 0.0):
            self.markers.append(self.to_uv(x, y))

    def add_vline(self, x: float) -> None:
        if math.isfinite(x) and (not self.log_x or x > 0.0):
            u, _ = self.to_uv(x, self.y0)
            if -0.02 <= u <= 1.02:
                self.vlines.append(u)

    def add_hline(self, y: float) -> None:
        if math.isfinite(y):
            _, v = self.to_uv(
                self.x0 if not self.log_x else max(self.x0, 1e-12), y
            )
            if -0.02 <= v <= 1.02:
                self.hlines.append(v)

    def reserve_rect(self, u0: float, v0: float, u1: float, v1: float) -> None:
        self.occupied.append(
            (min(u0, u1), min(v0, v1), max(u0, u1), max(v0, v1))
        )

    def estimate_box_uv(
        self, text: str, fontsize: float = 7.8
    ) -> tuple[float, float]:
        lines = str(text or "").splitlines() or [""]
        max_ch = max(len(ln) for ln in lines)
        n_ln = len(lines)
        box_w_pt = max_ch * (fontsize * 0.64) + 2.0 * (fontsize * 0.42 + 2.5)
        box_h_pt = n_ln * (fontsize * 1.28) + 2.0 * (fontsize * 0.30 + 1.5)
        bw = min(0.84, box_w_pt / self.ax_w_pt)
        bh = min(0.62, box_h_pt / self.ax_h_pt)
        return bw, bh

    def reserve_legend(
        self, loc: str, labels: list[str], fontsize: float = 8.0
    ) -> None:
        if not labels:
            return
        max_ch = max(len(str(lb)) for lb in labels)
        leg_w_pt = 28.0 + max_ch * (fontsize * 0.58) + 16.0
        leg_h_pt = len(labels) * (fontsize * 1.48) + 14.0
        lw = min(0.46, leg_w_pt / self.ax_w_pt)
        lh = min(0.55, leg_h_pt / self.ax_h_pt)
        px, py = 0.018, 0.022
        if loc == "lower left":
            self.reserve_rect(px, py, px + lw, py + lh)
        elif loc == "lower right":
            self.reserve_rect(1.0 - px - lw, py, 1.0 - px, py + lh)
        elif loc == "upper right":
            self.reserve_rect(1.0 - px - lw, 1.0 - py - lh, 1.0 - px, 1.0 - py)
        elif loc == "upper left":
            self.reserve_rect(px, 1.0 - py - lh, px + lw, 1.0 - py)

    def _sync_curves(self) -> None:
        if not self._dirty:
            return
        if self._curve_u:
            self._cu_all = np.concatenate(self._curve_u)
            self._cv_all = np.concatenate(self._curve_v)
            self._cw_all = np.concatenate(self._curve_w)
        else:
            self._cu_all = self._cv_all = self._cw_all = None
        self._dirty = False

    def reset_placements(self, *, ax_w_pt: float, ax_h_pt: float) -> None:
        self.ax_w_pt = max(120.0, float(ax_w_pt))
        self.ax_h_pt = max(54.0, float(ax_h_pt))
        self.occupied.clear()
        self.leaders.clear()

    def allocate(
        self,
        x: float,
        y: float,
        text: str,
        *,
        fontsize: float = 7.8,
        prefer_dx: float = 0.0,
        prefer_dy: float = 0.0,
        u_bounds: tuple[float, float] = (0.018, 0.982),
        v_bounds: tuple[float, float] = (0.04, 0.96),
        coord_mode: str = "axes_fraction",
    ) -> tuple[tuple[float, float], str]:
        """Choose a collision-free plate center for ``(x, y)`` and register its
        box & leader."""
        self._sync_curves()
        u_a, v_a = self.to_uv(x, y)
        bw, bh = self.estimate_box_uv(text, fontsize=fontsize)
        hx, hy = bw * 0.5, bh * 0.5

        u_lo = max(0.012, float(u_bounds[0])) + hx
        u_hi = min(0.988, float(u_bounds[1])) - hx
        v_lo = max(0.028, float(v_bounds[0])) + hy
        v_hi = min(0.972, float(v_bounds[1])) - hy
        if u_lo > u_hi:
            u_mid = max(
                hx + 0.01,
                min(1.0 - hx - 0.01, 0.5 * (u_bounds[0] + u_bounds[1])),
            )
            u_lo = u_hi = u_mid
        if v_lo > v_hi:
            v_mid = max(
                hy + 0.02,
                min(1.0 - hy - 0.02, 0.5 * (v_bounds[0] + v_bounds[1])),
            )
            v_lo = v_hi = v_mid

        # 1. Concentric rings around anchor using ray-to-box-border clearance
        angles = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
        ca, sa = np.cos(angles), np.sin(angles)
        t_box = np.minimum(
            hx / np.maximum(np.abs(ca), 1e-6),
            hy / np.maximum(np.abs(sa), 1e-6),
        )
        min_gap = max(8.0 / self.ax_w_pt, 8.0 / self.ax_h_pt, 0.024)
        extras = (
            min_gap,
            min_gap + 0.045,
            min_gap + 0.105,
            min_gap + 0.18,
            min_gap + 0.27,
            min_gap + 0.38,
        )
        cand_u_list: list[np.ndarray] = []
        cand_v_list: list[np.ndarray] = []
        for ex in extras:
            r = t_box + ex
            cand_u_list.append(u_a + ca * r)
            cand_v_list.append(v_a + sa * r)

        # 2. Full-region grid (13 x 11) so narrow/tall pockets are never skipped
        gx = np.linspace(u_lo, u_hi, 13)
        gy = np.linspace(v_lo, v_hi, 11)
        gu, gv = np.meshgrid(gx, gy)
        cand_u_list.append(gu.ravel())
        cand_v_list.append(gv.ravel())

        u_arr = np.clip(np.concatenate(cand_u_list), u_lo, u_hi)
        v_arr = np.clip(np.concatenate(cand_v_list), v_lo, v_hi)

        cost = np.zeros(u_arr.size, dtype=float)
        pad_u = 3.5 / self.ax_w_pt
        pad_v = 3.0 / self.ax_h_pt
        box_pad_u = 5.5 / self.ax_w_pt
        box_pad_v = 4.8 / self.ax_h_pt

        # Tier 1 (Hard Veto): Overlap with legends & previously placed plates
        for ou0, ov0, ou1, ov1 in self.occupied:
            ov_u = np.maximum(
                0.0,
                np.minimum(u_arr + hx + box_pad_u, ou1)
                - np.maximum(u_arr - hx - box_pad_u, ou0),
            )
            ov_v = np.maximum(
                0.0,
                np.minimum(v_arr + hy + box_pad_v, ov1)
                - np.maximum(v_arr - hy - box_pad_v, ov0),
            )
            hit = (ov_u > 0.0) & (ov_v > 0.0)
            cost += np.where(hit, 20000.0 + 80000.0 * ov_u * ov_v, 0.0)

        # Tier 2: Overlap with markers (including own anchor dot)
        m_pad_u = 7.5 / self.ax_w_pt
        m_pad_v = 7.5 / self.ax_h_pt
        for mu, mv in (*self.markers, (u_a, v_a)):
            m_hit = (
                (np.abs(u_arr - mu) < hx + m_pad_u)
                & (np.abs(v_arr - mv) < hy + m_pad_v)
            )
            cost += np.where(m_hit, 8000.0, 0.0)

        # Tier 3: Curve collision
        cu, cv, cw = self._cu_all, self._cv_all, self._cw_all
        if cu is not None and cu.size:
            dx_box = np.maximum(
                0.0, np.abs(u_arr[:, None] - cu[None, :]) - (hx + pad_u)
            )
            dy_box = np.maximum(
                0.0, np.abs(v_arr[:, None] - cv[None, :]) - (hy + pad_v)
            )
            inside = (dx_box == 0.0) & (dy_box == 0.0)
            strong_mask = cw >= 0.5
            if np.any(strong_mask):
                strong_w = np.sum(
                    inside[:, strong_mask] * cw[None, strong_mask], axis=1
                )
                strong_hit = strong_w > 0.0
                cost += np.where(
                    strong_hit,
                    1200.0 + 2800.0 * np.minimum(1.0, strong_w / 10.0),
                    0.0,
                )
                dist_pt = np.hypot(
                    dx_box[:, strong_mask] * self.ax_w_pt,
                    dy_box[:, strong_mask] * self.ax_h_pt,
                )
                min_dist_pt = np.min(dist_pt, axis=1)
                cost -= 0.65 * np.minimum(min_dist_pt, 10.0)
            light_mask = ~strong_mask
            if np.any(light_mask):
                light_w = np.sum(
                    inside[:, light_mask] * cw[None, light_mask], axis=1
                )
                cost += np.where(
                    light_w > 0.0,
                    140.0 + 220.0 * np.minimum(1.0, light_w / 6.0),
                    0.0,
                )

        # Tier 4: Reference vertical & horizontal lines
        v_pad = 3.5 / self.ax_w_pt
        for vu in self.vlines:
            cost += np.where(np.abs(u_arr - vu) < hx + v_pad, 85.0, 0.0)
        h_pad = 3.0 / self.ax_h_pt
        for hv in self.hlines:
            cost += np.where(np.abs(v_arr - hv) < hy + h_pad, 20.0, 0.0)

        # Tier 5: Leader-line cleanliness (avoid crossing leaders / plates)
        u_edge = np.clip(u_a, u_arr - hx, u_arr + hx)
        v_edge = np.clip(v_a, v_arr - hy, v_arr + hy)
        for lu0, lv0, lu1, lv1 in self.leaders:
            cost += np.where(
                _segments_intersect(u_a, v_a, u_arr, v_arr, lu0, lv0, lu1, lv1),
                650.0,
                0.0,
            )
        ts_lead = np.linspace(0.14, 0.86, 6, dtype=float)
        lu_pts = u_a + (u_edge - u_a)[:, None] * ts_lead[None, :]
        lv_pts = v_a + (v_edge - v_a)[:, None] * ts_lead[None, :]
        for ou0, ov0, ou1, ov1 in self.occupied:
            l_in = (
                (lu_pts >= ou0)
                & (lu_pts <= ou1)
                & (lv_pts >= ov0)
                & (lv_pts <= ov1)
            )
            cost += np.where(np.any(l_in, axis=1), 900.0, 0.0)

        # Tier 6: Distance from anchor + directional preference
        du = u_arr - u_a
        dv = v_arr - v_a
        dist = np.hypot(du, dv)
        cost += 125.0 * dist + 140.0 * (du * du + dv * dv)
        if prefer_dx != 0.0 or prefer_dy != 0.0:
            inv_d = 1.0 / np.maximum(dist, 1e-6)
            cost -= 8.0 * (prefer_dx * du * inv_d + prefer_dy * dv * inv_d)

        best = int(np.argmin(cost))
        u_c = float(u_arr[best])
        v_c = float(v_arr[best])
        self.reserve_rect(u_c - hx, v_c - hy, u_c + hx, v_c + hy)
        self.leaders.append((u_a, v_a, u_c, v_c))

        if coord_mode == "offset_points":
            dx_pt = (u_c - u_a) * self.ax_w_pt
            dy_pt = (v_c - v_a) * self.ax_h_pt
            return (dx_pt, dy_pt), "offset points"
        return (u_c, v_c), "axes fraction"


def draw_qpainter_plate(
    p,
    anchor_pt,
    center_pt,
    text: str,
    *,
    border_color,
    bg_color,
    text_color,
    font,
    draw_leader: bool = True,
    alpha: int = 232,
    instrument_mode: bool = False,
):
    """Draw a FilterBench-style rounded callout plate (or sharp sodium HUD box) with leader."""
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QFontMetricsF, QPen

    p.save()
    p.setFont(font)
    fm = QFontMetricsF(font)
    lines = str(text).splitlines() or [""]
    tw = max(fm.horizontalAdvance(ln) for ln in lines)
    lh = fm.height()
    th = lh * len(lines)
    pad_x, pad_y = 6.5, 4.0
    bw = tw + 2.0 * pad_x
    bh = th + 2.0 * pad_y
    rect = QRectF(
        center_pt.x() - 0.5 * bw,
        center_pt.y() - 0.5 * bh,
        bw,
        bh,
    )

    bcol = QColor(border_color)
    if draw_leader:
        # Connect anchor to nearest point on the plate rectangle edge
        ex = max(rect.left(), min(anchor_pt.x(), rect.right()))
        ey = max(rect.top(), min(anchor_pt.y(), rect.bottom()))
        lcol = QColor(bcol)
        lcol.setAlpha(220 if instrument_mode else 195)
        p.setPen(QPen(lcol, 1.1 if instrument_mode else 1.05))
        if instrument_mode:
            elbow = QPointF(ex, anchor_pt.y())
            p.drawLine(anchor_pt, elbow)
            p.drawLine(elbow, QPointF(ex, ey))
        else:
            p.drawLine(anchor_pt, QPointF(ex, ey))

    bg = QColor("#0B0601" if instrument_mode else bg_color)
    bg.setAlpha(244 if instrument_mode else alpha)
    p.setBrush(bg)
    p.setPen(QPen(bcol, 1.15 if instrument_mode else 1.1))
    if instrument_mode:
        p.drawRect(rect)
    else:
        p.drawRoundedRect(rect, 5.0, 5.0)

    p.setPen(QPen(QColor(text_color)))
    y_cur = rect.top() + pad_y
    for ln in lines:
        p.drawText(
            QRectF(rect.left() + pad_x, y_cur, tw + 2.0, lh),
            Qt.AlignLeft | Qt.AlignVCenter,
            ln,
        )
        y_cur += lh
    p.restore()
    return rect
