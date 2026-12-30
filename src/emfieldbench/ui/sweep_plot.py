"""Theme-aware embedded frequency-sweep plot (R, jX, and SWR vs frequency).

Plots directly from the engine's ``SweepDataset`` so GUI charts and CLI
sweeps share a single source of truth.

Interactive FilterBench-inspired features:
- Smooth 4-way pixel-exact panning (left / right / top / bottom) across both
  Impedance (R + twin jX) and SWR subplots and arrow-key pan (double-click /
  R / 0 resets); wheel zoom is intentionally disabled to avoid accidental
  over-zooming on dual-axis impedance/SWR plots.
- Curve- & obstacle-aware non-overlapping description plates (``FreeSpacePlacer``)
  for resonance (jX = 0), min SWR, 2:1 SWR bandwidth edges, and user-pinned
  points along the lines, auto-relayed on resize / pan.
- Synchronized interactive on-chart hover crosshair + snapped dots on R, jX,
  and SWR simultaneously + floating readout callout.
- Click-to-pin/unpin selected frequency points directly on the sweep lines.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget

from ..analysis.band_strip import BANDS, BandOverlap, interpolate_sweep_readout, overlaps
from .chart_plates import FreeSpacePlacer
from .theme import DARK_PALETTE


def _linear_crossings(
    xs: np.ndarray, ys: np.ndarray, level: float
) -> list[float]:
    """Find linearly interpolated x positions where ``ys`` crosses ``level``."""
    out: list[float] = []
    for i in range(len(xs) - 1):
        y0, y1 = float(ys[i]), float(ys[i + 1])
        if not (math.isfinite(y0) and math.isfinite(y1)):
            continue
        d0, d1 = y0 - level, y1 - level
        if d0 == 0.0:
            out.append(float(xs[i]))
        elif d0 * d1 < 0.0:
            frac = -d0 / (d1 - d0)
            out.append(float(xs[i] + frac * (xs[i + 1] - xs[i])))
    return out


class SweepPlotCanvas(QWidget):
    """Embedded dual-panel impedance (R / jX) and SWR vs frequency plot."""

    pins_changed = Signal(int)
    hover_readout_changed = Signal(object)

    def __init__(self, parent: QWidget | None = None, *,
                 palette: dict[str, Any] | None = None,
                 lang: str = "en") -> None:
        super().__init__(parent)
        self._pal: dict[str, Any] = palette or DARK_PALETTE
        self._lang = lang
        self._ds = None
        self._baseline_ds = None
        self._compare_ds = None
        self._vna_ts = None
        self._math_trace: dict[str, Any] | None = None
        self._limit_rules: list[dict[str, Any]] = []
        self._show_band_strip = True
        self._band_overlaps: list[BandOverlap] = []
        self._trace_vis: dict[str, bool] = {
            "unmatched": True,
            "mask": True,
            "matched": True,
            "reference": True,
        }
        self._ga_dbi = np.empty(0, dtype=float)
        self._fig = Figure(figsize=(5.4, 4.2), dpi=100)
        self._canvas = FigureCanvasQTAgg(self._fig)
        self._ax_z = None
        self._ax_x = None
        self._ax_s = None
        self._orig_xlim = None
        self._orig_ylim_z = None
        self._orig_ylim_x = None
        self._orig_ylim_s = None
        self._user_xlim = None
        self._user_ylim_z = None
        self._user_ylim_x = None
        self._user_ylim_s = None
        self._pan_state: dict[str, Any] | None = None
        self._f_mhz = np.empty(0, dtype=float)
        self._r_ohm = np.empty(0, dtype=float)
        self._x_ohm = np.empty(0, dtype=float)
        self._swr = np.empty(0, dtype=float)
        self._pinned_indices: list[int] = []
        self._plate_groups: list[dict[str, Any]] = []
        self._tracker: dict[str, Any] | None = None
        self._canvas.mpl_connect("button_press_event", self._on_press)
        self._canvas.mpl_connect("motion_notify_event", self._on_motion)
        self._canvas.mpl_connect("button_release_event", self._on_release)
        self._canvas.mpl_connect("axes_leave_event", self._on_leave)
        self._canvas.mpl_connect("figure_leave_event", self._on_leave)
        self._canvas.mpl_connect("resize_event", self._on_resize)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self._canvas)
        from .controls import install_rounded_viewport

        self._rounded_vp = install_rounded_viewport(self._canvas, palette=self._pal)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setMinimumSize(360, 320)
        self._redraw()

    def reset_view(self) -> None:
        self._user_xlim = None
        self._user_ylim_z = None
        self._user_ylim_x = None
        self._user_ylim_s = None
        if self._ax_z is not None and self._orig_xlim is not None:
            self._ax_z.set_xlim(*self._orig_xlim)
            if self._orig_ylim_z is not None:
                self._ax_z.set_ylim(*self._orig_ylim_z)
        if self._ax_x is not None and self._orig_ylim_x is not None:
            self._ax_x.set_ylim(*self._orig_ylim_x)
        if self._ax_s is not None and self._orig_ylim_s is not None:
            self._ax_s.set_ylim(*self._orig_ylim_s)
        self._relayout_plates(force=True)
        self._canvas.draw_idle()

    def reset_saved_view(self) -> None:
        """Clear persisted zoom/pan limits (called on new project/preset load)."""
        self._user_xlim = None
        self._user_ylim_z = None
        self._user_ylim_x = None
        self._user_ylim_s = None
        self._pinned_indices.clear()
        self.pins_changed.emit(0)

    def set_compare_sweep(self, ds) -> None:
        """Pin/clear a dashed reference SweepDataset (AFB-01 compare overlay)."""
        self._compare_ds = ds
        self._redraw()

    def set_vna_overlay(self, ts) -> None:
        """Set or clear a measured Touchstone1Port overlay (AFB-09)."""
        self._vna_ts = ts
        self._redraw()

    def set_trace_math_curve(
        self,
        freqs_mhz: np.ndarray | None,
        values: np.ndarray | None,
        *,
        label: str = "",
        unit: str = "",
    ) -> None:
        """Overlay or clear a Trace Math result curve on the SWR panel (AFB-09)."""
        if freqs_mhz is None or values is None or len(freqs_mhz) == 0:
            self._math_trace = None
        else:
            self._math_trace = {
                "f_mhz": np.asarray(freqs_mhz, dtype=float),
                "values": np.asarray(values, dtype=float),
                "label": str(label),
                "unit": str(unit),
            }
        self._redraw()

    def set_baseline_sweep(self, ds) -> None:
        """Set optional unmatched baseline SweepDataset (e.g. when feedline active)."""
        self._baseline_ds = ds
        self._redraw()

    def set_band_strip_visible(self, visible: bool) -> None:
        """Show/hide top amateur/ISM band ribbon on the Sweep X-axis (AFB-08)."""
        self._show_band_strip = bool(visible)
        self._redraw()

    def set_trace_visibility(self, vis: dict[str, bool]) -> None:
        """Update per-trace visibility toggles from the REW legend strip (AFB-08)."""
        for k in ("unmatched", "mask", "matched", "reference"):
            if k in vis:
                self._trace_vis[k] = bool(vis[k])
        self._redraw()

    def visible_band_overlaps(self) -> list[BandOverlap]:
        """Return currently rendered overlapping amateur/ISM bands."""
        return list(self._band_overlaps)

    def design_readout_text(self) -> str:
        """Format design-frequency summary for the legend strip idle state."""
        if self._ds is None or self._f_mhz.size == 0:
            return "—"
        f_des = float(getattr(self._ds, "design_freq_hz", 0.0)) / 1e6
        if f_des <= 0.0 or f_des < float(self._f_mhz[0]) or f_des > float(self._f_mhz[-1]):
            idx = int(self._f_mhz.size // 2)
            f_des = float(self._f_mhz[idx])
        ga = self._ga_dbi if self._ga_dbi.size == self._f_mhz.size else None
        ro = interpolate_sweep_readout(
            self._f_mhz, self._r_ohm, self._x_ohm, self._swr, f_des, gain_dbi=ga
        )
        if ro is None:
            return "—"
        txt = (
            f"{ro['freq_mhz']:.3f} MHz | SWR: {ro['swr']:.2f} | "
            f"R: {ro['r_ohm']:.1f} Ω | X: {ro['x_ohm']:+.1f} Ω"
        )
        if "gain_dbi" in ro:
            txt += f" | Ga: {ro['gain_dbi']:.2f} dBi"
        return txt

    def set_limits(self, rules: list[dict[str, Any]] | None) -> None:
        """Set AFB-02 pass/fail limit rules (shaded violation zones on Sweep)."""
        self._limit_rules = [dict(r) for r in (rules or [])]
        self._redraw()

    def clear_pins(self) -> None:
        if self._pinned_indices:
            self._pinned_indices.clear()
            self._redraw()
            self.pins_changed.emit(0)

    @property
    def pinned_indices(self) -> list[int]:
        return list(self._pinned_indices)

    def current_xlim(self) -> tuple[float, float] | None:
        if self._ax_z is not None:
            return tuple(float(v) for v in self._ax_z.get_xlim())
        return self._user_xlim

    def current_ylim_z(self) -> tuple[float, float] | None:
        if self._ax_z is not None:
            return tuple(float(v) for v in self._ax_z.get_ylim())
        return self._user_ylim_z

    def current_ylim_s(self) -> tuple[float, float] | None:
        if self._ax_s is not None:
            return tuple(float(v) for v in self._ax_s.get_ylim())
        return self._user_ylim_s

    def _capture_user_view(self) -> None:
        if self._ax_z is not None:
            self._user_xlim = tuple(float(v) for v in self._ax_z.get_xlim())
            self._user_ylim_z = tuple(float(v) for v in self._ax_z.get_ylim())
        if self._ax_x is not None:
            self._user_ylim_x = tuple(float(v) for v in self._ax_x.get_ylim())
        if self._ax_s is not None:
            self._user_ylim_s = tuple(float(v) for v in self._ax_s.get_ylim())

    def _axes_size_pt(self, ax) -> tuple[float, float]:
        fig_w_in, fig_h_in = self._fig.get_size_inches()
        pos = ax.get_position()
        w_pt = max(140.0, float(pos.width) * float(fig_w_in) * 72.0)
        h_pt = max(60.0, float(pos.height) * float(fig_h_in) * 72.0)
        return w_pt, h_pt

    def _relayout_plates(self, *, force: bool = False) -> None:
        """Re-allocate description plates using live xlim/ylim & axes size."""
        if not self._plate_groups:
            return
        for grp in self._plate_groups:
            ax = grp["ax"]
            if ax not in self._fig.axes:
                continue
            w_pt, h_pt = self._axes_size_pt(ax)
            xlim = tuple(float(v) for v in ax.get_xlim())
            ylim = tuple(float(v) for v in ax.get_ylim())
            if (not force
                    and grp.get("last_lim") == (xlim, ylim)
                    and abs(w_pt - grp.get("last_w", 0.0)) < 4.0
                    and abs(h_pt - grp.get("last_h", 0.0)) < 4.0):
                continue
            placer = FreeSpacePlacer(xlim, ylim, ax_w_pt=w_pt, ax_h_pt=h_pt)
            for cx, cy, cw in grp["curves"]:
                placer.add_curve(cx, cy, weight=cw)
            for hl in grp.get("hlines", ()):
                placer.add_hline(hl)
            if grp.get("legend_loc"):
                placer.reserve_legend(
                    grp["legend_loc"], grp.get("legend_labels", []))
            for _ann, px, py, _txt in grp["items"]:
                if xlim[0] <= px <= xlim[1] and ylim[0] <= py <= ylim[1]:
                    placer.add_marker(px, py)
            for ann, px, py, txt in grp["items"]:
                in_view = (xlim[0] <= px <= xlim[1] and ylim[0] <= py <= ylim[1])
                ann.set_visible(in_view)
                if not in_view:
                    continue
                xy_t, tc_t = placer.allocate(
                    px, py, txt, fontsize=7.6,
                    u_bounds=(0.02, 0.98), v_bounds=(0.06, 0.94),
                )
                ann.xyann = xy_t
                if ann.anncoords != tc_t:
                    ann.anncoords = tc_t
            grp["last_lim"] = (xlim, ylim)
            grp["last_w"] = w_pt
            grp["last_h"] = h_pt
            grp["occupied"] = list(placer.occupied)

    def _on_resize(self, _event) -> None:
        self._relayout_plates(force=False)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if self._ax_z is None or self._ax_s is None:
            super().keyPressEvent(event)
            return
        key = event.key()
        x0, x1 = self._ax_z.get_xlim()
        dx = 0.08 * (x1 - x0)
        yz0, yz1 = self._ax_z.get_ylim()
        dyz = 0.08 * (yz1 - yz0)
        yx0, yx1 = (self._ax_x.get_ylim()
                    if self._ax_x is not None else (0.0, 1.0))
        dyx = 0.08 * (yx1 - yx0)
        ys0, ys1 = self._ax_s.get_ylim()
        dys = 0.08 * (ys1 - ys0)
        if key == Qt.Key.Key_Left:
            self._ax_z.set_xlim(x0 - dx, x1 - dx)
        elif key == Qt.Key.Key_Right:
            self._ax_z.set_xlim(x0 + dx, x1 + dx)
        elif key == Qt.Key.Key_Up:
            self._ax_z.set_ylim(yz0 + dyz, yz1 + dyz)
            if self._ax_x is not None:
                self._ax_x.set_ylim(yx0 + dyx, yx1 + dyx)
            self._ax_s.set_ylim(ys0 + dys, ys1 + dys)
        elif key == Qt.Key.Key_Down:
            self._ax_z.set_ylim(yz0 - dyz, yz1 - dyz)
            if self._ax_x is not None:
                self._ax_x.set_ylim(yx0 - dyx, yx1 - dyx)
            self._ax_s.set_ylim(ys0 - dys, ys1 - dys)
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
        self._capture_user_view()
        self._relayout_plates(force=True)
        self._canvas.draw_idle()
        event.accept()

    def _on_scroll(self, _event) -> None:
        """Scroll-wheel zoom is intentionally disabled on the Sweep chart."""
        return

    def _hide_tracker(self) -> None:
        tr = self._tracker
        if not tr:
            return
        changed = False
        for art in tr["artists"]:
            if art is not None and art.get_visible():
                art.set_visible(False)
                changed = True
        if changed:
            self._canvas.draw_idle()
            self.hover_readout_changed.emit(None)

    def _on_leave(self, _event) -> None:
        self._hide_tracker()

    def update_tracker_at(self, ax, xdata: float) -> str | None:
        """Linearly interpolate synchronized vertical crosshair & readout at ``xdata``."""
        tr = self._tracker
        if tr is None or self._f_mhz.size == 0 or not math.isfinite(xdata):
            self._hide_tracker()
            return None
        ga = self._ga_dbi if self._ga_dbi.size == self._f_mhz.size else None
        ro = interpolate_sweep_readout(
            self._f_mhz, self._r_ohm, self._x_ohm, self._swr, float(xdata), gain_dbi=ga
        )
        if ro is None:
            self._hide_tracker()
            return None
        fx = float(ro["freq_mhz"])
        rv = float(ro["r_ohm"])
        xv = float(ro["x_ohm"])
        sv = float(ro["swr"])
        zref = float(self._ds.zref_ohm) if self._ds is not None else 50.0
        g_mag = abs((complex(rv, xv) - zref) / (complex(rv, xv) + zref))
        rl_db = 20.0 * math.log10(max(g_mag, 1e-12))

        tr["vline_z"].set_xdata([fx, fx])
        tr["vline_z"].set_visible(True)
        tr["vline_s"].set_xdata([fx, fx])
        tr["vline_s"].set_visible(True)
        tr["dot_r"].set_data([fx], [rv])
        tr["dot_r"].set_visible(True)
        tr["dot_x"].set_data([fx], [xv])
        tr["dot_x"].set_visible(True)

        swr_y = min(sv, tr["swr_cap"]) if math.isfinite(sv) else float("nan")
        if math.isfinite(swr_y):
            tr["dot_s"].set_data([fx], [swr_y])
            tr["dot_s"].set_visible(True)
        else:
            tr["dot_s"].set_visible(False)

        # Coloured axis coordinate pills (AFB-08 §3.1)
        x_pill = tr.get("x_pill")
        if x_pill is not None:
            x_pill.set_position((fx, 0.0))
            x_pill.set_text(f"{fx:.3f} MHz")
            x_pill.set_visible(True)
        y_pill_z = tr.get("y_pill_z")
        if y_pill_z is not None:
            y_pill_z.set_position((0.0, rv))
            y_pill_z.set_text(f"{rv:.1f} Ω")
            y_pill_z.set_visible(True)
        y_pill_s = tr.get("y_pill_s")
        if y_pill_s is not None and math.isfinite(swr_y):
            y_pill_s.set_position((0.0, swr_y))
            y_pill_s.set_text(f"{sv:.2f}")
            y_pill_s.set_visible(True)

        txt = (
            f"f = {fx:.4g} MHz\n"
            f"Z = {rv:.1f}{xv:+.1f}j Ω\n"
            f"SWR = {sv:.2f}  (RL {rl_db:.1f} dB)"
        )
        # Show callout in whichever panel the cursor is inside
        in_swr = (ax is self._ax_s)
        c_show = tr["callout_s"] if in_swr else tr["callout_z"]
        c_hide = tr["callout_z"] if in_swr else tr["callout_s"]
        c_hide.set_visible(False)
        target_ax = self._ax_s if in_swr else self._ax_z
        anchor_y = swr_y if (in_swr and math.isfinite(swr_y)) else rv
        x0, x1 = target_ax.get_xlim()
        y0, y1 = target_ax.get_ylim()
        xf = (fx - x0) / max(x1 - x0, 1e-12)
        yf = (anchor_y - y0) / max(y1 - y0, 1e-12)
        occ: list[tuple[float, float, float, float]] = []
        for grp in self._plate_groups:
            if grp["ax"] is target_ax:
                occ = grp.get("occupied", [])
                break
        bw_u, bh_v = 0.28, 0.28
        best_q = None
        best_score = float("inf")
        for dx, dy, ha, va in (
            (14, 14, "left", "bottom"),
            (-14, 14, "right", "bottom"),
            (14, -14, "left", "top"),
            (-14, -14, "right", "top"),
        ):
            u0 = xf + 0.02 if dx > 0 else xf - 0.02 - bw_u
            u1 = u0 + bw_u
            v0 = yf + 0.04 if dy > 0 else yf - 0.04 - bh_v
            v1 = v0 + bh_v
            score = 0.0
            if u0 < 0.01 or u1 > 0.99:
                score += 50.0
            if v0 < 0.02 or v1 > 0.98:
                score += 50.0
            for ou0, ov0, ou1, ov1 in occ:
                if min(u1, ou1) > max(u0, ou0) and min(v1, ov1) > max(v0, ov0):
                    score += 20.0
            if score < best_score:
                best_score = score
                best_q = (dx, dy, ha, va)
        dx, dy, ha, va = best_q
        c_show.xy = (fx, anchor_y)
        c_show.set_text(txt)
        c_show.set_position((dx, dy))
        c_show.set_ha(ha)
        c_show.set_va(va)
        c_show.set_visible(True)
        self._canvas.draw_idle()
        self.hover_readout_changed.emit(ro)
        return txt

    def toggle_pin_index(self, idx: int) -> None:
        """Pin or unpin a sweep sample index (also testable headless)."""
        if idx < 0 or idx >= self._f_mhz.size:
            return
        if idx in self._pinned_indices:
            self._pinned_indices.remove(idx)
        else:
            if len(self._pinned_indices) >= 5:
                self._pinned_indices.pop(0)
            self._pinned_indices.append(idx)
        self._redraw()
        self.pins_changed.emit(len(self._pinned_indices))

    def _on_press(self, event) -> None:
        if event.dblclick:
            self._pan_state = None
            self.reset_view()
            return
        if (event.inaxes is not None and event.button in (1, 2, 3)
                and self._ax_z is not None and self._ax_s is not None):
            in_top = event.inaxes in (self._ax_z, self._ax_x)
            ref_ax = self._ax_z if in_top else self._ax_s
            self._pan_state = {
                "button": event.button,
                "in_top": in_top,
                "x_px": float(event.x),
                "y_px": float(event.y),
                "xdata": event.xdata,
                "bbox": ref_ax.bbox,
                "xlim": self._ax_z.get_xlim(),
                "ylim_z": self._ax_z.get_ylim(),
                "ylim_x": (self._ax_x.get_ylim()
                           if self._ax_x is not None else None),
                "ylim_s": self._ax_s.get_ylim(),
                "moved": False,
            }

    def _on_motion(self, event) -> None:
        if self._pan_state is not None and self._ax_z is not None and self._ax_s is not None:
            st = self._pan_state
            dx_px = float(event.x) - st["x_px"]
            dy_px = float(event.y) - st["y_px"]
            if not st["moved"] and math.hypot(dx_px, dy_px) > 4.0:
                st["moved"] = True
                self._hide_tracker()
            if st["moved"]:
                bbox = st["bbox"]
                bw = max(float(bbox.width), 1.0)
                bh = max(float(bbox.height), 1.0)
                x0, x1 = st["xlim"]
                dx_data = (dx_px / bw) * (x1 - x0)
                self._ax_z.set_xlim(x0 - dx_data, x1 - dx_data)
                if st["in_top"]:
                    yz0, yz1 = st["ylim_z"]
                    dyz = (dy_px / bh) * (yz1 - yz0)
                    self._ax_z.set_ylim(yz0 - dyz, yz1 - dyz)
                    if self._ax_x is not None and st["ylim_x"] is not None:
                        yx0, yx1 = st["ylim_x"]
                        dyx = (dy_px / bh) * (yx1 - yx0)
                        self._ax_x.set_ylim(yx0 - dyx, yx1 - dyx)
                else:
                    ys0, ys1 = st["ylim_s"]
                    dys = (dy_px / bh) * (ys1 - ys0)
                    self._ax_s.set_ylim(ys0 - dys, ys1 - dys)
                self._capture_user_view()
                self._relayout_plates(force=True)
                self._canvas.draw_idle()
            return
        if event.inaxes is None or event.xdata is None:
            self._hide_tracker()
            return
        self.update_tracker_at(event.inaxes, float(event.xdata))

    def _on_release(self, event) -> None:
        st = self._pan_state
        self._pan_state = None
        if st is None or st["moved"]:
            return
        if st["button"] == 1 and st["xdata"] is not None and self._f_mhz.size > 0:
            idx = int(np.argmin(np.abs(self._f_mhz - float(st["xdata"]))))
            self.toggle_pin_index(idx)
        elif st["button"] == 3:
            self.clear_pins()

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        if getattr(self, "_rounded_vp", None) is not None:
            self._rounded_vp.set_palette(palette)
        self._redraw()

    def set_lang(self, lang: str) -> None:
        self._lang = lang
        self._redraw()

    def set_sweep(self, ds) -> None:
        """Bind a fresh ``SweepDataset`` (or ``None`` to clear)."""
        self._ds = ds
        if ds is None or not getattr(ds, "points", None):
            self._pinned_indices.clear()
        else:
            n = len(ds.points)
            self._pinned_indices = [i for i in self._pinned_indices if 0 <= i < n]
        self._redraw()
        self.pins_changed.emit(len(self._pinned_indices))

    def clear(self) -> None:
        self.set_sweep(None)

    def _is_instrument(self) -> bool:
        return bool(self._pal.get("instrument_mode", False))

    def _plot_glow_under(self, ax, xs, ys, *, color: str, lw: float, zorder: float = 4.0) -> None:
        if not self._is_instrument():
            return
        ax.plot(
            xs, ys, color=color, lw=lw + 3.4, alpha=0.14,
            solid_capstyle="round", label="_nolegend_", zorder=max(1.0, zorder - 0.35),
        )
        ax.plot(
            xs, ys, color=color, lw=lw + 1.5, alpha=0.28,
            solid_capstyle="round", label="_nolegend_", zorder=max(1.1, zorder - 0.18),
        )

    def _make_plate_annotation(self, ax, x: float, y: float, text: str,
                               *, color: str, marker: str = "o",
                               ms: float = 5.5, zorder: int = 8):
        pal = self._pal
        inst = self._is_instrument()
        ax.plot(
            [x], [y], marker="s" if (inst and marker == "o") else marker, ms=ms, mfc=color,
            mec=pal["plot_bg"], mew=1.2, linestyle="none", zorder=zorder,
        )
        arrow_kw: dict[str, Any] = dict(
            arrowstyle="-", color=color, lw=0.95 if inst else 0.85, alpha=0.92 if inst else 0.85
        )
        if inst:
            arrow_kw["connectionstyle"] = "angle,angleA=0,angleB=90,rad=0"
        ann = ax.annotate(
            text,
            xy=(x, y),
            xytext=(0.5, 0.5),
            textcoords="axes fraction",
            fontsize=7.6,
            fontweight="bold",
            family="monospace" if inst else "sans-serif",
            color=pal["text"],
            ha="center",
            va="center",
            zorder=zorder + 1,
            bbox=dict(
                boxstyle="square,pad=0.26" if inst else "round,pad=0.28",
                facecolor="#0B0601" if inst else pal["card_bg"],
                edgecolor=color,
                linewidth=1.1 if inst else 0.95,
                alpha=0.95 if inst else 0.92,
            ),
            arrowprops=arrow_kw,
        )
        ann.set_in_layout(False)
        return ann

    def _draw_limit_overlays(
        self, ax, f_mhz: np.ndarray, metric: str, pal: dict[str, Any]
    ) -> None:
        """Render AFB-02 threshold lines + translucent red violation shading."""
        if not self._limit_rules or f_mhz.size == 0:
            return
        x_lo_all = float(np.min(f_mhz))
        x_hi_all = float(np.max(f_mhz))
        if x_lo_all == x_hi_all:
            x_lo_all -= 0.1
            x_hi_all += 0.1
        y_lo, y_hi = ax.get_ylim()
        err_col = pal.get("err_color", "#FF453A")
        shade_alpha = 0.16 if pal.get("is_dark", True) else 0.12
        for rule in self._limit_rules:
            if rule.get("metric") != metric:
                continue
            thr = float(rule["threshold"])
            op = rule.get("op", "<=")
            fmin = rule.get("f_min_hz")
            fmax = rule.get("f_max_hz")
            x0 = x_lo_all if fmin is None else max(x_lo_all, float(fmin) / 1e6)
            x1 = x_hi_all if fmax is None else min(x_hi_all, float(fmax) / 1e6)
            if x1 < x0:
                continue
            xs = [x0, x1]
            ax.plot(xs, [thr, thr], color=err_col, lw=1.4, ls="--", alpha=0.9, zorder=5)
            if op == "<=":
                if y_hi > thr:
                    ax.fill_between(
                        xs, [thr, thr], [y_hi, y_hi],
                        color=err_col, alpha=shade_alpha, zorder=1,
                    )
            else:
                if thr > y_lo:
                    ax.fill_between(
                        xs, [y_lo, y_lo], [thr, thr],
                        color=err_col, alpha=shade_alpha, zorder=1,
                    )
            # Mark explicit band edges when bounded
            if fmin is not None and x_lo_all <= float(fmin) / 1e6 <= x_hi_all:
                ax.axvline(float(fmin) / 1e6, color=err_col, lw=0.8, ls=":", alpha=0.55)
            if fmax is not None and x_lo_all <= float(fmax) / 1e6 <= x_hi_all:
                ax.axvline(float(fmax) / 1e6, color=err_col, lw=0.8, ls=":", alpha=0.55)

    def _draw_band_strip(
        self, ax_z, f_min_mhz: float, f_max_mhz: float, pal: dict[str, Any]
    ) -> None:
        """Render colour-coded amateur/ISM band ribbon along top of ax_z (AFB-08 §3.2)."""
        self._band_overlaps = []
        if not self._show_band_strip or f_max_mhz <= f_min_mhz:
            return
        ovs = overlaps(BANDS, f_min_mhz, f_max_mhz)
        self._band_overlaps = ovs
        if not ovs:
            return
        trans = ax_z.get_xaxis_transform()
        inst = bool(pal.get("instrument_mode", False))
        for ov in ovs:
            w = max(ov.f_stop_mhz - ov.f_start_mhz, 0.0)
            if inst:
                rect = Rectangle(
                    (ov.f_start_mhz, 0.915),
                    w,
                    0.085,
                    transform=trans,
                    facecolor="#1E1103",
                    edgecolor=pal["accent"],
                    hatch="////",
                    linewidth=0.9,
                    alpha=0.92,
                    zorder=6,
                    clip_on=True,
                )
            else:
                rect = Rectangle(
                    (ov.f_start_mhz, 0.91),
                    w,
                    0.09,
                    transform=trans,
                    facecolor=ov.band.color,
                    edgecolor="none",
                    alpha=0.72 if pal.get("is_dark", True) else 0.78,
                    zorder=6,
                    clip_on=True,
                )
            ax_z.add_patch(rect)
            if ov.show_label:
                mid = 0.5 * (ov.f_start_mhz + ov.f_stop_mhz)
                lbl_kw: dict[str, Any] = dict(
                    transform=trans,
                    color=pal.get("accent_fg", "#070401") if inst else "#FFFFFF",
                    fontsize=7.0 if inst else 7.2,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    zorder=7,
                    clip_on=True,
                )
                if inst:
                    lbl_kw["family"] = "monospace"
                    lbl_kw["bbox"] = dict(
                        boxstyle="square,pad=0.14",
                        facecolor=pal["accent"],
                        edgecolor=pal["accent"],
                        linewidth=0.6,
                    )
                ax_z.text(mid, 0.955, ov.band.name, **lbl_kw)

    def _redraw(self) -> None:
        pal = self._pal
        ru = self._lang == "ru"
        self._fig.clear()
        self._fig.patch.set_facecolor(pal["plot_bg"])
        self._plate_groups = []
        self._tracker = None
        self._band_overlaps = []

        if self._ds is None or not getattr(self._ds, "points", None):
            self._ax_z = self._ax_x = self._ax_s = None
            self._orig_xlim = self._orig_ylim_z = None
            self._orig_ylim_x = self._orig_ylim_s = None
            self._f_mhz = self._r_ohm = self._x_ohm = self._swr = np.empty(0)
            self._ga_dbi = np.empty(0)
            ax = self._fig.add_subplot(111)
            ax.set_facecolor(pal["plot_bg"])
            ax.axis("off")
            msg = ("Нет данных развёртки — выполните развёртку"
                   if ru else "No sweep data — run a Sweep first")
            ax.text(0.5, 0.5, msg, ha="center", va="center",
                    color=pal["muted"], fontsize=10.5,
                    transform=ax.transAxes)
            self._canvas.draw_idle()
            return

        pts = self._ds.points
        f_mhz = np.array([p.freq_hz / 1e6 for p in pts], dtype=float)
        r_ohm = np.array([p.zin_ohm.real for p in pts], dtype=float)
        x_ohm = np.array([p.zin_ohm.imag for p in pts], dtype=float)
        swr = np.array([p.swr for p in pts], dtype=float)
        ga_vals = [
            float(p.max_gain_dbi) if p.max_gain_dbi is not None else float("nan")
            for p in pts
        ]
        self._ga_dbi = (
            np.array(ga_vals, dtype=float)
            if any(math.isfinite(v) for v in ga_vals)
            else np.empty(0, dtype=float)
        )
        self._f_mhz, self._r_ohm, self._x_ohm, self._swr = (
            f_mhz, r_ohm, x_ohm, swr
        )

        ax_z = self._fig.add_subplot(211)
        ax_s = self._fig.add_subplot(212, sharex=ax_z)
        self._ax_z = ax_z
        self._ax_s = ax_s
        self._fig.subplots_adjust(left=0.13, right=0.87, top=0.90,
                                  bottom=0.14, hspace=0.22)

        inst = self._is_instrument()
        for ax in (ax_z, ax_s):
            ax.set_facecolor(pal["axes_bg"])
            if inst:
                ax.grid(
                    True,
                    which="major",
                    color=pal.get("grid_major", pal["grid"]),
                    linewidth=0.75,
                    alpha=0.92,
                )
                ax.grid(True, which="minor", color=pal["grid"], linewidth=0.45, alpha=0.75)
            else:
                ax.grid(True, color=pal["grid"], linewidth=0.7, alpha=0.85)
            ax.tick_params(colors=pal["muted"], labelsize=8.5)
            if inst:
                for lbl in ax.get_xticklabels() + ax.get_yticklabels():
                    lbl.set_family("monospace")
            for sp in ax.spines.values():
                sp.set_color(pal["spine"])
                if inst:
                    sp.set_linewidth(1.0)

        has_baseline = (
            self._baseline_ds is not None
            and getattr(self._baseline_ds, "points", None)
        )
        show_primary = (
            self._trace_vis["matched"]
            if has_baseline
            else self._trace_vis["unmatched"]
        )
        show_base = has_baseline and self._trace_vis["unmatched"]
        show_mask = self._trace_vis["mask"]
        show_ref = self._trace_vis["reference"]

        # Top panel: R [ohm] on left, jX [ohm] on right
        r_col = pal.get("r_trace", pal["accent"])
        x_col = pal.get("x_trace", "#FF9F0A")
        l1 = (
            ax_z.plot(f_mhz, r_ohm, color=r_col, lw=1.9, marker="o",
                      ms=3.2, label="R [Ω]", zorder=4)
            if show_primary
            else []
        )
        if show_primary:
            self._plot_glow_under(ax_z, f_mhz, r_ohm, color=r_col, lw=1.9, zorder=4)
        if show_base:
            bpts = self._baseline_ds.points
            bf = np.array([p.freq_hz / 1e6 for p in bpts], dtype=float)
            br = np.array([p.zin_ohm.real for p in bpts], dtype=float)
            ax_z.plot(bf, br, color=r_col, lw=1.2, ls=":", alpha=0.55, zorder=2)
        ax_z.set_ylabel("R [Ω]", color=r_col, fontsize=9)
        ax_z.tick_params(axis="y", colors=r_col, labelsize=8.5)
        ax_z.tick_params(axis="x", labelbottom=False)

        ax_x = ax_z.twinx()
        self._ax_x = ax_x
        ax_x.axhline(0.0, color=pal["muted"], ls="--", lw=0.8, alpha=0.6)
        l2 = (
            ax_x.plot(f_mhz, x_ohm, color=x_col, lw=1.7, ls="-",
                      marker="s", ms=2.8, label="jX [Ω]", zorder=3)
            if show_primary
            else []
        )
        if show_primary:
            self._plot_glow_under(ax_x, f_mhz, x_ohm, color=x_col, lw=1.7, zorder=3)
        if show_base:
            bpts = self._baseline_ds.points
            bf = np.array([p.freq_hz / 1e6 for p in bpts], dtype=float)
            bx = np.array([p.zin_ohm.imag for p in bpts], dtype=float)
            ax_x.plot(bf, bx, color=x_col, lw=1.1, ls=":", alpha=0.55, zorder=2)
        ax_x.set_ylabel("jX [Ω]", color=x_col, fontsize=9)
        ax_x.tick_params(axis="y", colors=x_col, labelsize=8.5)
        for sp in ax_x.spines.values():
            sp.set_color(pal["spine"])

        # AFB-01: optional dashed pinned compare overlay on R, jX
        if (show_ref and self._compare_ds is not None
                and getattr(self._compare_ds, "points", None)):
            cpts = self._compare_ds.points
            cf = np.array([p.freq_hz / 1e6 for p in cpts], dtype=float)
            cr = np.array([p.zin_ohm.real for p in cpts], dtype=float)
            cx = np.array([p.zin_ohm.imag for p in cpts], dtype=float)
            ax_z.plot(cf, cr, color=r_col, lw=1.4, ls="--", alpha=0.62, zorder=2)
            ax_x.plot(cf, cx, color=x_col, lw=1.3, ls="--", alpha=0.62, zorder=2)

        # AFB-09: measured NanoVNA .s1p overlay on R, jX
        if self._vna_ts is not None and len(self._vna_ts.freqs_hz) >= 2:
            vna_col = "#FF375F" if pal.get("is_dark", True) else "#D6336C"
            vf = np.asarray(self._vna_ts.freqs_hz, dtype=float) / 1e6
            vz = np.asarray(self._vna_ts.z_ohm, dtype=np.complex128)
            fin = np.isfinite(vz.real) & np.isfinite(vz.imag)
            if np.any(fin):
                ax_z.plot(
                    vf[fin],
                    vz.real[fin],
                    color=vna_col,
                    lw=1.7,
                    ls="-.",
                    alpha=0.90,
                    label="VNA R",
                    zorder=5,
                )
                ax_x.plot(
                    vf[fin],
                    vz.imag[fin],
                    color=vna_col,
                    lw=1.3,
                    ls=":",
                    alpha=0.82,
                    label="VNA jX",
                    zorder=5,
                )

        # AFB-02: R / X limit mask overlays (horizontal / stepped bands + red shade)
        if show_mask:
            self._draw_limit_overlays(ax_z, f_mhz, "r_ohm", pal)
            self._draw_limit_overlays(ax_x, f_mhz, "x_ohm", pal)

        # AFB-08 §3.2: amateur/ISM band ribbon along top of ax_z
        if f_mhz.size >= 2:
            self._draw_band_strip(ax_z, float(f_mhz[0]), float(f_mhz[-1]), pal)

        lines = l1 + l2
        labels = [ln.get_label() for ln in lines]

        title = (f"Импеданс и КСВ ({len(pts)} точек, "
                 f"Zref = {self._ds.zref_ohm:g} Ω)"
                 if ru else
                 f"Feedpoint Impedance & SWR ({len(pts)} pts, "
                 f"Zref = {self._ds.zref_ohm:g} Ω)")
        ax_z.set_title(title, color=pal["text"], fontsize=10, pad=6,
                       fontweight="bold")

        # Bottom panel: SWR
        swr_col = pal.get("swr_trace", "#30D158")
        finite_swr = swr[np.isfinite(swr)]
        cap = 20.0
        if finite_swr.size:
            best_i = int(np.nanargmin(swr))
            cap = min(max(float(np.nanmax(swr)) * 1.12, 3.0), 25.0)
        else:
            best_i = -1
        swr_plot = np.where(np.isfinite(swr), np.minimum(swr, cap), np.nan)
        if show_primary:
            ax_s.plot(f_mhz, swr_plot, color=swr_col, lw=2.0, marker="o",
                      ms=3.2, zorder=4)
            self._plot_glow_under(ax_s, f_mhz, swr_plot, color=swr_col, lw=2.0, zorder=4)
        if show_base:
            bpts = self._baseline_ds.points
            bf = np.array([p.freq_hz / 1e6 for p in bpts], dtype=float)
            bs = np.array([p.swr for p in bpts], dtype=float)
            bs_plot = np.where(np.isfinite(bs), np.minimum(bs, cap), np.nan)
            ax_s.plot(bf, bs_plot, color=swr_col, lw=1.2, ls=":", alpha=0.55, zorder=2)
        if (show_ref and self._compare_ds is not None
                and getattr(self._compare_ds, "points", None)):
            cpts = self._compare_ds.points
            cf = np.array([p.freq_hz / 1e6 for p in cpts], dtype=float)
            cs = np.array([p.swr for p in cpts], dtype=float)
            cs_plot = np.where(np.isfinite(cs), np.minimum(cs, cap), np.nan)
            ax_s.plot(cf, cs_plot, color=swr_col, lw=1.4, ls="--", alpha=0.62, zorder=2)
        if self._vna_ts is not None and len(self._vna_ts.freqs_hz) >= 2:
            vna_col = "#FF375F" if pal.get("is_dark", True) else "#D6336C"
            vf = np.asarray(self._vna_ts.freqs_hz, dtype=float) / 1e6
            vs = np.asarray(self._vna_ts.swr, dtype=float)
            vs_plot = np.where(np.isfinite(vs), np.minimum(vs, cap), np.nan)
            ax_s.plot(
                vf,
                vs_plot,
                color=vna_col,
                lw=1.8,
                ls="-.",
                alpha=0.92,
                label="VNA SWR",
                zorder=5,
            )
        ax_s.axhline(2.0, color=pal["muted"], ls=":", lw=0.9, alpha=0.8)
        ax_s.set_ylim(1.0, cap)
        if show_mask:
            self._draw_limit_overlays(ax_s, f_mhz, "swr", pal)
        if self._math_trace is not None:
            mt = self._math_trace
            mf = mt["f_mhz"]
            mv = mt["values"]
            fin_m = np.isfinite(mf) & np.isfinite(mv)
            if np.any(fin_m):
                m_col = "#BF5AF2" if pal.get("is_dark", True) else "#9333EA"
                ax_m = ax_s.twinx()
                ax_m.plot(
                    mf[fin_m],
                    mv[fin_m],
                    color=m_col,
                    lw=1.9,
                    ls="-",
                    alpha=0.92,
                    zorder=6,
                )
                unit_s = f" [{mt['unit']}]" if mt["unit"] else ""
                ax_m.set_ylabel(
                    f"{mt['label']}{unit_s}", color=m_col, fontsize=8.5
                )
                ax_m.tick_params(axis="y", colors=m_col, labelsize=8.0)
                for sp in ax_m.spines.values():
                    sp.set_color(pal["spine"])
        ax_s.set_ylabel("КСВ" if ru else "SWR", color=swr_col, fontsize=9)
        ax_s.set_xlabel("Частота [МГц]" if ru else "Frequency [MHz]",
                        color=pal["text"], fontsize=9)

        # ---- Derived Special-Point & User-Pinned Non-Overlapping Plates ----
        gold = pal.get("smith_gold", "#FFD60A")
        accent = pal["accent"]
        # Map jX into R-axis coordinates so FreeSpacePlacer avoids BOTH R and jX!
        yz0, yz1 = ax_z.get_ylim()
        yx0, yx1 = ax_x.get_ylim()
        x_in_z = yz0 + (x_ohm - yx0) / max(yx1 - yx0, 1e-12) * (yz1 - yz0)

        z_items: list[tuple[Any, float, float, str]] = []
        # Resonance crossing (jX = 0)
        res_fs = _linear_crossings(f_mhz, x_ohm, 0.0)
        if res_fs:
            f_res = res_fs[0]
            r_res = float(np.interp(f_res, f_mhz, r_ohm))
            lbl_res = (f"X=0 @ {f_res:.3f} МГц\nR = {r_res:.1f} Ω" if ru
                       else f"X=0 @ {f_res:.3f} MHz\nR = {r_res:.1f} Ω")
            ann = self._make_plate_annotation(
                ax_z, f_res, r_res, lbl_res, color=gold, marker="D", ms=5.8)
            z_items.append((ann, f_res, r_res, lbl_res))
        elif f_mhz.size >= 1:
            # Nearest-to-resonance point when X doesn't cross 0 in band
            k_min_x = int(np.argmin(np.abs(x_ohm)))
            fx, rx, xx = float(f_mhz[k_min_x]), float(r_ohm[k_min_x]), float(x_ohm[k_min_x])
            lbl_nx = f"{fx:.3f} MHz\n{rx:.1f}{xx:+.1f}j Ω"
            ann = self._make_plate_annotation(
                ax_z, fx, rx, lbl_nx, color=gold, marker="D", ms=5.2)
            z_items.append((ann, fx, rx, lbl_nx))

        for pin_n, pi in enumerate(self._pinned_indices, start=1):
            fx, rx, xx = float(f_mhz[pi]), float(r_ohm[pi]), float(x_ohm[pi])
            lbl_p = f"P{pin_n} ({fx:.3f})\n{rx:.1f}{xx:+.1f}j Ω"
            ann = self._make_plate_annotation(
                ax_z, fx, rx, lbl_p, color=accent, marker="o", ms=5.5)
            z_items.append((ann, fx, rx, lbl_p))

        self._plate_groups.append({
            "ax": ax_z,
            "curves": [(f_mhz, r_ohm, 1.0), (f_mhz, x_in_z, 0.9)],
            "hlines": [],
            "legend_loc": "upper right",
            "legend_labels": labels,
            "items": z_items,
        })

        # SWR panel special & pinned plates
        s_items: list[tuple[Any, float, float, str]] = []
        if best_i >= 0 and np.isfinite(swr[best_i]):
            bf, bs = float(f_mhz[best_i]), float(swr[best_i])
            if bs <= cap:
                lbl_s = f"min {bs:.2f} @ {bf:.3f} MHz"
                ann = self._make_plate_annotation(
                    ax_s, bf, bs, lbl_s, color=gold, marker="D", ms=5.6)
                s_items.append((ann, bf, bs, lbl_s))
        # 2:1 SWR bandwidth edges if crossed
        bw_edges = _linear_crossings(f_mhz, swr, 2.0)
        if len(bw_edges) >= 2 and cap >= 2.0:
            f_lo, f_hi = bw_edges[0], bw_edges[-1]
            bw_khz = (f_hi - f_lo) * 1e3
            bw_str = (f"{bw_khz:.1f} kHz" if bw_khz < 1000.0
                      else f"{f_hi - f_lo:.3f} MHz")
            lbl_bw = f"SWR 2:1 BW\n{bw_str}"
            ann = self._make_plate_annotation(
                ax_s, f_hi, 2.0, lbl_bw, color=swr_col, marker="s", ms=4.8)
            s_items.append((ann, f_hi, 2.0, lbl_bw))
            ax_s.plot([f_lo], [2.0], marker="s", ms=4.8, mfc=swr_col,
                      mec=pal["plot_bg"], mew=1.1, linestyle="none", zorder=8)
            if inst and f_hi > f_lo:
                ax_s.add_patch(
                    Rectangle(
                        (f_lo, 0.935),
                        f_hi - f_lo,
                        0.065,
                        transform=ax_s.get_xaxis_transform(),
                        facecolor="#1F1203",
                        edgecolor=pal["accent"],
                        hatch="////",
                        linewidth=0.85,
                        alpha=0.88,
                        zorder=6,
                        clip_on=True,
                    )
                )

        for pin_n, pi in enumerate(self._pinned_indices, start=1):
            fx, sv = float(f_mhz[pi]), float(swr[pi])
            if math.isfinite(sv) and sv <= cap:
                lbl_ps = f"P{pin_n}: SWR {sv:.2f}\n@ {fx:.3f} MHz"
                ann = self._make_plate_annotation(
                    ax_s, fx, sv, lbl_ps, color=accent, marker="o", ms=5.5)
                s_items.append((ann, fx, sv, lbl_ps))

        self._plate_groups.append({
            "ax": ax_s,
            "curves": [(f_mhz, swr_plot, 1.0)],
            "hlines": [2.0],
            "legend_loc": None,
            "legend_labels": [],
            "items": s_items,
        })

        # ---- Synchronized Hover Crosshair & Floating Callouts ----
        f_init = float(f_mhz[0])
        r_init = float(r_ohm[0])
        x_init = float(x_ohm[0])
        s_init = float(swr_plot[0]) if np.isfinite(swr_plot[0]) else 1.0
        for ax_tmp in (ax_z, ax_x, ax_s):
            ax_tmp.set_autoscale_on(False)
        vline_z = ax_z.axvline(
            f_init, color=accent, lw=0.9, ls=":", alpha=0.8,
            visible=False, zorder=15)
        vline_s = ax_s.axvline(
            f_init, color=accent, lw=0.9, ls=":", alpha=0.8,
            visible=False, zorder=15)
        dot_r, = ax_z.plot(
            [f_init], [r_init], marker="o", ms=6.8, mfc=r_col,
            mec=pal["text"], mew=1.3, ls="none", visible=False, zorder=18)
        dot_x, = ax_x.plot(
            [f_init], [x_init], marker="s", ms=6.0, mfc=x_col,
            mec=pal["text"], mew=1.2, ls="none", visible=False, zorder=18)
        dot_s, = ax_s.plot(
            [f_init], [s_init], marker="o", ms=6.8, mfc=swr_col,
            mec=pal["text"], mew=1.3, ls="none", visible=False, zorder=18)

        def _make_callout(ax_target, x0_c, y0_c):
            c = ax_target.annotate(
                "", xy=(x0_c, y0_c), xytext=(14, 14),
                textcoords="offset points", fontsize=7.8,
                family="monospace", color=pal["text"], visible=False,
                zorder=22,
                bbox=dict(
                    boxstyle="square,pad=0.36" if inst else "round,pad=0.38",
                    facecolor="#0B0601" if inst else pal["card_bg"],
                    edgecolor=accent, linewidth=1.15 if inst else 1.1,
                    alpha=0.96 if inst else 0.95,
                ),
            )
            c.set_in_layout(False)
            return c

        callout_z = _make_callout(ax_z, f_init, r_init)
        callout_s = _make_callout(ax_s, f_init, s_init)
        pill_fg = pal.get("accent_fg", "#070401") if inst else "#FFFFFF"
        pill_box = "square,pad=0.20" if inst else "round,pad=0.22"
        pill_box_y = "square,pad=0.18" if inst else "round,pad=0.20"
        x_pill = ax_s.text(
            f_init,
            0.0,
            "",
            transform=ax_s.get_xaxis_transform(),
            fontsize=7.3,
            family="monospace" if inst else "sans-serif",
            fontweight="bold",
            color=pill_fg,
            ha="center",
            va="top",
            visible=False,
            zorder=25,
            bbox=dict(
                boxstyle=pill_box,
                facecolor=accent,
                edgecolor="none",
                alpha=0.96,
            ),
        )
        y_pill_z = ax_z.text(
            0.0,
            r_init,
            "",
            transform=ax_z.get_yaxis_transform(),
            fontsize=7.2,
            family="monospace" if inst else "sans-serif",
            fontweight="bold",
            color=pill_fg,
            ha="right",
            va="center",
            visible=False,
            zorder=25,
            bbox=dict(
                boxstyle=pill_box_y,
                facecolor=r_col,
                edgecolor="none",
                alpha=0.96,
            ),
        )
        y_pill_s = ax_s.text(
            0.0,
            s_init,
            "",
            transform=ax_s.get_yaxis_transform(),
            fontsize=7.2,
            family="monospace" if inst else "sans-serif",
            fontweight="bold",
            color=pill_fg,
            ha="right",
            va="center",
            visible=False,
            zorder=25,
            bbox=dict(
                boxstyle=pill_box_y,
                facecolor=swr_col,
                edgecolor="none",
                alpha=0.96,
            ),
        )
        self._tracker = {
            "vline_z": vline_z,
            "vline_s": vline_s,
            "dot_r": dot_r,
            "dot_x": dot_x,
            "dot_s": dot_s,
            "callout_z": callout_z,
            "callout_s": callout_s,
            "x_pill": x_pill,
            "y_pill_z": y_pill_z,
            "y_pill_s": y_pill_s,
            "swr_cap": cap,
            "artists": (
                vline_z, vline_s, dot_r, dot_x, dot_s,
                callout_z, callout_s, x_pill, y_pill_z, y_pill_s,
            ),
        }

        self._orig_xlim = ax_z.get_xlim()
        self._orig_ylim_z = ax_z.get_ylim()
        self._orig_ylim_x = ax_x.get_ylim()
        self._orig_ylim_s = ax_s.get_ylim()

        # Preserve user zoom/pan across re-solves if still overlapping the sweep
        if self._user_xlim is not None and f_mhz.size >= 2:
            ux0, ux1 = self._user_xlim
            if ux1 > float(f_mhz[0]) and ux0 < float(f_mhz[-1]):
                ax_z.set_xlim(ux0, ux1)
                if self._user_ylim_z is not None:
                    ax_z.set_ylim(*self._user_ylim_z)
                if self._user_ylim_x is not None:
                    ax_x.set_ylim(*self._user_ylim_x)
                if self._user_ylim_s is not None:
                    ax_s.set_ylim(*self._user_ylim_s)
            else:
                self.reset_saved_view()

        self._relayout_plates(force=True)
        self._canvas.draw_idle()

    def save_png(self, path: str) -> bool:
        """Save the Matplotlib R/jX/SWR sweep chart to a high-DPI PNG file."""
        if self._f_mhz.size == 0:
            return False
        self._canvas.draw()
        self._fig.savefig(
            str(path),
            dpi=200,
            facecolor=self._fig.get_facecolor(),
        )
        return True
