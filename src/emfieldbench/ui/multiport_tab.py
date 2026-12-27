"""AFB-05 §5 — Multi-Port / MIMO output tab widget.

Vertically stacked, splitter-resizable collapsible sections (matching the
Elements tab's ``QSplitter`` + ``SectionToggle`` disclosure pattern) so large
N×N arrays (8×8, 16×16 AESA) get full panel width and any remaining expanded
section — especially the S-Parameter Frequency Sweep chart — expands to fill
all available vertical space when sibling sections are collapsed:
1. S-Parameter Matrix (|S_ij| dB + phase°)
2. MIMO ECC / Diversity Gain
3. Excitation Weights & Active Port Impedance (seeded from model sources, with
   From Sources / Uniform / P1 Only quick presets; zero-solver-call updates)
4. S-Parameter Frequency Sweep (interactive chart with cursor-anchored wheel
   zoom, 4-way drag/arrow pan, hover crosshair + readout, click-to-pin points
   with collision-free ``FreeSpacePlacer`` plates, double-click / Fit reset,
   and dynamic resize-to-fit)

Single-source documents (or 3D surface models) show an honest refusal card
instead of an empty table. All chrome strings come from ``i18n.CATALOG``
(EN/RU); all colors come from ``theme.py`` palette tokens (all 4 themes).
"""
from __future__ import annotations

import contextlib
import math
from typing import Any

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .chart_plates import FreeSpacePlacer
from .controls import autosize_table_columns, make_disclosure_icon, polish_data_table
from .i18n import CATALOG
from .theme import LIGHT_PALETTE

__all__ = ["MultiPortTabWidget", "SParamSweepPlot"]


def _fmt_db(value: float) -> str:
    """Format a dB value honestly (−inf stays −inf)."""
    if value is None or (isinstance(value, float) and math.isinf(value) and value < 0):
        return "-inf"
    return f"{value:.1f}"


class SParamSweepPlot(QWidget):
    """Interactive S-parameter sweep chart (pan, hover tracker, click-to-pin).

    Matches ``SweepPlotCanvas`` interaction semantics: scroll-wheel zoom is
    disabled so scrolling the panel never accidentally zooms the chart, while
    4-way drag/arrow pan, hover readout, click-to-pin plates, and Fit reset
    stay active with dynamic fit-to-window resizing.
    """

    pins_changed = Signal(int)

    def __init__(
        self,
        *,
        palette: dict[str, str] | None = None,
        lang: str = "en",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._pal: dict[str, str] = dict(palette) if palette else dict(LIGHT_PALETTE)
        self._lang = lang
        self._sweep: list[Any] = []
        self._f_mhz = np.empty(0, dtype=float)
        self._traces: list[tuple[str, np.ndarray, str]] = []
        self._orig_xlim: tuple[float, float] | None = None
        self._orig_ylim: tuple[float, float] | None = None
        self._user_xlim: tuple[float, float] | None = None
        self._user_ylim: tuple[float, float] | None = None
        self._pan_state: dict[str, Any] | None = None
        self._pinned_indices: list[int] = []
        self._plate_group: dict[str, Any] | None = None
        self._tracker: dict[str, Any] | None = None

        self.fig = Figure(figsize=(5.4, 2.6), dpi=96)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.canvas.setMinimumHeight(130)
        self.ax = self.fig.add_subplot(111)

        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_release)
        self.canvas.mpl_connect("axes_leave_event", self._on_leave)
        self.canvas.mpl_connect("figure_leave_event", self._on_leave)
        self.canvas.mpl_connect("resize_event", self._on_resize)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.canvas)
        from .controls import install_rounded_viewport

        self._rounded_vp = install_rounded_viewport(self.canvas, palette=self._pal)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._redraw()

    def _tr(self, key: str, fallback: str) -> str:
        return CATALOG.get(self._lang, CATALOG["en"]).get(key, fallback)

    # ------------------------------------------------------------------
    # Public state / view controls
    # ------------------------------------------------------------------

    @property
    def pinned_indices(self) -> list[int]:
        return list(self._pinned_indices)

    def current_xlim(self) -> tuple[float, float] | None:
        if self.ax is not None and self._f_mhz.size >= 2:
            return tuple(float(v) for v in self.ax.get_xlim())
        return self._user_xlim

    def current_ylim(self) -> tuple[float, float] | None:
        if self.ax is not None and self._f_mhz.size >= 2:
            return tuple(float(v) for v in self.ax.get_ylim())
        return self._user_ylim

    def set_sweep(self, sweep_results: list[Any] | None) -> None:
        self._sweep = list(sweep_results or [])
        n = len(self._sweep)
        self._pinned_indices = [i for i in self._pinned_indices if 0 <= i < n]
        self._user_xlim = None
        self._user_ylim = None
        self._redraw()
        self.pins_changed.emit(len(self._pinned_indices))

    def set_palette(self, palette: dict[str, str]) -> None:
        self._pal = dict(palette) if palette else dict(LIGHT_PALETTE)
        p = self._pal
        panel_bg = str(p.get("panel_bg", "#F5F6F8"))
        self.canvas.setStyleSheet(f"background: {panel_bg}; border: none;")
        if getattr(self, "_rounded_vp", None) is not None:
            self._rounded_vp.set_palette(self._pal)
        self._redraw()

    def set_lang(self, lang: str) -> None:
        self._lang = lang
        self._redraw()

    def reset_view(self) -> None:
        """Fit chart view back to the full sweep extent."""
        self._user_xlim = None
        self._user_ylim = None
        if self._orig_xlim is not None and self._orig_ylim is not None:
            self.ax.set_xlim(*self._orig_xlim)
            self.ax.set_ylim(*self._orig_ylim)
            self._relayout_plates(force=True)
            self.canvas.draw_idle()

    def clear_pins(self) -> None:
        if self._pinned_indices:
            self._pinned_indices.clear()
            self._redraw()
            self.pins_changed.emit(0)

    def has_data(self) -> bool:
        """Return True when multi-port S-parameter sweep curves are plotted."""
        return len(self._sweep) >= 2 and self._f_mhz.size >= 2

    def save_png(self, path: str) -> bool:
        """Save the S-parameter sweep chart to a high-DPI PNG file."""
        if not self.has_data():
            return False
        self.canvas.draw()
        self.fig.savefig(
            str(path),
            dpi=200,
            facecolor=self.fig.get_facecolor(),
        )
        return True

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

    # ------------------------------------------------------------------
    # Zoom / Pan / Keyboard / Hover
    # ------------------------------------------------------------------

    def _capture_user_view(self) -> None:
        if self._f_mhz.size >= 2:
            self._user_xlim = tuple(float(v) for v in self.ax.get_xlim())
            self._user_ylim = tuple(float(v) for v in self.ax.get_ylim())

    def _zoom_about(
        self,
        scale_x: float,
        scale_y: float,
        cx: float | None = None,
        cy: float | None = None,
    ) -> None:
        if self._f_mhz.size < 2 or self._orig_xlim is None or self._orig_ylim is None:
            return
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        if cx is None or not math.isfinite(cx):
            cx = 0.5 * (x0 + x1)
        if cy is None or not math.isfinite(cy):
            cy = 0.5 * (y0 + y1)

        ox_span = max(self._orig_xlim[1] - self._orig_xlim[0], 1e-9)
        oy_span = max(self._orig_ylim[1] - self._orig_ylim[0], 1e-6)

        nx_span = (x1 - x0) * scale_x
        nx_span = max(ox_span * 0.02, min(ox_span * 6.0, nx_span))
        fx = (cx - x0) / max(x1 - x0, 1e-12)
        nx0 = cx - fx * nx_span
        nx1 = nx0 + nx_span

        ny_span = (y1 - y0) * scale_y
        ny_span = max(oy_span * 0.04, min(oy_span * 6.0, ny_span))
        fy = (cy - y0) / max(y1 - y0, 1e-12)
        ny0 = cy - fy * ny_span
        ny1 = ny0 + ny_span

        self.ax.set_xlim(nx0, nx1)
        self.ax.set_ylim(ny0, ny1)
        self._capture_user_view()
        self._relayout_plates(force=True)
        self.canvas.draw_idle()

    def _on_scroll(self, _event) -> None:
        """Scroll-wheel zoom is intentionally disabled on the S-parameter chart."""
        return

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if self._f_mhz.size < 2:
            super().keyPressEvent(event)
            return
        key = event.key()
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        dx = 0.08 * (x1 - x0)
        dy = 0.08 * (y1 - y0)
        if key == Qt.Key.Key_Left:
            self.ax.set_xlim(x0 - dx, x1 - dx)
        elif key == Qt.Key.Key_Right:
            self.ax.set_xlim(x0 + dx, x1 + dx)
        elif key == Qt.Key.Key_Up:
            self.ax.set_ylim(y0 + dy, y1 + dy)
        elif key == Qt.Key.Key_Down:
            self.ax.set_ylim(y0 - dy, y1 - dy)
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
        self.canvas.draw_idle()
        event.accept()

    def _on_press(self, event) -> None:
        if event.dblclick:
            self._pan_state = None
            self.reset_view()
            return
        if (
            event.inaxes is self.ax
            and event.button in (1, 2, 3)
            and self._f_mhz.size >= 2
        ):
            self._pan_state = {
                "button": event.button,
                "x_px": float(event.x),
                "y_px": float(event.y),
                "xdata": event.xdata,
                "bbox": self.ax.bbox,
                "xlim": self.ax.get_xlim(),
                "ylim": self.ax.get_ylim(),
                "moved": False,
            }

    def _on_motion(self, event) -> None:
        if self._pan_state is not None and self._f_mhz.size >= 2:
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
                y0, y1 = st["ylim"]
                dx_data = (dx_px / bw) * (x1 - x0)
                dy_data = (dy_px / bh) * (y1 - y0)
                self.ax.set_xlim(x0 - dx_data, x1 - dx_data)
                self.ax.set_ylim(y0 - dy_data, y1 - dy_data)
                self._capture_user_view()
                self._relayout_plates(force=True)
                self.canvas.draw_idle()
            return
        if event.inaxes is not self.ax or event.xdata is None:
            self._hide_tracker()
            return
        self.update_tracker_at(float(event.xdata))

    def _on_release(self, _event) -> None:
        st = self._pan_state
        self._pan_state = None
        if st is None or st["moved"]:
            return
        if st["button"] == 1 and st["xdata"] is not None and self._f_mhz.size > 0:
            idx = int(np.argmin(np.abs(self._f_mhz - float(st["xdata"]))))
            self.toggle_pin_index(idx)
        elif st["button"] == 3:
            self.clear_pins()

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
            self.canvas.draw_idle()

    def _on_leave(self, _event) -> None:
        self._hide_tracker()

    def update_tracker_at(self, xdata: float) -> str | None:
        """Snap vertical crosshair & curve dots to nearest frequency sample."""
        tr = self._tracker
        if tr is None or self._f_mhz.size == 0 or not math.isfinite(xdata):
            return None
        idx = int(np.argmin(np.abs(self._f_mhz - xdata)))
        fx = float(self._f_mhz[idx])
        tr["vline"].set_xdata([fx, fx])
        tr["vline"].set_visible(True)

        lines = [f"f = {fx:.4g} MHz"]
        anchor_y = None
        for dot, (lbl, vals, _col) in zip(tr["dots"], self._traces, strict=True):
            yv = float(vals[idx])
            if math.isfinite(yv):
                dot.set_data([fx], [yv])
                dot.set_visible(True)
                lines.append(f"{lbl}: {yv:.1f} dB")
                if anchor_y is None:
                    anchor_y = yv
            else:
                dot.set_visible(False)
                lines.append(f"{lbl}: -inf dB")

        if anchor_y is None:
            anchor_y = 0.5 * sum(self.ax.get_ylim())

        txt = "\n".join(lines)
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        xf = (fx - x0) / max(x1 - x0, 1e-12)
        yf = (anchor_y - y0) / max(y1 - y0, 1e-12)
        occ = self._plate_group.get("occupied", []) if self._plate_group else []
        bw_u, bh_v = 0.24, 0.28
        best_q = (14, 14, "left", "bottom")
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
        callout = tr["callout"]
        callout.xy = (fx, anchor_y)
        callout.set_text(txt)
        callout.set_position((dx, dy))
        callout.set_ha(ha)
        callout.set_va(va)
        callout.set_visible(True)
        self.canvas.draw_idle()
        return txt

    # ------------------------------------------------------------------
    # Dynamic resize & collision-free plate placement
    # ------------------------------------------------------------------

    def _axes_size_pt(self) -> tuple[float, float]:
        fig_w_in, fig_h_in = self.fig.get_size_inches()
        pos = self.ax.get_position()
        w_pt = max(140.0, float(pos.width) * float(fig_w_in) * 72.0)
        h_pt = max(60.0, float(pos.height) * float(fig_h_in) * 72.0)
        return w_pt, h_pt

    def _safe_tight_layout(self) -> None:
        w_in, h_in = self.fig.get_size_inches()
        if w_in >= 1.2 and h_in >= 0.8:
            with contextlib.suppress(Exception):
                self.fig.tight_layout(pad=0.6)

    def _relayout_plates(self, *, force: bool = False) -> None:
        grp = self._plate_group
        if not grp or self.ax not in self.fig.axes:
            return
        w_pt, h_pt = self._axes_size_pt()
        xlim = tuple(float(v) for v in self.ax.get_xlim())
        ylim = tuple(float(v) for v in self.ax.get_ylim())
        if (
            not force
            and grp.get("last_lim") == (xlim, ylim)
            and abs(w_pt - grp.get("last_w", 0.0)) < 4.0
            and abs(h_pt - grp.get("last_h", 0.0)) < 4.0
        ):
            return
        placer = FreeSpacePlacer(xlim, ylim, ax_w_pt=w_pt, ax_h_pt=h_pt)
        for cx, cy, cw in grp["curves"]:
            placer.add_curve(cx, cy, weight=cw)
        if grp.get("legend_loc"):
            placer.reserve_legend(grp["legend_loc"], grp.get("legend_labels", []))
        for _ann, px, py, _txt in grp["items"]:
            if xlim[0] <= px <= xlim[1] and ylim[0] <= py <= ylim[1]:
                placer.add_marker(px, py)
        for ann, px, py, txt in grp["items"]:
            in_view = xlim[0] <= px <= xlim[1] and ylim[0] <= py <= ylim[1]
            ann.set_visible(in_view)
            if not in_view:
                continue
            xy_t, tc_t = placer.allocate(
                px,
                py,
                txt,
                fontsize=7.6,
                u_bounds=(0.02, 0.98),
                v_bounds=(0.06, 0.94),
            )
            ann.xyann = xy_t
            if ann.anncoords != tc_t:
                ann.anncoords = tc_t
        grp["last_lim"] = (xlim, ylim)
        grp["last_w"] = w_pt
        grp["last_h"] = h_pt
        grp["occupied"] = list(placer.occupied)

    def _on_resize(self, _event) -> None:
        self._safe_tight_layout()
        self._relayout_plates(force=False)
        self.canvas.draw_idle()

    def _make_plate_annotation(
        self,
        x: float,
        y: float,
        text: str,
        *,
        color: str,
        marker: str = "o",
        ms: float = 5.5,
        zorder: int = 8,
    ):
        p = self._pal
        self.ax.plot(
            [x],
            [y],
            marker=marker,
            ms=ms,
            mfc=color,
            mec=str(p.get("plot_bg", p.get("axes_bg", "#FFFFFF"))),
            mew=1.2,
            linestyle="none",
            zorder=zorder,
        )
        ann = self.ax.annotate(
            text,
            xy=(x, y),
            xytext=(0.5, 0.5),
            textcoords="axes fraction",
            fontsize=7.6,
            fontweight="bold",
            color=str(p.get("text", "#1A1D24")),
            ha="center",
            va="center",
            zorder=zorder + 1,
            bbox=dict(
                boxstyle="round,pad=0.28",
                facecolor=str(p.get("card_bg", "#FFFFFF")),
                edgecolor=color,
                linewidth=0.95,
                alpha=0.92,
            ),
            arrowprops=dict(arrowstyle="-", color=color, lw=0.85, alpha=0.85),
        )
        ann.set_in_layout(False)
        return ann

    # ------------------------------------------------------------------
    # Render
    # ------------------------------------------------------------------

    def _redraw(self) -> None:
        ax = self.ax
        ax.clear()
        self._plate_group = None
        self._tracker = None
        self._traces = []

        p = self._pal
        panel_bg = str(p.get("panel_bg", "#F5F6F8"))
        axes_bg = str(p.get("axes_bg", "#FFFFFF"))
        card_bg = str(p.get("table_bg", p.get("card_bg", "#FFFFFF")))
        text_col = str(p.get("text", "#1A1D24"))
        muted_col = str(p.get("muted", "#6E7380"))
        grid_col = str(p.get("grid", "#E2E5EC"))
        spine_col = str(p.get("spine", "#C8CDD8"))
        accent = str(p.get("accent", "#007AFF"))

        self.fig.patch.set_facecolor(panel_bg)
        ax.set_facecolor(axes_bg)
        for spine in ax.spines.values():
            spine.set_color(spine_col)
        ax.tick_params(colors=text_col, labelsize=8.5)
        ax.grid(True, color=grid_col, linewidth=0.7)

        if len(self._sweep) < 2:
            self._f_mhz = np.empty(0, dtype=float)
            self._orig_xlim = None
            self._orig_ylim = None
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(
                0.5,
                0.5,
                self._tr(
                    "mp_no_sweep",
                    "Run a Sweep or multi-frequency solve to plot S11 / S21 vs frequency",
                ),
                transform=ax.transAxes,
                ha="center",
                va="center",
                color=muted_col,
                fontsize=9.5,
            )
            self._safe_tight_layout()
            self.canvas.draw_idle()
            return

        f_mhz = np.array([r.freq_hz / 1e6 for r in self._sweep], dtype=float)
        self._f_mhz = f_mhz
        n = int(np.asarray(self._sweep[0].s_params).shape[0])
        colors = [
            str(p.get("r_trace", "#007AFF")),
            str(p.get("x_trace", "#FF9500")),
            str(p.get("swr_trace", "#28A745")),
            str(p.get("err_color", "#FF3B30")),
        ]

        all_y: list[float] = []
        curves_for_placer: list[tuple[np.ndarray, np.ndarray, float]] = []
        legend_labels: list[str] = []
        for i in range(min(n, 4)):
            vals = np.array(
                [
                    float(r.s_db()[i, 0])
                    if math.isfinite(float(r.s_db()[i, 0]))
                    else -120.0
                    for r in self._sweep
                ],
                dtype=float,
            )
            lbl = "S11" if i == 0 else f"S{i + 1}1"
            col = colors[i % len(colors)]
            ax.plot(
                f_mhz,
                vals,
                color=col,
                linewidth=1.8 if i == 0 else 1.45,
                linestyle="-" if i == 0 else "--",
                label=lbl,
                zorder=4 if i == 0 else 3,
            )
            self._traces.append((lbl, vals, col))
            curves_for_placer.append((f_mhz, vals, 1.2 if i == 0 else 0.9))
            legend_labels.append(lbl)
            all_y.extend(float(v) for v in vals if math.isfinite(float(v)))

        ax.set_xlabel("f [MHz]", color=muted_col, fontsize=8.5)
        ax.set_ylabel("[dB]", color=muted_col, fontsize=8.5)
        ax.legend(
            loc="best",
            facecolor=axes_bg,
            edgecolor=spine_col,
            labelcolor=text_col,
            fontsize=8.3,
        )

        # Compute clean padded original limits
        x_lo, x_hi = float(np.min(f_mhz)), float(np.max(f_mhz))
        x_pad = max((x_hi - x_lo) * 0.03, 1e-6)
        if all_y:
            y_lo, y_hi = min(all_y), max(all_y)
            y_span = max(y_hi - y_lo, 4.0)
            orig_ylim = (y_lo - 0.14 * y_span, y_hi + 0.14 * y_span)
        else:
            orig_ylim = (-40.0, 0.0)
        orig_xlim = (x_lo - x_pad, x_hi + x_pad)
        self._orig_xlim = orig_xlim
        self._orig_ylim = orig_ylim

        if self._user_xlim is not None:
            ax.set_xlim(*self._user_xlim)
        else:
            ax.set_xlim(*orig_xlim)
        if self._user_ylim is not None:
            ax.set_ylim(*self._user_ylim)
        else:
            ax.set_ylim(*orig_ylim)

        # Plates: auto Best S11 + user-pinned points
        plate_items: list[tuple[Any, float, float, str]] = []
        if self._traces:
            _s11_lbl, s11_vals, s11_col = self._traces[0]
            best_idx = int(np.argmin(s11_vals))
            if best_idx not in self._pinned_indices:
                bx, by = float(f_mhz[best_idx]), float(s11_vals[best_idx])
                b_txt = f"Min S11 {by:.1f} dB\n@ {bx:.4g} MHz"
                ann = self._make_plate_annotation(
                    bx, by, b_txt, color=s11_col, marker="D", ms=5.5, zorder=7
                )
                plate_items.append((ann, bx, by, b_txt))

        for p_idx in self._pinned_indices:
            if not (0 <= p_idx < f_mhz.size):
                continue
            px = float(f_mhz[p_idx])
            py = float(self._traces[0][1][p_idx]) if self._traces else 0.0
            p_lines = [f"{px:.4g} MHz"]
            for lbl, vals, _col in self._traces[:3]:
                p_lines.append(f"{lbl} {float(vals[p_idx]):.1f} dB")
            p_txt = "\n".join(p_lines)
            ann = self._make_plate_annotation(
                px, py, p_txt, color=accent, marker="o", ms=6.0, zorder=9
            )
            plate_items.append((ann, px, py, p_txt))

        self._plate_group = {
            "curves": curves_for_placer,
            "items": plate_items,
            "legend_loc": "upper left",
            "legend_labels": legend_labels,
            "occupied": [],
        }

        # Hover tracker artists (hidden until pointer enters axes)
        vline = ax.axvline(
            float(f_mhz[0]),
            color=muted_col,
            lw=0.9,
            ls=":",
            alpha=0.85,
            visible=False,
            zorder=10,
        )
        dots = []
        for _lbl, _vals, col in self._traces:
            (d_art,) = ax.plot(
                [float(f_mhz[0])],
                [0.0],
                marker="o",
                ms=5.5,
                mfc=col,
                mec=axes_bg,
                mew=1.1,
                linestyle="none",
                visible=False,
                zorder=11,
            )
            dots.append(d_art)
        callout = ax.annotate(
            "",
            xy=(float(f_mhz[0]), 0.0),
            xytext=(14, 14),
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold",
            color=text_col,
            visible=False,
            zorder=12,
            bbox=dict(
                boxstyle="round,pad=0.32",
                facecolor=card_bg,
                edgecolor=accent,
                linewidth=1.0,
                alpha=0.95,
            ),
        )
        callout.set_in_layout(False)
        self._tracker = {
            "vline": vline,
            "dots": dots,
            "callout": callout,
            "artists": [vline, *dots, callout],
        }

        self._safe_tight_layout()
        self._relayout_plates(force=True)
        self.canvas.draw_idle()


class MultiPortTabWidget(QWidget):
    """Multi-Port / MIMO output tab with splitter-resizable collapsible sections."""

    compute_requested = Signal()
    export_touchstone_requested = Signal()
    weights_changed = Signal(object)  # emits list[complex]

    _SECTION_KEYS = ("s_matrix", "mimo_matrix", "weights", "sweep")
    _HDR_H = 38

    def __init__(
        self,
        *,
        lang: str = "en",
        pal: dict[str, str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("TabPage")
        self._lang = lang
        self._pal = dict(pal) if pal else dict(LIGHT_PALETTE)
        self._s_result = None
        self._mimo = None
        self._sweep: list = []
        self._source_weights: list[complex] = []
        self._weight_spins: list[tuple[QDoubleSpinBox, QDoubleSpinBox]] = []
        self._sections: dict[str, dict[str, Any]] = {}
        self._build_ui()
        self.apply_palette(self._pal)
        self.retranslate_ui(self._lang)

    def _tr(self, key: str, fallback: str) -> str:
        return CATALOG.get(self._lang, CATALOG["en"]).get(key, fallback)

    def _pal_get(self, key: str, fallback: str) -> str:
        return str(self._pal.get(key, fallback))

    # ------------------------------------------------------------------
    # Collapsible splitter sections (same pattern as Elements tab el_splitter)
    # ------------------------------------------------------------------

    def _make_section(
        self,
        key: str,
        title_key: str,
        title_fallback: str,
        header_widgets: list[QWidget],
        body: QWidget,
        *,
        min_h: int,
        default_h: int,
        expanded: bool = True,
    ) -> QFrame:
        card = QFrame()
        card.setObjectName("InfoCard")
        slay = QVBoxLayout(card)
        slay.setContentsMargins(8, 6, 8, 6)
        slay.setSpacing(6)

        hdr_bar = QFrame(card)
        hdr_bar.setObjectName("SectionHeaderBar")
        hdr_bar.setFixedHeight(30)
        hrow = QHBoxLayout(hdr_bar)
        hrow.setContentsMargins(6, 2, 6, 2)
        hrow.setSpacing(6)
        tbtn = QPushButton("", hdr_bar)
        tbtn.setObjectName("SectionToggle")
        tbtn.setFlat(True)
        tbtn.setCursor(Qt.CursorShape.PointingHandCursor)
        tbtn.setFixedHeight(26)
        tbtn.setIconSize(QSize(14, 14))
        tbtn.clicked.connect(
            lambda _=False, k=key: self.set_section_expanded(
                k, not self.is_section_expanded(k)
            )
        )
        hrow.addWidget(tbtn)
        hrow.addStretch(1)
        for hw in header_widgets:
            hrow.addWidget(hw)
        slay.addWidget(hdr_bar)
        slay.addWidget(body, 1)

        if expanded:
            card.setMinimumHeight(int(min_h))
            card.setMaximumHeight(16777215)
            body.setVisible(True)
        else:
            body.setVisible(False)
            card.setMinimumHeight(self._HDR_H)
            card.setMaximumHeight(self._HDR_H)

        self._sections[key] = {
            "card": card,
            "toggle_btn": tbtn,
            "body": body,
            "title_key": title_key,
            "title_fallback": title_fallback,
            "expanded": bool(expanded),
            "min_h": int(min_h),
            "default_h": int(default_h),
            "saved_h": int(default_h),
        }
        self._refresh_section_header(key)
        return card

    def _refresh_section_header(self, key: str) -> None:
        entry = self._sections.get(key)
        if not entry:
            return
        icon_col = (
            self._pal_get("accent", "#2E8BFF")
            if entry["expanded"]
            else self._pal_get("text", "#ECEEF2")
        )
        tbtn: QPushButton = entry["toggle_btn"]
        tbtn.setIcon(
            make_disclosure_icon(entry["expanded"], color=icon_col, size=16)
        )
        tbtn.setIconSize(QSize(16, 16))
        title = self._tr(entry["title_key"], entry["title_fallback"]).replace("&", "&&")
        tbtn.setText(title)

    def is_section_expanded(self, key: str) -> bool:
        entry = self._sections.get(key)
        return bool(entry["expanded"]) if entry else True

    def set_section_expanded(self, key: str, expanded: bool) -> None:
        sections = self._sections
        if key not in sections:
            return
        keys = self._SECTION_KEYS
        cur_sizes = self.mp_splitter.sizes()
        for i, k in enumerate(keys):
            ent = sections[k]
            if ent["expanded"] and i < len(cur_sizes) and cur_sizes[i] > self._HDR_H + 12:
                ent["saved_h"] = int(cur_sizes[i])

        entry = sections[key]
        want = bool(expanded)
        entry["expanded"] = want
        hdr_h = self._HDR_H
        if want:
            entry["card"].setMinimumHeight(int(entry["min_h"]))
            entry["card"].setMaximumHeight(16777215)
            entry["body"].setVisible(True)
        else:
            entry["body"].setVisible(False)
            entry["card"].setMinimumHeight(hdr_h)
            entry["card"].setMaximumHeight(hdr_h)
        self._refresh_section_header(key)
        self._redistribute_splitter(cur_sizes)

    def _redistribute_splitter(self, prev_sizes: list[int] | None = None) -> None:
        sections = self._sections
        keys = self._SECTION_KEYS
        hdr_h = self._HDR_H
        any_exp = any(sections[k]["expanded"] for k in keys)
        self._mp_tail_stretch.setVisible(not any_exp)

        prev_sum = sum(prev_sizes) if prev_sizes else 0
        total_h = max(prev_sum, self.mp_splitter.height(), 560)
        if not any_exp:
            new_sizes = [hdr_h for _ in keys]
        else:
            fixed = sum(hdr_h for k in keys if not sections[k]["expanded"])
            avail = max(total_h - fixed, 160)
            exp_keys = [k for k in keys if sections[k]["expanded"]]
            weights = [
                max(int(sections[k]["saved_h"]), int(sections[k]["min_h"]))
                for k in exp_keys
            ]
            w_sum = sum(weights) or 1
            alloc = {
                k: max(int(sections[k]["min_h"]), int(round(avail * w / w_sum)))
                for k, w in zip(exp_keys, weights, strict=True)
            }
            new_sizes = [
                alloc[k] if sections[k]["expanded"] else hdr_h for k in keys
            ]
        self.mp_splitter.setSizes(new_sizes)
        self.mp_splitter.updateGeometry()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # -- top toolbar row ------------------------------------------------
        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)
        self.compute_btn = QPushButton()
        self.compute_btn.setObjectName("PrimaryButton")
        self.compute_btn.clicked.connect(self.compute_requested)
        self.export_btn = QPushButton()
        self.export_btn.setObjectName("ToolButton")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self.export_touchstone_requested)
        self.include_sweep_chk = QCheckBox()
        self.include_sweep_chk.setChecked(False)
        self.summary_lbl = QLabel()
        self.summary_lbl.setObjectName("MutedLabel")
        toolbar.addWidget(self.compute_btn)
        toolbar.addWidget(self.export_btn)
        toolbar.addWidget(self.include_sweep_chk)
        toolbar.addStretch(1)
        toolbar.addWidget(self.summary_lbl)
        root.addLayout(toolbar)

        # -- honest refusal card (pinned directly below top toolbar) --------
        self._refusal_box = QWidget()
        self._refusal_box.setObjectName("TabPage")
        ref_lay = QVBoxLayout(self._refusal_box)
        ref_lay.setContentsMargins(0, 0, 0, 0)
        ref_lay.setSpacing(0)
        self.refusal_lbl = QLabel()
        self.refusal_lbl.setObjectName("InfoCard")
        self.refusal_lbl.setWordWrap(True)
        self.refusal_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.refusal_lbl.setMinimumHeight(72)
        self.refusal_lbl.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.refusal_lbl.setContentsMargins(16, 18, 16, 18)
        self.refusal_lbl.setVisible(False)
        ref_lay.addWidget(self.refusal_lbl)
        ref_lay.addStretch(1)
        self._refusal_box.setVisible(False)
        root.addWidget(self._refusal_box, 1)

        # -- main vertical splitter container (like Elements tab) -----------
        self._content_widget = QWidget()
        self._content_widget.setObjectName("TabPage")
        content_lay = QVBoxLayout(self._content_widget)
        content_lay.setContentsMargins(0, 0, 0, 0)
        content_lay.setSpacing(0)

        self.mp_splitter = QSplitter(Qt.Orientation.Vertical)
        self.mp_splitter.setChildrenCollapsible(False)
        self.mp_splitter.setHandleWidth(6)

        # Section 1: S-Parameter Matrix (full width, resizable)
        self.s_table = self._make_table(min_h=84)
        self.s_sec = self._make_section(
            "s_matrix",
            "mp_s_matrix",
            "S-Parameter Matrix",
            [],
            self.s_table,
            min_h=124,
            default_h=210,
            expanded=True,
        )
        self.mp_splitter.addWidget(self.s_sec)

        # Section 2: MIMO ECC / Diversity Gain (full width, resizable)
        self.mimo_table = self._make_table(min_h=84)
        self.mimo_sec = self._make_section(
            "mimo_matrix",
            "mp_mimo_matrix",
            "MIMO ECC / Diversity Gain",
            [],
            self.mimo_table,
            min_h=124,
            default_h=210,
            expanded=True,
        )
        self.mp_splitter.addWidget(self.mimo_sec)

        # Section 3: Excitation Weights + Active Port Impedance & SWR
        self.btn_from_sources = QPushButton()
        self.btn_from_sources.setObjectName("ToolButton")
        self.btn_from_sources.setFixedHeight(26)
        self.btn_from_sources.clicked.connect(self.apply_source_weights)
        self.btn_uniform = QPushButton()
        self.btn_uniform.setObjectName("ToolButton")
        self.btn_uniform.setFixedHeight(26)
        self.btn_uniform.clicked.connect(self.apply_uniform_weights)
        self.btn_port1 = QPushButton()
        self.btn_port1.setObjectName("ToolButton")
        self.btn_port1.setFixedHeight(26)
        self.btn_port1.clicked.connect(self.apply_port1_weights)
        self.tarc_lbl = QLabel()
        self.tarc_lbl.setObjectName("MutedLabel")

        weights_body = QWidget()
        w_lay = QVBoxLayout(weights_body)
        w_lay.setContentsMargins(0, 0, 0, 0)
        w_lay.setSpacing(6)

        preset_row = QHBoxLayout()
        preset_row.setContentsMargins(0, 0, 0, 0)
        preset_row.setSpacing(6)
        preset_row.addWidget(self.btn_from_sources)
        preset_row.addWidget(self.btn_uniform)
        preset_row.addWidget(self.btn_port1)
        preset_row.addStretch(1)
        w_lay.addLayout(preset_row)

        self._weights_host = QWidget()
        self._weights_lay = QGridLayout(self._weights_host)
        self._weights_lay.setContentsMargins(2, 2, 2, 2)
        self._weights_lay.setHorizontalSpacing(14)
        self._weights_lay.setVerticalSpacing(5)
        self._weights_lay.setAlignment(
            Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft
        )

        self._weights_scroll = QScrollArea()
        self._weights_scroll.setWidgetResizable(True)
        self._weights_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._weights_scroll.setAlignment(
            Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft
        )
        self._weights_scroll.setMinimumHeight(40)
        self._weights_scroll.setWidget(self._weights_host)

        self.active_table = self._make_table(min_h=72)
        self.active_table.setColumnCount(4)
        self.active_table.verticalHeader().setVisible(False)
        for ci, cw in enumerate((64, 132, 148, 96)):
            self.active_table.setColumnWidth(ci, cw)

        self.weights_splitter = QSplitter(Qt.Orientation.Vertical)
        self.weights_splitter.setChildrenCollapsible(False)
        self.weights_splitter.setHandleWidth(5)
        self.weights_splitter.addWidget(self._weights_scroll)
        self.weights_splitter.addWidget(self.active_table)
        self.weights_splitter.setStretchFactor(0, 0)
        self.weights_splitter.setStretchFactor(1, 1)
        self.weights_splitter.setSizes([84, 160])
        w_lay.addWidget(self.weights_splitter, 1)

        self.weights_sec = self._make_section(
            "weights",
            "mp_weights",
            "Excitation Weights (Zero-Solve Active Metrics)",
            [self.tarc_lbl],
            weights_body,
            min_h=168,
            default_h=240,
            expanded=True,
        )
        self.mp_splitter.addWidget(self.weights_sec)

        # Section 4: Interactive S-Parameter Frequency Sweep (fits available room!)
        self.sweep_clear_pins_btn = QPushButton()
        self.sweep_clear_pins_btn.setObjectName("ToolButton")
        self.sweep_clear_pins_btn.setFixedHeight(24)
        self.sweep_clear_pins_btn.setEnabled(False)

        self.sweep_plot = SParamSweepPlot(palette=self._pal, lang=self._lang)
        self.sweep_fig = self.sweep_plot.fig
        self.sweep_canvas = self.sweep_plot.canvas
        self.sweep_ax = self.sweep_plot.ax
        self.sweep_clear_pins_btn.clicked.connect(self.sweep_plot.clear_pins)
        self.sweep_plot.pins_changed.connect(
            lambda count: self.sweep_clear_pins_btn.setEnabled(count > 0)
        )

        self.sweep_sec = self._make_section(
            "sweep",
            "mp_sweep_title",
            "S-Parameter Frequency Sweep",
            [self.sweep_clear_pins_btn],
            self.sweep_plot,
            min_h=170,
            default_h=240,
            expanded=False,
        )
        self.mp_splitter.addWidget(self.sweep_sec)

        self.mp_splitter.setStretchFactor(0, 3)
        self.mp_splitter.setStretchFactor(1, 3)
        self.mp_splitter.setStretchFactor(2, 3)
        self.mp_splitter.setStretchFactor(3, 4)
        self.mp_splitter.setSizes([210, 210, 240, self._HDR_H])
        content_lay.addWidget(self.mp_splitter, 1)

        self._mp_tail_stretch = QWidget()
        self._mp_tail_stretch.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding
        )
        self._mp_tail_stretch.setVisible(False)
        content_lay.addWidget(self._mp_tail_stretch, 1)

        root.addWidget(self._content_widget, 1)

    def _make_table(self, *, min_h: int = 84) -> QTableWidget:
        table = QTableWidget()
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        table.setMinimumHeight(min_h)
        table.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        polish_data_table(
            table,
            row_height=38,
            alternating=True,
            show_vertical_header=False,
            header_align=Qt.AlignmentFlag.AlignCenter,
        )
        hdr = table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        hdr.setStretchLastSection(True)
        hdr.setMinimumSectionSize(44)
        table.verticalHeader().setMinimumSectionSize(32)
        return table

    # ------------------------------------------------------------------
    # Refusal / results
    # ------------------------------------------------------------------

    def show_ready(self, summary: str = "") -> None:
        """Show the Multi-Port workspace ready to compute (clears refusal box)."""
        self.refusal_lbl.setVisible(False)
        self._refusal_box.setVisible(False)
        self._content_widget.setVisible(True)
        self.compute_btn.setEnabled(True)
        self.compute_btn.setToolTip("")
        self.include_sweep_chk.setEnabled(True)
        self.include_sweep_chk.setToolTip("")
        self.export_btn.setEnabled(False)
        for btn in (self.btn_from_sources, self.btn_uniform, self.btn_port1):
            btn.setEnabled(True)
        self.summary_lbl.setText(summary)

    def set_refusal(self, message: str) -> None:
        """Show the honest refusal (single source / 3D surface) instead of tables."""
        self._s_result = None
        self._mimo = None
        self._sweep = []
        self._source_weights = []
        self.sweep_plot.set_sweep([])
        self.refusal_lbl.setText(message)
        self.refusal_lbl.setVisible(True)
        self._refusal_box.setVisible(True)
        self._content_widget.setVisible(False)
        self.compute_btn.setEnabled(False)
        self.compute_btn.setToolTip(message)
        self.include_sweep_chk.setEnabled(False)
        self.include_sweep_chk.setToolTip(message)
        self.export_btn.setEnabled(False)
        self.export_btn.setToolTip(message)
        for btn in (self.btn_from_sources, self.btn_uniform, self.btn_port1):
            btn.setEnabled(False)
        self.summary_lbl.setText("")

    def set_results(
        self,
        s_result,
        mimo_report=None,
        sweep_results=None,
        *,
        source_weights: list[complex] | None = None,
    ) -> None:
        """Populate all sections from a cached :class:`SParamsResult`."""
        self._s_result = s_result
        self._mimo = mimo_report
        if source_weights is not None:
            self._source_weights = [complex(w) for w in source_weights]
        else:
            self._source_weights = [complex(w) for w in s_result.weights]
        self.refusal_lbl.setVisible(False)
        self._refusal_box.setVisible(False)
        self._content_widget.setVisible(True)
        self.compute_btn.setEnabled(True)
        self.compute_btn.setToolTip("")
        self.include_sweep_chk.setEnabled(True)
        self.include_sweep_chk.setToolTip("")
        self.export_btn.setEnabled(True)
        self.export_btn.setToolTip("")
        for btn in (self.btn_from_sources, self.btn_uniform, self.btn_port1):
            btn.setEnabled(True)

        self._populate_s_table(s_result)
        self._populate_mimo_table(mimo_report)
        self._rebuild_weight_spins(s_result, preferred_weights=list(s_result.weights))
        self._update_active_metrics()
        if sweep_results is not None:
            self.set_sweep_results(sweep_results)
            if len(sweep_results) >= 2:
                self.set_section_expanded("sweep", True)
        else:
            self.sweep_plot.set_sweep(self._sweep)

    def set_sweep_results(self, sweep_results: list) -> None:
        self._sweep = list(sweep_results or [])
        self.sweep_plot.set_sweep(self._sweep)

    # ------------------------------------------------------------------
    # Weight quick presets (all zero-solver-call!)
    # ------------------------------------------------------------------

    def _set_weights_silent_and_update(self, weights: list[complex]) -> None:
        if self._s_result is None or not self._weight_spins:
            return
        n = len(self._weight_spins)
        ws = (list(weights) + [0j] * n)[:n]
        for (amp, phase), w in zip(self._weight_spins, ws, strict=True):
            amp.blockSignals(True)
            phase.blockSignals(True)
            amp.setValue(abs(w))
            phase.setValue(math.degrees(math.atan2(w.imag, w.real)))
            amp.blockSignals(False)
            phase.blockSignals(False)
        self._update_active_metrics()
        self.weights_changed.emit(self.current_weights())

    def apply_source_weights(self) -> None:
        if self._s_result is None:
            return
        n = self._s_result.n_ports
        src = (
            self._source_weights
            if len(self._source_weights) == n
            else [1.0 + 0j] * n
        )
        self._set_weights_silent_and_update(src)

    def apply_uniform_weights(self) -> None:
        if self._s_result is None:
            return
        self._set_weights_silent_and_update([1.0 + 0j] * self._s_result.n_ports)

    def apply_port1_weights(self) -> None:
        if self._s_result is None:
            return
        n = self._s_result.n_ports
        self._set_weights_silent_and_update([1.0 + 0j] + [0j] * (n - 1))

    # ------------------------------------------------------------------
    # Table population
    # ------------------------------------------------------------------

    def _populate_s_table(self, s_result) -> None:
        s = np.asarray(s_result.s_params)
        sdb = s_result.s_db()
        n = s.shape[0]
        self.s_table.clear()
        self.s_table.setRowCount(n)
        self.s_table.setColumnCount(n)
        self.s_table.verticalHeader().setVisible(True)
        self.s_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Interactive
        )
        self.s_table.horizontalHeader().setStretchLastSection(n <= 6)
        self.s_table.setHorizontalHeaderLabels([f"P{j + 1}" for j in range(n)])
        self.s_table.setVerticalHeaderLabels([f"P{i + 1}" for i in range(n)])
        diag_bg = QColor(
            self._pal_get("table_header_bg", self._pal_get("pill_bg", "#E8ECF2"))
        )
        fg_col = QColor(self._pal_get("text", "#1A1D24"))
        for i in range(n):
            for j in range(n):
                entry = s[i, j]
                mag_db = _fmt_db(float(sdb[i, j]))
                phase_deg = math.degrees(math.atan2(entry.imag, entry.real))
                item = QTableWidgetItem(f"{mag_db} dB\n{phase_deg:.0f}°")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setForeground(fg_col)
                if i == j:
                    item.setBackground(diag_bg)
                self.s_table.setItem(i, j, item)
        self.s_table.resizeRowsToContents()
        for r in range(n):
            if self.s_table.rowHeight(r) < 38:
                self.s_table.setRowHeight(r, 38)
        min_w = 66 if n > 6 else 84
        autosize_table_columns(
            self.s_table,
            min_col_w=min_w,
            max_col_w=220,
            stretch_last=(n <= 6),
        )

    def _populate_mimo_table(self, mimo_report) -> None:
        ecc = np.asarray(mimo_report.ecc) if mimo_report is not None else None
        dg = (
            np.asarray(mimo_report.diversity_gain_db)
            if mimo_report is not None
            else None
        )
        n = (
            ecc.shape[0]
            if ecc is not None
            else (self._s_result.n_ports if self._s_result is not None else 0)
        )
        self.mimo_table.clear()
        self.mimo_table.setRowCount(n)
        self.mimo_table.setColumnCount(n)
        self.mimo_table.verticalHeader().setVisible(True)
        self.mimo_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Interactive
        )
        self.mimo_table.horizontalHeader().setStretchLastSection(n <= 6)
        self.mimo_table.setHorizontalHeaderLabels([f"P{j + 1}" for j in range(n)])
        self.mimo_table.setVerticalHeaderLabels([f"P{i + 1}" for i in range(n)])
        diag_bg = QColor(
            self._pal_get("table_header_bg", self._pal_get("pill_bg", "#E8ECF2"))
        )
        fg_col = QColor(self._pal_get("text", "#1A1D24"))
        for i in range(n):
            for j in range(n):
                if ecc is None or dg is None:
                    text = "—"
                else:
                    text = f"{float(ecc[i, j]):.4f}\n{float(dg[i, j]):.2f} dB"
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setForeground(fg_col)
                if i == j:
                    item.setBackground(diag_bg)
                self.mimo_table.setItem(i, j, item)
        self.mimo_table.resizeRowsToContents()
        for r in range(n):
            if self.mimo_table.rowHeight(r) < 38:
                self.mimo_table.setRowHeight(r, 38)
        min_w = 70 if n > 6 else 88
        autosize_table_columns(
            self.mimo_table,
            min_col_w=min_w,
            max_col_w=220,
            stretch_last=(n <= 6),
        )

    # ------------------------------------------------------------------
    # Excitation weights (zero solver calls — cached S-matrix only)
    # ------------------------------------------------------------------

    def _rebuild_weight_spins(
        self, s_result, *, preferred_weights: list[complex] | None = None
    ) -> None:
        n = int(np.asarray(s_result.s_params).shape[0])
        if preferred_weights is not None and len(preferred_weights) == n:
            init_w = [complex(w) for w in preferred_weights]
        else:
            init_w = [complex(w) for w in s_result.weights]
        init_w = (init_w + [0j] * n)[:n]

        while self._weights_lay.count():
            item = self._weights_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._weight_spins = []

        cols = 2 if n > 2 else n
        for i in range(n):
            cell = QWidget(self._weights_host)
            row = QHBoxLayout(cell)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)
            port_lbl = QLabel(f"P{i + 1}:")
            port_lbl.setMinimumWidth(28)
            amp = QDoubleSpinBox()
            amp.setRange(0.0, 100.0)
            amp.setSingleStep(0.1)
            amp.setDecimals(3)
            amp.setMinimumWidth(82)
            phase = QDoubleSpinBox()
            phase.setRange(-180.0, 180.0)
            phase.setSingleStep(5.0)
            phase.setDecimals(1)
            phase.setSuffix("°")
            phase.setMinimumWidth(88)
            amp.setValue(abs(init_w[i]))
            phase.setValue(math.degrees(math.atan2(init_w[i].imag, init_w[i].real)))
            amp.valueChanged.connect(self._on_weight_edited)
            phase.valueChanged.connect(self._on_weight_edited)
            row.addWidget(port_lbl)
            row.addWidget(amp)
            row.addWidget(phase)
            row.addStretch(1)
            self._weights_lay.addWidget(cell, i // cols, i % cols)
            self._weight_spins.append((amp, phase))

        n_rows = max(1, (n + cols - 1) // cols)
        pref_h = min(220, max(40, n_rows * 33 + 8))
        self._weights_scroll.setMaximumHeight(pref_h)
        cur_w = self.weights_splitter.sizes()
        tot_w = max(sum(cur_w), pref_h + 120)
        self.weights_splitter.setSizes([pref_h, max(tot_w - pref_h, 96)])

    def _on_weight_edited(self, *_args) -> None:
        """Re-evaluate active_* / TARC from the cached S-matrix — ZERO solver calls."""
        if self._s_result is None:
            return
        self._update_active_metrics()
        self.weights_changed.emit(self.current_weights())

    def current_weights(self) -> list[complex]:
        if not self._weight_spins:
            return [1 + 0j]
        return [
            amp.value() * complex(
                math.cos(math.radians(phase.value())),
                math.sin(math.radians(phase.value())),
            )
            for amp, phase in self._weight_spins
        ]

    def _update_active_metrics(self) -> None:
        s_result = self._s_result
        if s_result is None:
            return
        weights = self.current_weights()
        n = s_result.n_ports
        try:
            active_z, active_swr, tarc = s_result.active_for_weights(weights)
        except ValueError:
            active_z = [complex(math.inf, 0.0)] * n
            active_swr = [math.inf] * n
            tarc = float("nan")
        self.active_table.clear()
        self.active_table.setRowCount(n)
        self.active_table.setColumnCount(4)
        self.active_table.setHorizontalHeaderLabels(
            [
                self._tr("mp_col_port", "Port"),
                self._tr("mp_col_weight", "Weight"),
                self._tr("mp_col_active_z", "Active Z [Ω]"),
                self._tr("mp_col_active_swr", "Active SWR"),
            ]
        )
        fg_col = QColor(self._pal_get("text", "#1A1D24"))
        for i in range(n):
            w = weights[i] if i < len(weights) else 0j
            z_act = active_z[i]
            swr_act = active_swr[i]
            z_txt = (
                f"{z_act.real:.2f}{z_act.imag:+.2f}j"
                if (math.isfinite(z_act.real) and math.isfinite(z_act.imag))
                else "∞"
            )
            swr_txt = f"{swr_act:.2f}" if math.isfinite(swr_act) else "∞"
            w_ang = math.degrees(math.atan2(w.imag, w.real))
            vals = (f"P{i + 1}", f"{abs(w):.3g} ∠{w_ang:.1f}°", z_txt, swr_txt)
            for col, txt in enumerate(vals):
                it = QTableWidgetItem(txt)
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                it.setForeground(fg_col)
                self.active_table.setItem(i, col, it)
            self.active_table.setRowHeight(i, 28)
        autosize_table_columns(self.active_table, min_col_w=64, max_col_w=240)

        if math.isfinite(tarc):
            tarc_db = _fmt_db(20.0 * math.log10(tarc)) if tarc > 0 else "-inf"
            self.tarc_lbl.setText(f"TARC {tarc:.4f} ({tarc_db} dB)")
        else:
            self.tarc_lbl.setText("TARC —")

        parts = [f"{n}×{n}", f"{s_result.freq_hz / 1e6:.2f} MHz"]
        if n >= 2:
            isos = [
                s_result.isolation_db(i, j)
                for i in range(n)
                for j in range(n)
                if i != j
            ]
            min_iso = min(isos)
            iso_s = "∞" if math.isinf(min_iso) else f"{min_iso:.1f} dB"
            parts.append(f"Iso {iso_s}")
        if self._mimo is not None and n >= 2:
            off_ecc = [
                float(self._mimo.ecc[i, j])
                for i in range(n)
                for j in range(n)
                if i != j
            ]
            parts.append(f"ECC {max(off_ecc):.3f}")
        self.summary_lbl.setText(" · ".join(parts))

    # ------------------------------------------------------------------
    # Palette / retranslation (uses exact theme.py palette keys)
    # ------------------------------------------------------------------

    def apply_palette(self, pal: dict[str, str]) -> None:
        self._pal = dict(pal) if pal else dict(LIGHT_PALETTE)
        p = self._pal
        card_bg = str(p.get("table_bg", p.get("card_bg", "#FFFFFF")))
        border = str(p.get("border", "#D1D5DC"))
        err = str(p.get("err_color", "#D70015"))
        muted = str(p.get("muted", "#6E7380"))

        self.setStyleSheet("")
        self.refusal_lbl.setStyleSheet(
            f"background: {card_bg}; color: {err}; "
            f"border: 1px solid {border}; border-radius: 8px; "
            f"font-weight: 600; padding: 14px;"
        )
        self.tarc_lbl.setStyleSheet(f"color: {muted}; font-weight: 600;")
        self.summary_lbl.setStyleSheet(f"color: {muted};")
        self.sweep_plot.set_palette(self._pal)

        for key in list(self._sections):
            self._refresh_section_header(key)
        if self._s_result is not None:
            self._populate_s_table(self._s_result)
            self._populate_mimo_table(self._mimo)
            self._update_active_metrics()

    def retranslate_ui(self, lang: str) -> None:
        self._lang = lang
        self.compute_btn.setText(self._tr("mp_compute", "Compute S-Params / MIMO"))
        self.export_btn.setText(self._tr("mp_export_snp", "Export .sNp…"))
        self.include_sweep_chk.setText(self._tr("mp_include_sweep", "Include Sweep"))
        self.btn_from_sources.setText(
            self._tr("mp_btn_from_sources", "From Sources")
        )
        self.btn_uniform.setText(self._tr("mp_btn_uniform", "Uniform"))
        self.btn_port1.setText(self._tr("mp_btn_port1", "P1 Only"))
        self.sweep_clear_pins_btn.setText(
            self._tr("mp_btn_clear_pins", "Clear Pins")
        )
        for key in list(self._sections):
            self._refresh_section_header(key)
        self.active_table.setHorizontalHeaderLabels(
            [
                self._tr("mp_col_port", "Port"),
                self._tr("mp_col_weight", "Weight"),
                self._tr("mp_col_active_z", "Active Z [Ω]"),
                self._tr("mp_col_active_swr", "Active SWR"),
            ]
        )
        if not self.refusal_lbl.text():
            self.refusal_lbl.setText(
                self._tr(
                    "mp_refusal_default",
                    "Multi-port analysis needs at least two sources.",
                )
            )
        self.sweep_plot.set_lang(self._lang)
