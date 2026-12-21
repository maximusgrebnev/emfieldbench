"""Theme-aware embedded frequency-sweep plot (R, jX, and SWR vs frequency).

Plots directly from the engine's ``SweepDataset`` so GUI charts and CLI
sweeps share a single source of truth.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import QVBoxLayout, QWidget

from .theme import DARK_PALETTE


class SweepPlotCanvas(QWidget):
    """Embedded dual-panel impedance (R / jX) and SWR vs frequency plot."""

    def __init__(self, parent: QWidget | None = None, *,
                 palette: dict[str, Any] | None = None,
                 lang: str = "en") -> None:
        super().__init__(parent)
        self._pal: dict[str, Any] = palette or DARK_PALETTE
        self._lang = lang
        self._ds = None
        self._fig = Figure(figsize=(5.4, 4.2), dpi=100)
        self._canvas = FigureCanvasQTAgg(self._fig)
        self._ax_z = None
        self._ax_s = None
        self._orig_xlim = None
        self._orig_ylim_z = None
        self._orig_ylim_s = None
        self._pan_state = None
        self._canvas.mpl_connect("scroll_event", self._on_scroll)
        self._canvas.mpl_connect("button_press_event", self._on_press)
        self._canvas.mpl_connect("motion_notify_event", self._on_motion)
        self._canvas.mpl_connect("button_release_event", self._on_release)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self._canvas)
        self.setMinimumSize(360, 320)
        self._redraw()

    def reset_view(self) -> None:
        if self._ax_z is not None and self._orig_xlim is not None:
            self._ax_z.set_xlim(*self._orig_xlim)
            if self._orig_ylim_z is not None:
                self._ax_z.set_ylim(*self._orig_ylim_z)
        if self._ax_s is not None and self._orig_ylim_s is not None:
            self._ax_s.set_ylim(*self._orig_ylim_s)
        self._canvas.draw_idle()

    def _on_scroll(self, event) -> None:
        if event.inaxes is None or event.xdata is None:
            return
        if self._ax_z is None or self._ax_s is None:
            return
        step = float(getattr(event, "step", 0.0))
        if step == 0.0:
            return
        # Gentle continuous zoom factor centered on cursor frequency
        scale = float(np.exp(-step * 0.085))
        x0, x1 = self._ax_z.get_xlim()
        xc = float(event.xdata)
        nx0 = xc - (xc - x0) * scale
        nx1 = xc + (x1 - xc) * scale
        if nx1 - nx0 > 1e-6:
            self._ax_z.set_xlim(nx0, nx1)
            self._canvas.draw_idle()

    def _on_press(self, event) -> None:
        if event.dblclick:
            self.reset_view()
            return
        if event.inaxes is not None and event.button in (1, 2, 3):
            self._pan_state = (
                event.xdata,
                self._ax_z.get_xlim() if self._ax_z else None,
            )

    def _on_motion(self, event) -> None:
        if (self._pan_state is None or event.xdata is None
                or self._ax_z is None):
            return
        x_start, xlim = self._pan_state
        if x_start is None or xlim is None:
            return
        dx = float(event.xdata) - float(x_start)
        self._ax_z.set_xlim(xlim[0] - dx, xlim[1] - dx)
        self._canvas.draw_idle()

    def _on_release(self, _event) -> None:
        self._pan_state = None

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self._redraw()

    def set_lang(self, lang: str) -> None:
        self._lang = lang
        self._redraw()

    def set_sweep(self, ds) -> None:
        """Bind a fresh ``SweepDataset`` (or ``None`` to clear)."""
        self._ds = ds
        self._redraw()

    def clear(self) -> None:
        self.set_sweep(None)

    def _redraw(self) -> None:
        pal = self._pal
        ru = self._lang == "ru"
        self._fig.clear()
        self._fig.patch.set_facecolor(pal["plot_bg"])

        if self._ds is None or not getattr(self._ds, "points", None):
            self._ax_z = self._ax_s = None
            self._orig_xlim = self._orig_ylim_z = self._orig_ylim_s = None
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

        ax_z = self._fig.add_subplot(211)
        ax_s = self._fig.add_subplot(212, sharex=ax_z)
        self._ax_z = ax_z
        self._ax_s = ax_s
        self._fig.subplots_adjust(left=0.13, right=0.87, top=0.90,
                                  bottom=0.12, hspace=0.22)

        for ax in (ax_z, ax_s):
            ax.set_facecolor(pal["axes_bg"])
            ax.grid(True, color=pal["grid"], linewidth=0.7, alpha=0.85)
            ax.tick_params(colors=pal["muted"], labelsize=8.5)
            for sp in ax.spines.values():
                sp.set_color(pal["spine"])

        # Top panel: R [ohm] on left, jX [ohm] on right
        r_col = pal.get("r_trace", pal["accent"])
        x_col = pal.get("x_trace", "#FF9F0A")
        l1 = ax_z.plot(f_mhz, r_ohm, color=r_col, lw=1.9, marker="o",
                       ms=3.2, label="R [Ω]")
        ax_z.set_ylabel("R [Ω]", color=r_col, fontsize=9)
        ax_z.tick_params(axis="y", colors=r_col, labelsize=8.5)
        ax_z.tick_params(axis="x", labelbottom=False)

        ax_x = ax_z.twinx()
        ax_x.axhline(0.0, color=pal["muted"], ls="--", lw=0.8, alpha=0.6)
        l2 = ax_x.plot(f_mhz, x_ohm, color=x_col, lw=1.7, ls="-",
                       marker="s", ms=2.8, label="jX [Ω]")
        ax_x.set_ylabel("jX [Ω]", color=x_col, fontsize=9)
        ax_x.tick_params(axis="y", colors=x_col, labelsize=8.5)
        for sp in ax_x.spines.values():
            sp.set_color(pal["spine"])

        lines = l1 + l2
        labels = [ln.get_label() for ln in lines]
        leg = ax_z.legend(lines, labels, loc="upper right", frameon=True,
                          fontsize=8, facecolor=pal["card_bg"],
                          edgecolor=pal["border"])
        for t in leg.get_texts():
            t.set_color(pal["text"])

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
        ax_s.plot(f_mhz, swr_plot, color=swr_col, lw=2.0, marker="o", ms=3.2)
        ax_s.axhline(2.0, color=pal["muted"], ls=":", lw=0.9, alpha=0.8)
        ax_s.set_ylim(1.0, cap)
        ax_s.set_ylabel("КСВ" if ru else "SWR", color=swr_col, fontsize=9)
        ax_s.set_xlabel("Частота [МГц]" if ru else "Frequency [MHz]",
                        color=pal["text"], fontsize=9)
        if best_i >= 0 and np.isfinite(swr[best_i]):
            bf, bs = float(f_mhz[best_i]), float(swr[best_i])
            if bs <= cap:
                ax_s.scatter([bf], [bs], color=pal.get("smith_gold", "#FFD60A"),
                             edgecolors=pal["text"], s=36, zorder=5)
                lbl = f"min {bs:.2f} @ {bf:.3f} MHz"
                ax_s.annotate(lbl, xy=(bf, bs), xytext=(8, 8),
                              textcoords="offset points",
                              color=pal["text"], fontsize=8,
                              bbox=dict(boxstyle="round,pad=0.25",
                                        fc=pal["card_bg"], ec=pal["border"],
                                        alpha=0.9))
        self._orig_xlim = ax_z.get_xlim()
        self._orig_ylim_z = ax_z.get_ylim()
        self._orig_ylim_s = ax_s.get_ylim()
        self._canvas.draw_idle()
