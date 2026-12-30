"""TDR impedance profile view (AFB-07)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..analysis.tdr import compute_tdr_profile
from ..analysis.waterfall import compute_tdr_spectrogram
from .chart_plates import FreeSpacePlacer
from .controls import CleanComboBox
from .i18n import CATALOG
from .theme import DARK_PALETTE, ensure_sodium_colormap

_VF_PRESETS = [
    ("tdr_vf_free", "Free space (1.00)", 1.0),
    ("tdr_vf_foam", "Foam coax (0.85)", 0.85),
    ("tdr_vf_pe", "Solid PE coax (0.66)", 0.66),
    ("tdr_vf_custom", "Custom", None),
]
_WINDOWS = [
    ("tdr_win_hann", "Hann", "hann"),
    ("tdr_win_kaiser", "Kaiser", "kaiser"),
    ("tdr_win_rect", "Rectangular", "rectangular"),
]


class TdrPlotWidget(QWidget):
    pins_changed = Signal(int)
    view_mode_changed = Signal(str)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        palette: dict[str, Any] | None = None,
        lang: str = "en",
    ) -> None:
        super().__init__(parent)
        self._pal: dict[str, Any] = palette or DARK_PALETTE
        self._lang = lang if lang in CATALOG else "en"
        self._freqs: np.ndarray | None = None
        self._gamma: np.ndarray | None = None
        self._z0 = 50.0
        self.profile = None
        self.spectrogram = None
        self._view_mode = "profile"  # "profile" or "spectrogram"
        self._pinned_indices: list[int] = []
        self._pan_state: dict[str, Any] | None = None
        self._tracker: dict[str, Any] | None = None
        self._plate_groups: list[dict[str, Any]] = []
        self._orig_xlim: tuple[float, float] | None = None
        self._orig_ylim_z: tuple[float, float] | None = None
        self._orig_ylim_rho: tuple[float, float] | None = None
        self._updating = False
        self._fig = Figure(figsize=(5.4, 4.2), dpi=100)
        self._canvas = FigureCanvasQTAgg(self._fig)
        self._ax_z = None
        self._ax_rho = None
        self._canvas.mpl_connect("button_press_event", self._on_press)
        self._canvas.mpl_connect("motion_notify_event", self._on_motion)
        self._canvas.mpl_connect("button_release_event", self._on_release)
        self._canvas.mpl_connect("axes_leave_event", self._on_leave)
        self._canvas.mpl_connect("figure_leave_event", self._on_leave)
        self._canvas.mpl_connect("resize_event", self._on_resize)
        self._canvas.mpl_connect("scroll_event", lambda _event: None)

        self.vf_combo = CleanComboBox()
        self.vf_combo.setObjectName("CompactCombo")
        self.vf_combo.setFixedHeight(26)
        self.vf_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        self.vf_combo.setMinimumWidth(154)
        for _k, label, _value in _VF_PRESETS:
            self.vf_combo.addItem(label)
        self.vf_spin = QDoubleSpinBox()
        self.vf_spin.setObjectName("vf_spin")
        self.vf_spin.setFixedHeight(26)
        self.vf_spin.setRange(0.10, 1.00)
        self.vf_spin.setDecimals(2)
        self.vf_spin.setSingleStep(0.01)
        self.vf_spin.setValue(1.0)
        self.vf_spin.setMinimumWidth(68)
        self.vf_spin.setMaximumWidth(86)
        self.window_combo = CleanComboBox()
        self.window_combo.setObjectName("CompactCombo")
        self.window_combo.setFixedHeight(26)
        self.window_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        self.window_combo.setMinimumWidth(108)
        for _k, label, _value in _WINDOWS:
            self.window_combo.addItem(label)
        self.log_z_check = QCheckBox("Log Z")
        self.log_z_check.setObjectName("log_z_check")
        self.status_label = QLabel("")
        self.status_label.setObjectName("status_label")
        self.status_label.setWordWrap(True)
        self._vf_lbl = QLabel("Vf")
        self._win_lbl = QLabel("Window")
        self.vf_preset_combo = self.vf_combo
        self.window_combo_box = self.window_combo

        # Mode switcher (docked onto Sweep top bar by MainWindow)
        self.header_controls = QWidget(self)
        hlay = QHBoxLayout(self.header_controls)
        hlay.setContentsMargins(0, 0, 0, 0)
        hlay.setSpacing(6)
        mode_track = QFrame(self.header_controls)
        mode_track.setObjectName("SegTrack")
        mode_track.setFixedHeight(28)
        mlay = QHBoxLayout(mode_track)
        mlay.setContentsMargins(3, 2, 3, 2)
        mlay.setSpacing(2)
        self.btn_mode_profile = QPushButton("Z(x) / ρ(x)", mode_track)
        self.btn_mode_profile.setObjectName("SegButton")
        self.btn_mode_profile.setCheckable(True)
        self.btn_mode_profile.setChecked(True)
        self.btn_mode_spec = QPushButton("Wavelet", mode_track)
        self.btn_mode_spec.setObjectName("SegButton")
        self.btn_mode_spec.setCheckable(True)
        self.btn_mode_spec.setChecked(False)
        self.btn_mode_profile.clicked.connect(lambda: self.set_view_mode("profile"))
        self.btn_mode_spec.clicked.connect(lambda: self.set_view_mode("spectrogram"))
        mlay.addWidget(self.btn_mode_profile)
        mlay.addWidget(self.btn_mode_spec)
        hlay.addWidget(mode_track)

        self.clear_pins_btn = QPushButton("Clear Pins", self)
        self.clear_pins_btn.setObjectName("ToolButton")
        self.clear_pins_btn.setFixedHeight(26)
        self.clear_pins_btn.setEnabled(False)

        # Single compact parameter row above the TDR / Wavelet plot
        bar1 = QHBoxLayout()
        bar1.setContentsMargins(0, 0, 0, 0)
        bar1.setSpacing(6)
        bar1.addWidget(self._vf_lbl)
        bar1.addWidget(self.vf_combo)
        bar1.addWidget(self.vf_spin)
        bar1.addWidget(self._win_lbl)
        bar1.addWidget(self.window_combo)
        bar1.addWidget(self.log_z_check)
        bar1.addStretch(1)
        bar1.addWidget(self.header_controls)
        bar1.addWidget(self.clear_pins_btn)
        self._param_bar = bar1

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(5)
        lay.addLayout(bar1)
        lay.addWidget(self._canvas, 1)
        from .controls import install_rounded_viewport

        self._rounded_vp = install_rounded_viewport(self._canvas, palette=self._pal)
        lay.addWidget(self.status_label)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setMinimumSize(360, 320)
        self.vf_combo.currentIndexChanged.connect(self._on_vf_preset)
        self.vf_spin.valueChanged.connect(self._on_vf_spin)
        self.window_combo.currentIndexChanged.connect(self._recompute)
        self.log_z_check.toggled.connect(self._redraw)
        self.clear_pins_btn.clicked.connect(self.clear_pins)
        self._retranslate()
        self._redraw()

    def take_header_controls(self) -> QWidget:
        """Detach the mode SegTrack + Clear Pins bar so ``MainWindow`` can host
        them on Sweep's top row opposite the subview switcher."""
        self._param_bar.removeWidget(self.header_controls)
        return self.header_controls

    def set_vf_value(self, vf: float) -> None:
        """Sync velocity factor (e.g. from active Feedline coax preset)."""
        val = max(0.10, min(1.00, float(vf)))
        if abs(self.vf - val) < 1e-4:
            return
        self.vf_spin.setValue(val)

    def _retranslate(self) -> None:
        self._vf_lbl.setText(self._tr("tdr_vf_lbl", "Vf"))
        self._win_lbl.setText(self._tr("tdr_win_lbl", "Window"))
        self.log_z_check.setText(self._tr("tdr_log_z", "Log Z"))
        self.clear_pins_btn.setText(self._tr("mp_btn_clear_pins", "Clear Pins"))
        self.btn_mode_profile.setText(self._tr("tdr_mode_profile", "Z(x) / ρ(x)"))
        self.btn_mode_spec.setText(self._tr("tdr_mode_spec", "Wavelet / Waterfall"))
        for i, (key, fallback, _val) in enumerate(_VF_PRESETS):
            self.vf_combo.setItemText(i, self._tr(key, fallback))
        for i, (key, fallback, _val) in enumerate(_WINDOWS):
            self.window_combo.setItemText(i, self._tr(key, fallback))

    def _tr(self, key: str, fallback: str) -> str:
        return CATALOG.get(self._lang, CATALOG["en"]).get(
            key, CATALOG["en"].get(key, fallback)
        )

    @property
    def pinned_indices(self) -> list[int]:
        return list(self._pinned_indices)

    @property
    def vf(self) -> float:
        return float(self.vf_spin.value())

    @property
    def window(self) -> str:
        return _WINDOWS[self.window_combo.currentIndex()][2]

    def _on_vf_preset(self, idx: int) -> None:
        if self._updating:
            return
        value = _VF_PRESETS[idx][2]
        if value is not None:
            self._updating = True
            self.vf_spin.setValue(value)
            self._updating = False
            self._recompute()

    def _on_vf_spin(self, _value: float) -> None:
        if self._updating:
            return
        value = float(self.vf_spin.value())
        match = next(
            (
                i
                for i, (_key, _label, preset) in enumerate(_VF_PRESETS)
                if preset is not None and abs(preset - value) < 1e-9
            ),
            3,
        )
        if self.vf_combo.currentIndex() != match:
            self._updating = True
            self.vf_combo.setCurrentIndex(match)
            self._updating = False
        self._recompute()

    def set_sweep_data(self, freqs_hz, gamma, z0_ohm: float = 50.0) -> None:
        self._freqs = np.asarray(freqs_hz, dtype=float)
        self._gamma = np.asarray(gamma, dtype=complex)
        self._z0 = float(z0_ohm)
        self._pinned_indices.clear()
        self.clear_pins_btn.setEnabled(False)
        self.pins_changed.emit(0)
        self._recompute()

    def set_view_mode(self, mode: str) -> None:
        """Toggle between TDR Z(x)/rho(x) profile and Morlet CWT spectrogram (AFB-08)."""
        norm = (
            "spectrogram"
            if str(mode).lower() in ("spectrogram", "wavelet", "cwt")
            else "profile"
        )
        self._view_mode = norm
        is_spec = norm == "spectrogram"
        self.btn_mode_profile.setChecked(not is_spec)
        self.btn_mode_spec.setChecked(is_spec)
        self._vf_lbl.setEnabled(not is_spec)
        self.vf_combo.setEnabled(not is_spec)
        self.vf_spin.setEnabled(not is_spec)
        self.log_z_check.setVisible(not is_spec)
        self.clear_pins_btn.setVisible(not is_spec)
        self._redraw()
        self.view_mode_changed.emit(norm)

    def clear(self) -> None:
        self._freqs = None
        self._gamma = None
        self.profile = None
        self.spectrogram = None
        self._pinned_indices.clear()
        self.clear_pins_btn.setEnabled(False)
        self.pins_changed.emit(0)
        self._redraw()

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        if getattr(self, "_rounded_vp", None) is not None:
            self._rounded_vp.set_palette(palette)
        self._redraw()

    def set_lang(self, lang: str) -> None:
        self._lang = lang if lang in CATALOG else "en"
        self._retranslate()
        self._redraw()

    def _recompute(self, *_args: Any) -> None:
        if self._freqs is None or self._gamma is None:
            self._redraw()
            return
        try:
            self.profile = compute_tdr_profile(
                self._freqs,
                self._gamma,
                z0_ohm=self._z0,
                vf=self.vf,
                window=self.window,
            )
        except Exception as exc:  # noqa: BLE001 - surface guard errors in status
            self.profile = None
            self.spectrogram = None
            self.status_label.setText(str(exc))
            self._redraw()
            return
        try:
            self.spectrogram = compute_tdr_spectrogram(self.profile, n_scales=44)
        except Exception:  # noqa: BLE001
            self.spectrogram = None
        self._pinned_indices = [
            i for i in self._pinned_indices if i < len(self.profile.distance_m)
        ]
        self.clear_pins_btn.setEnabled(bool(self._pinned_indices))
        self._redraw()

    def reset_view(self) -> None:
        if self._ax_z is not None and self._orig_xlim:
            self._ax_z.set_xlim(*self._orig_xlim)
        if self._ax_z is not None and self._orig_ylim_z:
            self._ax_z.set_ylim(*self._orig_ylim_z)
        if self._ax_rho is not None and self._orig_ylim_rho:
            self._ax_rho.set_ylim(*self._orig_ylim_rho)
        self._relayout_plates(force=True)
        self._canvas.draw_idle()

    def clear_pins(self) -> None:
        if self._pinned_indices:
            self._pinned_indices.clear()
        self.clear_pins_btn.setEnabled(False)
        self._redraw()
        self.pins_changed.emit(0)

    def toggle_pin_index(self, idx: int) -> None:
        if self.profile is None or idx < 0 or idx >= len(self.profile.distance_m):
            return
        if idx in self._pinned_indices:
            self._pinned_indices.remove(idx)
        else:
            if len(self._pinned_indices) >= 8:
                self._pinned_indices.pop(0)
            self._pinned_indices.append(idx)
        self.clear_pins_btn.setEnabled(bool(self._pinned_indices))
        self._redraw()
        self.pins_changed.emit(len(self._pinned_indices))

    def _axes_size_pt(self, ax) -> tuple[float, float]:
        fig_w_in, fig_h_in = self._fig.get_size_inches()
        pos = ax.get_position()
        return (
            max(140.0, float(pos.width) * fig_w_in * 72.0),
            max(60.0, float(pos.height) * fig_h_in * 72.0),
        )

    def _relayout_plates(self, *, force: bool = False) -> None:
        if not self._plate_groups:
            return
        for grp in self._plate_groups:
            ax = grp["ax"]
            if ax not in self._fig.axes:
                continue
            w_pt, h_pt = self._axes_size_pt(ax)
            xlim = tuple(float(v) for v in ax.get_xlim())
            ylim = tuple(float(v) for v in ax.get_ylim())
            if (
                not force
                and grp.get("last_lim") == (xlim, ylim)
                and abs(w_pt - grp.get("last_w", 0.0)) < 4.0
                and abs(h_pt - grp.get("last_h", 0.0)) < 4.0
            ):
                continue
            placer = FreeSpacePlacer(xlim, ylim, ax_w_pt=w_pt, ax_h_pt=h_pt)
            for cx, cy, cw in grp["curves"]:
                placer.add_curve(cx, cy, weight=cw)
            for hl in grp.get("hlines", ()):
                placer.add_hline(hl)
            for _ann, px, py, _txt in grp["items"]:
                if xlim[0] <= px <= xlim[1] and ylim[0] <= py <= ylim[1]:
                    placer.add_marker(px, py)
            for ann, px, py, txt in grp["items"]:
                in_view = (
                    xlim[0] <= px <= xlim[1] and ylim[0] <= py <= ylim[1]
                )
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

    def _on_resize(self, _event) -> None:
        self._relayout_plates(force=False)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if self._ax_z is None:
            super().keyPressEvent(event)
            return
        key = event.key()
        x0, x1 = self._ax_z.get_xlim()
        dx = 0.08 * (x1 - x0)
        yz0, yz1 = self._ax_z.get_ylim()
        dyz = 0.08 * (yz1 - yz0)
        yr0, yr1 = self._ax_rho.get_ylim()
        dyr = 0.08 * (yr1 - yr0)
        if key == Qt.Key.Key_Left:
            self._ax_z.set_xlim(x0 - dx, x1 - dx)
        elif key == Qt.Key.Key_Right:
            self._ax_z.set_xlim(x0 + dx, x1 + dx)
        elif key == Qt.Key.Key_Up:
            self._ax_z.set_ylim(yz0 + dyz, yz1 + dyz)
            self._ax_rho.set_ylim(yr0 + dyr, yr1 + dyr)
        elif key == Qt.Key.Key_Down:
            self._ax_z.set_ylim(yz0 - dyz, yz1 - dyz)
            self._ax_rho.set_ylim(yr0 - dyr, yr1 - dyr)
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
        self._relayout_plates(force=True)
        self._canvas.draw_idle()

    def _hide_tracker(self) -> None:
        if self._tracker:
            for art in self._tracker["artists"]:
                if art is not None and art.get_visible():
                    art.set_visible(False)
            self._canvas.draw_idle()

    def _on_leave(self, _event) -> None:
        self._hide_tracker()

    def update_tracker_at(self, ax, xdata: float) -> str | None:
        if (
            self.profile is None
            or self._tracker is None
            or not math.isfinite(xdata)
        ):
            return None
        p = self.profile
        idx = int(np.argmin(np.abs(p.distance_m - xdata)))
        x = float(p.distance_m[idx])
        z = float(p.z_ohm[idx])
        rho = float(p.rho[idx])
        tr = self._tracker
        tr["vline_z"].set_xdata([x, x])
        tr["vline_z"].set_visible(True)
        tr["vline_r"].set_xdata([x, x])
        tr["vline_r"].set_visible(True)
        tr["dot_z"].set_data([x], [z if math.isfinite(z) else float("nan")])
        tr["dot_z"].set_visible(math.isfinite(z))
        tr["dot_r"].set_data([x], [rho])
        tr["dot_r"].set_visible(True)
        txt = f"x = {x:.3f} m\nZ = {z:.1f} Ω\nρ = {rho:.3f}"
        callout = tr["callout_r"] if ax is self._ax_rho else tr["callout_z"]
        other = tr["callout_z"] if ax is self._ax_rho else tr["callout_r"]
        other.set_visible(False)
        callout.xy = (x, rho if ax is self._ax_rho else (z if math.isfinite(z) else 0.0))
        callout.set_text(txt)
        xlim = self._ax_z.get_xlim()
        right_side = xlim[1] > xlim[0] and (x - xlim[0]) / (xlim[1] - xlim[0]) > 0.65
        callout.set_position((-14, 14) if right_side else (14, 14))
        callout.set_ha("right" if right_side else "left")
        callout.set_va("bottom")
        callout.set_visible(True)
        self._canvas.draw_idle()
        return txt

    def _on_press(self, event) -> None:
        if event.dblclick:
            self._pan_state = None
            self.reset_view()
            return
        if event.inaxes is not None and event.button in (1, 2, 3):
            self._pan_state = {
                "button": event.button,
                "x_px": float(event.x),
                "y_px": float(event.y),
                "xdata": event.xdata,
                "bbox": event.inaxes.bbox,
                "xlim": self._ax_z.get_xlim(),
                "ylim_z": self._ax_z.get_ylim(),
                "ylim_r": self._ax_rho.get_ylim(),
                "moved": False,
            }

    def _on_motion(self, event) -> None:
        if self._pan_state is not None and self._ax_z is not None:
            st = self._pan_state
            dx_px = float(event.x) - st["x_px"]
            dy_px = float(event.y) - st["y_px"]
            if not st["moved"] and math.hypot(dx_px, dy_px) > 4.0:
                st["moved"] = True
                self._hide_tracker()
            if st["moved"]:
                bw = max(float(st["bbox"].width), 1.0)
                bh = max(float(st["bbox"].height), 1.0)
                x0, x1 = st["xlim"]
                self._ax_z.set_xlim(
                    x0 - (dx_px / bw) * (x1 - x0), x1 - (dx_px / bw) * (x1 - x0)
                )
                yz0, yz1 = st["ylim_z"]
                self._ax_z.set_ylim(
                    yz0 - (dy_px / bh) * (yz1 - yz0), yz1 - (dy_px / bh) * (yz1 - yz0)
                )
                yr0, yr1 = st["ylim_r"]
                self._ax_rho.set_ylim(
                    yr0 - (dy_px / bh) * (yr1 - yr0), yr1 - (dy_px / bh) * (yr1 - yr0)
                )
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
        if st["button"] == 1 and st["xdata"] is not None and self.profile is not None:
            idx = int(np.argmin(np.abs(self.profile.distance_m - float(st["xdata"]))))
            self.toggle_pin_index(idx)
        elif st["button"] == 3:
            self.clear_pins()

    def _redraw(self) -> None:
        pal = self._pal
        self._fig.clear()
        self._fig.patch.set_facecolor(pal["panel_bg"])
        self._plate_groups = []
        self._tracker = None
        if self._view_mode == "spectrogram":
            self._redraw_spectrogram(pal)
            return
        self._fig.subplots_adjust(left=0.12, right=0.88, top=0.93, bottom=0.20)
        ax = self._fig.add_subplot(111)
        ax.set_facecolor(pal["axes_bg"])
        ax2 = ax.twinx()
        ax2.set_facecolor(pal["axes_bg"])
        self._ax_z = ax
        self._ax_rho = ax2
        for axis in (ax, ax2):
            for spine in axis.spines.values():
                spine.set_color(pal["spine"])
            axis.tick_params(colors=pal["muted"])
            axis.grid(True, color=pal["grid"], lw=0.6, alpha=0.8)
        ax.set_xlabel(self._tr("tdr_distance", "Distance [m]"), color=pal["text"])
        ax.set_ylabel(self._tr("tdr_z", "Z(x) [Ω]"), color=pal["r_trace"])
        ax2.set_ylabel(self._tr("tdr_rho", "ρ(x)"), color=pal["x_trace"])
        ax2.set_ylim(-1.05, 1.05)
        if self.profile is not None:
            p = self.profile
            z = np.asarray(p.z_ohm, dtype=float).copy()
            if self.log_z_check.isChecked():
                ax.set_yscale("log")
                zd = np.where(
                    (z > 0) & np.isfinite(z), np.clip(z, 1e-2, 1e6), np.nan
                )
                ax.plot(p.distance_m, zd, color=pal["r_trace"], lw=1.4)
                finite = zd[np.isfinite(zd)]
                if finite.size:
                    ax.set_ylim(
                        max(1e-2, float(np.min(finite)) * 0.5),
                        min(1e6, float(np.max(finite)) * 2.0),
                    )
            else:
                ax.set_yscale("linear")
                zd = np.where(np.isfinite(z), np.clip(z, -1e5, 1e5), np.nan)
                ax.plot(p.distance_m, zd, color=pal["r_trace"], lw=1.4)
                finite = zd[np.isfinite(zd)]
                if finite.size:
                    ax.set_ylim(
                        min(0.0, float(np.min(finite)) * 1.1),
                        max(float(np.max(finite)) * 1.1, self._z0 * 1.2),
                    )
            ax.axhline(self._z0, color=pal["muted"], ls="--", lw=1.0)
            ax2.plot(p.distance_m, p.rho, color=pal["x_trace"], lw=1.2)
            ax.set_xlim(float(p.distance_m[0]), float(p.distance_m[-1]))
            self._orig_xlim = ax.get_xlim()
            self._orig_ylim_z = ax.get_ylim()
            self._orig_ylim_rho = ax2.get_ylim()
            items: list[tuple[Any, float, float, str]] = []
            for peak in p.peaks:
                x = float(peak["distance_m"])
                ax.axvline(x, color=pal["accent"], lw=1.0, ls=":")
                yv = float(peak.get("z_after_ohm") or 0.0)
                if not math.isfinite(yv):
                    finite_z = np.asarray(p.z_ohm, dtype=float)
                    finite_z = finite_z[np.isfinite(finite_z)]
                    yv = float(np.nanmedian(finite_z)) if finite_z.size else 0.0
                inst = bool(pal.get("instrument_mode", False))
                tdr_arrow: dict[str, Any] = dict(
                    arrowstyle="-",
                    color=pal["accent"],
                    lw=0.95 if inst else 0.85,
                    alpha=0.92 if inst else 0.85,
                )
                if inst:
                    tdr_arrow["connectionstyle"] = "angle,angleA=0,angleB=90,rad=0"
                ann = ax.annotate(
                    f"{x:.2f} m",
                    xy=(x, yv),
                    xytext=(0.5, 0.5),
                    textcoords="axes fraction",
                    fontsize=7.6,
                    fontweight="bold",
                    family="monospace" if inst else "sans-serif",
                    color=pal["text"],
                    ha="center",
                    va="center",
                    zorder=8,
                    bbox=dict(
                        boxstyle="square,pad=0.26" if inst else "round,pad=0.28",
                        facecolor="#0B0601" if inst else pal["card_bg"],
                        edgecolor=pal["accent"],
                        linewidth=1.1 if inst else 0.95,
                        alpha=0.95 if inst else 0.92,
                    ),
                    arrowprops=tdr_arrow,
                )
                ann.set_in_layout(False)
                items.append((ann, x, yv, f"{x:.2f} m"))
            for idx in self._pinned_indices:
                if idx < len(p.distance_m):
                    ax.plot(
                        [p.distance_m[idx]],
                        [p.z_ohm[idx] if math.isfinite(p.z_ohm[idx]) else 0.0],
                        marker="o",
                        ms=6,
                        mfc=pal["accent"],
                        mec=pal["text"],
                        mew=1.2,
                        linestyle="none",
                        zorder=9,
                    )
            if items:
                self._plate_groups.append(
                    {
                        "ax": ax,
                        "curves": [
                            (
                                p.distance_m,
                                np.where(
                                    np.isfinite(z), np.clip(z, -1e5, 1e5), np.nan
                                ),
                                1.0,
                            )
                        ],
                        "hlines": (self._z0,),
                        "items": items,
                    }
                )
            text = (
                f"Δx ≈ {p.resolution_m:.2f} m  BW {p.bandwidth_hz / 1e6:.1f} MHz"
                + (f"  ⚠ {p.warnings[0]}" if p.warnings else "")
            )
            self.status_label.setText(text)
            color = pal["warn_fg"] if p.warnings else pal["muted"]
            self.status_label.setStyleSheet(f"color: {color};")
        else:
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            self._orig_xlim = (0.0, 1.0)
            self._orig_ylim_z = (0.0, 1.0)
            self._orig_ylim_rho = (-1.05, 1.05)
            self.status_label.setText("")

        def _make_callout(axis, color: str):
            return axis.annotate(
                "",
                xy=(0, 0),
                xytext=(14, 14),
                textcoords="offset points",
                fontsize=7.6,
                color=pal["text"],
                ha="left",
                va="bottom",
                zorder=10,
                visible=False,
                bbox=dict(
                    boxstyle="round,pad=0.3",
                    facecolor=pal["card_bg"],
                    edgecolor=color,
                    linewidth=0.9,
                    alpha=0.95,
                ),
            )

        self._tracker = {
            "vline_z": ax.axvline(0, color=pal["accent"], lw=0.9, ls="--", visible=False),
            "vline_r": ax2.axvline(0, color=pal["accent"], lw=0.9, ls="--", visible=False),
            "dot_z": ax.plot(
                [], [], marker="o", ms=5, mfc=pal["r_trace"], mec=pal["text"],
                linestyle="none", zorder=9,
            )[0],
            "dot_r": ax2.plot(
                [], [], marker="o", ms=5, mfc=pal["x_trace"], mec=pal["text"],
                linestyle="none", zorder=9,
            )[0],
            "callout_z": _make_callout(ax, pal["r_trace"]),
            "callout_r": _make_callout(ax2, pal["x_trace"]),
            "artists": [],
        }
        self._tracker["artists"] = [
            self._tracker[key]
            for key in ("vline_z", "vline_r", "dot_z", "dot_r", "callout_z", "callout_r")
        ]
        self._relayout_plates(force=True)
        self._canvas.draw_idle()

    def _redraw_spectrogram(self, pal: dict[str, Any]) -> None:
        """Render Morlet CWT time-frequency ringing spectrogram (AFB-08 §6)."""
        self._fig.subplots_adjust(left=0.13, right=0.88, top=0.92, bottom=0.20)
        ax = self._fig.add_subplot(111)
        ax.set_facecolor(pal["axes_bg"])
        self._ax_z = ax
        self._ax_rho = None
        for spine in ax.spines.values():
            spine.set_color(pal["spine"])
        ax.tick_params(colors=pal["muted"])
        spec = self.spectrogram
        ru = self._lang == "ru"
        if spec is None or spec.power_db.size == 0:
            ax.axis("off")
            msg = (
                "Выполните широкополосную развёртку для вейвлет-спектрограммы"
                if ru
                else "Run a wideband sweep for the Morlet CWT spectrogram"
            )
            ax.text(
                0.5,
                0.5,
                msg,
                ha="center",
                va="center",
                color=pal["muted"],
                transform=ax.transAxes,
            )
            self.status_label.setText(self._tr("tdr_spec_note", ""))
            self.status_label.setStyleSheet(f"color: {pal['muted']};")
            self._canvas.draw_idle()
            return

        t_ns = spec.time_s * 1e9
        f_mhz = spec.freqs_hz / 1e6
        order = np.argsort(f_mhz)
        f_sorted = f_mhz[order]
        p_db = spec.power_db[order, :]
        vmax = float(np.nanmax(p_db))
        vmin = max(vmax - 40.0, float(np.nanmin(p_db)))
        inst = bool(pal.get("instrument_mode", False))
        cmap_name = ensure_sodium_colormap() if inst else "inferno"
        mesh = ax.pcolormesh(
            t_ns,
            f_sorted,
            p_db,
            shading="auto",
            cmap=cmap_name,
            vmin=vmin,
            vmax=vmax,
        )
        cbar = self._fig.colorbar(mesh, ax=ax, pad=0.02)
        cbar.ax.tick_params(colors=pal["muted"], labelsize=8)
        cbar.set_label("dB", color=pal["muted"], fontsize=8)
        ax.set_xlabel("Время [нс]" if ru else "Time [ns]", color=pal["text"])
        ax.set_ylabel("Частота [МГц]" if ru else "Frequency [MHz]", color=pal["text"])
        ax.set_title(
            self._tr("tdr_mode_spec", "Wavelet / Waterfall"),
            color=pal["text"],
            fontsize=9.5,
            fontweight="bold",
            pad=5,
        )
        peak_mhz = spec.peak_freq_hz() / 1e6
        note = self._tr(
            "tdr_spec_note",
            "Morlet CWT (ω₀=6) — high-Q ringing appears as a persistent horizontal ridge.",
        )
        self.status_label.setText(f"Peak ridge ≈ {peak_mhz:.2f} MHz · {note}")
        self.status_label.setStyleSheet(f"color: {pal['muted']};")
        self._canvas.draw_idle()

    def has_data(self) -> bool:
        """Return True when the active TDR / Wavelet sub-view has data."""
        if self._view_mode == "spectrogram":
            return (
                self.spectrogram is not None
                and self.spectrogram.power_db.size > 0
            )
        return self.profile is not None

    def save_png(self, path: str) -> bool:
        """Save the active TDR profile or Wavelet spectrogram figure to PNG."""
        if not self.has_data():
            return False
        self._canvas.draw()
        self._fig.savefig(
            str(path),
            dpi=200,
            facecolor=self._fig.get_facecolor(),
        )
        return True

    def save_csv(self, path: str) -> bool:
        """Export active TDR profile or Wavelet spectrogram data to CSV."""
        if self._view_mode == "spectrogram":
            spec = self.spectrogram
            if spec is None or spec.power_db.size == 0:
                return False
            import csv
            from pathlib import Path

            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            t_ns = spec.time_s * 1e9
            f_mhz = spec.freqs_hz / 1e6
            order = np.argsort(f_mhz)
            with p.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["freq_mhz", "time_ns", "power_db"])
                for fi in order:
                    f_val = f"{float(f_mhz[fi]):.8g}"
                    row_db = spec.power_db[fi]
                    for ti in range(len(t_ns)):
                        w.writerow(
                            [f_val, f"{float(t_ns[ti]):.8g}", f"{float(row_db[ti]):.6f}"]
                        )
            return True
        if self.profile is None:
            return False
        from ..analysis.tdr import write_tdr_csv

        write_tdr_csv(self.profile, path, force=True)
        return True
