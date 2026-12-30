from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..analysis.waterfall import PatternWaterfallResult, compute_pattern_waterfall
from ..model.hashing import document_model_hash
from .controls import CleanComboBox, disable_wheel_scroll, make_cmap_swatch_icon
from .i18n import CATALOG
from .theme import DARK_PALETTE
from .view3d import waterfall_scene
from .viewport_qt import CMAP_GROUPS, Viewport3D
from .workers import ComputeWorker

__all__ = ["PatternWaterfallWidget"]


class PatternWaterfallWidget(QWidget):
    """3D PyVista Pattern Waterfall viewer matching the 3D View tab look,
    controls, camera navigation, HUD card, and progress indicator.

    Frequency range and point count stay locked to the Solve / Sweep panel;
    opening the view or changing Step / Cut triggers automatic background
    recomputation while visual controls update instantaneously.
    """

    compute_requested = Signal(dict)
    result_ready = Signal(object)
    result_available_changed = Signal(bool)
    cli_command_logged = Signal(str)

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
        self._doc: Any = None
        self._doc_hash: Any = None
        self._f_start_hz = 13.5e6
        self._f_stop_hz = 14.5e6
        self._n_pts = 11
        self._backend_name: str | None = None
        self.result: PatternWaterfallResult | None = None
        self._scene: dict[str, Any] | None = None
        self._cache: dict[tuple[Any, ...], PatternWaterfallResult] = {}
        self._external_runner = False
        self._worker: ComputeWorker | None = None
        self._cancel_event: threading.Event | None = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(5)
        self._main_layout = lay

        # ---- Camera bar (docked onto Sweep top bar by MainWindow to mirror 3D View) ----
        self.camera_bar = QWidget(self)
        cam_lay = QHBoxLayout(self.camera_bar)
        cam_lay.setContentsMargins(0, 0, 0, 0)
        cam_lay.setSpacing(6)

        nav_track = QFrame(self.camera_bar)
        nav_track.setObjectName("SegTrack")
        nav_track.setFixedHeight(28)
        nlay = QHBoxLayout(nav_track)
        nlay.setContentsMargins(3, 2, 3, 2)
        nlay.setSpacing(2)
        self.orbit_btn = QPushButton(self.camera_bar)
        self.orbit_btn.setObjectName("SegButton")
        self.orbit_btn.setCheckable(True)
        self.orbit_btn.setChecked(True)
        self.pan_btn = QPushButton(self.camera_bar)
        self.pan_btn.setObjectName("SegButton")
        self.pan_btn.setCheckable(True)
        nlay.addWidget(self.orbit_btn)
        nlay.addWidget(self.pan_btn)
        cam_lay.addWidget(nav_track)

        self._cam_btns: list[QPushButton] = []
        for label, code in (("ISO", "iso"), ("XY", "xy"), ("XZ", "xz"), ("YZ", "yz")):
            cb = QPushButton(label, self.camera_bar)
            cb.setObjectName("ToolButton")
            cb.setFixedHeight(28)
            cb.setMinimumWidth(34)
            cb.clicked.connect(lambda _=False, v=code: self._set_camera(v))
            cam_lay.addWidget(cb)
            self._cam_btns.append(cb)
        self.peak_btn = QPushButton(self.camera_bar)
        self.peak_btn.setObjectName("ToolButton")
        self.peak_btn.setFixedHeight(28)
        self.peak_btn.clicked.connect(lambda _=False: self._set_camera("peak"))
        cam_lay.addWidget(self.peak_btn)
        self._camera_bar_holder = QHBoxLayout()
        self._camera_bar_holder.setContentsMargins(0, 0, 0, 0)
        self._camera_bar_holder.addStretch(1)
        self._camera_bar_holder.addWidget(self.camera_bar)
        lay.addLayout(self._camera_bar_holder)

        # ---- Row 1: Uniform-height single-row Params + Palette (matches 3D View Row 2)
        #      Order: Mesh - Floor - Step (1, 3, 5, 10, 15) - Cut - Metric ... Palette ----
        row1 = QHBoxLayout()
        row1.setSpacing(5)

        self._style_lbl = QLabel(self)
        self.style_combo = CleanComboBox(self)
        self.style_combo.setObjectName("CompactCombo")
        self.style_combo.setFixedHeight(26)
        self.style_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        for code in ("solid", "net", "triangulated", "wireframe"):
            self.style_combo.addItem(code, code)
        self.style_combo.setCurrentIndex(1)  # default: Net (Grid)

        self._floor_lbl = QLabel(self)
        self.floor_combo = CleanComboBox(self)
        self.floor_combo.setObjectName("CompactCombo")
        self.floor_combo.setFixedHeight(26)
        self.floor_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        for fl in (10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0):
            self.floor_combo.addItem(f"{fl:.0f} dB", fl)
        self.floor_combo.setCurrentIndex(3)  # default: 30 dB

        self._step_lbl = QLabel(self)
        self.step_combo = CleanComboBox(self)
        self.step_combo.setObjectName("CompactCombo")
        self.step_combo.setFixedHeight(26)
        self.step_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        for text, value in (
            ("1°", 1.0),
            ("3°", 3.0),
            ("5°", 5.0),
            ("10°", 10.0),
            ("15°", 15.0),
        ):
            self.step_combo.addItem(text, value)
        self.step_combo.setCurrentIndex(2)  # default: 5° (matches 3D View)

        self._cut_lbl = QLabel(self)
        self.cut_combo = CleanComboBox(self)
        self.cut_combo.setObjectName("CompactCombo")
        self.cut_combo.setFixedHeight(26)
        self.cut_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.cut_combo.addItem("az", "az")
        self.cut_combo.addItem("E", "E")
        self.cut_combo.addItem("H", "H")

        self._metric_lbl = QLabel(self)
        self.metric_combo = CleanComboBox(self)
        self.metric_combo.setObjectName("CompactCombo")
        self.metric_combo.setFixedHeight(26)
        self.metric_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.metric_combo.addItem("gain", "gain")
        self.metric_combo.addItem("fb", "fb")

        self._cmap_lbl = QLabel(self)
        self.cmap_combo = CleanComboBox(self)
        self.cmap_combo.setObjectName("CompactCombo")
        self.cmap_combo.setFixedHeight(26)
        self.cmap_combo.setIconSize(QSize(24, 11))
        self.cmap_combo.setMinimumWidth(98)
        self.cmap_combo.view().setMinimumWidth(205)

        row1.addWidget(self._style_lbl)
        row1.addWidget(self.style_combo)
        row1.addWidget(self._floor_lbl)
        row1.addWidget(self.floor_combo)
        row1.addWidget(self._step_lbl)
        row1.addWidget(self.step_combo)
        row1.addWidget(self._cut_lbl)
        row1.addWidget(self.cut_combo)
        row1.addWidget(self._metric_lbl)
        row1.addWidget(self.metric_combo)
        row1.addStretch(1)
        row1.addWidget(self._cmap_lbl)
        row1.addWidget(self.cmap_combo)
        lay.addLayout(row1)

        # ---- Row 2: 3D Display Toggles (matches 3D View Row 3) ----
        row2 = QHBoxLayout()
        row2.setSpacing(12)
        self.chk_axes = QCheckBox(self)
        self.chk_axes.setChecked(True)
        self.chk_peaks = QCheckBox(self)
        self.chk_peaks.setChecked(True)
        self.chk_body = QCheckBox(self)
        self.chk_body.setChecked(False)
        self.chk_trans = QCheckBox(self)
        self.chk_trans.setChecked(False)
        self.chk_ortho = QCheckBox(self)
        self.chk_ortho.setChecked(False)

        for chk in (
            self.chk_axes,
            self.chk_peaks,
            self.chk_body,
            self.chk_trans,
            self.chk_ortho,
        ):
            row2.addWidget(chk)
        row2.addStretch(1)
        lay.addLayout(row2)

        # ---- Slim 5px linear progress bar directly above 3D viewport (exact 3D View match) ----
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setObjectName("ViewProgress")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(5)
        self.progress_bar.setVisible(False)
        lay.addWidget(self.progress_bar)

        # ---- Stacked empty state / PyVista Viewport3D ----
        self._stack = QStackedWidget(self)
        self._empty_label = QLabel(self)
        self._empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_label.setWordWrap(True)
        self._empty_label.setObjectName("MutedLabel")
        self.viewport = Viewport3D(palette=self._pal, parent=self)
        self.viewport._on_nav_mode_changed = self._sync_nav_buttons
        self._stack.addWidget(self._empty_label)
        self._stack.addWidget(self.viewport)
        self._stack.setCurrentIndex(0)
        lay.addWidget(self._stack, 1)

        # ---- Quantitative 3D Metrics HUD bar (exact 3D View InfoCard match) ----
        hud = QFrame(self)
        hud.setObjectName("InfoCard")
        hud_lay = QHBoxLayout(hud)
        hud_lay.setContentsMargins(10, 6, 10, 6)
        self.hud_lbl = QLabel("", hud)
        self.hud_lbl.setObjectName("HudValue")
        self.hud_lbl.setWordWrap(True)
        self.hud_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        hud_lay.addWidget(self.hud_lbl, 1)
        self.status_label = self.hud_lbl  # backwards-compatible alias
        lay.addWidget(hud)

        # Wire signals: camera, instant visual changes, and auto-compute param changes
        self.orbit_btn.clicked.connect(lambda _=False: self._set_nav_mode("orbit"))
        self.pan_btn.clicked.connect(lambda _=False: self._set_nav_mode("pan"))
        self.metric_combo.currentIndexChanged.connect(self._rebuild_scene)
        self.floor_combo.currentIndexChanged.connect(self._rebuild_scene)
        self.style_combo.currentIndexChanged.connect(self._sync_display_options)
        self.cmap_combo.currentIndexChanged.connect(self._sync_display_options)
        for chk in (
            self.chk_axes,
            self.chk_peaks,
            self.chk_body,
            self.chk_trans,
            self.chk_ortho,
        ):
            chk.toggled.connect(self._sync_display_options)
        self.step_combo.activated.connect(self._on_solve_param_changed)
        self.cut_combo.activated.connect(self._on_solve_param_changed)

        disable_wheel_scroll(self)
        self._retranslate()
        self._sync_display_options()
        self._refresh_hud()

    # -- helpers ---------------------------------------------------------
    def take_camera_bar(self) -> QWidget:
        """Detach the Orbit/Pan + ISO/XY/XZ/YZ/Peak widget so ``MainWindow``
        can host it on the Sweep tab's top row right beside the subview switch,
        matching the 3D View tab layout with zero wasted vertical space."""
        self._camera_bar_holder.removeWidget(self.camera_bar)
        self._main_layout.removeItem(self._camera_bar_holder)
        return self.camera_bar

    def _tr(self, key: str) -> str:
        catalog = CATALOG.get(self._lang, CATALOG.get("en", {}))
        return str(catalog.get(key, key))

    def _populate_cmap_combo(self) -> None:
        cur_cm = self.cmap_combo.currentData() or "inferno"
        self.cmap_combo.blockSignals(True)
        try:
            model = QStandardItemModel(self.cmap_combo)
            hdr_font = QFont()
            hdr_font.setBold(True)
            hdr_color = QColor(self._pal.get("accent", "#0A84FF"))
            for grp_key, cmaps in CMAP_GROUPS:
                head = QStandardItem(f"── {self._tr(grp_key)} ──")
                head.setFlags(Qt.ItemFlag.NoItemFlags)
                head.setFont(hdr_font)
                head.setForeground(hdr_color)
                head.setData(None, Qt.ItemDataRole.UserRole)
                model.appendRow(head)
                for cm in cmaps:
                    row = QStandardItem(make_cmap_swatch_icon(cm), cm)
                    row.setData(cm, Qt.ItemDataRole.UserRole)
                    model.appendRow(row)
            self.cmap_combo.setModel(model)
            idx = self.cmap_combo.findData(cur_cm)
            self.cmap_combo.setCurrentIndex(idx if idx >= 0 else 1)
        finally:
            self.cmap_combo.blockSignals(False)

    def _retranslate(self) -> None:
        self.orbit_btn.setText(self._tr("v3d_nav_orbit"))
        self.orbit_btn.setToolTip(self._tr("v3d_nav_orbit_tip"))
        self.pan_btn.setText(self._tr("v3d_nav_pan"))
        self.pan_btn.setToolTip(self._tr("v3d_nav_pan_tip"))
        self.peak_btn.setText(self._tr("v3d_btn_peak"))
        self.peak_btn.setToolTip(self._tr("v3d_btn_peak_tip"))

        self._style_lbl.setText(self._tr("v3d_lbl_style"))
        self._floor_lbl.setText(self._tr("v3d_lbl_floor"))
        self._step_lbl.setText(self._tr("wf_step_lbl"))
        self._cut_lbl.setText(self._tr("wf_cut_lbl"))
        self._metric_lbl.setText(self._tr("wf_metric_lbl"))
        self._cmap_lbl.setText(self._tr("v3d_lbl_cmap"))

        self.chk_axes.setText(self._tr("v3d_chk_axes"))
        self.chk_peaks.setText(self._tr("v3d_chk_peaks"))
        self.chk_body.setText(self._tr("wf_chk_body"))
        self.chk_body.setToolTip(self._tr("wf_chk_body_tip"))
        self.chk_trans.setText(self._tr("v3d_chk_trans"))
        self.chk_ortho.setText(self._tr("v3d_chk_ortho"))
        self.chk_ortho.setToolTip(self._tr("v3d_chk_ortho_tip"))

        self._empty_label.setText(self._tr("wf_empty"))

        for combo, keys in (
            (self.cut_combo, ("wf_cut_az", "wf_cut_e", "wf_cut_h")),
            (self.metric_combo, ("wf_metric_gain", "wf_metric_fb")),
            (
                self.style_combo,
                (
                    "v3d_style_solid",
                    "v3d_style_net",
                    "v3d_style_tri",
                    "v3d_style_wire",
                ),
            ),
        ):
            combo.blockSignals(True)
            for idx, key in enumerate(keys):
                if idx < combo.count():
                    combo.setItemText(idx, self._tr(key))
            combo.blockSignals(False)

        self._populate_cmap_combo()

    # -- public API ------------------------------------------------------
    def set_external_runner(self, enabled: bool) -> None:
        self._external_runner = bool(enabled)

    def set_busy(self, busy: bool) -> None:
        _ = busy

    def _on_solve_param_changed(self, _idx: int = 0) -> None:
        if self._doc is not None:
            self.run_waterfall()

    def cache_key_for(
        self,
        doc: Any,
        *,
        cut: str,
        step_deg: float,
        f_start_hz: float,
        f_stop_hz: float,
        n_pts: int,
        backend_name: str | None,
    ) -> tuple[Any, ...]:
        return (
            document_model_hash(doc),
            str(cut),
            float(step_deg),
            round(float(f_start_hz), 1),
            round(float(f_stop_hz), 1),
            int(n_pts),
            backend_name,
        )

    def lookup_cache(self, key: tuple[Any, ...]) -> PatternWaterfallResult | None:
        return self._cache.get(key)

    def store_cache(
        self, key: tuple[Any, ...], result: PatternWaterfallResult
    ) -> None:
        self._cache[key] = result

    def current_request(self) -> dict[str, Any]:
        return {
            "cut": str(self.cut_combo.currentData() or "az"),
            "step_deg": float(self.step_combo.currentData() or 5.0),
            "n_pts": int(self._n_pts),
            "f_start_hz": float(self._f_start_hz),
            "f_stop_hz": float(self._f_stop_hz),
            "backend_name": self._backend_name,
        }

    def set_context(
        self,
        doc: Any,
        *,
        f_start_hz: float,
        f_stop_hz: float,
        n_pts: int = 11,
        backend_name: str | None = None,
    ) -> None:
        self._doc = doc
        self._f_start_hz = float(f_start_hz)
        self._f_stop_hz = float(f_stop_hz)
        self._n_pts = max(2, int(n_pts))
        self._backend_name = backend_name
        new_hash = document_model_hash(doc) if doc is not None else None
        if doc is None or new_hash != self._doc_hash:
            self._doc_hash = new_hash
            self.result = None
            self._scene = None
            self.viewport.scene = None
            self.viewport.clear_saved_cameras()
            self._stack.setCurrentIndex(0)
            self._refresh_hud()
            self.result_available_changed.emit(False)

    def set_result(self, result: PatternWaterfallResult | None) -> None:
        self.result = result
        has_res = result is not None
        if not has_res:
            self._scene = None
            self.viewport.scene = None
            self._stack.setCurrentIndex(0)
            self._refresh_hud()
            self.result_available_changed.emit(False)
            return
        self._rebuild_scene(reset_camera=None)
        self.result_available_changed.emit(True)

    def run_waterfall(self) -> None:
        req = self.current_request()
        if self._external_runner:
            self.compute_requested.emit(req)
            return
        if self._doc is None or not self._f_stop_hz > self._f_start_hz:
            return
        cut = req["cut"]
        step_deg = req["step_deg"]
        n_pts = req["n_pts"]
        f1, f2 = req["f_start_hz"], req["f_stop_hz"]
        backend_name = req["backend_name"]
        key = self.cache_key_for(
            self._doc,
            cut=cut,
            step_deg=step_deg,
            f_start_hz=f1,
            f_stop_hz=f2,
            n_pts=n_pts,
            backend_name=backend_name,
        )
        cached = self.lookup_cache(key)
        if cached is not None:
            self.set_result(cached)
            self.result_ready.emit(cached)
            return
        if self._worker is not None:
            self.cancel_waterfall()
        cancel_ev = threading.Event()
        self._cancel_event = cancel_ev
        doc = self._doc

        def _job(report_progress: Any) -> PatternWaterfallResult:
            def _on_frac(frac: float) -> None:
                report_progress(int(frac * 100.0), self._tr("wf_running"))

            return compute_pattern_waterfall(
                doc,
                np.linspace(f1, f2, n_pts),
                cut=cut,
                step_deg=step_deg,
                backend_name=backend_name,
                progress_cb=_on_frac,
                cancel_event=cancel_ev,
            )

        worker = ComputeWorker(_job, parent=self, pass_progress=True)
        self._worker = worker
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.hud_lbl.setText(self._tr("wf_running"))

        def _on_progress(pct: int, _stage: str) -> None:
            self.progress_bar.setValue(int(pct))

        def _on_finished(result: PatternWaterfallResult) -> None:
            self.store_cache(key, result)
            self._worker = None
            self.progress_bar.setVisible(False)
            self.progress_bar.setValue(0)
            self.set_result(result)
            self.result_ready.emit(result)
            b_flag = f" --backend {backend_name}" if backend_name else ""
            self.cli_command_logged.emit(
                f"$ emfieldbench pattern-waterfall <project> "
                f"--range {f1:g} {f2:g} {n_pts} --cut {cut} --step {step_deg:g}{b_flag}"
            )

        def _on_failed(error: Any) -> None:
            self._worker = None
            self.progress_bar.setVisible(False)
            self.progress_bar.setValue(0)
            self.hud_lbl.setText(str(error))

        def _on_cancelled() -> None:
            self._worker = None
            self.progress_bar.setVisible(False)
            self.progress_bar.setValue(0)
            self._refresh_hud()

        worker.progress.connect(_on_progress)
        worker.finished_ok.connect(_on_finished)
        worker.failed.connect(_on_failed)
        worker.cancelled.connect(_on_cancelled)
        worker.start()

    def cancel_waterfall(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
        if self._worker is not None:
            self._worker.request_cancel()

    def set_palette(self, palette: dict[str, Any]) -> None:
        was_inst = bool(self._pal.get("instrument_mode", False))
        now_inst = bool(palette.get("instrument_mode", False))
        self._pal = palette
        cur_cm = str(self.cmap_combo.currentData() or "inferno")
        if now_inst and not was_inst:
            if cur_cm != "sodium_amber":
                self._prev_cmap = cur_cm
            self._populate_cmap_combo()
            idx = self.cmap_combo.findData("sodium_amber")
            if idx >= 0:
                self.cmap_combo.blockSignals(True)
                self.cmap_combo.setCurrentIndex(idx)
                self.cmap_combo.blockSignals(False)
        elif not now_inst and was_inst:
            restore_cm = getattr(self, "_prev_cmap", "inferno")
            self._populate_cmap_combo()
            if cur_cm == "sodium_amber":
                idx = self.cmap_combo.findData(restore_cm)
                if idx >= 0:
                    self.cmap_combo.blockSignals(True)
                    self.cmap_combo.setCurrentIndex(idx)
                    self.cmap_combo.blockSignals(False)
        else:
            self._populate_cmap_combo()
            if now_inst and cur_cm == "inferno":
                idx = self.cmap_combo.findData("sodium_amber")
                if idx >= 0:
                    self.cmap_combo.blockSignals(True)
                    self.cmap_combo.setCurrentIndex(idx)
                    self.cmap_combo.blockSignals(False)
        self.viewport.set_palette(palette)
        self._sync_display_options()

    def set_lang(self, lang: str) -> None:
        self._lang = lang if lang in CATALOG else "en"
        self._retranslate()
        self._refresh_hud()

    # -- 3D viewport controls --------------------------------------------
    def _sync_nav_buttons(self, mode: str) -> None:
        is_pan = mode == "pan"
        self.orbit_btn.setChecked(not is_pan)
        self.pan_btn.setChecked(is_pan)

    def _set_nav_mode(self, mode: str) -> None:
        self._sync_nav_buttons(mode)
        self.viewport.set_nav_mode(mode)

    def _set_camera(self, view: str) -> None:
        self.viewport.set_camera_view(view)

    def _current_floor_db(self) -> float:
        val = self.floor_combo.currentData()
        return float(val) if val is not None else 30.0

    def _sync_display_options(self) -> None:
        self.viewport.set_display_options(
            mesh_style=str(self.style_combo.currentData() or "net"),
            cmap=str(self.cmap_combo.currentData() or "inferno"),
            show_axes_net=bool(self.chk_axes.isChecked()),
            show_peaks=bool(self.chk_peaks.isChecked()),
            waterfall_body=bool(self.chk_body.isChecked()),
            translucent=bool(self.chk_trans.isChecked()),
            parallel_projection=bool(self.chk_ortho.isChecked()),
        )

    def _rebuild_scene(self, _idx: Any = None, *, reset_camera: bool | None = False) -> None:
        if self.result is None:
            self._scene = None
            self._stack.setCurrentIndex(0)
            self._refresh_hud()
            return
        metric = str(self.metric_combo.currentData() or "gain")
        db_floor = self._current_floor_db()
        try:
            sc = waterfall_scene(self.result, metric=metric, db_floor=db_floor)
        except ValueError:
            self._scene = None
            self._stack.setCurrentIndex(0)
            self._refresh_hud()
            return
        self._scene = sc
        self._stack.setCurrentIndex(1)
        self._sync_display_options()
        self.viewport.show_scene(sc, reset_camera=reset_camera)
        self._refresh_hud()

    def _refresh_hud(self) -> None:
        txt = self.viewport.scene_summary_text(lang=self._lang)
        self.hud_lbl.setText(txt if txt else self._tr("wf_empty"))

    # -- export ----------------------------------------------------------
    def _default_waterfall_path(self, ext: str) -> str:
        win = self.window()
        fn = getattr(win, "_default_export_path", None)
        if callable(fn):
            return str(fn("waterfall", ext, for_export=True))
        return f"waterfall{ext}"

    def export_csv(self) -> None:
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, self._tr("wf_btn_export_csv"), self._default_waterfall_path(".csv"), "CSV (*.csv)"
        )
        if not path:
            return
        Path(path).write_text(self.result.to_csv(), encoding="utf-8")

    def export_png(self) -> None:
        if self.result is None or self.viewport.scene is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, self._tr("wf_btn_export_png"), self._default_waterfall_path(".png"), "PNG (*.png)"
        )
        if not path:
            return
        self.viewport.save_screenshot(path)

    _export_csv = export_csv
    _export_png = export_png
