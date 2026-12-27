"""AFB-06 §5 — Tolerance & Monte Carlo dialog (modal, never mutates doc)."""
from __future__ import annotations

import math
import time
from typing import Any

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QThread
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from ..analysis.tolerance import (
    MonteCarloReport,
    SensitivityRow,
    ToleranceParam,
    default_tolerance_params,
    run_monte_carlo,
    run_sensitivity,
)
from ..solver.gpu_dense.device import cuda_status, is_cuda_available
from .controls import (
    CleanComboBox,
    autosize_table_columns,
    disable_wheel_scroll,
    polish_data_table,
)
from .i18n import CATALOG
from .theme import DARK_PALETTE, build_qss
from .workers import ComputeWorker

__all__ = ["ToleranceDialog"]

_FALLBACKS: dict[str, str] = {
    "tol_title": "Tolerance & Monte Carlo",
    "tol_subtitle": (
        "One-at-a-time sensitivity (tornado) and seeded Monte Carlo yield. "
        "The document is never modified."
    ),
    "tol_btn_add": "Add",
    "tol_btn_remove": "Remove",
    "tol_btn_run": "Run",
    "tol_btn_cancel": "Cancel",
    "tol_btn_close": "Close",
    "tol_btn_refusals": "Refusals",
    "tol_lbl_trials": "Trials",
    "tol_lbl_seed": "Seed",
    "tol_lbl_target_swr": "Target SWR",
    "tol_chk_band": "5-point ±2% band envelope",
    "tol_lbl_backend": "Backend",
    "tol_col_target": "Target",
    "tol_col_item": "Element/Param",
    "tol_col_tol": "Tolerance",
    "tol_col_unit": "Mode",
    "tol_col_dist": "Distribution",
    "tol_col_on": "Enabled",
    "tol_yield_badge": "Production Yield: {yield:.1f}%",
    "tol_yield_empty": "Production Yield: —",
    "tol_tornado_title": "Sensitivity (tornado)",
    "tol_mc_hist_title": "Monte Carlo SWR distribution",
    "tol_mc_env_title": "Monte Carlo SWR envelope",
    "tol_no_params": "No tolerance parameters enabled.",
}


def _fmt_freq(hz: float) -> str:
    if hz >= 1e9:
        return f"{hz / 1e9:g} GHz"
    if hz >= 1e6:
        return f"{hz / 1e6:g} MHz"
    if hz >= 1e3:
        return f"{hz / 1e3:g} kHz"
    return f"{hz:g} Hz"


def _param_label(p: ToleranceParam) -> str:
    parts: list[str] = []
    if getattr(p, "wire_id", None) is not None:
        parts.append(f"wire {p.wire_id}")
    if getattr(p, "endpoint", None):
        parts.append(str(p.endpoint))
    if getattr(p, "axis", None):
        parts.append(str(p.axis))
    if getattr(p, "load_index", None) is not None:
        parts.append(f"load {p.load_index}")
    if getattr(p, "param", None):
        parts.append(str(p.param))
    return " ".join(parts) if parts else "—"


def _scalar_percentile(pcts: Any, key: str) -> float | None:
    """Extract a scalar percentile from the various report shapes."""
    if not isinstance(pcts, dict) or key not in pcts:
        return None
    val = pcts[key]
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, dict):
        # {freq: value} or {freq: {"p05": ...}} — take first value.
        for v in val.values():
            if isinstance(v, (int, float)):
                return float(v)
            if isinstance(v, dict) and key in v and isinstance(v[key], (int, float)):
                return float(v[key])
        return None
    if isinstance(val, (list, tuple)) and val:
        first = val[0]
        if isinstance(first, (int, float)):
            return float(first)
        if isinstance(first, dict) and key in first and isinstance(first[key], (int, float)):
            return float(first[key])
    return None


def _percentile_series(pcts: Any, key: str) -> list[float] | None:
    """Extract a per-frequency percentile series, or None."""
    if not isinstance(pcts, dict) or key not in pcts:
        return None
    val = pcts[key]
    if isinstance(val, (list, tuple)):
        out = [float(v) for v in val if isinstance(v, (int, float))]
        return out or None
    if isinstance(val, dict):
        # {freq: value} sorted by frequency, or {freq: {key: value}}.
        items: list[tuple[float, float]] = []
        for k, v in val.items():
            try:
                fk = float(k)
            except (TypeError, ValueError):
                continue
            if isinstance(v, (int, float)):
                items.append((fk, float(v)))
            elif isinstance(v, dict) and key in v and isinstance(v[key], (int, float)):
                items.append((fk, float(v[key])))
        if items:
            items.sort()
            return [v for _k, v in items]
    return None


class ToleranceDialog(QDialog):
    """Modal tolerance sensitivity + Monte Carlo yield dialog."""

    def __init__(
        self,
        doc,
        parent=None,
        *,
        palette: dict[str, Any] | None = None,
        lang: str = "en",
        default_backend: str | None = None,
    ) -> None:
        super().__init__(parent)
        self.doc = doc
        self._lang = lang if lang in CATALOG else "en"
        self._pal: dict[str, Any] = palette or DARK_PALETTE
        self._default_backend = default_backend
        self.last_sensitivity: list[SensitivityRow] | None = None
        self.last_report: MonteCarloReport | None = None
        self._worker: ComputeWorker | None = None
        self._row_meta: dict[int, ToleranceParam] = {}

        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setModal(True)
        self.resize(1080, 740)
        self.setMinimumSize(860, 580)
        self.setWindowTitle(self._tr("tol_title"))

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        self._subtitle_lbl = QLabel(self)
        self._subtitle_lbl.setObjectName("MutedLabel")
        self._subtitle_lbl.setWordWrap(True)
        root.addWidget(self._subtitle_lbl)

        # Yield badge + summary.
        badge_row = QHBoxLayout()
        badge_row.setSpacing(10)
        self.lbl_yield_badge = QLabel(self)
        self.lbl_yield_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge_row.addWidget(self.lbl_yield_badge, 0)
        self.lbl_summary = QLabel(self)
        self.lbl_summary.setObjectName("MutedLabel")
        self.lbl_summary.setWordWrap(True)
        badge_row.addWidget(self.lbl_summary, 1)
        root.addLayout(badge_row)

        # Controls (2 clean rows so no label/combo ever clips in EN or RU).
        ctrl1 = QHBoxLayout()
        ctrl1.setSpacing(8)
        self._trials_lbl = QLabel(self)
        ctrl1.addWidget(self._trials_lbl)
        self.trials_spin = QSpinBox(self)
        self.trials_spin.setRange(5, 2000)
        self.trials_spin.setValue(50)
        self.trials_spin.setMinimumWidth(84)
        ctrl1.addWidget(self.trials_spin)

        self._seed_lbl = QLabel(self)
        ctrl1.addWidget(self._seed_lbl)
        self.seed_spin = QSpinBox(self)
        self.seed_spin.setRange(0, 999999)
        self.seed_spin.setValue(42)
        self.seed_spin.setMinimumWidth(84)
        ctrl1.addWidget(self.seed_spin)

        self._target_lbl = QLabel(self)
        ctrl1.addWidget(self._target_lbl)
        self.target_swr_spin = QDoubleSpinBox(self)
        self.target_swr_spin.setRange(1.05, 20.0)
        self.target_swr_spin.setDecimals(2)
        self.target_swr_spin.setValue(2.0)
        self.target_swr_spin.setMinimumWidth(84)
        ctrl1.addWidget(self.target_swr_spin)
        self._apply_target_swr_state()

        self.chk_band = QCheckBox(self)
        self.chk_band.setChecked(False)
        ctrl1.addWidget(self.chk_band)
        ctrl1.addStretch(1)
        root.addLayout(ctrl1)

        ctrl2 = QHBoxLayout()
        ctrl2.setSpacing(8)
        self._backend_lbl = QLabel(self)
        ctrl2.addWidget(self._backend_lbl)
        self.backend_combo = CleanComboBox(self)
        self.backend_combo.setMinimumWidth(250)
        ctrl2.addWidget(self.backend_combo)
        self.lbl_cuda_status = QLabel(self)
        self.lbl_cuda_status.setObjectName("MutedLabel")
        ctrl2.addWidget(self.lbl_cuda_status, 1)
        root.addLayout(ctrl2)

        # Table.
        self.table = QTableWidget(0, 6, self)
        polish_data_table(
            self.table,
            row_height=28,
            alternating=True,
            show_vertical_header=False,
        )
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.ExtendedSelection)
        self.table.setMinimumHeight(140)
        self.table.setMaximumHeight(220)
        header = self.table.horizontalHeader()
        for ci in range(6):
            header.setSectionResizeMode(ci, QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(True)
        header.setMinimumSectionSize(56)
        for ci, cw in enumerate((155, 220, 110, 90, 145, 80)):
            self.table.setColumnWidth(ci, cw)
        root.addWidget(self.table, 1)

        tool_row = QHBoxLayout()
        tool_row.setSpacing(8)
        self.btn_add = QPushButton(self)
        self.btn_add.setObjectName("ToolButton")
        self.btn_add.setAutoDefault(False)
        self.btn_add.clicked.connect(self._on_add)
        tool_row.addWidget(self.btn_add)
        self.btn_remove = QPushButton(self)
        self.btn_remove.setObjectName("ToolButton")
        self.btn_remove.setAutoDefault(False)
        self.btn_remove.clicked.connect(self._on_remove)
        tool_row.addWidget(self.btn_remove)
        tool_row.addStretch(1)
        root.addLayout(tool_row)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        root.addWidget(self.progress_bar)

        # Figure: tornado (left) + Monte Carlo (right).
        self.fig = Figure(figsize=(10.4, 4.4), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.fig)
        root.addWidget(self.canvas, 2)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_refusals = QPushButton(self)
        self.btn_refusals.setObjectName("ToolButton")
        self.btn_refusals.setAutoDefault(False)
        self.btn_refusals.setEnabled(False)
        self.btn_refusals.clicked.connect(self._on_refusals)
        btn_row.addWidget(self.btn_refusals)
        btn_row.addStretch(1)
        self.btn_run = QPushButton(self)
        self.btn_run.setObjectName("PrimaryButton")
        self.btn_run.setAutoDefault(False)
        self.btn_run.clicked.connect(self.start_run)
        btn_row.addWidget(self.btn_run)
        self.btn_cancel = QPushButton(self)
        self.btn_cancel.setObjectName("ToolButton")
        self.btn_cancel.setAutoDefault(False)
        self.btn_cancel.clicked.connect(self._on_cancel)
        btn_row.addWidget(self.btn_cancel)
        self.btn_close = QPushButton(self)
        self.btn_close.setObjectName("ToolButton")
        self.btn_close.setAutoDefault(False)
        self.btn_close.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_close)
        root.addLayout(btn_row)

        self._populate_backend_combo()
        self._update_cuda_badge()
        self._retranslate()
        self._populate_defaults()
        self.setStyleSheet(build_qss(self._pal))
        self._redraw()
        disable_wheel_scroll(self)

    # ------------------------------------------------------------------
    # i18n / theming
    # ------------------------------------------------------------------
    def _tr(self, key: str, **fmt: Any) -> str:
        text = CATALOG.get(self._lang, CATALOG["en"]).get(
            key, CATALOG["en"].get(key, _FALLBACKS.get(key, key))
        )
        if fmt:
            try:
                return text.format(**fmt)
            except (KeyError, IndexError, ValueError):
                return text
        return text

    def set_lang(self, lang: str) -> None:
        self._lang = lang if lang in CATALOG else "en"
        self._retranslate()
        self._redraw()

    def set_palette(self, pal: dict[str, Any]) -> None:
        self._pal = pal
        self.setStyleSheet(build_qss(self._pal))
        self._style_yield_badge()
        self._redraw()

    def _retranslate(self) -> None:
        self.setWindowTitle(self._tr("tol_title"))
        self._subtitle_lbl.setText(self._tr("tol_subtitle"))
        self._trials_lbl.setText(self._tr("tol_lbl_trials"))
        self._seed_lbl.setText(self._tr("tol_lbl_seed"))
        self._target_lbl.setText(self._tr("tol_lbl_target_swr"))
        self.chk_band.setText(self._tr("tol_chk_band"))
        self._backend_lbl.setText(self._tr("tol_lbl_backend"))
        self.table.setHorizontalHeaderLabels(
            [
                self._tr("tol_col_target"),
                self._tr("tol_col_item"),
                self._tr("tol_col_tol"),
                self._tr("tol_col_unit"),
                self._tr("tol_col_dist"),
                self._tr("tol_col_on"),
            ]
        )
        self.btn_add.setText(self._tr("tol_btn_add"))
        self.btn_remove.setText(self._tr("tol_btn_remove"))
        self.btn_run.setText(self._tr("tol_btn_run"))
        self.btn_cancel.setText(self._tr("tol_btn_cancel"))
        self.btn_close.setText(self._tr("tol_btn_close"))
        self.btn_refusals.setText(self._tr("tol_btn_refusals"))
        # Backend combo: refresh the Auto label (data preserved).
        try:
            cuda = is_cuda_available()
        except Exception:  # noqa: BLE001
            cuda = False
        if self.backend_combo.count() >= 1:
            self.backend_combo.setItemText(
                0, "Auto (CUDA -> PWS)" if cuda else "Auto (PWS · no CUDA)"
            )
        if self.last_report is None:
            self.lbl_yield_badge.setText(self._tr("tol_yield_empty"))
            self.lbl_summary.setText("")
        else:
            self._update_results_ui()
        self._update_cuda_badge()

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _freq_hz(self) -> float:
        try:
            return float(self.doc.meta.freq_hz)
        except Exception:  # noqa: BLE001
            return 14.05e6

    def _has_limits(self) -> bool:
        try:
            return bool(self.doc.setup.limits)
        except Exception:  # noqa: BLE001
            return False

    def _apply_target_swr_state(self) -> None:
        if self._has_limits():
            self.target_swr_spin.setEnabled(False)
            self.target_swr_spin.setToolTip(
                "Disabled: doc.setup.limits is non-empty; pass/fail uses setup.limits."
            )
        else:
            self.target_swr_spin.setEnabled(True)
            self.target_swr_spin.setToolTip("")

    def _populate_backend_combo(self) -> None:
        try:
            cuda = is_cuda_available()
        except Exception:  # noqa: BLE001
            cuda = False
        self.backend_combo.clear()
        self.backend_combo.addItem(
            "Auto (CUDA -> PWS)" if cuda else "Auto (PWS · no CUDA)", None
        )
        self.backend_combo.addItem(
            "[CPU] PWS Exact-Kernel MoM (FP64)", "galerkin_pws"
        )
        self.backend_combo.addItem("[GPU] Dense MoM — CUDA (FP64)", "gpu_dense")
        if self._default_backend is not None:
            idx = self.backend_combo.findData(self._default_backend)
            if idx >= 0:
                self.backend_combo.setCurrentIndex(idx)

    def _update_cuda_badge(self) -> None:
        try:
            st = cuda_status()
        except Exception as exc:  # noqa: BLE001
            st = {"available": False, "device": None, "reason": str(exc)}
        if st.get("available"):
            dev = st.get("device") or "CUDA GPU"
            self.lbl_cuda_status.setText(f"CUDA: {dev}")
            self.lbl_cuda_status.setStyleSheet(
                f"color: {self._pal.get('sync_fg', '#6EE78F')};"
            )
        else:
            reason = st.get("reason") or "unavailable"
            self.lbl_cuda_status.setText(f"CUDA: unavailable — {reason}")
            self.lbl_cuda_status.setStyleSheet(
                f"color: {self._pal.get('muted', '#9898A2')};"
            )

    def _style_yield_badge(self) -> None:
        pal = self._pal
        if self.last_report is None:
            color = pal.get("accent", "#0A84FF")
            bg = pal.get("card_bg", "#23252C")
        else:
            y = float(getattr(self.last_report, "yield_percent", 0.0) or 0.0)
            if y >= 95.0:
                color = pal.get("sync_fg", "#6EE78F")
            elif y >= 80.0:
                color = pal.get("warn_fg", "#FFD60A")
            else:
                color = pal.get("err_color", "#FF453A")
            bg = pal.get("card_bg", "#23252C")
        self.lbl_yield_badge.setStyleSheet(
            f"font-size: 18px; font-weight: bold; color: {color}; "
            f"background: {bg}; border: 1px solid {pal.get('border', '#333640')}; "
            f"border-radius: 8px; padding: 8px 14px;"
        )

    # ------------------------------------------------------------------
    # table
    # ------------------------------------------------------------------
    def _populate_defaults(self) -> None:
        try:
            params = list(default_tolerance_params(self.doc))
        except Exception:  # noqa: BLE001
            params = []
        for p in params:
            self._add_param_row(p)
        autosize_table_columns(self.table, min_col_w=54, max_col_w=260)

    def _add_param_row(self, param: ToleranceParam) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        self._row_meta[row] = param
        self.table.setItem(row, 0, QTableWidgetItem(str(getattr(param, "target", ""))))
        self.table.setItem(row, 1, QTableWidgetItem(_param_label(param)))
        is_pct = bool(getattr(param, "percent", False))
        tol_val = float(getattr(param, "tol", 0.0) or 0.0)
        disp_val = tol_val * 100.0 if is_pct else tol_val
        self.table.setItem(row, 2, QTableWidgetItem(f"{disp_val:g}"))
        mode = CleanComboBox(self.table)
        mode.addItem("SI", False)
        mode.addItem("%", True)
        mode.setCurrentIndex(1 if is_pct else 0)
        self.table.setCellWidget(row, 3, mode)
        dist = CleanComboBox(self.table)
        dist.addItem("normal", "normal")
        dist.addItem("uniform", "uniform")
        idx = dist.findData(getattr(param, "distribution", "normal") or "normal")
        dist.setCurrentIndex(idx if idx >= 0 else 0)
        self.table.setCellWidget(row, 4, dist)
        chk = QCheckBox(self.table)
        chk.setChecked(True)
        self.table.setCellWidget(row, 5, chk)
        autosize_table_columns(self.table, min_col_w=54, max_col_w=260)

    def _on_add(self) -> None:
        first_wire_id: int | None = None
        if self.doc is not None and getattr(self.doc, "antennas", None):
            for ant in self.doc.antennas:
                if ant.wires:
                    first_wire_id = int(ant.wires[0].id)
                    break
        if first_wire_id is not None:
            p = ToleranceParam(
                target="wire_length",
                wire_id=first_wire_id,
                tol=0.01,
                percent=True,
                distribution="normal",
            )
        else:
            p = ToleranceParam(
                target="height_z", tol=0.05, percent=False, distribution="normal"
            )
        self._add_param_row(p)

    def _on_remove(self) -> None:
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()}, reverse=True)
        for row in rows:
            self.table.removeRow(row)
        # Rebuild meta mapping by row order is unreliable after removal;
        # keep remaining entries keyed by their (possibly shifted) rows.
        self._row_meta = {
            r - sum(1 for d in rows if d < r): p
            for r, p in self._row_meta.items()
            if r not in rows
        }

    def collect_params(self) -> list[ToleranceParam]:
        params: list[ToleranceParam] = []
        for row in range(self.table.rowCount()):
            chk = self.table.cellWidget(row, 5)
            if isinstance(chk, QCheckBox) and not chk.isChecked():
                continue
            tol_item = self.table.item(row, 2)
            try:
                tol_disp = float(tol_item.text().strip()) if tol_item else 0.0
            except ValueError:
                continue
            mode = self.table.cellWidget(row, 3)
            percent = bool(mode.currentData()) if isinstance(mode, QComboBox) else False
            tol = tol_disp / 100.0 if percent else tol_disp
            if not math.isfinite(tol) or tol <= 0.0:
                continue
            dist_box = self.table.cellWidget(row, 4)
            dist = (
                str(dist_box.currentData() or "normal")
                if isinstance(dist_box, QComboBox)
                else "normal"
            )
            target_item = self.table.item(row, 0)
            target = target_item.text().strip() if target_item else ""
            base = self._row_meta.get(row)
            if base is not None:
                params.append(
                    ToleranceParam(
                        target=target or base.target,
                        wire_id=getattr(base, "wire_id", None),
                        endpoint=getattr(base, "endpoint", None),
                        axis=getattr(base, "axis", None),
                        load_index=getattr(base, "load_index", None),
                        param=getattr(base, "param", None),
                        tol=tol,
                        percent=percent,
                        distribution=dist,
                    )
                )
            else:
                params.append(
                    ToleranceParam(target=target, tol=tol, percent=percent, distribution=dist)
                )
        return params

    # ------------------------------------------------------------------
    # run
    # ------------------------------------------------------------------
    def _band_freqs(self) -> list[float]:
        f = self._freq_hz()
        return [f * 0.98, f * 0.99, f, f * 1.01, f * 1.02]

    def _selected_backend(self) -> str | None:
        data = self.backend_combo.currentData()
        return data if isinstance(data, str) else None

    def start_run(self) -> bool:
        if self._worker is not None and self._worker.isRunning():
            return False
        params = self.collect_params()
        if not params:
            self.lbl_summary.setText(self._tr("tol_no_params"))
            self._redraw()
            return False
        backend = self._selected_backend()
        band = self.chk_band.isChecked()
        sens_freqs = self._band_freqs() if band else [
            self._freq_hz() * 0.99,
            self._freq_hz(),
            self._freq_hz() * 1.01,
        ]
        mc_freqs = self._band_freqs() if band else None
        n_trials = int(self.trials_spin.value())
        seed = int(self.seed_spin.value())
        target_swr = float(self.target_swr_spin.value())
        doc = self.doc
        holder: dict[str, ComputeWorker] = {}

        def _job(progress_cb):
            worker = holder.get("worker")
            cancel_check = worker.is_cancelled if worker is not None else None
            progress_cb(5, "Sensitivity")
            sens = run_sensitivity(
                doc,
                params,
                freqs_hz=sens_freqs,
                backend_name=backend,
                progress_cb=lambda p, _s="": progress_cb(5 + int(0.30 * p), "Sensitivity"),
                cancel_check=cancel_check,
            )
            progress_cb(35, "Monte Carlo")
            report = run_monte_carlo(
                doc,
                params,
                n_trials=n_trials,
                seed=seed,
                freqs_hz=mc_freqs,
                backend_name=backend,
                limit_rules=None,
                target_swr=target_swr,
                progress_cb=lambda p, _s="": progress_cb(35 + int(0.65 * p), "Monte Carlo"),
                cancel_check=cancel_check,
            )
            progress_cb(100, "Done")
            return sens, report

        worker = ComputeWorker(_job, parent=self, pass_progress=True)
        holder["worker"] = worker
        self._worker = worker
        worker.progress.connect(self._on_progress, Qt.ConnectionType.QueuedConnection)
        worker.finished_ok.connect(self._on_finished, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self._on_failed, Qt.ConnectionType.QueuedConnection)
        worker.cancelled.connect(self._on_cancelled, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(self._on_worker_finished, Qt.ConnectionType.QueuedConnection)
        self.btn_run.setEnabled(False)
        self.progress_bar.setValue(0)
        worker.start()
        return True

    def run_sync_for_test(
        self, timeout_s: float = 120.0
    ) -> tuple[list[SensitivityRow] | None, MonteCarloReport | None]:
        if self._worker is None or not self._worker.isRunning():
            self.start_run()
        deadline = time.monotonic() + timeout_s
        # Wait until the worker is fully cleaned up (``_on_worker_finished``
        # clears ``self._worker``), not merely until the thread stops: the
        # queued ``finished_ok``/``finished`` signals are delivered by
        # ``processEvents`` and may still be pending after ``isRunning()``
        # flips to False.
        while self._worker is not None:
            if time.monotonic() > deadline:
                break
            QApplication.processEvents()
            QThread.msleep(10)
        QApplication.processEvents()
        return self.last_sensitivity, self.last_report

    def _on_progress(self, pct: int, _stage: str = "") -> None:
        self.progress_bar.setValue(int(pct))

    def _on_finished(self, result) -> None:
        try:
            sens, report = result
        except Exception:  # noqa: BLE001
            self._on_failed(f"Unexpected result: {result!r}")
            return
        self.last_sensitivity = list(sens) if sens is not None else None
        self.last_report = report
        self._update_results_ui()
        self._redraw()

    def _on_failed(self, msg: str) -> None:
        self.lbl_summary.setText(str(msg).splitlines()[0] if msg else "Run failed")
        self.progress_bar.setValue(0)

    def _on_cancelled(self) -> None:
        self.progress_bar.setValue(0)

    def _on_worker_finished(self) -> None:
        if self._worker is not None and not self._worker.isRunning():
            self._worker = None
        self.btn_run.setEnabled(True)
        self.progress_bar.setValue(100 if self.last_report is not None else 0)

    def _on_cancel(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
        else:
            self.reject()

    def _update_results_ui(self) -> None:
        report = self.last_report
        if report is None:
            return
        y = float(getattr(report, "yield_percent", 0.0) or 0.0)
        self.lbl_yield_badge.setText(self._tr("tol_yield_badge", **{"yield": y}))
        self._style_yield_badge()
        n_trials = int(getattr(report, "n_trials", 0) or 0)
        n_ok = int(getattr(report, "n_ok", 0) or 0)
        n_refused = int(getattr(report, "n_refused", 0) or 0)
        n_pass = getattr(report, "n_pass", None)
        if n_pass is None:
            n_pass = int(round(y / 100.0 * n_trials)) if n_trials else n_ok
        pcts = getattr(report, "swr_percentiles", None) or {}
        p05 = _scalar_percentile(pcts, "p05")
        p50 = _scalar_percentile(pcts, "p50")
        p95 = _scalar_percentile(pcts, "p95")
        parts = [
            f"n_pass={int(n_pass)}",
            f"n_ok={n_ok}",
            f"n_refused={n_refused}",
            f"backend={getattr(report, 'backend', self._selected_backend() or 'auto')}",
            f"seed={getattr(report, 'seed', self.seed_spin.value())}",
        ]
        if p05 is not None and p50 is not None and p95 is not None:
            parts.append(f"P05={p05:.2f} / P50={p50:.2f} / P95={p95:.2f} SWR")
        self.lbl_summary.setText(" · ".join(parts))
        self.btn_refusals.setEnabled(n_refused > 0)

    def _on_refusals(self) -> None:
        report = self.last_report
        reasons = list(getattr(report, "refusals", []) or []) if report else []
        if not reasons:
            return
        QMessageBox.information(
            self,
            self._tr("tol_btn_refusals"),
            "\n".join(f"• {r}" for r in reasons),
        )

    # ------------------------------------------------------------------
    # plotting
    # ------------------------------------------------------------------
    def _style_ax(self, ax) -> None:
        pal = self._pal
        ax.set_facecolor(pal.get("axes_bg", "#171920"))
        for spine in ax.spines.values():
            spine.set_color(pal.get("spine", "#3A3E4C"))
        ax.tick_params(colors=pal.get("muted", "#9898A2"))
        ax.grid(True, color=pal.get("grid", "#2B2F3B"), lw=0.6, alpha=0.8)
        ax.title.set_color(pal.get("text", "#F5F5F7"))
        ax.xaxis.label.set_color(pal.get("text", "#F5F5F7"))
        ax.yaxis.label.set_color(pal.get("text", "#F5F5F7"))

    def _redraw(self) -> None:
        pal = self._pal
        self.fig.clear()
        self.fig.patch.set_facecolor(pal.get("panel_bg", "#1C1D22"))
        self.fig.subplots_adjust(left=0.22, right=0.97, top=0.87, bottom=0.19, wspace=0.28)
        ax_l = self.fig.add_subplot(1, 2, 1)
        ax_r = self.fig.add_subplot(1, 2, 2)
        self._style_ax(ax_l)
        self._style_ax(ax_r)
        self._draw_tornado(ax_l)
        self._draw_mc(ax_r)
        self.canvas.draw_idle()

    def _draw_tornado(self, ax) -> None:
        ax.set_title(self._tr("tol_tornado_title"))
        ax.set_xlabel("ΔSWR")
        rows = self.last_sensitivity or []
        usable = [
            r for r in rows
            if getattr(r, "status", None) != "refused"
            and isinstance(getattr(r, "span_swr", None), (int, float))
            and math.isfinite(float(r.span_swr))
        ]
        if not usable:
            ax.text(0.5, 0.5, self._tr("tol_no_params"), ha="center", va="center",
                    transform=ax.transAxes, color=self._pal.get("muted", "#9898A2"))
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            return
        usable = sorted(usable, key=lambda r: float(r.span_swr), reverse=True)
        # barh plots first item at bottom; reverse so largest is on top.
        plot_rows = list(reversed(usable))
        labels = []
        for r in plot_rows:
            p = getattr(r, "param", None)
            lbl = p.display_label() if (p is not None and hasattr(p, "display_label")) else "?"
            if len(lbl) > 28:
                lbl = lbl[:27] + "…"
            labels.append(lbl)
        values = [float(r.span_swr) for r in plot_rows]
        ax.barh(labels, values, color=self._pal.get("accent", "#0A84FF"), height=0.58)
        vmax = max(values) if values else 1.0
        for y, r in enumerate(plot_rows):
            df0 = float(getattr(r, "span_f0_hz", 0.0) or 0.0)
            if abs(df0) < 100.0:
                f_txt = ""
            elif abs(df0) < 1e6:
                f_txt = f"  Δf₀ {df0 / 1e3:.0f} kHz"
            else:
                f_txt = f"  Δf₀ {df0 / 1e6:.2f} MHz"
            ax.text(
                float(r.span_swr) + 0.02 * max(vmax, 1e-6), y,
                f"ΔSWR {float(r.span_swr):.3f}{f_txt}",
                va="center", color=self._pal.get("text", "#F5F5F7"), fontsize=8,
            )
        ax.set_xlim(0, max(vmax * 1.55, 0.05))
        ax.tick_params(axis="y", labelsize=8)

    def _draw_mc(self, ax) -> None:
        band = self.chk_band.isChecked()
        ax.set_title(self._tr("tol_mc_env_title") if band else self._tr("tol_mc_hist_title"))
        ax.set_xlabel("Frequency [MHz]" if band else "SWR")
        ax.set_ylabel("SWR" if band else "Count")
        report = self.last_report
        if report is None:
            ax.text(0.5, 0.5, self._tr("tol_no_params"), ha="center", va="center",
                    transform=ax.transAxes, color=self._pal.get("muted", "#9898A2"))
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            return
        pcts = getattr(report, "swr_percentiles", None) or {}
        freqs = getattr(report, "freqs_hz", None)
        if band and freqs:
            f_mhz = [float(f) / 1e6 for f in freqs]
            p05 = _percentile_series(pcts, "p05")
            p50 = _percentile_series(pcts, "p50")
            p95 = _percentile_series(pcts, "p95")
            if p05 and p95 and len(p05) == len(p95) == len(f_mhz):
                accent = self._pal.get("accent", "#0A84FF")
                muted = self._pal.get("muted", "#9898A2")
                curves = getattr(report, "trial_swr_curves", None) or []
                for curve in curves[:40]:
                    if len(curve) == len(f_mhz) and all(
                        v is not None and math.isfinite(float(v)) for v in curve
                    ):
                        ax.plot(f_mhz, [float(v) for v in curve], color=accent, lw=0.6, alpha=0.14)
                ax.fill_between(f_mhz, p05, p95, color=accent, alpha=0.26, label="P05–P95")
                if p50 and len(p50) == len(f_mhz):
                    ax.plot(f_mhz, p50, color=accent, lw=1.8, label="P50")
                ax.plot(f_mhz, p05, color=muted, lw=0.9, ls="--")
                ax.plot(f_mhz, p95, color=muted, lw=0.9, ls="--")
                tgt = float(self.target_swr_spin.value())
                ax.axhline(
                    tgt,
                    color=self._pal.get("err_color", "#FF453A"),
                    ls=":",
                    lw=1.3,
                    label=f"Target {tgt:g}",
                )
                ax.legend(fontsize=8)
                return
        # Single-frequency mode.
        samples = None
        for attr in ("trial_swr", "swr_samples", "swr_values", "samples", "trial_swrs"):
            cand = getattr(report, attr, None)
            if isinstance(cand, (list, tuple)) and cand:
                vals = [
                    float(v) for v in cand
                    if isinstance(v, (int, float)) and math.isfinite(float(v))
                ]
                if vals:
                    samples = vals
                    break
        if samples:
            ax.hist(
                samples,
                bins=min(18, max(6, len(samples) // 2)),
                color=self._pal.get("swr_trace", "#30D158"),
                alpha=0.78,
                edgecolor=self._pal.get("panel_bg", "#1C1D22"),
                linewidth=0.6,
            )
        p05 = _scalar_percentile(pcts, "p05")
        p50 = _scalar_percentile(pcts, "p50")
        p95 = _scalar_percentile(pcts, "p95")
        if p05 is not None and p95 is not None:
            ax.axvspan(p05, p95, color=self._pal.get("accent", "#0A84FF"), alpha=0.14)
        for val, label, color in (
            (p05, "P05", self._pal.get("muted", "#9898A2")),
            (p50, "P50", self._pal.get("accent", "#0A84FF")),
            (p95, "P95", self._pal.get("muted", "#9898A2")),
        ):
            if val is not None:
                ax.axvline(float(val), color=color, lw=1.4, label=f"{label}={val:.2f}")
        tgt = float(self.target_swr_spin.value())
        ax.axvline(
            tgt,
            color=self._pal.get("err_color", "#FF453A"),
            ls="--",
            lw=1.4,
            label=f"Target {tgt:g}",
        )
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
        if samples:
            lo = min(min(samples), tgt)
            hi = max(max(samples), tgt)
            pad = max(0.05, 0.12 * (hi - lo))
            ax.set_xlim(max(1.0, lo - pad), hi + pad)
        elif p05 is not None and p95 is not None:
            lo = max(1.0, min(p05, tgt) - 0.15 * max(0.2, p95 - p05))
            hi = max(p95, tgt) + 0.15 * max(0.2, p95 - p05)
            ax.set_xlim(lo, hi)

    # ------------------------------------------------------------------
    def closeEvent(self, event) -> None:  # noqa: N802
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self._worker.wait(10000)
            self._worker = None
        super().closeEvent(event)
