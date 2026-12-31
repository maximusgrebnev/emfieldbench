"""AFB-14 Engineering Trust, 1-Click Mesh Convergence & Hardware Benchmarks Dialog.

Provides three focused tabs inside one themed, bilingual (EN/RU) instrument
dialog:

1. **Mesh Convergence (1× vs ~1.4×):** runs
   :func:`~emfieldbench.analysis.convergence.verify_mesh_convergence` off the
   GUI thread and reports ``Δ|S11|``, ``|ΔΓ|``, ``ΔZin``, ``ΔSWR``, ``ΔGain``,
   ``ΔF/B``, ``ΔAR``, and power-balance closure with explicit PASS / MARGINAL /
   NOT CONVERGED gates.
2. **Validity Audit:** displays every physics-regime, discretization, geometry,
   and numerical-invariant finding from
   :func:`~emfieldbench.analysis.trust.audit_validity_envelope`.
3. **Hardware Benchmarks:** runs the versioned IEEE / NBS / Kraus / Balanis
   measured-hardware & cross-solver benchmark suite
   (:mod:`emfieldbench.benchmarks.hardware`) with live ``nec2c`` comparison and
   one-click Matplotlib error-bar overlay export.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..analysis.convergence import MeshConvergenceReport, verify_mesh_convergence
from ..analysis.trust import ValidityAudit, audit_validity_envelope
from ..benchmarks.hardware import (
    HardwareBenchmarkResult,
    run_hardware_benchmarks,
    write_hardware_benchmark_plot,
)
from ..model.document import AntennaDocument
from .controls import disable_wheel_scroll, polish_data_table
from .i18n import CATALOG
from .theme import DARK_PALETTE, build_qss


class _ConvergenceWorker(QThread):
    progress = Signal(int, str)
    finished_report = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        doc: AntennaDocument,
        freq_hz: float,
        backend: str,
        factor: float,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._doc = doc
        self._freq_hz = float(freq_hz)
        self._backend = str(backend)
        self._factor = float(factor)

    def run(self) -> None:
        try:
            rep = verify_mesh_convergence(
                self._doc,
                freq_hz=self._freq_hz,
                backend=self._backend,
                factor=self._factor,
                progress_cb=lambda pct, msg: self.progress.emit(int(pct), str(msg)),
            )
            self.finished_report.emit(rep)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class _HardwareBenchWorker(QThread):
    finished_results = Signal(object)
    failed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

    def run(self) -> None:
        try:
            results = run_hardware_benchmarks(run_cross_solver=True)
            self.finished_results.emit(results)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class VerifyMeshDialog(QDialog):
    """Engineering Trust, 1-Click Mesh Convergence & Hardware Benchmarks dialog."""

    verification_completed = Signal(object)  # emits MeshConvergenceReport
    apply_refined_requested = Signal(object)  # emits refined AntennaDocument

    def __init__(
        self,
        doc: AntennaDocument,
        freq_hz: float,
        *,
        backend: str = "auto",
        initial_audit: ValidityAudit | None = None,
        initial_report: MeshConvergenceReport | None = None,
        initial_tab: int = 0,
        auto_run: bool = False,
        lang: str = "en",
        pal: dict[str, str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._doc = doc
        self._freq_hz = float(freq_hz)
        self._backend = str(backend or "auto")
        self._lang = "ru" if str(lang).lower().startswith("ru") else "en"
        self._pal = dict(pal or DARK_PALETTE)
        self._audit = initial_audit or audit_validity_envelope(doc, freq_hz)
        self._report: MeshConvergenceReport | None = initial_report
        self._hw_results: list[HardwareBenchmarkResult] = []
        self._conv_worker: _ConvergenceWorker | None = None
        self._hw_worker: _HardwareBenchWorker | None = None
        self._browsing_file: bool = False
        self._suppress_stray_reject: bool = False
        self._explicit_close: bool = False

        self.setWindowTitle(self._T("vm_title"))
        self.resize(980, 600)
        self.setStyleSheet(build_qss(self._pal))

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        subtitle = QLabel(self._T("vm_subtitle"))
        subtitle.setObjectName("MutedLabel")
        subtitle.setWordWrap(True)
        root.addWidget(subtitle)

        self.tabs = QTabWidget(self)
        self.tabs.addTab(self._build_convergence_tab(), self._T("vm_tab_conv"))
        self.tabs.addTab(self._build_audit_tab(), self._T("vm_tab_audit"))
        self.tabs.addTab(self._build_hardware_tab(), self._T("vm_tab_hw"))
        self.tabs.setCurrentIndex(max(0, min(2, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        footer = QHBoxLayout()
        self.status_lbl = QLabel("")
        self.status_lbl.setObjectName("MutedLabel")
        footer.addWidget(self.status_lbl, 1)
        self.close_btn = QPushButton(self._T("vm_btn_close"))
        self.close_btn.setObjectName("ToolButton")
        self.close_btn.setAutoDefault(False)
        self.close_btn.setDefault(False)
        self.close_btn.clicked.connect(self.accept)
        footer.addWidget(self.close_btn)
        root.addLayout(footer)

        self._populate_audit_table(self._audit)
        if self._report is not None:
            self._populate_convergence_report(self._report)
        if auto_run and self._report is None:
            self.start_convergence_check()

    def _T(self, key: str) -> str:
        return CATALOG.get(self._lang, CATALOG["en"]).get(key, key)

    # -- Tab 1: Mesh Convergence -------------------------------------------

    def _build_convergence_tab(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(8)
        lbl_fac = QLabel(self._T("vm_factor_lbl"))
        self.factor_spin = QDoubleSpinBox()
        self.factor_spin.setRange(1.15, 2.0)
        self.factor_spin.setSingleStep(0.1)
        self.factor_spin.setDecimals(2)
        self.factor_spin.setValue(1.40)
        self.factor_spin.setSuffix("×")
        self.factor_spin.setFixedWidth(84)
        disable_wheel_scroll(self.factor_spin)

        self.run_conv_btn = QPushButton(self._T("vm_run_conv"))
        self.run_conv_btn.setObjectName("PrimaryButton")
        self.run_conv_btn.setAutoDefault(False)
        self.run_conv_btn.clicked.connect(self.start_convergence_check)

        self.apply_refined_btn = QPushButton(self._T("vm_apply_refined"))
        self.apply_refined_btn.setObjectName("ToolButton")
        self.apply_refined_btn.setAutoDefault(False)
        self.apply_refined_btn.setEnabled(False)
        self.apply_refined_btn.clicked.connect(self._on_apply_refined)

        self.verdict_pill = QLabel("—")
        self.verdict_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.verdict_pill.setMinimumWidth(120)

        ctrl.addWidget(lbl_fac)
        ctrl.addWidget(self.factor_spin)
        ctrl.addWidget(self.run_conv_btn)
        ctrl.addWidget(self.apply_refined_btn)
        ctrl.addStretch(1)
        ctrl.addWidget(self.verdict_pill)
        lay.addLayout(ctrl)

        self.conv_progress = QProgressBar()
        self.conv_progress.setObjectName("ViewProgress")
        self.conv_progress.setRange(0, 100)
        self.conv_progress.setValue(0)
        self.conv_progress.setFixedHeight(6)
        self.conv_progress.setTextVisible(False)
        self.conv_progress.setVisible(False)
        lay.addWidget(self.conv_progress)

        self.conv_banner = QFrame()
        self.conv_banner.setObjectName("InfoCard")
        blay = QHBoxLayout(self.conv_banner)
        blay.setContentsMargins(10, 6, 10, 6)
        self.conv_summary_lbl = QLabel(self._T("vm_conv_idle"))
        self.conv_summary_lbl.setWordWrap(True)
        blay.addWidget(self.conv_summary_lbl, 1)
        lay.addWidget(self.conv_banner)

        self.conv_table = QTableWidget(0, 5)
        polish_data_table(self.conv_table, row_height=28, alternating=True)
        self.conv_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.conv_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.conv_table.setHorizontalHeaderLabels(
            [
                self._T("vm_col_metric"),
                self._T("vm_col_base"),
                self._T("vm_col_ref"),
                self._T("vm_col_delta"),
                self._T("vm_col_gate"),
            ]
        )
        hdr = self.conv_table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        lay.addWidget(self.conv_table, 1)
        return page

    # -- Tab 2: Validity Audit ---------------------------------------------

    def _build_audit_tab(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)

        top = QHBoxLayout()
        self.audit_badge_lbl = QLabel("—")
        self.audit_headline_lbl = QLabel("")
        self.audit_headline_lbl.setWordWrap(True)
        top.addWidget(self.audit_badge_lbl)
        top.addWidget(self.audit_headline_lbl, 1)
        lay.addLayout(top)

        self.audit_metrics_lbl = QLabel("")
        self.audit_metrics_lbl.setObjectName("MutedLabel")
        self.audit_metrics_lbl.setWordWrap(True)
        lay.addWidget(self.audit_metrics_lbl)

        self.audit_table = QTableWidget(0, 4)
        polish_data_table(self.audit_table, row_height=34, alternating=True)
        self.audit_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.audit_table.setWordWrap(True)
        self.audit_table.setHorizontalHeaderLabels(
            [
                self._T("vm_col_sev"),
                self._T("vm_col_cat"),
                self._T("vm_col_finding"),
                self._T("vm_col_detail"),
            ]
        )
        hdr = self.audit_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.audit_table.setColumnWidth(2, 230)
        lay.addWidget(self.audit_table, 1)
        return page

    # -- Tab 3: Hardware Benchmarks ----------------------------------------

    def _build_hardware_tab(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(8)
        self.run_hw_btn = QPushButton(self._T("vm_run_hw"))
        self.run_hw_btn.setObjectName("PrimaryButton")
        self.run_hw_btn.setAutoDefault(False)
        self.run_hw_btn.clicked.connect(self.start_hardware_benchmarks)

        self.save_hw_plot_btn = QPushButton(self._T("vm_save_plot"))
        self.save_hw_plot_btn.setObjectName("ToolButton")
        self.save_hw_plot_btn.setAutoDefault(False)
        self.save_hw_plot_btn.setEnabled(False)
        self.save_hw_plot_btn.clicked.connect(self._save_hardware_plot)

        self.hw_summary_lbl = QLabel(self._T("vm_hw_idle"))
        self.hw_summary_lbl.setObjectName("MutedLabel")

        ctrl.addWidget(self.run_hw_btn)
        ctrl.addWidget(self.save_hw_plot_btn)
        ctrl.addWidget(self.hw_summary_lbl, 1)
        lay.addLayout(ctrl)

        self.hw_progress = QProgressBar()
        self.hw_progress.setObjectName("ViewProgress")
        self.hw_progress.setRange(0, 0)  # indeterminate busy pulse while running
        self.hw_progress.setFixedHeight(6)
        self.hw_progress.setTextVisible(False)
        self.hw_progress.setVisible(False)
        lay.addWidget(self.hw_progress)

        self.hw_table = QTableWidget(0, 6)
        polish_data_table(self.hw_table, row_height=28, alternating=True)
        self.hw_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.hw_table.setHorizontalHeaderLabels(
            [
                self._T("vm_hw_card"),
                self._T("vm_hw_status"),
                self._T("vm_hw_obs"),
                self._T("vm_hw_meas"),
                self._T("vm_hw_sim"),
                self._T("vm_hw_cross"),
            ]
        )
        hdr = self.hw_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        lay.addWidget(self.hw_table, 1)
        return page

    # -- Actions & Population ----------------------------------------------

    def start_convergence_check(self) -> None:
        if self._conv_worker is not None and self._conv_worker.isRunning():
            return
        self.run_conv_btn.setEnabled(False)
        self.conv_progress.setValue(5)
        self.conv_progress.setVisible(True)
        self.status_lbl.setText(self._T("vm_running_conv"))
        self._conv_worker = _ConvergenceWorker(
            self._doc,
            self._freq_hz,
            self._backend,
            float(self.factor_spin.value()),
            parent=self,
        )
        self._conv_worker.progress.connect(self._on_conv_progress)
        self._conv_worker.finished_report.connect(self._on_conv_finished)
        self._conv_worker.failed.connect(self._on_conv_failed)
        self._conv_worker.start()

    def _on_conv_progress(self, pct: int, msg: str) -> None:
        self.conv_progress.setValue(max(0, min(100, int(pct))))
        self.status_lbl.setText(msg)

    def _on_apply_refined(self) -> None:
        if self._report is None or self._report.refined_document is None:
            return
        self.apply_refined_requested.emit(self._report.refined_document)
        self.accept()

    def _on_conv_finished(self, report: MeshConvergenceReport) -> None:
        self.run_conv_btn.setEnabled(True)
        self.conv_progress.setVisible(False)
        self._report = report
        is_coarsen = report.refinement_details.get("direction") == "coarsen"
        self._audit = report.refined_audit if is_coarsen else report.baseline_audit
        self._populate_convergence_report(report)
        self._populate_audit_table(self._audit)
        self.status_lbl.setText(
            f"{self._T('vm_done_in')} {report.total_elapsed_s:.2f}s"
        )
        self.verification_completed.emit(report)

    def _on_conv_failed(self, err: str) -> None:
        self.run_conv_btn.setEnabled(True)
        self.conv_progress.setVisible(False)
        self.status_lbl.setText(err)
        self.conv_summary_lbl.setText(err)

    def _style_pill(self, lbl: QLabel, kind: str) -> None:
        if kind in ("converged", "trusted", "pass", "passed"):
            fg, bg = self._pal["sync_fg"], self._pal["sync_bg"]
        elif kind in ("marginal", "caution", "warn", "refused"):
            fg, bg = self._pal["warn_fg"], self._pal["warn_bg"]
        else:
            fg, bg = self._pal["err_color"], self._pal["warn_bg"]
        lbl.setStyleSheet(
            f"padding: 2px 10px; border-radius: 9px; font-weight: 700; "
            f"color: {fg}; background: {bg};"
        )

    def _populate_convergence_report(self, rep: MeshConvergenceReport) -> None:
        b = rep.baseline
        r = rep.refined
        is_coarsen = rep.refinement_details.get("direction") == "coarsen"
        self.apply_refined_btn.setEnabled(rep.refined_document is not None)
        self.conv_table.setHorizontalHeaderLabels(
            [
                self._T("vm_col_metric"),
                self._T("vm_col_coarse") if is_coarsen else self._T("vm_col_base"),
                self._T("vm_col_current") if is_coarsen else self._T("vm_col_ref"),
                self._T("vm_col_delta"),
                self._T("vm_col_gate"),
            ]
        )
        self.verdict_pill.setText(rep.verdict.upper().replace("_", " "))
        self._style_pill(self.verdict_pill, rep.verdict)
        self.conv_summary_lbl.setText(rep.compact_stamp(self._lang))

        def _fmt_opt(v: float | None, fmt: str = "{:.2f}") -> str:
            return "—" if (v is None or not math.isfinite(v)) else fmt.format(v)

        rows: list[tuple[str, str, str, str, str]] = [
            (
                f"Discretization ({b.unknowns_label})",
                f"{b.unknowns}" + (f" ({b.n_triangles} Δ)" if b.n_triangles else ""),
                f"{r.unknowns}" + (f" ({r.n_triangles} Δ)" if r.n_triangles else ""),
                f"×{r.unknowns / max(b.unknowns, 1):.2f}",
                rep.refinement_strategy,
            ),
            ("Backend", b.backend, r.backend, "—", "—"),
            (
                "Zin [Ω]",
                f"{b.zin_ohm.real:+.2f}{b.zin_ohm.imag:+.2f}j",
                f"{r.zin_ohm.real:+.2f}{r.zin_ohm.imag:+.2f}j",
                f"{rep.delta_zin_ohm:.2f} Ω ({rep.delta_zin_rel * 100:.1f}%)",
                rep.criteria_checks.get("zin_rel", "na").upper(),
            ),
            (
                "|S11| [dB]",
                f"{b.s11_db:.2f}",
                f"{r.s11_db:.2f}",
                f"{rep.delta_s11_db:.2f} dB (|ΔΓ|={rep.delta_gamma:.3f})",
                rep.criteria_checks.get("s11", "na").upper(),
            ),
            (
                "SWR",
                _fmt_opt(b.swr, "{:.3f}"),
                _fmt_opt(r.swr, "{:.3f}"),
                _fmt_opt(rep.delta_swr, "{:.3f}"),
                "—",
            ),
            (
                "Max Gain [dBi]",
                _fmt_opt(b.max_gain_dbi, "{:.2f}"),
                _fmt_opt(r.max_gain_dbi, "{:.2f}"),
                _fmt_opt(rep.delta_gain_db, "{:.3f} dB"),
                rep.criteria_checks.get("gain_db", "na").upper(),
            ),
            (
                "F/B [dB]",
                _fmt_opt(b.fb_db, "{:.2f}"),
                _fmt_opt(r.fb_db, "{:.2f}"),
                _fmt_opt(rep.delta_fb_db, "{:.2f} dB"),
                "—",
            ),
            (
                "Peak AR [dB]",
                _fmt_opt(b.peak_ar_db, "{:.2f}"),
                _fmt_opt(r.peak_ar_db, "{:.2f}"),
                _fmt_opt(rep.delta_ar_db, "{:.3f} dB"),
                rep.criteria_checks.get("ar_db", "na").upper(),
            ),
            (
                "Power Balance [%]",
                _fmt_opt(
                    None if b.power_balance_rel is None else b.power_balance_rel * 100.0,
                    "{:.3f}%",
                ),
                _fmt_opt(
                    None if r.power_balance_rel is None else r.power_balance_rel * 100.0,
                    "{:.3f}%",
                ),
                "—",
                "—",
            ),
            (
                "Solve Time [s]",
                f"{b.elapsed_s:.2f} s",
                f"{r.elapsed_s:.2f} s",
                f"total {rep.total_elapsed_s:.2f} s",
                "—",
            ),
        ]

        self.conv_table.setRowCount(len(rows))
        bold = QFont()
        bold.setBold(True)
        for ri, row in enumerate(rows):
            for ci, text in enumerate(row):
                item = QTableWidgetItem(text)
                if ci == 4 and text in ("PASS", "MARGINAL", "FAIL"):
                    item.setFont(bold)
                    if text == "PASS":
                        item.setForeground(QColor(self._pal["sync_fg"]))
                    elif text == "MARGINAL":
                        item.setForeground(QColor(self._pal["warn_fg"]))
                    else:
                        item.setForeground(QColor(self._pal["err_color"]))
                self.conv_table.setItem(ri, ci, item)

    def _populate_audit_table(self, audit: ValidityAudit) -> None:
        self.audit_badge_lbl.setText(audit.badge_label)
        self._style_pill(self.audit_badge_lbl, audit.status)
        self.audit_headline_lbl.setText(audit.headline(self._lang))

        metric_bits = [f"{k}={v}" for k, v in audit.summary_metrics.items()]
        self.audit_metrics_lbl.setText(" · ".join(metric_bits))

        findings = audit.findings
        if not findings:
            self.audit_table.setRowCount(1)
            self.audit_table.setItem(0, 0, QTableWidgetItem("OK"))
            self.audit_table.setItem(0, 1, QTableWidgetItem("all"))
            self.audit_table.setItem(0, 2, QTableWidgetItem(audit.headline(self._lang)))
            self.audit_table.setItem(0, 3, QTableWidgetItem(self._T("vm_audit_clean")))
            return

        self.audit_table.setRowCount(len(findings))
        bold = QFont()
        bold.setBold(True)
        for ri, fitem in enumerate(findings):
            sev_item = QTableWidgetItem(fitem.severity.upper())
            sev_item.setFont(bold)
            if fitem.severity == "fail":
                sev_item.setForeground(QColor(self._pal["err_color"]))
            elif fitem.severity == "warn":
                sev_item.setForeground(QColor(self._pal["warn_fg"]))
            else:
                sev_item.setForeground(QColor(self._pal["muted"]))
            self.audit_table.setItem(ri, 0, sev_item)
            self.audit_table.setItem(ri, 1, QTableWidgetItem(fitem.category))
            self.audit_table.setItem(ri, 2, QTableWidgetItem(fitem.title(self._lang)))
            self.audit_table.setItem(ri, 3, QTableWidgetItem(fitem.detail(self._lang)))
        self.audit_table.resizeRowsToContents()

    def start_hardware_benchmarks(self) -> None:
        if self._hw_worker is not None and self._hw_worker.isRunning():
            return
        self.run_hw_btn.setEnabled(False)
        self.save_hw_plot_btn.setEnabled(False)
        self.hw_summary_lbl.setText(self._T("vm_running_hw"))
        self.status_lbl.setText(self._T("vm_running_hw"))
        self.hw_progress.setVisible(True)
        self._hw_worker = _HardwareBenchWorker(parent=self)
        self._hw_worker.finished_results.connect(self._on_hw_finished)
        self._hw_worker.failed.connect(self._on_hw_failed)
        self._hw_worker.start()

    def _on_hw_finished(self, results: list[HardwareBenchmarkResult]) -> None:
        self.run_hw_btn.setEnabled(True)
        self.hw_progress.setVisible(False)
        self._hw_results = list(results)
        self.save_hw_plot_btn.setEnabled(bool(self._hw_results))
        n_pass = sum(1 for r in results if r.status == "passed")
        n_fail = sum(1 for r in results if r.status == "failed")
        n_ref = sum(1 for r in results if r.status == "refused")
        summary_txt = (
            f"PASS {n_pass} · FAIL {n_fail} · REFUSED {n_ref} (volumetric AFB-16)"
            if n_ref > 0
            else f"PASS {n_pass} · FAIL {n_fail} · REFUSED 0"
        )
        self.hw_summary_lbl.setText(summary_txt)
        self.status_lbl.setText(summary_txt)
        rows: list[tuple[str, str, str, str, str, str]] = []
        for r in results:
            if r.status == "refused":
                rows.append(
                    (
                        r.card_id,
                        "REFUSED",
                        "volumetric",
                        "—",
                        "—",
                        ", ".join(r.planned_cross_solvers) or r.message,
                    )
                )
            elif r.status == "error":
                rows.append((r.card_id, "ERROR", "—", "—", "—", r.message))
            else:
                for idx, o in enumerate(r.observables):
                    u = f" {o.unit}" if o.unit else ""
                    cs = (
                        f"{o.cross_solver_value:.2f} ({o.cross_solver_name})"
                        if o.cross_solver_value is not None
                        else "—"
                    )
                    rows.append(
                        (
                            r.card_id if idx == 0 else "",
                            ("PASS" if o.within_error_bar else "FAIL"),
                            o.observable,
                            f"{o.measured:.2f} ± {o.uncertainty:.2f}{u}",
                            f"{o.simulated:.2f}{u}",
                            cs,
                        )
                    )
        self.hw_table.setRowCount(len(rows))
        bold = QFont()
        bold.setBold(True)
        for ri, row in enumerate(rows):
            for ci, txt in enumerate(row):
                item = QTableWidgetItem(txt)
                if ci == 1:
                    item.setFont(bold)
                    if txt == "PASS":
                        item.setForeground(QColor(self._pal["sync_fg"]))
                    elif txt == "REFUSED":
                        item.setForeground(QColor(self._pal["warn_fg"]))
                    else:
                        item.setForeground(QColor(self._pal["err_color"]))
                self.hw_table.setItem(ri, ci, item)

    def _on_hw_failed(self, err: str) -> None:
        self.run_hw_btn.setEnabled(True)
        self.hw_progress.setVisible(False)
        self.hw_summary_lbl.setText(err)

    def _restore_window_focus(self) -> None:
        if not self.isVisible():
            self.show()
        if self.isMinimized():
            self.showNormal()
        self.raise_()
        self.activateWindow()

    def _restore_after_child_dialog(self) -> None:
        if self._explicit_close:
            return
        self._restore_window_focus()

    def _clear_stray_reject_guard(self) -> None:
        self._suppress_stray_reject = False

    def _raise_if_visible(self) -> None:
        if self.isVisible() and not self._explicit_close:
            self.raise_()
            self.activateWindow()

    def showEvent(self, event: Any) -> None:  # noqa: N802
        self._explicit_close = False
        super().showEvent(event)

    def accept(self) -> None:  # noqa: N802
        self._explicit_close = True
        self._suppress_stray_reject = False
        super().accept()

    def reject(self) -> None:  # noqa: N802
        if self._browsing_file or self._suppress_stray_reject:
            return
        self._explicit_close = True
        super().reject()

    def done(self, result: int) -> None:  # noqa: N802
        if self._browsing_file or (
            self._suppress_stray_reject
            and result == int(QDialog.DialogCode.Rejected)
        ):
            return
        self._explicit_close = True
        super().done(result)

    def _save_hardware_plot(self) -> None:
        if not self._hw_results or self._browsing_file:
            return
        dl_dir = Path.home() / "Downloads"
        base_dir = dl_dir if dl_dir.is_dir() else Path.home()
        default_path = str(base_dir / "emfieldbench_hardware_benchmarks.png")
        self._explicit_close = False
        self._browsing_file = True
        self._suppress_stray_reject = True
        path = ""
        try:
            path, _ = QFileDialog.getSaveFileName(
                self,
                self._T("vm_save_plot"),
                default_path,
                "PNG Image (*.png);;SVG Vector (*.svg);;PDF Document (*.pdf)",
            )
        finally:
            self._browsing_file = False
            # macOS AppKit may emit a stray reject/hide and drop focus back to
            # MainWindow when NSSavePanel cancels; keep VerifyMeshDialog open.
            self._restore_after_child_dialog()
            QTimer.singleShot(0, self._restore_after_child_dialog)
            QTimer.singleShot(80, self._restore_after_child_dialog)
            QTimer.singleShot(180, self._raise_if_visible)
            QTimer.singleShot(200, self._clear_stray_reject_guard)
        if path:
            out = write_hardware_benchmark_plot(self._hw_results, path)
            self.status_lbl.setText(f"saved: {out}")

    def closeEvent(self, event: Any) -> None:  # noqa: N802
        if self._browsing_file:
            event.ignore()
            return
        self._explicit_close = True
        for w in (self._conv_worker, self._hw_worker):
            if w is not None and w.isRunning():
                w.wait(2000)
        super().closeEvent(event)


__all__ = ["VerifyMeshDialog"]
