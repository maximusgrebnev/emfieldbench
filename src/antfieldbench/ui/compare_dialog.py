"""Side-by-side Solver Accuracy Comparison dialog.

Runs the active antenna at the active frequency across AntFieldBench's built-in
``galerkin_pws`` (``AFB-EFIE-PWS-3.0``), ``gpu_metal`` (on Apple Silicon),
``rwg_surface`` (``AFB-EFIE-RWG-3D-1.0``), ``galerkin_dense``
(``AFB-EFIE-GALERKIN-2.0``), external ``nec2c`` (when installed), and — when
experimental solvers are enabled — PWS ``matrix_free`` / ``hmat``
(``AFB-EFIE-PWS-3.0``) and CUDA ``gpu_dense``, with an optional 2x
mesh-refinement convergence check.
"""
from __future__ import annotations

import contextlib
import copy
import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from PySide6.QtCore import QRect, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..analysis.derived import swr_from_zin as compute_swr
from ..discretization.segment import discretize_document
from ..fields.farfield import compute_far_field, compute_surface_far_field
from ..model.document import AntennaDocument
from ..preset_references import preset_reference_spec
from ..solver import get_backend
from ..solver.gpu_dense import is_cuda_available
from ..solver.gpu_metal import is_metal_available
from ..solver.nec2c import is_engine_installed
from ..solver.protocol import SolveProblem, SolverOptions
from .controls import disable_wheel_scroll
from .i18n import CATALOG
from .theme import DARK_PALETTE, build_qss


def refine_document_mesh(doc: AntennaDocument, factor: int = 2) -> AntennaDocument:
    """Return a copy of ``doc`` with every positive wire ``seg`` scaled by ``factor``.

    Preserves odd parity on wires referenced by ``C``-pulse sources or loads so
    centre-segment indices remain unambiguous.
    """
    dd = copy.deepcopy(doc.to_dict())
    odd_wires: set[tuple[int, int]] = set()
    for ai, ant in enumerate(dd.get("antennas", [])):
        for src in ant.get("sources", []):
            if str(src.get("pulse", "")).startswith("C"):
                odd_wires.add((ai, int(src["wire"])))
        for ld in ant.get("loads", []):
            if str(ld.get("pulse", "")).startswith("C"):
                odd_wires.add((ai, int(ld["wire"])))
    for ai, ant in enumerate(dd.get("antennas", [])):
        for w in ant.get("wires", []):
            seg = int(w.get("seg", 0))
            if seg <= 0:
                continue
            new_seg = max(seg * factor, seg + 2)
            if (
                ((ai, int(w["id"])) in odd_wires or seg % 2 == 1)
                and new_seg % 2 == 0
            ):
                new_seg += 1
            w["seg"] = new_seg
    return AntennaDocument.from_dict(dd)


def run_solver_comparison(
    doc: AntennaDocument,
    freq_hz: float,
    zref_ohm: float = 50.0,
    *,
    include_refined: bool = False,
    include_experimental: bool = False,
    progress_cb: Callable[[int, int, str, str], None] | None = None,
) -> list[dict[str, Any]]:
    """Run AntFieldBench's active solver suite on ``doc`` at ``freq_hz``.

    Pure numerical helper (no widget mutation — safe in worker threads and
    headless tests). Returns a list of structured row dicts.
    """
    nec_ok = is_engine_installed()
    metal_ok = bool(is_metal_available())
    cuda_ok = bool(is_cuda_available())
    zen = np.repeat(np.linspace(0.0, 180.0, 37), 72)
    az = np.tile(np.linspace(0.0, 355.0, 72), 37)

    is_surface = bool(doc.has_surface and not any(a.wires for a in doc.antennas))
    meshes: list[tuple[str, AntennaDocument]] = [("1x", doc)]
    if include_refined and not is_surface:
        with contextlib.suppress(Exception):
            meshes.append(("2x", refine_document_mesh(doc, factor=2)))

    if is_surface:
        backends: tuple[str, ...] = (
            ("rwg_surface", "gpu_metal") if metal_ok else ("rwg_surface",)
        )
    else:
        base: list[str] = ["galerkin_pws"]
        if metal_ok:
            base.append("gpu_metal")
        base.extend(("rwg_surface", "nec2c", "galerkin_dense"))
        if include_experimental:
            base.extend(("matrix_free", "hmat"))
            if cuda_ok:
                base.append("gpu_dense")
        backends = tuple(base)
    rows: list[dict[str, Any]] = []
    total_runs = len(meshes) * len(backends)
    step_idx = 0

    for mesh_tag, mdoc in meshes:
        n_total = sum(
            max(int(w.seg), 0) for ant in mdoc.antennas for w in ant.wires
        )
        for bcode in backends:
            step_idx += 1
            if progress_cb is not None:
                progress_cb(step_idx, total_runs, bcode, mesh_tag)
            row: dict[str, Any] = {
                "backend": bcode,
                "mesh": mesh_tag,
                "n_segments": n_total,
                "mesh_extra": "",
                "status": "ok",
                "formulation": "",
                "zin": None,
                "swr": None,
                "max_gain_dbi": None,
                "fb_db": None,
                "wall_ms": None,
                "error": None,
            }
            if bcode == "nec2c" and not nec_ok:
                row["status"] = "not_installed"
                rows.append(row)
                continue
            if bcode == "rwg_surface" and mesh_tag == "2x" and n_total > 120:
                row["status"] = "error"
                row["error"] = (
                    f"3D surface tube skipped on 2× ({n_total} seg > 120); "
                    "compare at 1×"
                )
                rows.append(row)
                continue
            t0 = time.perf_counter()
            prec = "fp64"
            try:
                sol = get_backend(bcode).solve(
                    SolveProblem(document=mdoc, freq_hz=freq_hz),
                    SolverOptions(backend=bcode, precision=prec),
                )
                wall_ms = (time.perf_counter() - t0) * 1e3
                if is_surface:
                    ds = compute_surface_far_field(
                        mdoc,
                        sol.effective_currents(),
                        sol.provenance,
                        freq_hz=freq_hz,
                        p_acc_w=float(sol.diagnostics.get("p_acc_w", 0.0)),
                        zenith_deg=zen,
                        azimuth_deg=az,
                        rear_sector_deg=float(mdoc.setup.fb_rear_sector_deg),
                    )
                else:
                    model = discretize_document(mdoc, freq_hz)
                    ds = compute_far_field(
                        model,
                        sol.effective_currents(),
                        sol.provenance,
                        zin=sol.zin,
                        feed_segment=int(model.feeds[0].segment),
                        zenith_deg=zen,
                        azimuth_deg=az,
                        rear_sector_deg=float(mdoc.setup.fb_rear_sector_deg),
                    )
                row["n_segments"] = int(len(sol.currents))
                if bcode in ("rwg_surface", "gpu_metal") and "n_triangles" in sol.diagnostics:
                    row["mesh_extra"] = (
                        f"{sol.diagnostics['n_triangles']} tri / "
                        f"{sol.diagnostics['n_edges']} RWG"
                    )
                form_str = str(sol.provenance.formulation)
                if bcode == "gpu_metal":
                    m_meta = sol.diagnostics.get("metal")
                    if isinstance(m_meta, dict):
                        dev_tag = str(m_meta.get("device") or "Metal")
                        form_str = f"{form_str} ({dev_tag})"
                row["formulation"] = form_str
                row["zin"] = complex(sol.zin)
                row["swr"] = float(compute_swr(sol.zin, zref_ohm))
                mg = ds.extras.get("max_gain_dbi")
                fb = ds.extras.get("fb_db")
                row["max_gain_dbi"] = (
                    float(mg) if mg is not None and math.isfinite(float(mg)) else None
                )
                row["fb_db"] = (
                    float(fb) if fb is not None and math.isfinite(float(fb)) else None
                )
                row["wall_ms"] = float(wall_ms)
            except Exception as exc:  # noqa: BLE001
                row["status"] = "error"
                row["error"] = str(exc).splitlines()[0]
            rows.append(row)

    # Pick reference row: prefer finest-mesh nec2c, else finest-mesh galerkin_pws
    ref_row = None
    for pref_mesh in ("2x", "1x"):
        for pref_b in (
            "nec2c",
            "galerkin_pws",
            "gpu_metal",
            "rwg_surface",
            "galerkin_dense",
            "reference_dense",
        ):
            for r in rows:
                if r["mesh"] == pref_mesh and r["backend"] == pref_b and r["status"] == "ok":
                    ref_row = r
                    break
            if ref_row is not None:
                break
        if ref_row is not None:
            break

    for r in rows:
        r["is_ref"] = r is ref_row
        if ref_row is not None and r["status"] == "ok" and r["zin"] is not None:
            r["dz"] = complex(r["zin"]) - complex(ref_row["zin"])
            if r["max_gain_dbi"] is not None and ref_row["max_gain_dbi"] is not None:
                r["dg"] = float(r["max_gain_dbi"]) - float(ref_row["max_gain_dbi"])
            else:
                r["dg"] = None
        else:
            r["dz"] = None
            r["dg"] = None

    # Order rows: Reference first, then remaining successful solvers from best
    # (smallest |ΔZ|, then |ΔGain|, then fastest) to worst, then non-ok rows.
    def _rank_key(r: dict[str, Any]) -> tuple[int, float, float, float]:
        if r.get("is_ref"):
            return (0, 0.0, 0.0, 0.0)
        if r["status"] == "ok":
            dz = r.get("dz")
            dg = r.get("dg")
            dz_mag = float(abs(dz)) if dz is not None else float("inf")
            dg_mag = float(abs(dg)) if dg is not None else float("inf")
            t_ms = float(r["wall_ms"]) if r.get("wall_ms") is not None else float("inf")
            return (1, dz_mag, dg_mag, t_ms)
        if r["status"] == "not_installed":
            return (2, float("inf"), float("inf"), float("inf"))
        return (3, float("inf"), float("inf"), float("inf"))

    rows.sort(key=_rank_key)
    if progress_cb is not None:
        progress_cb(total_runs, total_runs, "", "")
    return rows


class _CompareWorker(QThread):
    progress = Signal(int, int, str, str)
    finished_rows = Signal(list)
    failed = Signal(str)

    def __init__(
        self,
        doc: AntennaDocument,
        freq_hz: float,
        zref_ohm: float,
        include_refined: bool,
        include_experimental: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._doc = doc
        self._freq_hz = float(freq_hz)
        self._zref_ohm = float(zref_ohm)
        self._include_refined = bool(include_refined)
        self._include_experimental = bool(include_experimental)

    def run(self) -> None:
        try:
            rows = run_solver_comparison(
                self._doc,
                self._freq_hz,
                self._zref_ohm,
                include_refined=self._include_refined,
                include_experimental=self._include_experimental,
                progress_cb=self.progress.emit,
            )
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))
            return
        self.finished_rows.emit(rows)


class CompareSolversDialog(QDialog):
    """Side-by-side accuracy & convergence comparison across solver backends."""

    backend_chosen = Signal(str)

    def __init__(
        self,
        win,
        parent: QWidget | None = None,
        *,
        palette: dict[str, Any] | None = None,
        lang: str = "en",
    ) -> None:
        super().__init__(parent)
        self._win = win
        self._pal: dict[str, Any] = palette or DARK_PALETTE
        self._lang = lang if lang in CATALOG else "en"
        self._rows: list[dict[str, Any]] = []
        self._worker: _CompareWorker | None = None
        self._busy = False
        self._last_include_exp: bool | None = None
        self.ref_spec: dict[str, Any] | None = None

        self.resize(1080, 560)
        self.setMinimumSize(880, 420)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        self.lbl_subtitle = QLabel("", self)
        self.lbl_subtitle.setObjectName("MutedLabel")
        self.lbl_subtitle.setWordWrap(True)
        lay.addWidget(self.lbl_subtitle)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(10)
        self.chk_refine = QCheckBox("", self)
        self.chk_refine.setChecked(False)
        ctrl.addWidget(self.chk_refine)
        ctrl.addStretch(1)
        self.btn_run = QPushButton("", self)
        self.btn_run.setObjectName("PrimaryButton")
        self.btn_run.setFixedHeight(28)
        self.btn_run.clicked.connect(self.run_comparison)
        ctrl.addWidget(self.btn_run)
        lay.addLayout(ctrl)

        self.ref_card = QFrame(self)
        self.ref_card.setObjectName("CompareRefCard")
        rc_lay = QVBoxLayout(self.ref_card)
        rc_lay.setContentsMargins(12, 8, 12, 8)
        rc_lay.setSpacing(3)
        self.lbl_ref_title = QLabel("", self.ref_card)
        self.lbl_ref_title.setWordWrap(True)
        self.lbl_ref_metrics = QLabel("", self.ref_card)
        self.lbl_ref_metrics.setWordWrap(True)
        rc_lay.addWidget(self.lbl_ref_title)
        rc_lay.addWidget(self.lbl_ref_metrics)
        self.ref_card.hide()
        lay.addWidget(self.ref_card)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setObjectName("ViewProgress")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(6)
        self.progress_bar.hide()
        lay.addWidget(self.progress_bar)

        self.table = QTableWidget(0, 9, self)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(False)
        self.table.setWordWrap(True)
        self.table.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setMinimumSectionSize(56)
        for col in range(1, 9):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
        self.table.itemSelectionChanged.connect(self._sync_use_button)
        self.table.cellDoubleClicked.connect(self._on_row_double_clicked)
        lay.addWidget(self.table, 1)

        foot = QHBoxLayout()
        foot.setSpacing(8)
        self.lbl_status = QLabel("", self)
        self.lbl_status.setObjectName("MutedLabel")
        foot.addWidget(self.lbl_status, 1)
        self.btn_use = QPushButton("", self)
        self.btn_use.setObjectName("ToolButton")
        self.btn_use.setFixedHeight(28)
        self.btn_use.setEnabled(False)
        self.btn_use.clicked.connect(self._on_use_selected)
        foot.addWidget(self.btn_use)
        self.btn_close = QPushButton("", self)
        self.btn_close.setObjectName("ToolButton")
        self.btn_close.setFixedHeight(28)
        self.btn_close.clicked.connect(self.accept)
        foot.addWidget(self.btn_close)
        lay.addLayout(foot)

        self.apply_palette(self._pal)
        self.retranslate_ui(self._lang)
        disable_wheel_scroll(self)

    def _tr(self, key: str) -> str:
        return CATALOG.get(self._lang, CATALOG["en"]).get(key, key)

    def apply_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self.setStyleSheet(build_qss(palette))
        is_dark = bool(palette.get("is_dark", True))
        accent = str(palette.get("accent", "#0A84FF"))
        bg = "rgba(10, 132, 255, 0.10)" if is_dark else "rgba(10, 132, 255, 0.07)"
        bd = "rgba(10, 132, 255, 0.38)" if is_dark else "rgba(10, 132, 255, 0.30)"
        self.ref_card.setStyleSheet(
            f"QFrame#CompareRefCard {{ background: {bg}; border: 1px solid {bd}; "
            f"border-radius: 6px; }}"
        )
        self.lbl_ref_title.setStyleSheet(
            f"color: {accent}; font-weight: 600; background: transparent; border: none;"
        )
        self.lbl_ref_metrics.setStyleSheet(
            "font-family: Menlo, Consolas, monospace; font-size: 12px; "
            "background: transparent; border: none;"
        )
        if self._rows:
            self._populate_table(self._rows)

    def _refresh_reference_banner(self) -> None:
        key = getattr(self._win, "_last_applied_preset_key", None)
        title = getattr(self._win, "_project_name", None)
        spec = preset_reference_spec(key, title=title)
        self.ref_spec = spec
        if spec is None:
            self.ref_card.hide()
            self.ref_card.setToolTip("")
            return
        header = (
            f"{self._tr('cmp_ref_card_title')} — {spec['title']}"
            f"   [{spec['source']}]"
        )
        if bool(getattr(self._win, "_project_dirty", False)):
            header += f"  {self._tr('cmp_ref_card_modified')}"
        self.lbl_ref_title.setText(header)
        self.lbl_ref_metrics.setText(
            self._tr("cmp_ref_metrics_fmt").format(
                zin=spec["zin"],
                swr=spec["swr"],
                gain=spec["gain_dbi"],
                fb=spec["fb_db"],
            )
        )
        note = str(spec.get("note") or "")
        self.ref_card.setToolTip(note)
        self.lbl_ref_title.setToolTip(note)
        self.lbl_ref_metrics.setToolTip(note)
        self.ref_card.show()

    def _include_experimental(self) -> bool:
        return bool(
            getattr(
                getattr(self._win, "_settings", None),
                "show_experimental_solvers",
                False,
            )
        )

    def sync_experimental_flag(self) -> None:
        inc = self._include_experimental()
        self.lbl_subtitle.setText(
            self._tr("cmp_subtitle_exp" if inc else "cmp_subtitle")
        )
        if self._last_include_exp is not None and inc != self._last_include_exp:
            self._last_include_exp = inc
            if not self._busy:
                self._rows = []
                self.table.setRowCount(0)
                if self.isVisible() and self._win.doc is not None:
                    self.run_comparison()
                else:
                    self.lbl_status.setText(self._tr("cmp_status_ready"))

    def retranslate_ui(self, lang: str) -> None:
        self._lang = lang if lang in CATALOG else "en"
        self.setWindowTitle(self._tr("cmp_title"))
        self.sync_experimental_flag()
        self.chk_refine.setText(self._tr("cmp_chk_refine"))
        self.btn_run.setText(
            self._tr("cmp_btn_running") if self._busy else self._tr("cmp_btn_run")
        )
        self.btn_use.setText(self._tr("cmp_btn_use_selected"))
        self.btn_close.setText(self._tr("cmp_btn_close"))
        self.table.setHorizontalHeaderLabels([
            self._tr("cmp_hdr_solver"),
            self._tr("cmp_hdr_mesh"),
            self._tr("cmp_hdr_zin"),
            self._tr("cmp_hdr_swr"),
            self._tr("cmp_hdr_gain"),
            self._tr("cmp_hdr_fb"),
            self._tr("cmp_hdr_dz"),
            self._tr("cmp_hdr_dg"),
            self._tr("cmp_hdr_time"),
        ])
        self._refresh_reference_banner()
        if self._rows:
            self._populate_table(self._rows)
            self._update_status_from_rows()
        elif not self._busy:
            self.lbl_status.setText(self._tr("cmp_status_ready"))

    def run_comparison(self) -> None:
        if self._busy or self._win.doc is None:
            return
        self._refresh_reference_banner()
        doc = AntennaDocument.from_dict(self._win.doc.to_dict())
        freq_hz = float(self._win._active_freq_hz())
        zref_ohm = float(doc.setup.zref_ohm)
        self._busy = True
        self.btn_run.setEnabled(False)
        self.btn_run.setText(self._tr("cmp_btn_running"))
        self.btn_use.setEnabled(False)
        self.progress_bar.setValue(4)
        self.progress_bar.show()
        self.lbl_status.setText(self._tr("cmp_status_running"))

        inc_exp = self._include_experimental()
        self._last_include_exp = inc_exp
        worker = _CompareWorker(
            doc,
            freq_hz,
            zref_ohm,
            self.chk_refine.isChecked(),
            include_experimental=inc_exp,
            parent=self,
        )
        worker.progress.connect(self._on_progress)
        worker.finished_rows.connect(self._on_finished)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(worker.deleteLater)
        self._worker = worker
        worker.start()

    def run_comparison_sync(self) -> list[dict[str, Any]]:
        """Synchronous comparison entrypoint for deterministic tests."""
        if self._win.doc is None:
            return []
        self._refresh_reference_banner()
        doc = AntennaDocument.from_dict(self._win.doc.to_dict())
        inc_exp = self._include_experimental()
        self._last_include_exp = inc_exp
        self.sync_experimental_flag()
        rows = run_solver_comparison(
            doc,
            float(self._win._active_freq_hz()),
            float(doc.setup.zref_ohm),
            include_refined=self.chk_refine.isChecked(),
            include_experimental=inc_exp,
        )
        self._on_finished(rows)
        return rows

    def _update_status_from_rows(self) -> None:
        ref_lbl = "—"
        ok_cnt = 0
        for r in self._rows:
            if r["status"] == "ok":
                ok_cnt += 1
            if r.get("is_ref"):
                ref_lbl = self._tr(f"backend_{r['backend']}")
                if r["mesh"] == "2x":
                    ref_lbl += " (2×)"
        self.lbl_status.setText(
            self._tr("cmp_status_done").format(ref=ref_lbl, count=ok_cnt)
        )

    def _on_progress(
        self, step: int, total: int, bcode: str, mesh_tag: str
    ) -> None:
        if total <= 0:
            return
        if bcode:
            pct = max(4, min(95, int(round(100.0 * step / (total + 1)))))
            self.progress_bar.setValue(pct)
            self.progress_bar.show()
            mesh_lbl = "2×" if mesh_tag == "2x" else "1×"
            self.lbl_status.setText(
                self._tr("cmp_status_progress").format(
                    step=step,
                    total=total,
                    solver=self._tr(f"backend_{bcode}"),
                    mesh=mesh_lbl,
                )
            )
        else:
            self.progress_bar.setValue(100)

    def _on_finished(self, rows: list[dict[str, Any]]) -> None:
        self._busy = False
        self._worker = None
        self._rows = rows
        self.progress_bar.setValue(100)
        self.progress_bar.hide()
        self.btn_run.setEnabled(True)
        self.btn_run.setText(self._tr("cmp_btn_run"))
        self._populate_table(rows)
        self._update_status_from_rows()
        self._sync_use_button()

    def _on_failed(self, err: str) -> None:
        self._busy = False
        self._worker = None
        self.progress_bar.setValue(0)
        self.progress_bar.hide()
        self.btn_run.setEnabled(True)
        self.btn_run.setText(self._tr("cmp_btn_run"))
        self.lbl_status.setText(self._tr("cmp_error_prefix").format(err=err))

    def _fit_numeric_columns(self, rows: list[dict[str, Any]]) -> None:
        """Size cols 1..8 from headers + OK rows only so long error strings
        wrapped across cols 2..8 never blow out the Zin column width."""
        fm = QFontMetrics(self.table.font())
        hdr_fm = QFontMetrics(self.table.horizontalHeader().font())
        min_widths = (0, 84, 108, 62, 86, 68, 132, 74, 72)
        for c_idx in range(1, 9):
            hdr_it = self.table.horizontalHeaderItem(c_idx)
            w = hdr_fm.horizontalAdvance(hdr_it.text() if hdr_it else "") + 22
            w = max(w, min_widths[c_idx])
            for r_idx, row in enumerate(rows):
                if c_idx >= 2 and row["status"] != "ok":
                    continue
                it = self.table.item(r_idx, c_idx)
                if it is None:
                    continue
                for ln in it.text().splitlines() or [""]:
                    w = max(w, fm.horizontalAdvance(ln) + 22)
            self.table.setColumnWidth(c_idx, w)

    def _fit_spanned_error_rows(self, rows: list[dict[str, Any]]) -> None:
        """Qt's resizeRowsToContents() ignores wrapped height on spanned cells;
        compute the exact wrapped height across cols 2..8."""
        fm = QFontMetrics(self.table.font())
        span_w = max(
            120, sum(self.table.columnWidth(c) for c in range(2, 9)) - 20
        )
        for r_idx, row in enumerate(rows):
            if row["status"] == "ok":
                continue
            it = self.table.item(r_idx, 2)
            if it is None:
                continue
            br = fm.boundingRect(
                QRect(0, 0, span_w, 2000),
                int(Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap),
                it.text(),
            )
            needed_h = br.height() + 16
            if needed_h > self.table.rowHeight(r_idx):
                self.table.setRowHeight(r_idx, needed_h)

    def _populate_table(self, rows: list[dict[str, Any]]) -> None:
        self.table.clearSpans()
        self.table.setRowCount(len(rows))
        muted = QColor(self._pal.get("muted", "#8E93A2"))
        accent = QColor(self._pal.get("accent", "#0A84FF"))
        is_dark = bool(self._pal.get("is_dark", True))
        good_col = QColor("#30D158" if is_dark else "#15803D")
        warn_col = QColor("#FF9F0A" if is_dark else "#B45309")

        for r_idx, row in enumerate(rows):
            bcode = row["backend"]
            bname = self._tr(f"backend_{bcode}")
            form = row.get("formulation") or ""
            solver_txt = f"{bname}\n{form}" if form else bname
            mesh_key = "cmp_mesh_2x" if row["mesh"] == "2x" else "cmp_mesh_base"
            mesh_txt = self._tr(mesh_key).format(n=row["n_segments"])
            if row.get("mesh_extra"):
                mesh_txt = f"{row['mesh']} ({row['mesh_extra']})"

            if row["status"] == "ok" and row["zin"] is not None:
                z = row["zin"]
                zin_txt = f"{z.real:+.2f}{z.imag:+.2f}j"
                swr_txt = f"{row['swr']:.3f}" if row["swr"] is not None else "—"
                g_txt = (
                    f"{row['max_gain_dbi']:.3f}"
                    if row["max_gain_dbi"] is not None
                    else "—"
                )
                fb_txt = f"{row['fb_db']:.2f}" if row["fb_db"] is not None else "—"
                if row.get("is_ref"):
                    dz_txt = self._tr("cmp_ref_tag")
                    dg_txt = "0.000"
                else:
                    dz = row.get("dz")
                    dz_txt = (
                        f"{dz.real:+.2f}{dz.imag:+.2f}j (|Δ|={abs(dz):.2f})"
                        if dz is not None
                        else "—"
                    )
                    dg = row.get("dg")
                    dg_txt = f"{dg:+.3f}" if dg is not None else "—"
                t_txt = (
                    f"{row['wall_ms']:.1f}" if row["wall_ms"] is not None else "—"
                )
                vals = (
                    solver_txt, mesh_txt, zin_txt, swr_txt, g_txt,
                    fb_txt, dz_txt, dg_txt, t_txt,
                )
            elif row["status"] == "not_installed":
                err_txt = self._tr("cmp_not_installed")
                vals = (bname, mesh_txt, err_txt, "", "", "", "", "", "")
            else:
                err_txt = self._tr("cmp_error_prefix").format(
                    err=row.get("error") or "?"
                )
                vals = (bname, mesh_txt, err_txt, "", "", "", "", "", "")

            for c_idx, txt in enumerate(vals):
                it = QTableWidgetItem(txt)
                if c_idx == 0:
                    it.setData(Qt.ItemDataRole.UserRole, bcode)
                    it.setData(Qt.ItemDataRole.UserRole + 1, row["status"])
                if c_idx >= 2:
                    if row["status"] != "ok" and c_idx == 2:
                        it.setTextAlignment(
                            Qt.AlignmentFlag.AlignLeft
                            | Qt.AlignmentFlag.AlignVCenter
                        )
                        it.setToolTip(txt)
                    else:
                        it.setTextAlignment(
                            Qt.AlignmentFlag.AlignRight
                            | Qt.AlignmentFlag.AlignVCenter
                        )
                if row["status"] != "ok":
                    it.setForeground(muted)
                elif row.get("is_ref") and c_idx in (0, 6):
                    fnt = QFont(it.font())
                    fnt.setBold(True)
                    it.setFont(fnt)
                    it.setForeground(accent)
                elif c_idx == 6 and row.get("dz") is not None:
                    dz_mag = abs(row["dz"])
                    if dz_mag <= 3.0:
                        it.setForeground(good_col)
                    elif dz_mag >= 15.0:
                        it.setForeground(warn_col)
                self.table.setItem(r_idx, c_idx, it)
            if row["status"] != "ok":
                self.table.setSpan(r_idx, 2, 1, 7)

        self._fit_numeric_columns(rows)
        self.table.resizeRowsToContents()
        self._fit_spanned_error_rows(rows)

    def _selected_backend(self) -> str | None:
        r = self.table.currentRow()
        if r < 0:
            return None
        it = self.table.item(r, 0)
        if it is None:
            return None
        if it.data(Qt.ItemDataRole.UserRole + 1) != "ok":
            return None
        code = str(it.data(Qt.ItemDataRole.UserRole) or "")
        return code if code else None

    def _sync_use_button(self) -> None:
        self.btn_use.setEnabled(self._selected_backend() is not None)

    def _on_use_selected(self) -> None:
        code = self._selected_backend()
        if code:
            self.backend_chosen.emit(code)
            self.accept()

    def _on_row_double_clicked(self, _row: int, _col: int) -> None:
        self._on_use_selected()

    def _auto_compare_if_needed(self) -> None:
        if not self._rows and not self._busy and self.isVisible() and self._win.doc is not None:
            self.run_comparison()

    def _stop_worker(self) -> None:
        w = self._worker
        if w is not None and w.isRunning():
            w.wait(15_000)
        self._worker = None
        self._busy = False

    def closeEvent(self, event) -> None:  # noqa: N802
        self._stop_worker()
        super().closeEvent(event)

    def done(self, r: int) -> None:
        self._stop_worker()
        super().done(r)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._rows:
            self.table.resizeRowsToContents()
            self._fit_spanned_error_rows(self._rows)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.sync_experimental_flag()
        self._refresh_reference_banner()
        if self._rows:
            self._fit_numeric_columns(self._rows)
            self.table.resizeRowsToContents()
            self._fit_spanned_error_rows(self._rows)
        elif not self._busy and self._win.doc is not None:
            QTimer.singleShot(0, self._auto_compare_if_needed)
