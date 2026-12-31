"""Side-by-side Solver Accuracy Comparison dialog.

Runs the active antenna at the active frequency across EMFieldBench's built-in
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
import sys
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
from .controls import disable_wheel_scroll, polish_data_table
from .i18n import CATALOG
from .theme import DARK_PALETTE, build_qss


def format_compare_subtitle(
    lang: str,
    *,
    include_experimental: bool = False,
    platform: str | None = None,
    metal_available: bool | None = None,
    cuda_available: bool | None = None,
) -> str:
    """Build platform-aware comparison subtitle (Metal on macOS, CUDA on Win/Linux)."""
    plat = sys.platform if platform is None else platform
    metal_ok = (
        bool(is_metal_available()) if metal_available is None else bool(metal_available)
    )
    cuda_ok = (
        bool(is_cuda_available()) if cuda_available is None else bool(cuda_available)
    )
    gpu_bits: list[str] = []
    if plat == "darwin" and metal_ok:
        gpu_bits.append("Metal GPU (Apple Silicon)")
    elif plat != "darwin" and cuda_ok:
        gpu_bits.append("CUDA GPU (NVIDIA FP64)")
    gpu_part = (", ".join(gpu_bits) + ", ") if gpu_bits else ""

    if lang == "ru":
        if include_experimental:
            return (
                f"Сравнение основных PWS Exact-Kernel (AFB-EFIE-PWS-3.0), {gpu_part}"
                "Full-Wave 3D Surface RWG (AFB-EFIE-RWG-3D-1.0), 2.5D Substrate & "
                "3D PMCHWT Dielectric MoM, H-Matrix ACA (PWS и 3D RWG), Galerkin v2, "
                "внешнего NEC-2 (nec2c) и экспериментального Matrix-Free GMRES на текущей антенне."
            )
        return (
            f"Сравнение основных PWS Exact-Kernel (AFB-EFIE-PWS-3.0), {gpu_part}"
            "Full-Wave 3D Surface RWG (AFB-EFIE-RWG-3D-1.0), 2.5D Substrate & "
            "3D PMCHWT Dielectric MoM, H-Matrix ACA (PWS и 3D RWG), Galerkin v2 "
            "и внешнего NEC-2 (nec2c) на текущей антенне."
        )
    if include_experimental:
        return (
            f"Compare built-in PWS Exact-Kernel (AFB-EFIE-PWS-3.0), {gpu_part}"
            "Full-Wave 3D Surface RWG (AFB-EFIE-RWG-3D-1.0), 2.5D Substrate & "
            "3D PMCHWT Dielectric MoM, H-Matrix ACA (PWS & 3D RWG), Galerkin v2, "
            "External NEC-2 (nec2c), and experimental Matrix-Free GMRES on the active antenna."
        )
    return (
        f"Compare built-in PWS Exact-Kernel (AFB-EFIE-PWS-3.0), {gpu_part}"
        "Full-Wave 3D Surface RWG (AFB-EFIE-RWG-3D-1.0), 2.5D Substrate & "
        "3D PMCHWT Dielectric MoM, H-Matrix ACA (PWS & 3D RWG), Galerkin v2, "
        "and External NEC-2 (nec2c) on the active antenna."
    )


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
    """Run EMFieldBench's active solver suite on ``doc`` at ``freq_hz``.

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
    if include_refined:
        if is_surface:
            with contextlib.suppress(Exception):
                from ..analysis.convergence import refine_document_for_convergence

                ref_doc, ref_meta = refine_document_for_convergence(
                    doc, factor=1.4, freq_hz=freq_hz
                )
                if ref_meta.get("direction") != "coarsen":
                    meshes.append(("1.4x", ref_doc))
        else:
            with contextlib.suppress(Exception):
                meshes.append(("2x", refine_document_mesh(doc, factor=2)))

    if is_surface:
        surf_spec = doc.primary_surface
        surf_sub = surf_spec.substrate if surf_spec is not None else None
        if surf_spec is not None and (
            surf_spec.template == "dielectric_dra"
            or (surf_sub is not None and surf_sub.model == "pmchwt_3d")
        ):
            backends = ("pmchwt_rwg",)
        elif surf_sub is not None and surf_sub.model == "multilayer_25d":
            backends = ("multilayer_25d_mom",)
        else:
            s_base: list[str] = ["rwg_surface", "hmat"]
            if metal_ok:
                s_base.append("gpu_metal")
            if cuda_ok:
                s_base.append("gpu_dense")
            backends = tuple(s_base)
    else:
        base: list[str] = ["galerkin_pws"]
        if metal_ok:
            base.append("gpu_metal")
        if cuda_ok:
            base.append("gpu_dense")
        base.extend(("rwg_surface", "hmat", "nec2c", "galerkin_dense"))
        if include_experimental:
            base.append("matrix_free")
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
                zin_cmp = complex(sol.zin)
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
                    # For multi-source arrays, NEC-2 reports active (simultaneously
                    # driven) impedance V1 / I_total[seg1] while internal solvers
                    # keep sol.zin = 1/Y11 (solo port 1). Use active V1/I_total so
                    # all solvers compare the same physical driving-point quantity.
                    if (
                        len(model.feeds) > 1
                        and sol.currents_total is not None
                        and len(sol.currents_total) == model.n_segments
                    ):
                        f0 = model.feeds[0]
                        i_act0 = complex(sol.currents_total[int(f0.segment)])
                        if abs(i_act0) > 0.0:
                            z_act0 = complex(f0.voltage / i_act0)
                            if math.isfinite(z_act0.real) and math.isfinite(z_act0.imag):
                                zin_cmp = z_act0
                    ds = compute_far_field(
                        model,
                        sol.effective_currents(),
                        sol.provenance,
                        zin=zin_cmp,
                        feed_segment=int(model.feeds[0].segment),
                        zenith_deg=zen,
                        azimuth_deg=az,
                        rear_sector_deg=float(mdoc.setup.fb_rear_sector_deg),
                    )
                row["n_segments"] = int(len(sol.currents))
                if (
                    bcode
                    in (
                        "rwg_surface",
                        "gpu_metal",
                        "gpu_dense",
                        "hmat",
                        "multilayer_25d_mom",
                        "pmchwt_rwg",
                    )
                    and "n_triangles" in sol.diagnostics
                ):
                    n_e = sol.diagnostics.get(
                        "n_edges", sol.diagnostics.get("n_rwg_edges", len(sol.currents))
                    )
                    row["mesh_extra"] = (
                        f"{sol.diagnostics['n_triangles']} tri / {n_e} RWG"
                    )
                form_str = str(sol.provenance.formulation)
                if bcode == "hmat" and is_surface:
                    st_h = (sol.diagnostics.get("solver_extra") or {}).get("approx_stats")
                    if isinstance(st_h, dict) and st_h.get("compression_ratio"):
                        form_str = (
                            f"{form_str} (H-Mat {st_h['compression_ratio']:.2f}×)"
                        )
                elif bcode == "gpu_metal":
                    m_meta = sol.diagnostics.get("metal")
                    if isinstance(m_meta, dict):
                        dev_tag = str(m_meta.get("device") or "Metal")
                        form_str = f"{form_str} ({dev_tag})"
                elif bcode == "gpu_dense":
                    g_meta = sol.diagnostics.get("gpu")
                    if isinstance(g_meta, dict):
                        dev_tag = str(g_meta.get("name") or "CUDA")
                        form_str = f"{form_str} ({dev_tag})"
                row["formulation"] = form_str
                row["zin"] = zin_cmp
                row["swr"] = float(compute_swr(zin_cmp, zref_ohm))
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

    # Pick reference row: prefer finest-mesh nec2c, else finest-mesh primary solver
    ref_row = None
    for pref_mesh in ("2x", "1.4x", "1x"):
        for pref_b in (
            "nec2c",
            "galerkin_pws",
            "gpu_metal",
            "gpu_dense",
            "rwg_surface",
            "multilayer_25d_mom",
            "pmchwt_rwg",
            "galerkin_dense",
            "reference_dense",
            "hmat",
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

        self.resize(1200, 600)
        self.setMinimumSize(940, 440)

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
        self.lbl_ref_title.setObjectName("CompareRefTitle")
        self.lbl_ref_title.setWordWrap(True)
        self.lbl_ref_metrics = QLabel("", self.ref_card)
        self.lbl_ref_metrics.setObjectName("CompareRefMetrics")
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
        polish_data_table(
            self.table,
            row_height=28,
            alternating=True,
            show_vertical_header=False,
        )
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.table.setWordWrap(True)
        self.table.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        hdr.setStretchLastSection(True)
        hdr.setMinimumSectionSize(56)
        self.table.setColumnWidth(0, 240)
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
        inst = bool(palette.get("instrument_mode", False))
        accent = str(palette.get("accent", "#0A84FF"))
        if inst:
            bg = "rgba(255, 184, 28, 0.10)"
            bd = "rgba(255, 184, 28, 0.42)"
        else:
            bg = "rgba(10, 132, 255, 0.10)" if is_dark else "rgba(10, 132, 255, 0.07)"
            bd = "rgba(10, 132, 255, 0.38)" if is_dark else "rgba(10, 132, 255, 0.30)"
        self.ref_card.setStyleSheet(
            f"QFrame#CompareRefCard {{ background: {bg}; border: 1px solid {bd}; "
            f"border-radius: 6px; }}"
        )
        self.lbl_ref_title.setStyleSheet(
            f"QLabel#CompareRefTitle {{ color: {accent}; font-weight: 600; "
            f"background: transparent; border: none; }}"
        )
        from .theme import MONO_FONT_FAMILY

        self.lbl_ref_metrics.setStyleSheet(
            f"QLabel#CompareRefMetrics {{ font-family: {MONO_FONT_FAMILY}; "
            "font-size: 12px; background: transparent; border: none; }"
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
        metrics_txt = self._tr("cmp_ref_metrics_fmt").format(
            zin=spec["zin"],
            swr=spec["swr"],
            gain=spec["gain_dbi"],
            fb=spec["fb_db"],
        )
        fb_val = str(spec["fb_db"]).strip()
        if fb_val.startswith(("∞", "N/A", "—")) or "dB" in fb_val or "дБ" in fb_val:
            metrics_txt = metrics_txt.replace(f"{fb_val} dB", fb_val).replace(
                f"{fb_val} дБ", fb_val
            )
        gain_val = str(spec["gain_dbi"]).strip()
        if "dB" in gain_val or "дБ" in gain_val:
            metrics_txt = metrics_txt.replace(f"{gain_val} dBi", gain_val).replace(
                f"{gain_val} дБи", gain_val
            )
        self.lbl_ref_metrics.setText(metrics_txt)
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
            format_compare_subtitle(self._lang, include_experimental=inc)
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
                if r["mesh"] in ("2x", "1.4x"):
                    ref_lbl += f" ({r['mesh'].replace('x', '×')})"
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
            mesh_lbl = (
                mesh_tag.replace("x", "×") if mesh_tag in ("2x", "1.4x") else "1×"
            )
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

    def _fit_all_row_heights(self, rows: list[dict[str, Any]]) -> None:
        """Compute exact wrapped row heights for solver names (col 0) and
        spanned error cells (cols 2..8) so multi-line labels never clip."""
        base_fm = QFontMetrics(self.table.font())
        col0_w = max(220, self.table.columnWidth(0) - 16)
        span_w = max(
            120, sum(self.table.columnWidth(c) for c in range(2, 9)) - 20
        )
        for r_idx, row in enumerate(rows):
            needed_h = 34
            it0 = self.table.item(r_idx, 0)
            if it0 is not None and it0.text():
                fm0 = QFontMetrics(it0.font()) if it0.font().bold() else base_fm
                br0 = fm0.boundingRect(
                    QRect(0, 0, col0_w, 2000),
                    int(Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap),
                    it0.text(),
                )
                needed_h = max(needed_h, br0.height() + 14)
            if row["status"] != "ok":
                it2 = self.table.item(r_idx, 2)
                if it2 is not None and it2.text():
                    br2 = base_fm.boundingRect(
                        QRect(0, 0, span_w, 2000),
                        int(Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap),
                        it2.text(),
                    )
                    needed_h = max(needed_h, br2.height() + 16)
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
                    if dg is not None and abs(dg) < 5e-4:
                        dg = 0.0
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
        self._fit_all_row_heights(rows)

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
        code = self._selected_backend()
        can_select = bool(code)
        if can_select and hasattr(self._win, "backend_combo"):
            bc = self._win.backend_combo
            if hasattr(bc, "is_backend_enabled"):
                can_select = bool(bc.is_backend_enabled(code))
        self.btn_use.setEnabled(can_select)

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
            self._fit_all_row_heights(self._rows)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.sync_experimental_flag()
        self._refresh_reference_banner()
        if self._rows:
            self._fit_numeric_columns(self._rows)
            self.table.resizeRowsToContents()
            self._fit_all_row_heights(self._rows)
        elif not self._busy and self._win.doc is not None:
            QTimer.singleShot(0, self._auto_compare_if_needed)
