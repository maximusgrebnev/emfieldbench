"""M8 workbench window: project I/O (incl. .maa), geometry table,
solve/sweep controls on QThread workers, 2D pattern plot, action log
with the exact CLI-equivalent of every action (GUI/CLI parity, ARCHITECTURE §7).

Deferred honestly (documented in docs/FEATURE_PARITY.md): the PRO-parity
3D viewport (PyVista+VTK) is not installed here and not claimed; wire
EDITING (undo stack) is a follow-on — the geometry table is inspection-
only in v1. PySide6 stays confined to ``ui/`` (headless-core rule).
"""
from __future__ import annotations

import numpy as np

from .. import __version__
from ..io.project import (
    PROJECT_EXTENSION,
    load_project,
    save_project,
)
from ..model.document import SCHEMA_ID, AntennaDocument
from .pattern_view import PatternPlot
from .workers import ComputeWorker

BACKENDS = ("auto", "reference_dense", "mixed_dense", "matrix_free",
            "hmat", "nec2c")


def _fmt_c(z: complex) -> str:
    return f"{z.real:+.4f}{z.imag:+.4f}j"


def _make_workbench_class():
    """Build the Workbench QMainWindow class (imports PySide6 here)."""
    from PySide6.QtWidgets import (
        QComboBox,
        QFileDialog,
        QFormLayout,
        QGroupBox,
        QHBoxLayout,
        QHeaderView,
        QLabel,
        QLineEdit,
        QMainWindow,
        QPlainTextEdit,
        QPushButton,
        QTableWidget,
        QTableWidgetItem,
        QTabWidget,
        QVBoxLayout,
        QWidget,
    )

    class WorkbenchWindow(QMainWindow):
        def __init__(self, project_path: str | None = None) -> None:
            super().__init__()
            self.setWindowTitle(f"AntFieldBench {__version__} — workbench")
            self.doc: AntennaDocument | None = None
            self.project_path: str | None = None
            self._worker: ComputeWorker | None = None

            self.tabs = QTabWidget()
            self.setCentralWidget(self.tabs)
            self._build_geometry_tab()
            self._build_solve_tab()
            self._build_pattern_tab()
            self._build_view3d_tab()
            self._build_log_tab()
            self.statusBar().showMessage(f"schema {SCHEMA_ID} · no project")
            self.resize(1100, 720)
            if project_path:
                self.open_project(project_path)

        # -- tabs ------------------------------------------------------
        def _build_geometry_tab(self) -> None:
            from PySide6.QtCore import Qt

            self.wire_table = QTableWidget(0, 9)
            self.wire_table.setHorizontalHeaderLabels(
                ["id", "x1", "y1", "z1", "x2", "y2", "z2", "r [mm]", "seg"])
            self.wire_table.horizontalHeader().setSectionResizeMode(
                QHeaderView.Stretch)
            self._id_flags = Qt.ItemIsEnabled | Qt.ItemIsSelectable
            note = QLabel("geometry (project units) — edit cells, then "
                          "Apply; the document guards decide (invalid -> "
                          "refusal, table reverts). Undo / add/remove wire: "
                          "follow-on")
            btn = QPushButton("Apply edits")
            btn.clicked.connect(self._apply_geometry)
            hdr = QHBoxLayout()
            hdr.addWidget(note)
            hdr.addWidget(btn)
            box = QWidget()
            lay = QVBoxLayout(box)
            lay.addLayout(hdr)
            lay.addWidget(self.wire_table)
            self.tabs.addTab(box, "Geometry")

        def _build_solve_tab(self) -> None:
            box = QWidget()
            lay = QVBoxLayout(box)

            row = QHBoxLayout()
            self.freq_edit = QLineEdit()
            self.zref_edit = QLineEdit()
            self.backend_combo = QComboBox()
            self.backend_combo.addItems(BACKENDS)
            self.solve_btn = QPushButton("Solve")
            self.solve_btn.clicked.connect(self._on_solve)
            for lbl, w in (("freq [MHz]", self.freq_edit),
                           ("zref [Ω]", self.zref_edit)):
                row.addWidget(QLabel(lbl))
                row.addWidget(w)
            row.addWidget(QLabel("backend"))
            row.addWidget(self.backend_combo)
            row.addWidget(self.solve_btn)
            lay.addLayout(row)

            form = QFormLayout()
            self.zin_lbl = QLabel("—")
            self.swr_lbl = QLabel("—")
            self.gain_lbl = QLabel("—")
            self.auto_lbl = QLabel("")
            for lbl, w in (("Zin [Ω]", self.zin_lbl), ("SWR", self.swr_lbl),
                           ("max gain / F-B", self.gain_lbl),
                           ("auto policy", self.auto_lbl)):
                form.addRow(lbl, w)
            group = QGroupBox("result (fresh gated solve, own provenance)")
            group.setLayout(form)
            lay.addWidget(group)

            srow = QHBoxLayout()
            self.sw_start = QLineEdit()
            self.sw_stop = QLineEdit()
            self.sw_points = QLineEdit("5")
            self.sweep_btn = QPushButton("Sweep")
            self.sweep_btn.clicked.connect(self._on_sweep)
            for lbl, w in (("start [MHz]", self.sw_start),
                           ("stop [MHz]", self.sw_stop),
                           ("points", self.sw_points)):
                srow.addWidget(QLabel(lbl))
                srow.addWidget(w)
            srow.addWidget(self.sweep_btn)
            lay.addLayout(srow)

            self.sweep_table = QTableWidget(0, 5)
            self.sweep_table.setHorizontalHeaderLabels(
                ["f [MHz]", "R [Ω]", "jX [Ω]", "|Z| [Ω]", "SWR"])
            lay.addWidget(self.sweep_table)
            self.tabs.addTab(box, "Solve / Sweep")

        def _build_pattern_tab(self) -> None:
            box = QWidget()
            lay = QVBoxLayout(box)
            row = QHBoxLayout()
            self.cut_combo = QComboBox()
            self.cut_combo.addItems(["azimuth cut (el = 0°)",
                                     "elevation cut (az = 0°)"])
            self.pattern_btn = QPushButton("Compute pattern")
            self.pattern_btn.clicked.connect(self._on_pattern)
            row.addWidget(self.cut_combo)
            row.addWidget(self.pattern_btn)
            lay.addLayout(row)
            self.pattern_plot = PatternPlot()
            lay.addWidget(self.pattern_plot)
            self.tabs.addTab(box, "Pattern")

        def _build_log_tab(self) -> None:
            self.log_view = QPlainTextEdit()
            self.log_view.setReadOnly(True)
            self.tabs.addTab(self.log_view, "Log")

        def _build_view3d_tab(self) -> None:
            box = QWidget()
            lay = QVBoxLayout(box)
            row = QHBoxLayout()
            self.pat3d_btn = QPushButton("Pattern surface @ design f")
            self.pat3d_btn.clicked.connect(self._on_view_pattern)
            self.cur_btn = QPushButton("Currents on wires")
            self.cur_btn.clicked.connect(self._on_view_currents)
            row.addWidget(self.pat3d_btn)
            row.addWidget(self.cur_btn)
            lay.addLayout(row)
            try:
                from .viewport_qt import Viewport3D

                self.viewport = Viewport3D()
            except ImportError as exc:
                self.viewport = None
                lay.addWidget(QLabel(
                    "3D viewport unavailable (pyvista/pyvistaqt not "
                    f"installed: {exc}) — 2D Pattern tab still works"))
            else:
                lay.addWidget(self.viewport)
            self.tabs.addTab(box, "3D View")

        def log(self, text: str) -> None:
            self.log_view.appendPlainText(text)

        def _log_action(self, cli: str) -> None:
            """Every GUI action records its exact CLI equivalent (parity)."""
            self.log(f"$ {cli}")

        # -- project I/O ------------------------------------------------
        def open_project(self, path: str) -> bool:
            try:
                doc = load_project(path)
            except Exception as exc:  # noqa: BLE001 — surfaced in the log
                self.log(f"error: {exc}")
                return False
            self._adopt(doc, str(path), f"antfieldbench info {path}")
            return True

        def import_maa(self, path: str) -> bool:
            from ..io.maa import maa_to_document

            try:
                doc, report = maa_to_document(
                    __import__("pathlib").Path(path).read_text(
                        encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                self.log(f"error: {exc}")
                return False
            self._log_action(f"antfieldbench convert {path} <project>")
            self.log(f"imported .maa variant {report.variant}")
            if report.ground_soil_note:
                self.log(f"note: {report.ground_soil_note}")
            for w in report.warnings:
                self.log(f"warning: {w}")
            for s in report.ignored_sections:
                self.log(f"ignored: {s}")
            self._adopt(doc, None, cli=None)  # CLI already logged
            return True

        def export_maa(self, path: str) -> bool:
            from ..io.maa import document_to_maa

            if self.doc is None:
                self.log("error: no project loaded")
                return False
            try:
                text = document_to_maa(self.doc)
                __import__("pathlib").Path(path).write_text(text,
                                                            encoding="utf-8")
            except Exception as exc:  # noqa: BLE001
                self.log(f"error: {exc}")
                return False
            self._log_action(f"antfieldbench convert <project> {path}")
            self.log(f"exported variant B: {path}")
            return True

        def save_project(self, path: str | None = None) -> bool:
            if self.doc is None:
                self.log("error: no project loaded")
                return False
            target = path or self.project_path
            if not target:
                return False
            if not target.endswith(PROJECT_EXTENSION):
                target += PROJECT_EXTENSION
            try:
                save_project(self.doc, target)
            except Exception as exc:  # noqa: BLE001
                self.log(f"error: {exc}")
                return False
            self.project_path = target
            self._log_action(f"antfieldbench export/save -> {target}")
            self._update_status()
            return True

        def _adopt(self, doc: AntennaDocument, path: str | None,
                   cli: str | None) -> None:
            if cli:
                self._log_action(cli)
            self.doc = doc
            self.project_path = path
            self.freq_edit.setText(f"{doc.meta.freq_hz / 1e6:g}")
            self.zref_edit.setText(f"{doc.setup.zref_ohm:g}")
            self.sw_start.setText(f"{doc.meta.freq_hz / 1e6 * 0.98:g}")
            self.sw_stop.setText(f"{doc.meta.freq_hz / 1e6 * 1.02:g}")
            self._refresh_geometry_table()
            self._update_status()
            self.update_view_wires()

        def _refresh_geometry_table(self) -> None:
            wires = [w for a in (self.doc.antennas if self.doc else [])
                     for w in a.wires]
            self.wire_table.setRowCount(len(wires))
            for i, w in enumerate(wires):
                vals = [str(w.id), *(f"{v:g}" for v in
                                     (w.p1.x, w.p1.y, w.p1.z,
                                      w.p2.x, w.p2.y, w.p2.z)),
                        f"{w.radius_mm:g}", str(int(w.seg))]
                for j, v in enumerate(vals):
                    it = QTableWidgetItem(v)
                    if j == 0:
                        it.setFlags(self._id_flags)  # ids are fixed
                    self.wire_table.setItem(i, j, it)

        def _apply_geometry(self) -> bool:
            """Validate table -> document through the document guards.

            A refusal keeps the OLD document and reverts the table —
            there is no partially-applied state. Undo stack / add /
            remove wire: follow-on (documented)."""
            if self.doc is None:
                self.log("error: no project loaded")
                return False
            dd = self.doc.to_dict()
            wires = [w for a in dd["antennas"] for w in a["wires"]]
            if self.wire_table.rowCount() != len(wires):
                self.log("error: geometry table out of sync — reopen")
                return False
            pts = ("p1", "x"), ("p1", "y"), ("p1", "z"), \
                   ("p2", "x"), ("p2", "y"), ("p2", "z")
            try:
                for i, w in enumerate(wires):
                    for col, (pt, ax) in enumerate(pts, start=1):
                        item = self.wire_table.item(i, col)
                        if item is not None and item.text().strip():
                            w[pt][ax] = float(item.text())
                    r = self.wire_table.item(i, 7)
                    if r is not None and r.text().strip():
                        w["radius_mm"] = float(r.text())
                    s = self.wire_table.item(i, 8)
                    if s is not None and s.text().strip():
                        try:
                            w["seg"] = int(s.text())
                        except ValueError:
                            raise ValueError(
                                f"segment count must be an integer, got "
                                f"{s.text()!r}") from None
                new_doc = AntennaDocument.from_dict(dd)  # guard validation
                errors, _warnings = new_doc.audit()
                if errors:
                    raise ValueError("check FAILED: " + "; ".join(errors))
                # deep guard = exactly what a solve runs first:
                # discretization (catches e.g. insulated r=0 links,
                # zero-length wires) — NotImplementedError surfaces as a
                # plain refusal, not a crash
                from ..discretization.segment import discretize_document

                try:
                    discretize_document(new_doc, new_doc.meta.freq_hz)
                except NotImplementedError as exc:
                    raise ValueError(f"discretization refused: {exc}") \
                        from None
            except (ValueError, TypeError) as exc:
                self.log(f"error: {exc} — document NOT modified")
                self._refresh_geometry_table()  # revert visible state
                return False
            self.doc = new_doc
            from ..model.hashing import document_model_hash

            self._log_action(
                f"antfieldbench check {self.project_path or '<project>'} "
                f"(verification of GUI-applied geometry)")
            self.log(f"geometry applied; model hash now "
                     f"{document_model_hash(new_doc)[:18]}…")
            self._update_status()
            return True

        def _update_status(self) -> None:
            from ..model.hashing import document_model_hash

            if self.doc is None:
                self.statusBar().showMessage(f"schema {SCHEMA_ID} · no project")
                return
            self.statusBar().showMessage(
                f"schema {SCHEMA_ID} · {self.project_path or 'unsaved'} · "
                f"model {document_model_hash(self.doc)[:18]}…")

        # -- computation (worker threads; GUI thread only touches labels)
        def _start(self, fn, on_ok) -> bool:
            if self._worker is not None and self._worker.isRunning():
                self.log("error: a computation is already running")
                return False
            self._worker = ComputeWorker(fn, parent=self)
            self._worker.finished_ok.connect(on_ok)
            self._worker.failed.connect(self._on_failed)
            self._worker.start()
            return True

        def _on_failed(self, msg: str) -> None:
            self.log(msg)

        def wait_for_work(self, timeout_ms: int = 120_000) -> bool:
            """Block until the current worker finishes (test/pump helper)."""
            from PySide6.QtWidgets import QApplication

            if self._worker is None:
                return True
            ok = self._worker.wait(timeout_ms)
            QApplication.processEvents()
            return ok

        def _read_float(self, edit: QLineEdit, what: str) -> float | None:
            try:
                v = float(edit.text())
            except ValueError:
                self.log(f"error: {what} is not a number: {edit.text()!r}")
                return None
            if not np.isfinite(v):
                self.log(f"error: {what} must be finite")
                return None
            return v

        def _solve_params(self):
            if self.doc is None:
                self.log("error: no project loaded")
                return None
            freq_mhz = self._read_float(self.freq_edit, "frequency [MHz]")
            zref = self._read_float(self.zref_edit, "zref [ohm]")
            if freq_mhz is None or zref is None or freq_mhz <= 0 or zref <= 0:
                return None
            return freq_mhz * 1e6, zref, self.backend_combo.currentText()

        def _on_solve(self) -> None:
            params = self._solve_params()
            if params is None:
                return
            freq_hz, zref, backend = params
            doc = self.doc
            self._log_action(
                f"antfieldbench solve {self.project_path or '<project>'} "
                f"--freq {freq_hz:g} --backend {backend}")

            def run():
                from ..analysis.derived import swr_from_zin
                from ..solver import get_backend
                from ..solver.protocol import SolveProblem, SolverOptions

                sol = get_backend(backend).solve(
                    SolveProblem(document=doc, freq_hz=freq_hz),
                    SolverOptions(backend=backend, precision="fp64"))
                prov = sol.provenance
                return {
                    "zin": complex(sol.zin),
                    "swr": swr_from_zin(sol.zin, zref),
                    "backend_used": prov.backend if prov else backend,
                    "formulation": prov.formulation if prov else "?",
                    "model_hash": prov.model_hash if prov else "?",
                    "auto_selection": dict(
                        sol.diagnostics.get("auto_selection", {})),
                }

            if self._start(run, self._show_solve_result):
                self.zin_lbl.setText("solving…")

        def _show_solve_result(self, payload: dict) -> None:
            self.zin_lbl.setText(_fmt_c(payload["zin"]))
            self.swr_lbl.setText(f"{payload['swr']:.4f}")
            sel = payload["auto_selection"]
            self.auto_lbl.setText(
                f"auto → {sel['chosen']}: {sel['reason']}" if sel else
                f"backend {payload['backend_used']} · "
                f"{payload['formulation']} · hash {payload['model_hash'][:18]}…")
            self.log(f"solve: Zin {_fmt_c(payload['zin'])} Ω, "
                     f"SWR {payload['swr']:.4f} via {payload['backend_used']}")
            self._last_solve_ok = True

        def _on_sweep(self) -> None:
            if self.doc is None:
                self.log("error: no project loaded")
                return
            start = self._read_float(self.sw_start, "start [MHz]")
            stop = self._read_float(self.sw_stop, "stop [MHz]")
            n = self._read_float(self.sw_points, "points")
            if start is None or stop is None or n is None:
                return
            if not (0 < start < stop) or int(n) < 2:
                self.log("error: need 0 < start < stop and points >= 2")
                return
            n = int(n)
            backend = self.backend_combo.currentText()
            doc = self.doc
            self._log_action(
                f"antfieldbench sweep {self.project_path or '<project>'} "
                f"--band {start}-{stop} --points {n} --backend {backend}")

            def run():
                from ..analysis.sweep import sweep_frequencies

                freqs = np.linspace(start * 1e6, stop * 1e6, n)
                return sweep_frequencies(doc, freqs, backend_name=backend)

            def show(ds) -> None:
                self.sweep_table.setRowCount(len(ds.points))
                for i, p in enumerate(ds.points):
                    z = p.zin_ohm
                    vals = [f"{p.freq_hz / 1e6:.6f}", f"{z.real:.4f}",
                            f"{z.imag:+.4f}", f"{abs(z):.4f}",
                            f"{p.swr:.4f}"]
                    for j, v in enumerate(vals):
                        self.sweep_table.setItem(i, j, QTableWidgetItem(v))
                self.log(f"sweep: {len(ds.points)} points via {ds.backend}")

            self._start(run, show)

        def _on_pattern(self) -> None:
            if self.doc is None:
                self.log("error: no project loaded")
                return
            azimuth_cut = self.cut_combo.currentIndex() == 0
            freq_mhz = self._read_float(self.freq_edit, "frequency [MHz]")
            if freq_mhz is None or freq_mhz <= 0:
                return
            doc = self.doc
            backend = self.backend_combo.currentText()
            self._log_action(
                f"antfieldbench farfield {self.project_path or '<project>'} "
                f"--freq {freq_mhz * 1e6:g} --backend {backend}")

            def run():
                from ..analysis.derived import gain_dbi
                from ..discretization.segment import discretize_document
                from ..fields.farfield import compute_far_field
                from ..solver import get_backend
                from ..solver.protocol import SolveProblem, SolverOptions

                sol = get_backend(backend).solve(
                    SolveProblem(document=doc, freq_hz=freq_mhz * 1e6),
                    SolverOptions(backend=backend, precision="fp64"))
                # deterministic re-discretization (same rule as the CLI
                # helper) to reach the SI-metre segment arrays
                model = discretize_document(doc, freq_mhz * 1e6)
                if azimuth_cut:
                    zen = np.full(72, 90.0)
                    az = np.linspace(0.0, 355.0, 72)
                else:
                    zen = np.linspace(0.0, 180.0, 73)
                    az = np.zeros(73)
                ds = compute_far_field(
                    model, sol.currents, sol.provenance, zin=sol.zin,
                    feed_segment=int(model.feeds[0].segment),
                    zenith_deg=zen, azimuth_deg=az,
                    rear_sector_deg=doc.setup.fb_rear_sector_deg)
                gain = gain_dbi(ds.e_theta, ds.e_phi,
                                float(ds.extras["p_acc_w"]))
                gain = np.where(np.asarray(ds.valid), gain, np.nan)
                angles = (ds.azimuth_deg if azimuth_cut else ds.zenith_deg)
                return {
                    "angles": [float(a) for a in angles],
                    "gain": [float(g) for g in gain],
                    "max_gain": ds.extras["max_gain_dbi"],
                    "fb_db": ds.extras["fb_db"],
                }

            def show(payload) -> None:
                cut = ("azimuth cut, el=0°" if azimuth_cut
                       else "elevation cut, az=0°")
                title = (f"gain dBi — {cut} @ {freq_mhz:g} MHz, "
                         f"max {payload['max_gain']:.3f} dBi")
                self.pattern_plot.set_cut(payload["angles"], payload["gain"],
                                          title)
                self.gain_lbl.setText(
                    f"max {payload['max_gain']:.3f} dBi · "
                    f"F/B {payload['fb_db']:.2f} dB")
                self.log(f"pattern: {title}")

            self._start(run, show)

        # -- 3D view (M8i): scenes built from canonical engine outputs ---
        def update_view_wires(self) -> None:
            if self.viewport is None or self.doc is None:
                return
            try:
                from ..discretization.segment import discretize_document
                from .view3d import wires_scene

                model = discretize_document(self.doc, self.doc.meta.freq_hz)
                self.viewport.show_scene(wires_scene(model))
            except (ImportError, ValueError, NotImplementedError) as exc:
                self.log(f"3d wires: {exc}")

        def _view_worker(self, compute, kind: str) -> None:
            if self.doc is None:
                self.log("error: no project loaded")
                return

            def run():
                return compute()

            def show(payload) -> None:
                try:
                    self.viewport.show_scene(payload)
                except (ImportError, ValueError) as exc:
                    self.log(f"3d {kind}: {exc}")

            if self._start(run, show):
                self.log(f"3d {kind}: computing…")

        def _on_view_pattern(self) -> None:
            if self.viewport is None:
                self.log("error: 3D viewport unavailable")
                return
            doc = self.doc
            freq = float(doc.meta.freq_hz)
            backend = self.backend_combo.currentText()
            self._log_action(
                f"antfieldbench farfield {self.project_path or '<project>'}"
                " --zenith-step 5 --azimuth-step 5 (3D surface grid)")

            def compute():
                from ..analysis.derived import gain_dbi
                from ..discretization.segment import discretize_document
                from ..fields.farfield import compute_far_field
                from ..solver import get_backend
                from ..solver.protocol import SolveProblem, SolverOptions
                from .view3d import pattern_scene

                sol = get_backend(backend).solve(
                    SolveProblem(document=doc, freq_hz=freq),
                    SolverOptions(backend=backend, precision="fp64"))
                model = discretize_document(doc, freq)
                zen = np.repeat(np.linspace(0.0, 180.0, 37), 72)
                az = np.tile(np.linspace(0.0, 355.0, 72), 37)
                ds = compute_far_field(
                    model, sol.currents, sol.provenance, zin=sol.zin,
                    feed_segment=int(model.feeds[0].segment),
                    zenith_deg=zen, azimuth_deg=az,
                    rear_sector_deg=float(doc.setup.fb_rear_sector_deg))
                gain = gain_dbi(ds.e_theta, ds.e_phi,
                                float(ds.extras["p_acc_w"]))
                return pattern_scene(ds, gain)

            self._view_worker(compute, "pattern")

        def _on_view_currents(self) -> None:
            if self.viewport is None:
                self.log("error: 3D viewport unavailable")
                return
            doc = self.doc
            freq = float(doc.meta.freq_hz)
            backend = self.backend_combo.currentText()
            self._log_action(
                f"antfieldbench solve {self.project_path or '<project>'}"
                f" --backend {backend} (current magnitudes)")

            def compute():
                from ..discretization.segment import discretize_document
                from ..solver import get_backend
                from ..solver.protocol import SolveProblem, SolverOptions
                from .view3d import wires_scene

                sol = get_backend(backend).solve(
                    SolveProblem(document=doc, freq_hz=freq),
                    SolverOptions(backend=backend, precision="fp64"))
                model = discretize_document(doc, freq)
                return wires_scene(model, sol.currents)

            self._view_worker(compute, "currents")

        # -- dialogs (thin wrappers over the programmatic methods) ------
        def open_hf_tools(self):
            from .hf_tools import build_hf_tools_dialog

            if not hasattr(self, "_hf_dlg"):
                self._hf_dlg = build_hf_tools_dialog(self)
                self._log_action(
                    "Tools > HF calculators — closed-form parity surface, "
                    "no CLI equivalent (formulas: analysis/hfcalc.py)")
            return self._hf_dlg

        def _dialog_open(self) -> None:

            path, _ = QFileDialog.getOpenFileName(
                self, "Open project", "",
                "AntFieldBench projects (*.afb.json);;All files (*)")
            if path:
                self.open_project(path)

        def _dialog_open_maa(self) -> None:

            path, _ = QFileDialog.getOpenFileName(
                self, "Import .maa", "", "MMANA models (*.maa *.mma)")
            if path:
                self.import_maa(path)

        def _dialog_save_as(self) -> None:

            path, _ = QFileDialog.getOpenFileName(
                self, "Save project", "", "AntFieldBench projects (*.afb.json)")
            if path:
                self.save_project(path)

        def _dialog_export_maa(self) -> None:

            path, _ = QFileDialog.getSaveFileName(
                self, "Export .maa", "model.maa", "MMANA models (*.maa)")
            if path:
                self.export_maa(path)

    # menus
    def _install_menus(win: WorkbenchWindow) -> None:  # noqa: ANN001
        m_file = win.menuBar().addMenu("&File")
        for text, fn in (
            ("Open project…", win._dialog_open),
            ("Import .maa…", win._dialog_open_maa),
            ("Save", win.save_project),
            ("Save as…", win._dialog_save_as),
            ("Export .maa…", win._dialog_export_maa),
        ):
            act = m_file.addAction(text)
            # 'triggered' passes a checked bool — swallow it so save_project
            # is never called with path=True
            act.triggered.connect(lambda _=False, f=fn: f())

        m_tools = win.menuBar().addMenu("&Tools")
        m_tools.addAction("HF calculators…").triggered.connect(
            lambda _=False: win.open_hf_tools().show())

    return WorkbenchWindow, _install_menus


def build_main_window(project_path: str | None = None):
    """Construct the workbench window (caller owns the QApplication)."""
    cls, install_menus = _make_workbench_class()
    win = cls(project_path)
    install_menus(win)
    return win


def run_gui(project_path: str | None = None) -> int:
    """Launch the workbench. Returns a process exit code."""
    import sys

    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        print(
            'error: GUI requires the optional "gui" extra — install with: '
            'pip install "antfieldbench[gui]"',
            file=sys.stderr,
        )
        return 2
    app = QApplication.instance() or QApplication(sys.argv[:1])
    win = build_main_window(project_path)
    win.show()
    return int(app.exec())
