"""M8 workbench window: project I/O (incl. .maa), geometry table,
solve/sweep controls on QThread workers, 2D pattern plot + 3D viewport
(M8i), action log with the exact CLI-equivalent of every action
(GUI/CLI parity, ARCHITECTURE §7).

i18n (M9c): all chrome strings go through ``ui/i18n.py`` (EN/RU, live
switch via Tools menu); the action LOG stays English by decision —
logged commands must match CLI output in every language (parity), and
the leak-scan gate (docs/VERIFICATION.md layer 5) enforces the
catalog. Deferred honestly (docs/FEATURE_PARITY.md): undo stack,
add/remove wire, modal editors, PRO 3D options. PySide6 stays confined
to ``ui/`` (headless-core rule).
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
from .i18n import CATALOG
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
        QSplitter,
        QTableWidget,
        QTableWidgetItem,
        QTabWidget,
        QVBoxLayout,
        QWidget,
    )

    class WorkbenchWindow(QMainWindow):
        def __init__(self, project_path: str | None = None,
                     lang: str = "en") -> None:
            super().__init__()
            assert lang in CATALOG
            self.lang = lang
            self._retranslators: list = []
            # window title is a technical token (leak-scan allowlisted)
            self.setWindowTitle(f"AntFieldBench {__version__} — workbench")
            self.doc: AntennaDocument | None = None
            self._last_sweep = None
            self.project_path: str | None = None
            self._worker: ComputeWorker | None = None
            # M9d edit history: full validated document snapshots (the
            # unit of truth). Loading a project RESETS history (a fresh
            # file is not a user edit) — documented, not incidental.
            self._undo_stack: list[dict] = []
            self._redo_stack: list[dict] = []
            self._history_limit = 50

            self._build_menus()
            # M9s: filterbench-style side panels (layout pattern
            # follows FilterBench's left-work / right-charts split,
            # Apache-2.0 reference project; transcript moved from a
            # tab to a bottom panel — log semantics unchanged)
            from PySide6.QtCore import Qt

            self.tabs = QTabWidget()
            self.tabs_out = QTabWidget()
            self.pane_left = self._pane("panel_left", self.tabs)
            self.pane_right = self._pane("panel_right", self.tabs_out)
            self.panes = QSplitter(Qt.Orientation.Horizontal)
            self.panes.addWidget(self.pane_left)
            self.panes.addWidget(self.pane_right)
            self.panes.setSizes([560, 620])
            self.log_view = QPlainTextEdit()
            self.log_view.setReadOnly(True)
            vsplit = QSplitter(Qt.Orientation.Vertical)
            vsplit.addWidget(self.panes)
            vsplit.addWidget(self._pane("panel_log", self.log_view))
            vsplit.setSizes([560, 150])
            self.setCentralWidget(vsplit)
            self.setStyleSheet(
                "QFrame#WorkPane { border: 1px solid palette(mid); }"
                "QLabel#PaneCaption { font-weight: bold; }")
            self._build_geometry_tab()
            self._build_elements_tab()
            self._build_solve_tab()
            self._build_presets_tab()
            self._build_pattern_tab()
            self._build_view3d_tab()
            self._update_status()
            self.resize(1280, 800)
            if project_path:
                self.open_project(project_path)

        # -- i18n (M9c): chrome strings, live switch; log stays English --
        def T(self, key: str) -> str:
            return CATALOG[self.lang][key]

        def _reg(self, fn) -> None:
            """Register a retranslate callback and apply it immediately."""
            self._retranslators.append(fn)
            fn()

        def set_lang(self, code: str) -> None:
            if code not in CATALOG or code == self.lang:
                return
            self.lang = code
            for fn in self._retranslators:
                fn()
            self._update_status()  # status bar message follows language
            # the LOG is intentionally English in every language:
            # logged CLI-equivalents must match CLI output verbatim
            self.log(f"language -> {code} "
                     "(action log stays English: CLI parity)")

        def _build_menus(self) -> None:
            m_file = self.menuBar().addMenu("")
            self._reg(lambda: m_file.setTitle(self.T("menu_file")))
            for key, fn in (
                ("m_open", self._dialog_open),
                ("m_import_maa", self._dialog_open_maa),
                ("m_save", self.save_project),
                ("m_save_as", self._dialog_save_as),
                ("m_export_maa", self._dialog_export_maa),
            ):
                act = m_file.addAction("")
                self._reg(lambda k=key, a=act: a.setText(self.T(k)))
                act.triggered.connect(
                    lambda _=False, f=fn: f())  # swallow the checked bool

            m_edit = self.menuBar().addMenu("")
            self._reg(lambda: m_edit.setTitle(self.T("menu_edit")))
            for key, fn, sc in (
                ("m_undo", self.undo, "Ctrl+Z"),
                ("m_redo", self.redo, "Ctrl+Shift+Z"),
            ):
                act = m_edit.addAction("")
                self._reg(lambda k=key, a=act: a.setText(self.T(k)))
                act.setShortcut(sc)
                act.triggered.connect(
                    lambda _=False, f=fn: f())  # swallow the checked bool

            m_tools = self.menuBar().addMenu("")
            self._reg(lambda: m_tools.setTitle(self.T("menu_tools")))
            act = m_tools.addAction("")
            self._reg(lambda a=act: a.setText(self.T("m_hf")))
            act.triggered.connect(
                lambda _=False: self.open_hf_tools().show())
            act = m_tools.addAction("")
            self._reg(lambda a=act: a.setText(self.T("m_build")))
            act.triggered.connect(
                lambda _=False: self.open_build_dialog().show())
            act = m_tools.addAction("")
            self._reg(lambda a=act: a.setText(self.T("m_match")))
            act.triggered.connect(
                lambda _=False: self.open_match_dialog().show())
            act = m_tools.addAction("")
            self._reg(lambda a=act: a.setText(self.T("m_ladder")))
            act.triggered.connect(
                lambda _=False: self.open_ladder_dialog().show())
            act = m_tools.addAction("")
            self._reg(lambda a=act: a.setText(self.T("m_pad")))
            act.triggered.connect(
                lambda _=False: self.open_pad_dialog().show())
            act = m_tools.addAction("")
            self._reg(lambda a=act: a.setText(self.T("m_optimizer")))
            act.triggered.connect(
                lambda _=False: self.open_optimizer().show())
            m_lang = m_tools.addMenu("")
            self._reg(lambda: m_lang.setTitle(self.T("m_language")))
            for code in ("en", "ru"):
                a = m_lang.addAction("English" if code == "en" else "Русский")
                a.triggered.connect(
                    lambda _=False, c=code: self.set_lang(c))

        # -- tabs ------------------------------------------------------
        def _pane(self, key: str, inner):
            """WorkPane frame with a caption — the filterbench-style
            side panel (objectName styled in the window stylesheet)."""
            from PySide6.QtWidgets import QFrame

            f = QFrame()
            f.setObjectName("WorkPane")
            lay = QVBoxLayout(f)
            lay.setContentsMargins(6, 4, 6, 6)
            cap = QLabel("")
            cap.setObjectName("PaneCaption")
            self._reg(lambda c=cap, k=key: c.setText(self.T(k)))
            lay.addWidget(cap)
            lay.addWidget(inner)
            return f

        def _add_tab(self, widget, key: str, out: bool = False) -> None:
            tabs = self.tabs_out if out else self.tabs
            i = tabs.addTab(widget, "")
            self._reg(lambda i=i, k=key, t=tabs: t.setTabText(
                i, self.T(k)))

        def _table_headers(self, table, keys: list[str]) -> None:
            self._reg(lambda t=table, ks=keys: t.setHorizontalHeaderLabels(
                [self.T(k) for k in ks]))

        def _lbl(self, key: str) -> QLabel:
            w = QLabel("")
            self._reg(lambda w=w, k=key: w.setText(self.T(k)))
            return w

        def _btn(self, key: str, slot) -> QPushButton:
            b = QPushButton("")
            b.clicked.connect(slot)
            self._reg(lambda b=b, k=key: b.setText(self.T(k)))
            return b

        def _build_geometry_tab(self) -> None:
            from PySide6.QtCore import Qt

            self.wire_table = QTableWidget(0, 9)
            self._table_headers(self.wire_table, [
                "hdr_id", "hdr_x1", "hdr_y1", "hdr_z1", "hdr_x2",
                "hdr_y2", "hdr_z2", "hdr_r", "hdr_seg"])
            self.wire_table.horizontalHeader().setSectionResizeMode(
                QHeaderView.Stretch)
            self._id_flags = Qt.ItemIsEnabled | Qt.ItemIsSelectable
            note = self._lbl("geometry_note")
            btn = self._btn("apply_edits", self._apply_geometry)
            hdr = QHBoxLayout()
            hdr.addWidget(note)
            hdr.addWidget(btn)
            # M9d structural edits + transform
            brow = QHBoxLayout()
            for key, fn in (
                ("btn_add_wire", self.add_wire),
                ("btn_del_wire", self.delete_selected_wire),
                ("btn_edit_wire", self.edit_selected_wire),
                ("btn_undo", self.undo),
                ("btn_redo", self.redo),
            ):
                brow.addWidget(self._btn(key, fn))
            hdr.addLayout(brow)
            trow = QHBoxLayout()
            self.tr_dx = QLineEdit("0")
            self.tr_dy = QLineEdit("0")
            self.tr_dz = QLineEdit("0")
            self.tr_rz = QLineEdit("0")
            for key, w in (("lbl_dx", self.tr_dx), ("lbl_dy", self.tr_dy),
                           ("lbl_dz", self.tr_dz), ("lbl_rz", self.tr_rz)):
                trow.addWidget(self._lbl(key))
                trow.addWidget(w)
            trow.addWidget(self._btn("btn_transform", self.transform_geometry))
            box = QWidget()
            lay = QVBoxLayout(box)
            lay.addLayout(hdr)
            lay.addLayout(trow)
            lay.addWidget(self.wire_table)
            self._add_tab(box, "tab_geometry")

        def _build_solve_tab(self) -> None:
            box = QWidget()
            lay = QVBoxLayout(box)

            row = QHBoxLayout()
            self.freq_edit = QLineEdit()
            self.zref_edit = QLineEdit()
            self.backend_combo = QComboBox()
            self.backend_combo.addItems(BACKENDS)
            self.solve_btn = self._btn("btn_solve", self._on_solve)
            row.addWidget(self._lbl("lbl_freq"))
            row.addWidget(self.freq_edit)
            row.addWidget(self._lbl("lbl_zref"))
            row.addWidget(self.zref_edit)
            row.addWidget(self._lbl("lbl_backend"))
            row.addWidget(self.backend_combo)
            row.addWidget(self.solve_btn)
            lay.addLayout(row)

            form = QFormLayout()
            self.zin_lbl = QLabel("—")
            self.swr_lbl = QLabel("—")
            self.gain_lbl = QLabel("—")
            self.auto_lbl = QLabel("")
            form.addRow(self._lbl("lbl_zin"), self.zin_lbl)
            form.addRow(self._lbl("lbl_swr"), self.swr_lbl)
            form.addRow(self._lbl("lbl_gain_fb"), self.gain_lbl)
            form.addRow(self._lbl("lbl_auto"), self.auto_lbl)
            group = QGroupBox()
            self._reg(lambda g=group: g.setTitle(self.T("grp_results")))
            group.setLayout(form)
            lay.addWidget(group)

            srow = QHBoxLayout()
            self.sw_start = QLineEdit()
            self.sw_stop = QLineEdit()
            self.sw_points = QLineEdit("5")
            self.sweep_btn = self._btn("btn_sweep", self._on_sweep)
            row_sweep = [("lbl_sw_start", self.sw_start),
                         ("lbl_sw_stop", self.sw_stop),
                         ("lbl_sw_points", self.sw_points)]
            for k, w in row_sweep:
                srow.addWidget(self._lbl(k))
                srow.addWidget(w)
            srow.addWidget(self.sweep_btn)
            lay.addLayout(srow)

            self.sweep_table = QTableWidget(0, 5)
            self._table_headers(self.sweep_table, [
                "hdr_f", "hdr_r_ohm", "hdr_jx", "hdr_absz", "hdr_swr"])
            lay.addWidget(self.sweep_table)
            self.smith_btn = self._btn("smith_btn", self._on_smith)
            lay.addWidget(self.smith_btn)
            self._add_tab(box, "tab_solve")

        def _build_pattern_tab(self) -> None:
            box = QWidget()
            lay = QVBoxLayout(box)
            row = QHBoxLayout()
            self.cut_combo = QComboBox()
            self._reg_cut_items()
            self.pattern_btn = self._btn("btn_pattern", self._on_pattern)
            row.addWidget(self.cut_combo)
            row.addWidget(self.pattern_btn)
            lay.addLayout(row)
            self.pattern_plot = PatternPlot()
            self._reg(lambda: self.pattern_plot.set_texts(
                self.T("pat_none"), self.T("pat_foot")))
            lay.addWidget(self.pattern_plot)
            self._add_tab(box, "tab_pattern", out=True)

        def _reg_cut_items(self) -> None:
            def fill() -> None:
                idx = self.cut_combo.currentIndex()
                self.cut_combo.blockSignals(True)
                self.cut_combo.clear()
                self.cut_combo.addItems(
                    [self.T("cut_az"), self.T("cut_el")])
                self.cut_combo.setCurrentIndex(idx if idx >= 0 else 0)
                self.cut_combo.blockSignals(False)

            self._retranslators.append(fill)
            fill()

        def _build_view3d_tab(self) -> None:
            box = QWidget()
            lay = QVBoxLayout(box)
            row = QHBoxLayout()
            self.pat3d_btn = self._btn("btn_pat3d", self._on_view_pattern)
            self.cur_btn = self._btn("btn_currents", self._on_view_currents)
            row.addWidget(self.pat3d_btn)
            row.addWidget(self.cur_btn)
            lay.addLayout(row)
            try:
                from .viewport_qt import Viewport3D

                self.viewport = Viewport3D()
            except ImportError:
                self.viewport = None
                lay.addWidget(self._lbl("viewport_unavailable"))
            else:
                lay.addWidget(self.viewport)
                self.viewport.set_edit_target(self)
            self._add_tab(box, "tab_view3d", out=True)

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
            self._last_sweep = None  # new document, stale plots
            self._reset_history()  # loading a file is not a user edit
            self.freq_edit.setText(f"{doc.meta.freq_hz / 1e6:g}")
            self.zref_edit.setText(f"{doc.setup.zref_ohm:g}")
            self.sw_start.setText(f"{doc.meta.freq_hz / 1e6 * 0.98:g}")
            self.sw_stop.setText(f"{doc.meta.freq_hz / 1e6 * 1.02:g}")
            self._refresh_geometry_table()
            self._refresh_elements_tables()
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

        # -- elements (M9h): sources & loads tables, same guard chain --
        def _build_elements_tab(self) -> None:
            box = QWidget()
            lay = QVBoxLayout(box)
            self.el_note_lbl = self._lbl("el_note")
            lay.addWidget(self.el_note_lbl)

            srcrow = QHBoxLayout()
            self.src_add_btn = self._btn("el_btn_add_src",
                                         self.add_source_row)
            self.src_del_btn = self._btn("el_btn_del_src",
                                         self.remove_source_row)
            srcrow.addWidget(self.src_add_btn)
            srcrow.addWidget(self.src_del_btn)
            lay.addLayout(srcrow)
            self.src_table = QTableWidget(0, 4)
            self._table_headers(self.src_table, ["el_hdr_wire",
                                                 "el_hdr_pulse",
                                                 "el_hdr_v",
                                                 "el_hdr_phase"])
            lay.addWidget(self.src_table)

            ldrow = QHBoxLayout()
            self.ld_add_btn = self._btn("el_btn_add_load",
                                        self.add_load_row)
            self.ld_del_btn = self._btn("el_btn_del_load",
                                        self.remove_load_row)
            ldrow.addWidget(self.ld_add_btn)
            ldrow.addWidget(self.ld_del_btn)
            lay.addLayout(ldrow)
            self.ld_table = QTableWidget(0, 4)
            self._table_headers(self.ld_table, ["el_hdr_kind",
                                                "el_hdr_wire",
                                                "el_hdr_pulse",
                                                "el_hdr_params"])
            lay.addWidget(self.ld_table)

            lay.addWidget(self._btn("el_btn_apply", self.apply_elements))
            self._add_tab(box, "tab_elements")

        def _refresh_elements_tables(self) -> None:
            import json as _json

            if self.doc is None:
                self.src_table.setRowCount(0)
                self.ld_table.setRowCount(0)
                return
            ant = self.doc.to_dict()["antennas"][0]
            self.src_table.setRowCount(len(ant["sources"]))
            for i, s in enumerate(ant["sources"]):
                for c, v in enumerate([s["wire"], s["pulse"],
                                       s["voltage_v"], s["phase_deg"]]):
                    self.src_table.setItem(i, c, QTableWidgetItem(
                        str(v) if not isinstance(v, float)
                        else f"{v:g}"))
            loads = ant["loads"]
            self.ld_table.setRowCount(len(loads))
            for i, ld in enumerate(loads):
                vals = [ld["kind"], ld["wire"], ld["pulse"],
                        _json.dumps(ld["params"], sort_keys=True)]
                for c, v in enumerate(vals):
                    self.ld_table.setItem(i, c, QTableWidgetItem(str(v)))

        def _cell(self, table, row, col, default=""):
            item = table.item(row, col)
            return item.text().strip() if item is not None else default

        def add_source_row(self) -> None:
            r = self.src_table.rowCount()
            self.src_table.insertRow(r)
            for c, v in enumerate(["1", "C0", "1", "0"]):
                self.src_table.setItem(r, c, QTableWidgetItem(v))

        def remove_source_row(self) -> None:
            r = self.src_table.currentRow()
            if r >= 0:
                self.src_table.removeRow(r)

        def add_load_row(self) -> None:
            import json as _json

            r = self.ld_table.rowCount()
            self.ld_table.insertRow(r)
            vals = ["rjx", "1", "C0",
                    _json.dumps({"r_ohm": 50.0, "x_ohm": 0.0},
                                sort_keys=True)]
            for c, v in enumerate(vals):
                self.ld_table.setItem(r, c, QTableWidgetItem(v))

        def remove_load_row(self) -> None:
            r = self.ld_table.currentRow()
            if r >= 0:
                self.ld_table.removeRow(r)

        def apply_elements(self) -> bool:
            """Tables -> antenna[0] sources/loads through the shared
            guarded commit. Refusal: tables revert, nothing else."""
            import json as _json

            if self.doc is None:
                self.log("error: no project loaded")
                return False
            dd = self.doc.to_dict()
            ant = dd["antennas"][0]
            try:
                sources = []
                for i in range(self.src_table.rowCount()):
                    sources.append({
                        "wire": int(self._cell(self.src_table, i, 0)),
                        "pulse": self._cell(self.src_table, i, 1),
                        "voltage_v": float(
                            self._cell(self.src_table, i, 2, "1")),
                        "phase_deg": float(
                            self._cell(self.src_table, i, 3, "0")),
                    })
                loads = []
                for i in range(self.ld_table.rowCount()):
                    params = _json.loads(
                        self._cell(self.ld_table, i, 3, "{}"))
                    if not isinstance(params, dict):
                        raise ValueError(
                            "load params must be a JSON object")
                    loads.append({
                        "kind": self._cell(self.ld_table, i, 0),
                        "wire": int(self._cell(self.ld_table, i, 1)),
                        "pulse": self._cell(self.ld_table, i, 2),
                        "params": params,
                    })
            except (ValueError, TypeError) as exc:
                self.log(f"error: elements: {exc} — document NOT "
                         "modified")
                self._refresh_elements_tables()
                return False
            ant["sources"] = sources
            ant["loads"] = loads
            # refusal: apply_candidate reverts BOTH tables
            return self.apply_candidate(dd, "elements applied")

        # -- document mutations (M9d): every one runs the SAME guard
        #    chain a solve runs; success pushes the prior snapshot on
        #    the undo stack; refusal changes nothing ------------------
        def _guard_candidate(self, dd: dict) -> AntennaDocument:
            """dict -> validated document, or ValueError (refusal)."""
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
            return new_doc

        def _push_history(self) -> None:
            assert self.doc is not None
            self._undo_stack.append(self.doc.to_dict())
            if len(self._undo_stack) > self._history_limit:
                del self._undo_stack[0]
            self._redo_stack.clear()

        def _commit_doc(self, new_doc: AntennaDocument, action: str) -> None:
            from ..model.hashing import document_model_hash

            self.doc = new_doc
            self._last_sweep = None  # a changed model invalidates plots
            self._refresh_geometry_table()
            self._refresh_elements_tables()
            self._update_status()
            self.update_view_wires()
            self.log(f"{action}; model hash now "
                     f"{document_model_hash(new_doc)[:18]}…")

        def _reset_history(self) -> None:
            self._undo_stack.clear()
            self._redo_stack.clear()

        def apply_candidate(self, dd: dict, action: str) -> bool:
            """Public commit path (also used by the modal wire editor):
            guard the candidate document, and only on success push
            history + commit. Refusal: nothing changes, error logged."""
            if self.doc is None:
                self.log("error: no project loaded")
                return False
            try:
                new_doc = self._guard_candidate(dd)
            except (ValueError, TypeError) as exc:
                self.log(f"error: {exc} — document NOT modified")
                self._refresh_geometry_table()
                self._refresh_elements_tables()
                return False
            self._push_history()
            self._log_action(
                f"antfieldbench check {self.project_path or '<project>'} "
                f"(verification of GUI: {action})")
            self._commit_doc(new_doc, action)
            return True

        def undo(self) -> bool:
            return self._step_history(self._undo_stack, self._redo_stack,
                                      "undo")

        def redo(self) -> bool:
            return self._step_history(self._redo_stack, self._undo_stack,
                                      "redo")

        def _step_history(self, src: list, dst: list, what: str) -> bool:
            if self.doc is None:
                self.log("error: no project loaded")
                return False
            if not src:
                self.log(f"{what}: nothing to {what}")
                return False
            dst.append(self.doc.to_dict())
            snap = src.pop()
            try:
                new_doc = AntennaDocument.from_dict(snap)
                errors, _ = new_doc.audit()
                if errors:
                    raise ValueError("; ".join(errors))
            except ValueError as exc:
                # must not happen: snapshots are only taken from
                # guarded documents — if it ever does, change nothing
                src.append(dst.pop())
                self.log(f"error: {what} snapshot rejected: {exc} "
                         "— document NOT modified")
                return False
            self._commit_doc(new_doc, what)
            return True

        def add_wire(self) -> bool:
            """Append a wire continuing the feed wire (MMANA-style
            extension: shares the feed wire's far endpoint, so the new
            wire joins the structure at an exact-XYZ junction)."""
            if self.doc is None:
                self.log("error: no project loaded")
                return False
            dd = self.doc.to_dict()
            ant = dd["antennas"][0]
            wires = ant["wires"]
            feed_id = ant["sources"][0]["wire"]
            fw = next(w for w in wires if w["id"] == feed_id)
            new_id = max(w["id"] for w in wires) + 1
            p1 = dict(fw["p2"])
            p2 = {ax: fw["p2"][ax] + (fw["p2"][ax] - fw["p1"][ax])
                  for ax in ("x", "y", "z")}
            wires.append({"id": new_id, "p1": p1, "p2": p2,
                          "radius_mm": fw["radius_mm"], "seg": fw["seg"]})
            return self.apply_candidate(dd, f"wire {new_id} added")

        def delete_selected_wire(self) -> bool:
            row = self.wire_table.currentRow()
            if row < 0:
                self.log("error: select a wire row first")
                return False
            return self.delete_wire_row(row)

        def delete_wire_row(self, row: int) -> bool:
            if self.doc is None:
                self.log("error: no project loaded")
                return False
            item = self.wire_table.item(row, 0)
            if item is None:
                self.log("error: cannot resolve wire id for row")
                return False
            wire_id = int(item.text())
            dd = self.doc.to_dict()
            ant = dd["antennas"][0]
            ant["wires"] = [w for w in ant["wires"] if w["id"] != wire_id]
            # a still-referenced wire is refused BY NAME by the schema
            # guard inside apply_candidate — never silently re-pointed
            return self.apply_candidate(dd, f"wire {wire_id} deleted")

        def transform_geometry(self) -> bool:
            """Rotate all wires about the z axis (project axes), then
            translate — endpoints only; ids/feed references untouched."""
            if self.doc is None:
                self.log("error: no project loaded")
                return False
            vals = {}
            for edit, key in ((self.tr_dx, "dx"), (self.tr_dy, "dy"),
                              (self.tr_dz, "dz"), (self.tr_rz, "rz")):
                try:
                    vals[key] = float(edit.text() or 0.0)
                except ValueError:
                    self.log(f"error: {key} is not a number: "
                             f"{edit.text()!r}")
                    return False
                if not np.isfinite(vals[key]):
                    self.log(f"error: {key} must be finite")
                    return False
            ang = np.radians(vals["rz"])
            cos_a, sin_a = float(np.cos(ang)), float(np.sin(ang))
            dd = self.doc.to_dict()
            for a in dd["antennas"]:
                for w in a["wires"]:
                    for pt in ("p1", "p2"):
                        x, y, z = (w[pt][ax] for ax in ("x", "y", "z"))
                        w[pt]["x"] = cos_a * x - sin_a * y + vals["dx"]
                        w[pt]["y"] = sin_a * x + cos_a * y + vals["dy"]
                        w[pt]["z"] = z + vals["dz"]
            return self.apply_candidate(
                dd,
                f"transform rz={vals['rz']:g}° "
                f"d=({vals['dx']:g},{vals['dy']:g},{vals['dz']:g})")

        def _apply_geometry(self) -> bool:
            """Validate table -> document through the document guards.

            A refusal keeps the OLD document and reverts the table —
            there is no partially-applied state."""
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
                new_doc = self._guard_candidate(dd)
            except (ValueError, TypeError) as exc:
                self.log(f"error: {exc} — document NOT modified")
                self._refresh_geometry_table()  # revert visible state
                return False
            self._push_history()
            self._log_action(
                f"antfieldbench check {self.project_path or '<project>'} "
                f"(verification of GUI-applied geometry)")
            self._commit_doc(new_doc, "geometry applied")
            return True

        def _update_status(self) -> None:
            from ..model.hashing import document_model_hash

            if self.doc is None:
                self.statusBar().showMessage(
                    f"schema {SCHEMA_ID} · {self.T('status_none')}")
                return
            self.statusBar().showMessage(
                f"schema {SCHEMA_ID} · {self.project_path or 'unsaved'} · "
                f"model {document_model_hash(self.doc)[:18]}…")

        # -- computation (worker threads; GUI thread only touches labels)
        def _start(self, fn, on_ok, on_fail=None) -> bool:
            if self._worker is not None and self._worker.isRunning():
                self.log("error: a computation is already running")
                return False
            self._worker = ComputeWorker(fn, parent=self)
            self._worker.finished_ok.connect(on_ok)
            self._worker.failed.connect(on_fail or self._on_failed)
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
                self._last_sweep = ds
                self.log(f"sweep: {len(ds.points)} points via {ds.backend}")

            self._start(run, show)

        def _on_smith(self) -> None:
            """Smith chart of the LAST sweep (points are the engine
            dataset verbatim; a changed model clears it)."""
            from PySide6.QtWidgets import (
                QDialog,
                QLabel,
                QPushButton,
                QVBoxLayout,
            )

            from ..model.hashing import document_model_hash
            from .smith_view import (
                SmithPlot,
                smith_gamma,
                smith_z_from_gamma,
            )

            tr = CATALOG[self.lang]
            zref = (float(self.doc.setup.zref_ohm)
                    if self.doc is not None else 50.0)
            dlg = QDialog(self)
            title = tr["smith_title"].format(zref=zref)
            dlg.setWindowTitle(title)
            plot = SmithPlot()
            ds = self._last_sweep
            foot = ""
            if ds is None or self.doc is None:
                plot.set_points([], zref, title, tr["smith_none"], "")
            else:
                gammas = [smith_gamma(p.zin_ohm, zref)
                          for p in ds.points]
                f0 = ds.points[0].freq_hz / 1e6
                f1 = ds.points[-1].freq_hz / 1e6
                foot = tr["smith_foot"].format(n=len(gammas), f0=f0,
                                               f1=f1)
                plot.set_points(gammas, zref, title, tr["smith_none"],
                                foot)
                # advisor candidate trace — ONLY if the candidate was
                # made from THIS document (hash-pinned), and it is a
                # real second sweep, never an interpolated fiction
                mdd = getattr(self, "_match_new_dd", None)
                if mdd is not None and (
                        self._match_base_hash
                        == document_model_hash(self.doc)):
                    from ..analysis.sweep import sweep_frequencies
                    from ..model.document import AntennaDocument

                    try:
                        mds = sweep_frequencies(
                            AntennaDocument.from_dict(mdd),
                            ds.freqs_hz,
                            backend_name=ds.backend)
                    except (ValueError, NotImplementedError) as exc:
                        self.log(f"smith: candidate re-sweep refused "
                                 f"({exc}) — trace skipped")
                        mds = None
                    if mds is not None:
                        mg = [smith_gamma(p.zin_ohm, zref)
                              for p in mds.points]
                        fdes = self.doc.meta.freq_hz
                        idx = min(
                            range(len(ds.points)),
                            key=lambda i: abs(ds.points[i].freq_hz
                                              - fdes))
                        plot.set_match_trace(mg, idx)
                        plot.set_points(
                            gammas, zref, title, tr["smith_none"],
                            foot + tr["smith_foot_match"].format(
                                x=self._match_report["x_ohm"]))
            lay = QVBoxLayout(dlg)
            lay.addWidget(plot)
            lay.addWidget(QLabel(tr["smith_hint"]))
            report = QLabel("")
            report.setObjectName("smith_report")
            report.setWordWrap(True)
            lay.addWidget(report)
            apply_btn = QPushButton(tr["smith_btn_apply_target"])
            apply_btn.setEnabled(False)
            lay.addWidget(apply_btn)

            state = {"dd": None, "h": None, "zbase": None}

            def do_press(gamma: complex) -> None:
                state["zbase"] = None
                if self.doc is None:
                    return
                from ..solver import get_backend
                from ..solver.protocol import SolveProblem, SolverOptions

                try:
                    sol = get_backend("reference_dense").solve(
                        SolveProblem(document=self.doc,
                                     freq_hz=self.doc.meta.freq_hz),
                        SolverOptions())
                    state["zbase"] = complex(sol.zin)
                except (ValueError, NotImplementedError):
                    state["zbase"] = None

            def do_propose(gamma: complex) -> None:
                zb = state["zbase"]
                if zb is None:
                    return
                try:
                    z_t = smith_z_from_gamma(gamma, zref)
                except ZeroDivisionError:
                    return
                report.setText(
                    f"{tr['smith_lbl_proposed']} "
                    f"r={z_t.real - zb.real:.4g}, "
                    f"x={z_t.imag - zb.imag:+.4g}  "
                    f"{tr['smith_unverified']}")
                apply_btn.setEnabled(False)

            def do_target(gamma: complex) -> None:
                if self.doc is None:
                    report.setText(tr["we_err_refused"].format(
                        reason="no project"))
                    return
                try:
                    z_t = smith_z_from_gamma(gamma, zref)
                except ZeroDivisionError:
                    report.setText(tr["we_err_refused"].format(
                        reason="G = 1 (open circuit)"))
                    return
                from ..analysis.matching import series_to_target

                try:
                    new_doc, rep = series_to_target(
                        self.doc, self.doc.meta.freq_hz, z_t)
                except ValueError as exc:
                    state["dd"] = state["h"] = None
                    apply_btn.setEnabled(False)
                    report.setText(tr["we_err_refused"].format(
                        reason=str(exc)))
                    return
                el, t, v = (rep["element"], rep["target"],
                            rep["zin_verified"])
                state["dd"] = new_doc.to_dict()
                state["h"] = document_model_hash(self.doc)
                report.setText(
                    f"{tr['smith_lbl_target']} {t['r_ohm']:.4g}"
                    f"{t['x_ohm']:+.4g}j\n"
                    f"{tr['match_lbl_element']} "
                    f"r={el['r_ohm']:.4g}, x={el['x_ohm']:+.4g}\n"
                    f"{tr['smith_lbl_verified']} {v['r_ohm']:.4g}"
                    f"{v['x_ohm']:+.4g}j "
                    f"(rel {rep['verify_rel_err']:.2g})")
                apply_btn.setEnabled(True)

            def do_apply() -> None:
                if state["dd"] is None or (
                        state["h"] != document_model_hash(self.doc)):
                    report.setText(tr["we_err_refused"].format(
                        reason="stale candidate"))
                    return
                if self.apply_candidate(state["dd"],
                                        "target rjx element applied"):
                    report.setText(tr["smith_applied_target"])
                    apply_btn.setEnabled(False)
                    state["dd"] = state["h"] = None
                else:
                    report.setText(tr["we_err_refused"].format(
                        reason="see log"))

            apply_btn.clicked.connect(do_apply)
            plot.enable_scrub(do_press, do_propose, do_target)
            dlg.resize(460, 520)
            self._smith_dlg = dlg
            dlg.show()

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
                cut_key = "cut_az" if azimuth_cut else "cut_el"
                fmt = dict(freq=freq_mhz, gmax=payload["max_gain"])
                title = self.T("pat_title").format(cut=self.T(cut_key),
                                                   **fmt)
                self.pattern_plot.set_cut(payload["angles"], payload["gain"],
                                          title)
                self.gain_lbl.setText(
                    f"{payload['max_gain']:.3f} dBi · "
                    f"F/B {payload['fb_db']:.2f} dB")
                # the LOG title is English in every language (CLI parity)
                en = CATALOG["en"]
                self.log("pattern: " + en["pat_title"].format(
                    cut=en[cut_key], **fmt))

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

            if getattr(self, "_hf_lang", None) != self.lang:
                old = getattr(self, "_hf_dlg", None)
                if old is not None:
                    old.close()
                self._hf_dlg = build_hf_tools_dialog(
                    self, title=self.T("hf_title"), lang=self.lang)
                self._hf_lang = self.lang
                self._log_action(
                    "Tools > HF calculators — closed-form parity surface, "
                    "no CLI equivalent (formulas: analysis/hfcalc.py)")
            return self._hf_dlg

        # -- builder (M9i): parametric templates -> guard-valid docs,
        #    adopted like an opened project (history resets, undo of
        #    the previous document is NOT across builds — documented) --
        def open_build_dialog(self):
            from PySide6.QtWidgets import (
                QComboBox,
                QDialog,
                QFormLayout,
                QLabel,
                QLineEdit,
                QPushButton,
                QVBoxLayout,
            )

            if getattr(self, "_build_lang", None) != self.lang:
                old = getattr(self, "_build_dlg", None)
                if old is not None:
                    old.close()
                dlg = QDialog(self)
                tr = CATALOG[self.lang]
                dlg.setWindowTitle(tr["build_title"])
                lay = QVBoxLayout(dlg)
                lay.addWidget(QLabel(tr["build_note"]))
                form = QFormLayout()
                tpl = QComboBox()
                tpl.addItems(["dipole", "loop", "vertical", "yagi",
                              "vquad", "triangle", "fan", "gp",
                              "inverted_v", "inverted_l"])
                freq = QLineEdit("14050000")
                params = QLineEdit("{}")
                form.addRow(tr["build_lbl_template"], tpl)
                form.addRow(tr["build_lbl_freq"], freq)
                form.addRow(tr["build_lbl_params"], params)
                lay.addLayout(form)
                status = QLabel("")
                status.setWordWrap(True)
                lay.addWidget(status)
                btn = QPushButton(tr["build_btn"])
                lay.addWidget(btn)

                def do_build() -> None:
                    ok = self.build_antenna(tpl.currentText(), freq.text(),
                                            params.text())
                    if ok:
                        status.setText(tr["build_done"].format(
                            tpl=tpl.currentText()))
                        dlg.close()
                    else:
                        status.setText(
                            tr["we_err_refused"].format(
                                reason="see log"))

                btn.clicked.connect(do_build)
                self._build_dlg = dlg
                self._build_lang = self.lang
            return self._build_dlg

        def build_antenna(self, template: str, freq_text: str,
                          params_text: str) -> bool:
            import json as _json

            from ..model import builders

            try:
                freq = float(freq_text)
                params = _json.loads(params_text or "{}")
                if not isinstance(params, dict):
                    raise ValueError("params must be a JSON object")
                fn = getattr(builders, f"build_{template}", None)
                if fn is None:
                    raise ValueError(f"unknown template {template!r}")
                doc = fn(freq, **params)
            except (ValueError, TypeError) as exc:
                self.log(f"error: build {template}: {exc}")
                return False
            doc.meta.antfieldbench_version = __version__
            from ..model.hashing import document_model_hash

            param_str = _json.dumps(params, sort_keys=True)
            self._adopt(doc, None,
                        f"antfieldbench build {template} <unsaved> "
                        f"--freq {freq:g}"
                        + (f"  # params {param_str}"
                           if params else ""))
            self.log(f"built {template}: model hash now "
                     f"{document_model_hash(doc)[:18]}…")
            return True

        # -- preset library (M9s): built-ins REBUILD through the
        #    builders; user presets replay guarded documents --
        def _build_presets_tab(self) -> None:
            box = QWidget()
            lay = QVBoxLayout(box)
            lay.addWidget(self._lbl("pre_note"))
            self.preset_combo = QComboBox()
            self.preset_combo.currentIndexChanged.connect(
                self._on_preset_pick)
            lay.addWidget(self.preset_combo)
            self.preset_info = QLabel("")
            self.preset_info.setWordWrap(True)
            self.preset_info.setObjectName("preset_info")
            lay.addWidget(self.preset_info)
            row = QHBoxLayout()
            row.addWidget(self._btn("pre_btn_load",
                                    self._on_preset_load))
            row.addWidget(self._btn("pre_btn_save",
                                    self._on_preset_save))
            row.addWidget(self._btn("pre_btn_delete",
                                    self._on_preset_delete))
            lay.addLayout(row)
            lay.addStretch(1)
            self._add_tab(box, "tab_presets")
            self._refresh_presets()

        def _refresh_presets(self, keep: str | None = None) -> None:
            from PySide6.QtCore import Qt
            from PySide6.QtGui import QStandardItem

            from .. import presets as P

            keep = keep or self._preset_key()
            self.preset_combo.blockSignals(True)
            self.preset_combo.clear()
            for group, items in P.grouped_presets():
                head = QStandardItem(group)
                head.setEnabled(False)
                self.preset_combo.model().appendRow(head)
                for e in items:
                    row = QStandardItem(f"  {e['preset_label']}")
                    row.setData(e["key"], Qt.ItemDataRole.UserRole)
                    self.preset_combo.model().appendRow(row)
            self.preset_combo.blockSignals(False)
            if keep:
                for i in range(self.preset_combo.count()):
                    if self.preset_combo.itemData(i) == keep:
                        self.preset_combo.setCurrentIndex(i)
                        break
            self._on_preset_pick()

        def _preset_key(self) -> str | None:
            i = self.preset_combo.currentIndex()
            return self.preset_combo.itemData(i) if i >= 0 else None

        def _on_preset_pick(self) -> None:
            from .. import presets as P

            key = self._preset_key()
            entry = P.find_preset(key) if key else None
            if entry is None:
                self.preset_info.setText("")
                return
            lines = [entry["title"], f"[{entry['badge']}]"]
            if entry.get("summary"):
                lines.append(entry["summary"])
            if entry.get("specs"):
                lines.append(entry["specs"])
            if entry.get("cli"):
                lines.append("$ " + entry["cli"])
            self.preset_info.setText("\n".join(lines))

        def _on_preset_load(self) -> None:
            from .. import presets as P
            from ..model.hashing import document_model_hash

            key = self._preset_key()
            entry = P.find_preset(key) if key else None
            if entry is None:
                self.log("error: preset: no selection")
                return
            try:
                doc = P.preset_document(entry)
            except (ValueError, TypeError) as exc:
                self.log(f"error: preset {key}: {exc}")
                return
            doc.meta.antfieldbench_version = __version__
            self._adopt(doc, None,
                        f"antfieldbench presets build {key} <memory>")
            self.log(f"preset {key} loaded: model hash now "
                     f"{document_model_hash(doc)[:18]}…")

        def _on_preset_save(self) -> None:
            from PySide6.QtWidgets import QInputDialog

            from .. import presets as P

            if self.doc is None:
                self.log("error: preset save: no project loaded")
                return
            name, ok = QInputDialog.getText(
                self, self.T("pre_save_title"),
                self.T("pre_save_label"))
            if not ok or not name.strip():
                return
            try:
                entry = P.save_user_preset(name, self.doc.to_dict())
            except (ValueError, TypeError) as exc:
                self.log(f"error: preset save: {exc}")
                return
            self._refresh_presets(keep=entry["key"])
            self.log(f"preset saved: {entry['key']}")

        def _on_preset_delete(self) -> None:
            from .. import presets as P

            key = self._preset_key()
            if key is None:
                return
            if P.delete_user_preset(key):
                self.log(f"preset deleted: {key}")
                self._refresh_presets()
            else:
                self.log(f"error: preset delete: {key} is a built-in "
                         "(protected) or unknown — nothing removed")

        # -- matching advisor (M9k): numbers only from fresh solves;
        #    Apply goes through apply_candidate (guards + history) --
        def match_advisor(self) -> bool:
            from ..analysis.matching import match_series_reactance

            if self.doc is None:
                self.log("error: no project loaded")
                return False
            try:
                new_doc, rep = match_series_reactance(
                    self.doc, self.doc.meta.freq_hz)
            except ValueError as exc:
                self.log(f"error: match: {exc}")
                return False
            b, a = rep["zin_before"], rep["zin_after"]
            self.log(  # CLI-parity line (logs stay English by decision)
                f"$ antfieldbench match <memory> --freq "
                f"{rep['freq_hz']:g} --zref {rep['zref_ohm']:g} "
                f"--backend {rep['backend']}  # zin {b['r_ohm']:g}"
                f"{b['x_ohm']:+g}j SWR {rep['swr_before']:g} -> "
                f"X {rep['x_ohm']:+g} -> zin {a['r_ohm']:g}{a['x_ohm']:+g}j "
                f"SWR {rep['swr_after']:g} ({rep['n_evals']} evals)")
            self._match_new_dd = new_doc.to_dict()
            self._match_report = rep
            from ..model.hashing import document_model_hash

            self._match_base_hash = document_model_hash(self.doc)
            return True

        def open_match_dialog(self):
            from PySide6.QtWidgets import (
                QDialog,
                QLabel,
                QPushButton,
                QVBoxLayout,
            )

            if getattr(self, "_match_lang", None) == self.lang:
                return self._match_dlg
            old = getattr(self, "_match_dlg", None)
            if old is not None:
                old.close()
            dlg = QDialog(self)
            tr = CATALOG[self.lang]
            dlg.setWindowTitle(tr["match_title"])
            lay = QVBoxLayout(dlg)
            lay.addWidget(QLabel(tr["match_note"]))
            report = QLabel("")
            report.setWordWrap(True)
            lay.addWidget(report)

            def el_str(rep) -> str:
                el = rep["element"]
                if el["kind"] == "series L":
                    return (f"L = {el['value_H'] * 1e6:.4g} uH "
                            f"({el['ohms']:+.4g} ohm)")
                if el["kind"] == "series C":
                    return (f"C = {el['value_F'] * 1e12:.4g} pF "
                            f"({el['ohms']:+.4g} ohm)")
                return tr["match_noop"]

            def do_analyze() -> None:
                if not self.match_advisor():
                    report.setText(tr["we_err_refused"].format(
                        reason="see log"))
                    return
                rep = self._match_report
                b, a = rep["zin_before"], rep["zin_after"]
                report.setText(
                    f"{tr['match_lbl_before']} {b['r_ohm']:.4g}"
                    f"{b['x_ohm']:+.4g}j, SWR {rep['swr_before']:.4g}\n"
                    f"{tr['match_lbl_element']} {el_str(rep)}\n"
                    f"{tr['match_lbl_after']} {a['r_ohm']:.4g}"
                    f"{a['x_ohm']:+.4g}j, SWR {rep['swr_after']:.4g}\n"
                    f"{tr['match_lbl_evals']} {rep['n_evals']}")
                apply_btn.setEnabled(True)

            def do_apply() -> None:
                if self.apply_candidate(
                        self._match_new_dd, "matched rjx load applied"):
                    report.setText(tr["match_applied"])
                    apply_btn.setEnabled(False)

            run_btn = QPushButton(tr["match_btn_run"])
            apply_btn = QPushButton(tr["match_btn_apply"])
            apply_btn.setEnabled(False)
            run_btn.clicked.connect(do_analyze)
            apply_btn.clicked.connect(do_apply)
            lay.addWidget(run_btn)
            lay.addWidget(apply_btn)
            self._match_dlg = dlg
            self._match_lang = self.lang
            return dlg

        # -- series ladder (M9q): GUI wiring of the M9p spike; every
        #    accepted ladder is solver-verified BEFORE Apply can arm --
        def _ladder_default_positions(self) -> str:
            if self.doc is None:
                return "1:B4,1:B12"
            w = self.doc.antennas[0].sources[0].wire
            seg = self.doc.antennas[0].wires[w - 1].seg
            q = max(1, (seg if seg > 0 else 16) // 4)
            return f"{w}:B{q},{w}:B{3 * q}"

        def open_ladder_dialog(self):
            from PySide6.QtWidgets import (
                QDialog,
                QLabel,
                QLineEdit,
                QPushButton,
                QVBoxLayout,
            )

            if getattr(self, "_lad_lang", None) == self.lang:
                return self._lad_dlg
            old = getattr(self, "_lad_dlg", None)
            if old is not None:
                old.close()
            dlg = QDialog(self)
            tr = CATALOG[self.lang]
            dlg.setWindowTitle(tr["lad_title"])
            lay = QVBoxLayout(dlg)
            lay.addWidget(QLabel(tr["lad_note"]))
            tgt = QLineEdit("50+0j")
            pos = QLineEdit(self._ladder_default_positions())
            ev = QLineEdit("160")
            for key, wid in (("lad_lbl_target", tgt),
                             ("lad_lbl_positions", pos),
                             ("lad_lbl_evals", ev)):
                lay.addWidget(QLabel(tr[key]))
                lay.addWidget(wid)
            report = QLabel("")
            report.setObjectName("lad_report")
            report.setWordWrap(True)
            lay.addWidget(report)

            def do_run() -> None:
                self._lad_new_dd = self._lad_base_hash = None
                apply_btn.setEnabled(False)
                if self.doc is None:
                    report.setText(tr["we_err_refused"].format(
                        reason="no project"))
                    return
                try:
                    target = complex(tgt.text())
                    positions = []
                    for raw in pos.text().split(","):
                        w, _, p = raw.partition(":")
                        positions.append((int(w.strip()), p.strip()))
                    budget = int(ev.text())
                except ValueError as exc:
                    report.setText(tr["we_err_refused"].format(
                        reason=str(exc)))
                    return
                from ..analysis.matching import match_series_ladder
                from ..model.hashing import document_model_hash

                try:
                    new_doc, rep = match_series_ladder(
                        self.doc, self.doc.meta.freq_hz, target,
                        positions, max_evals=budget)
                except ValueError as exc:
                    report.setText(tr["we_err_refused"].format(
                        reason=str(exc)))
                    return
                self._lad_new_dd = new_doc.to_dict()
                self._lad_base_hash = document_model_hash(self.doc)
                lines = [f"{tr['smith_lbl_target']} "
                         f"{target.real:.4g}{target.imag:+.4g}j"]
                for el in rep["elements"]:
                    lines.append(
                        f"wire {el['wire']} pulse {el['pulse']}: "
                        f"x = {el['x_ohm']:+.4g}")
                v = rep["zin_verified"]
                lines.append(
                    f"{tr['smith_lbl_verified']} {v['r_ohm']:.4g}"
                    f"{v['x_ohm']:+.4g}j "
                    f"(rel {rep['verify_rel_err']:.2g}, "
                    f"{tr['match_lbl_evals']} {rep['n_evals']})")
                report.setText("\n".join(lines))
                apply_btn.setEnabled(True)

            def do_apply() -> None:
                from ..model.hashing import document_model_hash

                if self._lad_new_dd is None or (
                        self._lad_base_hash
                        != document_model_hash(self.doc)):
                    report.setText(tr["we_err_refused"].format(
                        reason="stale candidate"))
                    return
                if self.apply_candidate(
                        self._lad_new_dd, "ladder rjx loads applied"):
                    report.setText(tr["lad_applied"])
                    apply_btn.setEnabled(False)
                    self._lad_new_dd = self._lad_base_hash = None

            run_btn = QPushButton(tr["match_btn_run"])
            apply_btn = QPushButton(tr["lad_btn_apply"])
            apply_btn.setEnabled(False)
            run_btn.clicked.connect(do_run)
            apply_btn.clicked.connect(do_apply)
            lay.addWidget(run_btn)
            lay.addWidget(apply_btn)
            self._lad_dlg = dlg
            self._lad_lang = self.lang
            return dlg

        # -- lossy pad (M9r): match to zref via one series r+jX; the
        #    dissipation is reported, never hidden --
        def open_pad_dialog(self):
            from PySide6.QtWidgets import (
                QDialog,
                QLabel,
                QLineEdit,
                QPushButton,
                QVBoxLayout,
            )

            if getattr(self, "_pad_lang", None) == self.lang:
                return self._pad_dlg
            old = getattr(self, "_pad_dlg", None)
            if old is not None:
                old.close()
            dlg = QDialog(self)
            tr = CATALOG[self.lang]
            dlg.setWindowTitle(tr["pad_title"])
            lay = QVBoxLayout(dlg)
            lay.addWidget(QLabel(tr["pad_note"]))
            zr = QLineEdit(
                f"{self.doc.setup.zref_ohm:g}" if self.doc
                else "50")
            lay.addWidget(QLabel(tr["pad_lbl_zref"]))
            lay.addWidget(zr)
            report = QLabel("")
            report.setObjectName("pad_report")
            report.setWordWrap(True)
            lay.addWidget(report)

            def do_run() -> None:
                self._pad_new_dd = self._pad_base_hash = None
                apply_btn.setEnabled(False)
                if self.doc is None:
                    report.setText(tr["we_err_refused"].format(
                        reason="no project"))
                    return
                try:
                    zref = float(zr.text())
                except ValueError as exc:
                    report.setText(tr["we_err_refused"].format(
                        reason=str(exc)))
                    return
                from ..analysis.matching import pad_match
                from ..model.hashing import document_model_hash

                try:
                    new_doc, rep = pad_match(
                        self.doc, self.doc.meta.freq_hz,
                        zref_ohm=zref)
                except ValueError as exc:
                    report.setText(tr["we_err_refused"].format(
                        reason=str(exc)))
                    return
                self._pad_new_dd = new_doc.to_dict()
                self._pad_base_hash = document_model_hash(self.doc)
                p, a = rep["pad"], rep["zin_after"]
                report.setText(
                    f"{tr['pad_lbl_pad']} r={p['r_ohm']:.4g}, "
                    f"x={p['x_ohm']:+.4g}\n"
                    f"{tr['pad_lbl_eff']} "
                    f"{rep['efficiency'] * 100:.4g}% "
                    f"({tr['pad_lbl_loss']} "
                    f"{rep['pad_dissipated_fraction'] * 100:.4g}%)\n"
                    f"{tr['smith_lbl_verified']} {a['r_ohm']:.4g}"
                    f"{a['x_ohm']:+.4g}j "
                    f"(rel {rep['verify_rel_err']:.2g})")
                apply_btn.setEnabled(True)

            def do_apply() -> None:
                from ..model.hashing import document_model_hash

                if self._pad_new_dd is None or (
                        self._pad_base_hash
                        != document_model_hash(self.doc)):
                    report.setText(tr["we_err_refused"].format(
                        reason="stale candidate"))
                    return
                if self.apply_candidate(
                        self._pad_new_dd, "pad rjx load applied"):
                    report.setText(tr["pad_applied"])
                    apply_btn.setEnabled(False)
                    self._pad_new_dd = self._pad_base_hash = None

            run_btn = QPushButton(tr["match_btn_run"])
            apply_btn = QPushButton(tr["pad_btn_apply"])
            apply_btn.setEnabled(False)
            run_btn.clicked.connect(do_run)
            apply_btn.clicked.connect(do_apply)
            lay.addWidget(run_btn)
            lay.addWidget(apply_btn)
            self._pad_dlg = dlg
            self._pad_lang = self.lang
            return dlg

        # -- modal wire editor (M9f): pending coord edits commit via
        #    apply_candidate; connect/split are guarded structural ops --
        def edit_selected_wire(self):
            from .wire_editor import build_wire_editor_dialog

            row = self.wire_table.currentRow()
            if row < 0 and self.wire_table.rowCount() == 1:
                row = 0
            dlg = build_wire_editor_dialog(self, row, lang=self.lang)
            if dlg is not None:
                dlg.show()
            return dlg

        # -- optimizer window (M9e): thin shell over analysis.optimizer;
        #    the engine contract is unchanged (full gated solve per
        #    evaluation, budget overrun = refusal) ---------------------
        def open_optimizer(self):
            from .optimizer_dlg import build_optimizer_dialog

            if getattr(self, "_opt_lang", None) != self.lang:
                old = getattr(self, "_opt_dlg", None)
                if old is not None:
                    old.close()
                self._opt_dlg = build_optimizer_dialog(
                    self, self, lang=self.lang)
                self._opt_lang = self.lang
            return self._opt_dlg

        def _optimizer_specs(self, dlg):
            """Dialog table -> WireCoordParam list, or None (logged)."""
            from ..analysis.optimizer import WireCoordParam

            specs = []
            for i in range(dlg.param_table.rowCount()):
                try:
                    cells = [dlg.param_table.item(i, c)
                             and dlg.param_table.item(i, c).text().strip()
                             for c in range(5)]
                    if not all(cells):
                        raise ValueError("all five fields are required")
                    specs.append(WireCoordParam(
                        int(cells[0]), cells[1], cells[2],
                        (float(cells[3]), float(cells[4]))))
                except (ValueError, TypeError) as exc:
                    self.log(f"error: optimizer param row {i + 1}: {exc}")
                    return None
            if not specs:
                self.log("error: optimizer needs at least one parameter")
                return None
            return specs

        def optimize_start(self, dlg) -> bool:
            if self.doc is None:
                self.log("error: no project loaded")
                return False
            specs = self._optimizer_specs(dlg)
            if specs is None:
                return False
            freq_mhz = self._read_float(dlg.freq_edit, "frequency [MHz]")
            zref = self._read_float(dlg.zref_edit, "zref [ohm]")
            evals = self._read_float(dlg.evals_edit, "max evaluations")
            if not freq_mhz or not zref or not evals or int(evals) < 1:
                return False
            freq_hz, zref, max_evals = freq_mhz * 1e6, zref, int(evals)
            backend = dlg.backend_combo.currentText()
            doc = self.doc
            param_strs = [f"{s.wire_id}:{s.endpoint}:{s.axis}:"
                          f"{s.bounds[0]:g}:{s.bounds[1]:g}" for s in specs]
            self._log_action(
                f"antfieldbench optimize "
                f"{self.project_path or '<project>'} "
                + " ".join(f"--param {p}" for p in param_strs)
                + f" --freq {freq_hz:g} --zref {zref:g}"
                  f" --max-evals {max_evals} --backend {backend}")

            def run():
                from ..analysis.optimizer import optimize_swr

                return optimize_swr(
                    doc, specs, freq_hz=freq_hz, zref_ohm=zref,
                    max_evals=max_evals, backend=backend)

            ok = self._start(run, dlg.show_result, dlg.show_failure)
            if ok:
                self.log(f"optimize: {max_evals}-eval budget via "
                         f"{backend} (each eval = full gated solve)")
            return ok

        def optimize_apply_best(self, dlg) -> bool:
            best = getattr(dlg, "_best_doc", None)
            if best is None:
                self.log("error: no optimizer result to apply")
                return False
            self._push_history()
            self._log_action(
                f"antfieldbench check {self.project_path or '<project>'} "
                f"(verification of GUI-applied optimizer result)")
            self._commit_doc(best, "optimizer best applied")
            return True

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

    return WorkbenchWindow


def build_main_window(project_path: str | None = None, lang: str = "en"):
    """Construct the workbench window (caller owns the QApplication)."""
    cls = _make_workbench_class()
    return cls(project_path, lang=lang)


def run_gui(project_path: str | None = None, lang: str = "en") -> int:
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
    win = build_main_window(project_path, lang=lang)
    win.show()
    return int(app.exec())
