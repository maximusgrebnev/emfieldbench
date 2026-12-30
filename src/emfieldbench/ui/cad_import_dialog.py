"""CAD 3D surface mesh import dialog (AFB-11).

Uses EMFieldBench's studio-grade pure ``QPainter`` ``SurfaceEditorViewport``
(shaded translucent faces, 4-tier CAD edges, Hybrid 3D+2D / XY / XZ / YZ views,
metric grid net, rotating XYZ triad, and glowing RWG feed markers).
"""
from __future__ import annotations

import contextlib
import math
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QLocale, Qt
from PySide6.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..constants import C0
from ..io.cad_mesh import (
    CadMeshData,
    MeshValidationReport,
    find_bridge_feed_edges,
    find_feed_edge_nearest_xyz,
    load_cad_mesh,
    validate_rwg_mesh,
)
from ..io.cad_mesh import mesh_edge_bounds as _mesh_edge_bounds
from ..io.cad_mesh import parse_filename_freq_hz as _parse_filename_freq_hz
from ..io.cad_mesh import suggest_mesh_freq_hz as _suggest_mesh_freq_hz
from ..model.builders import build_imported_mesh_document
from ..model.document import AntennaDocument
from ..model.errors import MeshValidationError
from .controls import (
    CleanComboBox,
    attach_dialog_fullscreen_button,
    disable_wheel_scroll,
    make_maximize_icon,
)
from .surface_viewport import SurfaceEditorViewport
from .theme import DARK_PALETTE, build_qss

__all__ = ["CadMeshImportDialog"]


class CadMeshImportDialog(QDialog):
    """Modal dialog for importing and validating a CAD surface mesh."""

    def __init__(
        self,
        *,
        default_freq_hz: float = 2.45e9,
        default_zref_ohm: float = 50.0,
        initial_path: str | Path | None = None,
        palette: dict[str, Any] | None = None,
        lang: str = "en",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._pal: dict[str, Any] = dict(palette) if palette else DARK_PALETTE
        self._lang = lang if lang in ("en", "ru") else "en"
        self.mesh_data: CadMeshData | None = None
        self.edges: list[Any] = []
        self.report: MeshValidationReport | None = None
        self.resolved_feeds: list[dict[str, Any]] = []
        self.result_document: AntennaDocument | None = None
        self.result_cli_args: list[str] = []
        self._error: str | None = None
        self._info_note: str | None = None
        self._name_edited = False
        self._loaded_path: str = ""
        self._initial_path = str(initial_path) if initial_path else ""
        self.setModal(True)
        ic_col = str(self._pal.get("text", "#F5F5F7"))
        self.fullscreen_btn, self.toggle_fill_screen = attach_dialog_fullscreen_button(
            self,
            parent=parent,
            target_w=1180,
            target_h=700,
            color=ic_col,
            ru=(self._lang == "ru"),
        )
        self.setMinimumSize(940, 560)
        self._build_ui(default_freq_hz, default_zref_ohm)
        self.set_palette(self._pal)
        self.set_lang(self._lang)
        if self._initial_path:
            self.ed_path.setText(self._initial_path)
        else:
            self.refresh_inspection()
        disable_wheel_scroll(self)

    # -- helpers ---------------------------------------------------------
    def _tr(self, en: str, ru: str) -> str:
        return ru if self._lang == "ru" else en

    def set_lang(self, lang: str) -> None:
        self._lang = lang if lang in ("en", "ru") else "en"
        self.setWindowTitle(self._tr("Import 3D Surface Mesh", "Импорт 3D сетки поверхности"))
        self.btn_browse.setText(self._tr("Browse…", "Обзор…"))
        self.btn_auto_freq.setText(self._tr("Auto", "Авто"))
        self.btn_cancel.setText(self._tr("Cancel", "Отмена"))
        self.btn_import.setText(self._tr("Import Mesh", "Импортировать сетку"))
        self.btn_center_xyz.setText(self._tr("Center", "Центр"))
        m_suf = self._tr(" m", " м")
        for sp in (self.sp_x, self.sp_y, self.sp_z):
            sp.setSuffix(m_suf)
        self.fullscreen_btn.setToolTip(
            self._tr("Restore window size (F11)", "Восстановить размер окна (F11)")
            if self.fullscreen_btn.isChecked()
            else self._tr("Fill screen (F11)", "На весь экран (F11)")
        )
        if hasattr(self, "cb_feed_mode"):
            self.cb_feed_mode.setItemText(
                0, self._tr("Nearest XYZ Coordinates", "Ближайшие координаты XYZ")
            )
            self.cb_feed_mode.setItemText(
                1, self._tr("Two-Group Bridge (.obj)", "Мост двух групп (.obj)")
            )
            self.cb_feed_mode.setItemText(
                2, self._tr("Direct RWG Edge Index", "Индекс ребра RWG")
            )
        self.preview.set_lang(self._lang)
        self._refresh_labels()
        self._sync_preview()
        self._update_banner()
        self._update_feed_status()

    def set_palette(self, palette: dict[str, Any] | None) -> None:
        self._pal = dict(palette) if palette else DARK_PALETTE
        with contextlib.suppress(Exception):
            self.setStyleSheet(build_qss(self._pal))
        ic_col = str(self._pal.get("text", "#F5F5F7"))
        self.fullscreen_btn.setIcon(
            make_maximize_icon(ic_col, 14, restore=self.fullscreen_btn.isChecked())
        )
        self.preview.set_palette(self._pal)
        self._update_banner()

    def _refresh_labels(self) -> None:
        # Form row labels are set via addRow widgets; update stored labels.
        for lbl, en, ru in self._label_defs:
            lbl.setText(self._tr(en, ru))
        self._update_stats()

    # -- UI --------------------------------------------------------------
    def _build_ui(self, default_freq_hz: float, default_zref_ohm: float) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)
        split = QSplitter(Qt.Orientation.Horizontal, self)
        split.setChildrenCollapsible(False)
        split.setHandleWidth(6)
        root.addWidget(split, 1)

        # Left pane: studio-grade Hybrid 3D+2D CAD viewport + compact stats/banner
        left_pane = QWidget(split)
        left = QVBoxLayout(left_pane)
        left.setContentsMargins(0, 0, 4, 0)
        left.setSpacing(8)
        self.preview = SurfaceEditorViewport(
            left_pane,
            palette=self._pal,
            lang=self._lang,
            compact_toolbar=True,
            show_ground_toggle=False,
            default_view_mode="3d",
            trailing_toolbar_widgets=[self.fullscreen_btn],
        )
        self.preview.setMinimumSize(460, 380)
        left.addWidget(self.preview, 1)
        self.stats_card = QFrame(left_pane)
        self.stats_card.setObjectName("InfoCard")
        sl = QVBoxLayout(self.stats_card)
        sl.setContentsMargins(10, 7, 10, 7)
        self.lbl_stats = QLabel(self.stats_card)
        self.lbl_stats.setObjectName("MutedLabel")
        self.lbl_stats.setWordWrap(True)
        sl.addWidget(self.lbl_stats)
        left.addWidget(self.stats_card)
        self.lbl_banner = QLabel(left_pane)
        self.lbl_banner.setWordWrap(True)
        self.lbl_banner.setVisible(False)
        left.addWidget(self.lbl_banner)
        split.addWidget(left_pane)

        # Right pane: scrollable import & feed parameter form
        right_scroll = QScrollArea(split)
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.Shape.NoFrame)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right_scroll.viewport().setObjectName("TransparentBox")
        right_scroll.setMinimumWidth(420)
        card = QFrame(right_scroll)
        card.setObjectName("InfoCard")
        form = QFormLayout(card)
        form.setContentsMargins(12, 10, 12, 10)
        form.setSpacing(8)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        right_scroll.setWidget(card)
        split.addWidget(right_scroll)
        split.setStretchFactor(0, 6)
        split.setStretchFactor(1, 4)
        split.setSizes([660, 480])
        self._label_defs: list[tuple[QLabel, str, str]] = []

        def row(en: str, ru: str, widget: QWidget) -> None:
            lbl = QLabel(self._tr(en, ru), card)
            self._label_defs.append((lbl, en, ru))
            form.addRow(lbl, widget)

        path_row = QHBoxLayout()
        path_row.setContentsMargins(0, 0, 0, 0)
        path_row.setSpacing(6)
        self.ed_path = QLineEdit(card)
        self.ed_path.setMinimumWidth(110)
        self.ed_path.textChanged.connect(self._on_path_changed)
        self.btn_browse = QPushButton(self._tr("Browse…", "Обзор…"), card)
        self.btn_browse.setObjectName("ToolButton")
        self.btn_browse.clicked.connect(self._on_browse)
        path_row.addWidget(self.ed_path, 1)
        path_row.addWidget(self.btn_browse)
        row("Mesh File", "Файл сетки", self._wrap(path_row))
        self.cb_unit = CleanComboBox(card)
        for u in ("mm", "cm", "m", "in"):
            self.cb_unit.addItem(u, u)
        self.cb_unit.currentIndexChanged.connect(self._on_unit_changed)
        row("CAD Unit", "Единица CAD", self.cb_unit)
        freq_row = QHBoxLayout()
        freq_row.setContentsMargins(0, 0, 0, 0)
        freq_row.setSpacing(6)
        self.sp_freq_mhz = QDoubleSpinBox(card)
        self.sp_freq_mhz.setLocale(QLocale.c())
        self.sp_freq_mhz.setRange(0.1, 300000.0)
        self.sp_freq_mhz.setDecimals(3)
        self.sp_freq_mhz.setValue(float(default_freq_hz) / 1e6)
        self.sp_freq_mhz.valueChanged.connect(self._on_freq_edited)
        self.btn_auto_freq = QPushButton(self._tr("Auto", "Авто"), card)
        self.btn_auto_freq.setObjectName("ToolButton")
        self.btn_auto_freq.clicked.connect(self._on_auto_freq)
        freq_row.addWidget(self.sp_freq_mhz, 1)
        freq_row.addWidget(self.btn_auto_freq)
        row("Frequency [MHz]", "Частота [МГц]", self._wrap(freq_row))
        self.sp_zref = QDoubleSpinBox(card)
        self.sp_zref.setLocale(QLocale.c())
        self.sp_zref.setRange(1.0, 10000.0)
        self.sp_zref.setDecimals(3)
        self.sp_zref.setValue(float(default_zref_ohm))
        self.sp_zref.valueChanged.connect(lambda *_: self.refresh_inspection())
        row("Reference Z0 [Ω]", "Опорное Z0 [Ом]", self.sp_zref)
        self.ed_name = QLineEdit(card)
        self.ed_name.textChanged.connect(self._on_name_changed)
        row("Project Name", "Имя проекта", self.ed_name)
        self.cb_feed_mode = CleanComboBox(card)
        self.cb_feed_mode.addItem(
            self._tr("Nearest XYZ Coordinates", "Ближайшие координаты XYZ"), "xyz")
        self.cb_feed_mode.addItem(
            self._tr("Two-Group Bridge (.obj)", "Мост двух групп (.obj)"), "bridge")
        self.cb_feed_mode.addItem(self._tr("Direct RWG Edge Index", "Индекс ребра RWG"), "edge")
        self.cb_feed_mode.currentIndexChanged.connect(self._on_feed_mode_changed)
        row("Feed Method", "Метод питания", self.cb_feed_mode)
        # Feed sub-panels
        self.xyz_panel = QWidget(card)
        xl = QGridLayout(self.xyz_panel)
        xl.setContentsMargins(0, 0, 0, 0)
        xl.setHorizontalSpacing(6)
        xl.setVerticalSpacing(5)
        self.sp_x = self._xyz_spin(self.xyz_panel, "X ")
        self.sp_y = self._xyz_spin(self.xyz_panel, "Y ")
        self.sp_z = self._xyz_spin(self.xyz_panel, "Z ")
        self.btn_center_xyz = QPushButton(self._tr("Center", "Центр"), self.xyz_panel)
        self.btn_center_xyz.setObjectName("ToolButton")
        self.btn_center_xyz.clicked.connect(self._on_center_xyz)
        xl.addWidget(self.sp_x, 0, 0)
        xl.addWidget(self.sp_y, 0, 1)
        xl.addWidget(self.sp_z, 1, 0)
        xl.addWidget(self.btn_center_xyz, 1, 1)
        xl.setColumnStretch(0, 1)
        xl.setColumnStretch(1, 1)
        form.addRow("", self.xyz_panel)
        self.bridge_panel = QWidget(card)
        bl = QHBoxLayout(self.bridge_panel)
        bl.setContentsMargins(0, 0, 0, 0)
        self.cb_group_a = CleanComboBox(card)
        self.cb_group_b = CleanComboBox(card)
        self.cb_group_a.currentIndexChanged.connect(lambda *_: self.refresh_inspection())
        self.cb_group_b.currentIndexChanged.connect(lambda *_: self.refresh_inspection())
        bl.addWidget(self.cb_group_a)
        bl.addWidget(self.cb_group_b)
        form.addRow("", self.bridge_panel)
        self.edge_panel = QWidget(card)
        el = QHBoxLayout(self.edge_panel)
        el.setContentsMargins(0, 0, 0, 0)
        self.sp_edge_idx = QSpinBox(card)
        self.sp_edge_idx.setRange(0, 0)
        self.sp_edge_idx.valueChanged.connect(lambda *_: self.refresh_inspection())
        el.addWidget(self.sp_edge_idx)
        form.addRow("", self.edge_panel)
        self._on_feed_mode_changed()
        self.sp_voltage = QDoubleSpinBox(card)
        self.sp_voltage.setLocale(QLocale.c())
        self.sp_voltage.setRange(0.0, 1e6)
        self.sp_voltage.setDecimals(4)
        self.sp_voltage.setValue(1.0)
        self.sp_voltage.valueChanged.connect(lambda *_: self.refresh_inspection())
        row("Excitation Voltage [V]", "Напряжение возбуждения [В]", self.sp_voltage)
        self.sp_phase = QDoubleSpinBox(card)
        self.sp_phase.setLocale(QLocale.c())
        self.sp_phase.setRange(-360.0, 360.0)
        self.sp_phase.setDecimals(3)
        self.sp_phase.setValue(0.0)
        self.sp_phase.valueChanged.connect(lambda *_: self.refresh_inspection())
        row("Phase [°]", "Фаза [°]", self.sp_phase)
        self.lbl_feed_status = QLabel(self._tr("No feed resolved.", "Питание не определено."), card)
        self.lbl_feed_status.setWordWrap(True)
        self.lbl_feed_status.setMinimumWidth(140)
        self.lbl_feed_status.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        self.lbl_feed_status.setObjectName("MutedLabel")
        row("Resolved Feed", "Определённое питание", self.lbl_feed_status)
        # Bottom bar
        bar = QHBoxLayout()
        self.btn_cancel = QPushButton(self._tr("Cancel", "Отмена"), self)
        self.btn_cancel.setObjectName("ToolButton")
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_import = QPushButton(self._tr("Import Mesh", "Импортировать сетку"), self)
        self.btn_import.setObjectName("PrimaryButton")
        self.btn_import.setEnabled(False)
        self.btn_import.clicked.connect(self._on_import)
        bar.addStretch(1)
        bar.addWidget(self.btn_cancel)
        bar.addWidget(self.btn_import)
        root.addLayout(bar)

    @staticmethod
    def _wrap(layout: QHBoxLayout) -> QWidget:
        w = QWidget()
        w.setLayout(layout)
        return w

    def _xyz_spin(self, parent: QWidget, prefix: str = "") -> QDoubleSpinBox:
        s = QDoubleSpinBox(parent)
        s.setLocale(QLocale.c())
        s.setRange(-1000.0, 1000.0)
        s.setDecimals(5)
        s.setSingleStep(0.001)
        if prefix:
            s.setPrefix(prefix)
        s.setSuffix(" m")
        s.setMinimumWidth(96)
        s.setValue(0.0)
        s.valueChanged.connect(lambda *_: self.refresh_inspection())
        return s

    # -- actions ---------------------------------------------------------
    def _sync_preview(self) -> None:
        if self.mesh_data is None or len(self.mesh_data.triangles) == 0:
            self.preview.set_surface_mesh(
                None,
                None,
                ground_mode="free",
                info_text="",
                error_text=self._error
                or self._tr(
                    "Choose a .stl or .obj CAD mesh to preview in 3D",
                    "Выберите CAD-файл .stl или .obj для 3D-предпросмотра",
                ),
            )
            return

        verts = np.asarray(self.mesh_data.vertices_m, dtype=np.float64)
        tris = np.asarray(self.mesh_data.triangles, dtype=np.int64)
        span_mm = (verts.max(axis=0) - verts.min(axis=0)) * 1000.0
        n_t = int(len(tris))
        if self.report is not None:
            n_e = int(self.report.n_rwg_edges)
            n_f = len(self.resolved_feeds)
            info = (
                f"{n_t} {'треуг.' if self._lang == 'ru' else 'tri'} · "
                f"{n_e} RWG · "
                f"{n_f} {'порт' if self._lang == 'ru' else 'feed'} · "
                f"{span_mm[0]:.1f}×{span_mm[1]:.1f}×{span_mm[2]:.1f} "
                f"{'мм' if self._lang == 'ru' else 'mm'}"
            )
        else:
            info = (
                f"{n_t} {'треуг.' if self._lang == 'ru' else 'tri'} · "
                f"{len(verts)} {'верш.' if self._lang == 'ru' else 'vtx'} · "
                f"{span_mm[0]:.1f}×{span_mm[1]:.1f}×{span_mm[2]:.1f} "
                f"{'мм' if self._lang == 'ru' else 'mm'}"
            )

        feeds_complex: list[tuple[int, complex]] = []
        for f in self.resolved_feeds:
            ph = math.radians(float(f["phase_deg"]))
            mag = float(f["voltage_v"])
            feeds_complex.append(
                (int(f["edge_idx"]), complex(mag * math.cos(ph), mag * math.sin(ph)))
            )

        self.preview.set_surface_mesh(
            verts,
            tris,
            self.edges,
            feeds_complex,
            ground_mode="free",
            info_text=info,
            error_text="",
        )

    def _on_path_changed(self, text: str) -> None:
        if text.strip():
            self.load_file(text)
        else:
            self.mesh_data = None
            self.edges = []
            self.report = None
            self.resolved_feeds = []
            self._error = None
            self._loaded_path = ""
            self._sync_preview()
            self.refresh_inspection()

    def _on_name_changed(self, *_args: Any) -> None:
        self._name_edited = True

    def _on_browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, self._tr("Select Mesh File", "Выберите файл сетки"),
            str(Path(self.ed_path.text()).parent) if self.ed_path.text() else "",
            "Mesh files (*.stl *.obj)",
        )
        if path:
            self.ed_path.setText(path)

    def _on_feed_mode_changed(self, *_args: Any) -> None:
        mode = str(self.cb_feed_mode.currentData() or "xyz")
        self.xyz_panel.setVisible(mode == "xyz")
        self.bridge_panel.setVisible(mode == "bridge")
        self.edge_panel.setVisible(mode == "edge")
        self.refresh_inspection()

    def _on_center_xyz(self) -> None:
        if self.mesh_data is not None and len(self.mesh_data.vertices_m):
            c = np.asarray(self.mesh_data.vertices_m, dtype=float).mean(axis=0)
            for spin, val in ((self.sp_x, c[0]), (self.sp_y, c[1]), (self.sp_z, c[2])):
                spin.blockSignals(True)
                spin.setValue(float(val))
                spin.blockSignals(False)
        self.refresh_inspection()

    def _on_freq_edited(self, *_args: Any) -> None:
        self._info_note = None
        self.refresh_inspection()

    def _on_auto_freq(self) -> None:
        if self.mesh_data is None:
            return
        suggested = _suggest_mesh_freq_hz(
            self.ed_path.text().strip(),
            self.mesh_data.vertices_m,
            self.mesh_data.triangles,
        )
        if suggested is not None:
            self.sp_freq_mhz.blockSignals(True)
            self.sp_freq_mhz.setValue(suggested / 1e6)
            self.sp_freq_mhz.blockSignals(False)
            self._info_note = self._tr(
                f"Auto-matched frequency to {suggested / 1e6:.3f} MHz for CAD mesh size.",
                f"Частота подобрана автоматически: {suggested / 1e6:.3f} МГц под размер сетки.",
            )
            self.refresh_inspection()

    def _on_unit_changed(self, *_args: Any) -> None:
        path = self.ed_path.text().strip()
        if path:
            self.load_file(path)
        else:
            self.refresh_inspection()

    def _snap_xyz_to_nearest_edge(self, mesh: CadMeshData, edges: list[Any]) -> None:
        if not len(mesh.vertices_m):
            return
        c = np.asarray(mesh.vertices_m, dtype=float).mean(axis=0)
        target = c
        if edges:
            mids = np.array(
                [
                    0.5 * (mesh.vertices_m[int(e.u)] + mesh.vertices_m[int(e.v)])
                    for e in edges
                ],
                dtype=np.float64,
            )
            best = int(np.argmin(np.linalg.norm(mids - c[None, :], axis=1)))
            target = mids[best]
        for spin, val in ((self.sp_x, target[0]), (self.sp_y, target[1]), (self.sp_z, target[2])):
            spin.blockSignals(True)
            spin.setValue(float(val))
            spin.blockSignals(False)

    def load_file(self, path: str | Path) -> bool:
        self._info_note = None
        try:
            mesh = load_cad_mesh(path, unit=str(self.cb_unit.currentData() or "mm"))
        except (MeshValidationError, OSError) as exc:
            self.mesh_data = None
            self.edges = []
            self.report = None
            self.resolved_feeds = []
            self._error = str(exc)
            self._loaded_path = ""
            self._sync_preview()
            self._update_stats()
            self._update_banner()
            self._update_feed_status()
            self.btn_import.setEnabled(False)
            return False
        new_file = str(path) != self._loaded_path
        self._loaded_path = str(path)
        self.mesh_data = mesh
        if not self._name_edited:
            self.ed_name.blockSignals(True)
            self.ed_name.setText(Path(str(path)).stem)
            self.ed_name.blockSignals(False)
        self._populate_groups()

        # Auto-adjust frequency when inherited workbench frequency violates RWG electrical
        # bounds (e.g. opening a GHz microwave STL while a 14.15 MHz HF dipole is active)
        # or when the filename carries an explicit valid frequency hint.
        cur_freq = float(self.sp_freq_mhz.value()) * 1e6
        min_e, max_e, _ext = _mesh_edge_bounds(mesh.vertices_m, mesh.triangles)
        hint_freq = _parse_filename_freq_hz(path)
        out_of_band = (
            min_e > 0.0
            and max_e > 0.0
            and (min_e < (C0 / cur_freq) / 2000.0 or max_e > (C0 / cur_freq) / 2.0)
        )
        if out_of_band or (
            hint_freq is not None
            and abs(hint_freq - cur_freq) / max(cur_freq, 1.0) > 0.01
        ):
            suggested = _suggest_mesh_freq_hz(path, mesh.vertices_m, mesh.triangles)
            if suggested is not None:
                prev_mhz = cur_freq / 1e6
                self.sp_freq_mhz.blockSignals(True)
                self.sp_freq_mhz.setValue(suggested / 1e6)
                self.sp_freq_mhz.blockSignals(False)
                self._info_note = self._tr(
                    f"Auto-set frequency to {suggested / 1e6:.3f} MHz to match CAD mesh "
                    f"(was {prev_mhz:.3f} MHz).",
                    f"Частота автоматически установлена {suggested / 1e6:.3f} МГц под сетку "
                    f"(было {prev_mhz:.3f} МГц).",
                )

        # Auto-select Two-Group Bridge feed when an .obj has >=2 named groups with a valid seam
        edges_tmp: list[Any] = []
        try:
            edges_tmp, _rep_tmp = validate_rwg_mesh(
                mesh.vertices_m,
                mesh.triangles,
                freq_hz=float(self.sp_freq_mhz.value()) * 1e6,
            )
        except MeshValidationError:
            edges_tmp = []

        use_bridge = False
        if len(mesh.groups or {}) >= 2 and edges_tmp:
            ga = str(self.cb_group_a.currentData() or "")
            gb = str(self.cb_group_b.currentData() or "")
            if ga and gb and ga != gb:
                with contextlib.suppress(MeshValidationError):
                    if find_bridge_feed_edges(mesh.triangles, edges_tmp, mesh.groups, ga, gb):
                        use_bridge = True

        target_mode = "bridge" if use_bridge else (
            "xyz" if str(self.cb_feed_mode.currentData() or "xyz") == "bridge" else None
        )
        if target_mode is not None:
            idx = self.cb_feed_mode.findData(target_mode)
            if idx >= 0:
                self.cb_feed_mode.blockSignals(True)
                self.cb_feed_mode.setCurrentIndex(idx)
                self.cb_feed_mode.blockSignals(False)
                self.xyz_panel.setVisible(target_mode == "xyz")
                self.bridge_panel.setVisible(target_mode == "bridge")
                self.edge_panel.setVisible(target_mode == "edge")

        self._snap_xyz_to_nearest_edge(mesh, edges_tmp)
        ok = self.refresh_inspection()
        if new_file:
            self.preview.reset_all_views()
        return ok

    def _populate_groups(self) -> None:
        groups = sorted((self.mesh_data.groups or {}).keys()) if self.mesh_data else []
        for cb in (self.cb_group_a, self.cb_group_b):
            cb.blockSignals(True)
            cb.clear()
            for g in groups:
                cb.addItem(g, g)
            cb.blockSignals(False)
        if groups:
            if self.cb_group_a.count():
                self.cb_group_a.setCurrentIndex(0)
            if self.cb_group_b.count() > 1:
                self.cb_group_b.setCurrentIndex(1)

    def refresh_inspection(self) -> bool:
        if self.mesh_data is None:
            self.resolved_feeds = []
            self._sync_preview()
            self._update_stats()
            self._update_banner()
            if hasattr(self, "lbl_feed_status"):
                self.lbl_feed_status.setText(
                    self._tr("No mesh loaded.", "Сетка не загружена."))
            if hasattr(self, "btn_import"):
                self.btn_import.setEnabled(False)
            return False
        try:
            freq_hz = float(self.sp_freq_mhz.value()) * 1e6
            self.edges, self.report = validate_rwg_mesh(
                self.mesh_data.vertices_m, self.mesh_data.triangles, freq_hz=freq_hz)
            self._error = None
            self.sp_edge_idx.blockSignals(True)
            self.sp_edge_idx.setRange(0, max(0, len(self.edges) - 1))
            self.sp_edge_idx.blockSignals(False)
            self.resolved_feeds = self._resolve_feeds()
        except MeshValidationError as exc:
            self.edges = []
            self.report = None
            self.resolved_feeds = []
            self._error = str(exc)
        except Exception as exc:  # noqa: BLE001 - surface as validation error
            self._error = str(exc)
        self._sync_preview()
        self._update_stats()
        self._update_banner()
        self._update_feed_status()
        self.btn_import.setEnabled(bool(self.report is not None and self.resolved_feeds))
        return bool(self.report is not None and self.resolved_feeds)

    def _resolve_feeds(self) -> list[dict[str, Any]]:
        mode = str(self.cb_feed_mode.currentData() or "xyz")
        feeds: list[dict[str, Any]] = []
        if mode == "xyz":
            idx, dist = find_feed_edge_nearest_xyz(
                self.mesh_data.vertices_m, self.edges,
                (self.sp_x.value(), self.sp_y.value(), self.sp_z.value()))
            feeds.append(self._feed_dict(idx, dist))
        elif mode == "bridge":
            ga = str(self.cb_group_a.currentData() or "")
            gb = str(self.cb_group_b.currentData() or "")
            for idx in find_bridge_feed_edges(
                    self.mesh_data.triangles, self.edges, self.mesh_data.groups, ga, gb):
                feeds.append(self._feed_dict(idx))
        else:
            idx = int(self.sp_edge_idx.value())
            if not (0 <= idx < len(self.edges)):
                raise MeshValidationError(f"feed edge index {idx} out of range")
            feeds.append(self._feed_dict(idx))
        return feeds

    def _feed_dict(self, idx: int, dist: float | None = None) -> dict[str, Any]:
        e = self.edges[idx]
        mid = 0.5 * (np.asarray(self.mesh_data.vertices_m[int(e.u)], dtype=float)
                     + np.asarray(self.mesh_data.vertices_m[int(e.v)], dtype=float))
        d = float(dist) if dist is not None else float(np.linalg.norm(mid - np.array(
            [self.sp_x.value(), self.sp_y.value(), self.sp_z.value()]))) if str(
            self.cb_feed_mode.currentData() or "xyz") == "xyz" else float(e.length)
        return {"edge_idx": int(idx), "voltage_v": float(self.sp_voltage.value()),
                "phase_deg": float(self.sp_phase.value()),
                "midpoint_m": [float(x) for x in mid],
                "midpoint_mm": [float(x * 1000.0) for x in mid],
                "distance_m": d, "length_m": float(e.length),
                "length_mm": float(e.length * 1000.0), "u": int(e.u), "v": int(e.v)}

    def _update_stats(self) -> None:
        if self.report is None:
            if self.mesh_data is not None:
                n_t = int(len(self.mesh_data.triangles))
                n_v = int(len(self.mesh_data.vertices_m))
                self.lbl_stats.setText(
                    f"{self._tr('Triangles', 'Треугольники')}: {n_t}  ·  "
                    f"{self._tr('Vertices', 'Вершины')}: {n_v}  ·  "
                    f"{self._tr('RWG validation failed', 'Ошибка проверки RWG')}"
                )
            else:
                self.lbl_stats.setText(self._tr("No mesh loaded.", "Сетка не загружена."))
            return
        r = self.report
        bbox = (f"[{r.bbox_min_m[0]*1000:.3f}, {r.bbox_min_m[1]*1000:.3f}, "
                f"{r.bbox_min_m[2]*1000:.3f}] .. "
                f"[{r.bbox_max_m[0]*1000:.3f}, {r.bbox_max_m[1]*1000:.3f}, "
                f"{r.bbox_max_m[2]*1000:.3f}]")
        self.lbl_stats.setText(
            f"{self._tr('Triangles', 'Треугольники')}: {r.n_triangles}  ·  "
            f"{self._tr('Vertices', 'Вершины')}: {r.n_vertices}  ·  "
            f"{self._tr('RWG Interior Edges', 'Внутренние рёбра RWG')}: {r.n_rwg_edges}  ·  "
            f"{self._tr('Bounding Box [mm]', 'Ограничивающий параллелепипед [мм]')}: {bbox}  ·  "
            f"{self._tr('Est. FP64 Matrix [MB]', 'Оценка FP64 матрицы [МБ]')}: {r.matrix_mb:.2f}")

    def _update_banner(self) -> None:
        if self._error:
            self.lbl_banner.setText(self._error)
            self.lbl_banner.setStyleSheet(f"color: {self._pal.get('err_color', '#FF5A52')};")
            self.lbl_banner.setVisible(True)
        elif self.report and self.report.warnings:
            msgs = list(self.report.warnings)
            if self._info_note:
                msgs.insert(0, self._info_note)
            self.lbl_banner.setText(" ".join(msgs))
            self.lbl_banner.setStyleSheet(f"color: {self._pal.get('warn_fg', '#FFD60A')};")
            self.lbl_banner.setVisible(True)
        elif self._info_note:
            self.lbl_banner.setText(self._info_note)
            self.lbl_banner.setStyleSheet(f"color: {self._pal.get('accent', '#2E8BFF')};")
            self.lbl_banner.setVisible(True)
        else:
            self.lbl_banner.setVisible(False)

    def _update_feed_status(self) -> None:
        if self._error:
            self.lbl_feed_status.setText(self._error)
            return
        if not self.resolved_feeds:
            self.lbl_feed_status.setText(self._tr("No feed resolved.", "Питание не определено."))
            return
        if len(self.resolved_feeds) > 3:
            idxs = ", ".join(str(f["edge_idx"]) for f in self.resolved_feeds[:4])
            cx = sum(f["midpoint_mm"][0] for f in self.resolved_feeds) / len(self.resolved_feeds)
            cy = sum(f["midpoint_mm"][1] for f in self.resolved_feeds) / len(self.resolved_feeds)
            cz = sum(f["midpoint_mm"][2] for f in self.resolved_feeds) / len(self.resolved_feeds)
            cx = 0.0 if abs(cx) < 1e-9 else cx
            cy = 0.0 if abs(cy) < 1e-9 else cy
            cz = 0.0 if abs(cz) < 1e-9 else cz
            tot_len = sum(f["length_mm"] for f in self.resolved_feeds)
            if self._lang == "ru":
                self.lbl_feed_status.setText(
                    f"{len(self.resolved_feeds)} рёбер ({idxs}, …) · "
                    f"центр [{cx:.3f}, {cy:.3f}, {cz:.3f}] мм · длина {tot_len:.2f} мм"
                )
            else:
                self.lbl_feed_status.setText(
                    f"{len(self.resolved_feeds)} edges ({idxs}, …) · "
                    f"centroid [{cx:.3f}, {cy:.3f}, {cz:.3f}] mm · total len {tot_len:.2f} mm"
                )
            return
        parts = []
        for f in self.resolved_feeds:
            mx = 0.0 if abs(f["midpoint_mm"][0]) < 1e-9 else f["midpoint_mm"][0]
            my = 0.0 if abs(f["midpoint_mm"][1]) < 1e-9 else f["midpoint_mm"][1]
            mz = 0.0 if abs(f["midpoint_mm"][2]) < 1e-9 else f["midpoint_mm"][2]
            if self._lang == "ru":
                parts.append(
                    f"ребро {f['edge_idx']} @ [{mx:.3f}, {my:.3f}, {mz:.3f}] мм, "
                    f"длина {f['length_mm']:.3f} мм, расст. {f['distance_m']*1000:.3f} мм"
                )
            else:
                parts.append(
                    f"edge {f['edge_idx']} @ [{mx:.3f}, {my:.3f}, {mz:.3f}] mm, "
                    f"len {f['length_mm']:.3f} mm, dist {f['distance_m']*1000:.3f} mm"
                )
        self.lbl_feed_status.setText("; ".join(parts))

    def build_document(self) -> AntennaDocument:
        if self.mesh_data is None or not self.resolved_feeds:
            raise MeshValidationError("no validated mesh with resolved feed edges")
        feeds = [{"edge_idx": f["edge_idx"], "voltage_v": f["voltage_v"],
                  "phase_deg": f["phase_deg"]} for f in self.resolved_feeds]
        doc = build_imported_mesh_document(
            self.mesh_data, freq_hz=float(self.sp_freq_mhz.value()) * 1e6,
            feeds=feeds, name=self.ed_name.text().strip() or Path(self.ed_path.text()).stem
            or "imported-mesh", zref_ohm=float(self.sp_zref.value()))
        self.result_document = doc
        self.result_cli_args = self._cli_args()
        return doc

    def _cli_args(self) -> list[str]:
        path = self.ed_path.text().strip()
        name = self.ed_name.text().strip() or Path(path).stem or "imported-mesh"
        args = ["emfieldbench", "import-mesh", path, f"{name}.emfb.json",
                "--unit", str(self.cb_unit.currentData() or "mm"),
                "--freq", repr(float(self.sp_freq_mhz.value()) * 1e6)]
        mode = str(self.cb_feed_mode.currentData() or "xyz")
        if mode == "xyz":
            args += ["--feed-xyz", repr(self.sp_x.value()), repr(self.sp_y.value()),
                     repr(self.sp_z.value())]
        elif mode == "bridge":
            args += ["--bridge-groups", str(self.cb_group_a.currentData() or ""),
                     str(self.cb_group_b.currentData() or "")]
        else:
            args += ["--feed-edge", str(int(self.sp_edge_idx.value()))]
        args += ["--zref", repr(float(self.sp_zref.value())), "--name", name]
        return args

    def _on_import(self) -> None:
        try:
            self.build_document()
        except Exception:  # noqa: BLE001
            self.btn_import.setEnabled(False)
            return
        self.accept()
