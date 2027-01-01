"""Unified Add / Build Antenna Element wizard (single gate, live 3D/2D preview).

Combines the 4 context-aware basic wire elements (simple wire, attached branch,
parasitic director/reflector, stepped telescoping tube) and all 32 validated
parametric antenna templates into ONE single categorized dropdown — zero raw
JSON, zero duplicate lists.

Layout:
- Left pane: interactive live 3D / XY / XZ / YZ preview canvas showing the new
  element/antenna in real time (and in spatial context next to the existing
  antenna when ``Add to current antenna`` is active).
- Right pane: top ``Add to current antenna`` (default) | ``Create new antenna``
  action switcher, single merged ``Element / Antenna`` selector + ``Defaults``,
  adaptive typed parameter form, and live guard-checked commit.
"""
from __future__ import annotations

import contextlib
import json
from typing import Any

from PySide6.QtCore import QLocale, Qt
from PySide6.QtGui import QColor, QFont, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..formulation.rwg_meshes import (
    SURFACE_DEFAULT_FREQ_MHZ,
    SURFACE_PARAM_SPECS,
    SURFACE_TEMPLATES,
    build_surface_mesh_from_spec,
    default_surface_params,
)
from ..model.builders import C_M_PER_S
from ..model.document import SCHEMA_ID, SurfaceSpec
from ..model.elements import (
    LENGTH_UNIT_TO_M,
    add_attached_wire,
    add_stepped_element,
    add_straight_element,
    add_template_element,
    auto_segment_count,
    suggest_element_defaults,
)
from .build_dialog import TEMPLATE_SPEC_MAP, AntennaBuilderWidget
from .controls import (
    CheckedCategoryComboBox,
    CleanComboBox,
    attach_dialog_fullscreen_button,
    disable_wheel_scroll,
    polish_data_table,
)
from .element_preview import ElementPreviewWidget, feed_points_from_doc_dict
from .i18n import CATALOG
from .theme import DARK_PALETTE, build_qss

BASIC_ELEMENT_KINDS: tuple[str, ...] = (
    "simple",
    "attached",
    "parasitic",
    "stepped",
)

SURFACE_ELEMENT_MAP: dict[str, str] = {
    f"surf_{tpl}": tpl for tpl in SURFACE_TEMPLATES
}
SURFACE_ELEMENT_KEYS: tuple[str, ...] = tuple(SURFACE_ELEMENT_MAP)

UNIFIED_GROUPS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "Basic Wire Elements",
        "Базовые элементы из проводов",
        ("simple", "attached", "parasitic", "stepped"),
    ),
    (
        "3D Solid Surfaces & Patches (RWG)",
        "Сплошные 3D-поверхности и патчи (RWG)",
        SURFACE_ELEMENT_KEYS,
    ),
    (
        "Dipoles, Verticals & Loops",
        "Диполи, вертикалы и рамки",
        (
            "dipole",
            "inverted_v",
            "folded_dipole",
            "ocfd",
            "fan",
            "vertical",
            "gp",
            "inverted_l",
            "jpole",
            "collinear",
            "loop",
            "vquad",
            "triangle",
        ),
    ),
    (
        "Directional Beams & Arrays",
        "Направленные антенны и решётки",
        (
            "yagi",
            "moxon",
            "quad",
            "biquad",
            "corner_reflector",
            "lpda",
            "vbeam",
            "rhombic",
            "phased_array",
            "reflectarray",
        ),
    ),
    (
        "Circular Pol, Helices & 3D Shapes",
        "Круговая поляризация, спирали и 3D",
        (
            "qfh",
            "cloverleaf",
            "circle",
            "ellipse",
            "star",
            "spiral",
            "parabolic",
            "conical",
            "spherical",
        ),
    ),
)

ALL_UNIFIED_KEYS: tuple[str, ...] = tuple(
    k for _, _, keys in UNIFIED_GROUPS for k in keys
)

_TEXTS: dict[str, dict[str, str]] = {
    "en": {
        "title": "Add / Build Antenna Element",
        "act_append": "Add to current antenna",
        "act_replace": "Create new antenna",
        "surf_replace_only_tip": (
            "Solid 3D RWG surfaces create a standalone 3D surface antenna."
        ),
        "kind_lbl": "Element / Antenna",
        "btn_defaults": "Defaults",
        "kind_simple": "Simple Wire (Straight)",
        "kind_attached": "Attached Branch / Radial (Auto-Connect)",
        "kind_parasitic": "Parasitic Director / Reflector",
        "kind_stepped": "Stepped / Telescoping Tube (Auto-Connect)",
        "desc_simple": (
            "Single straight conductor sized automatically from the active "
            "antenna (or design frequency)."
        ),
        "desc_attached": (
            "Conductor attached directly to an existing wire endpoint via an "
            "exact-XYZ junction."
        ),
        "desc_parasitic": (
            "Unfed director or reflector placed parallel to the active "
            "antenna at a suggested boom offset."
        ),
        "desc_stepped": (
            "Multi-diameter telescoping tubing with automatic exact-XYZ "
            "junctions between sections."
        ),
        "unit_lbl": "Unit",
        "len_lbl": "Length",
        "diam_lbl": "Diameter Ø [mm]",
        "orient_lbl": "Orientation",
        "attach_lbl": "Attach to endpoint",
        "pos_lbl": "Position (X, Y, Z)",
        "az_lbl": "Az [°]",
        "el_lbl": "El [°]",
        "sym_chk": "Symmetric (mirror both halves around center)",
        "snap_chk": "Auto-connect nearby endpoints",
        "hdr_sec": "Section",
        "hdr_len": "Length",
        "hdr_diam": "Ø [mm]",
        "hdr_seg": "Seg",
        "btn_add_sec": "+ Section",
        "btn_del_sec": "− Section",
        "tpl_offset_lbl": "Offset [m]",
        "btn_cancel": "Cancel",
        "btn_commit_append": "Add to Antenna",
        "btn_commit_replace": "Create New Antenna",
        "err_no_ep": "Select an existing wire endpoint to attach to.",
        "err_bad": "Check numeric dimensions (all lengths and Ø must be > 0).",
        "err_guard": "Refused by document guards (see Logs tab).",
        "warn_thin": "Warning: thin-wire ratio Δ/a < 8 on one or more wires.",
    },
    "ru": {
        "title": "Построить / добавить элемент антенны",
        "act_append": "Добавить к текущей антенне",
        "act_replace": "Создать новую антенну",
        "surf_replace_only_tip": (
            "Сплошные 3D-поверхности RWG создаются как отдельная 3D-антенна."
        ),
        "kind_lbl": "Элемент / Антенна",
        "btn_defaults": "Сброс",
        "kind_simple": "Простой провод (прямой)",
        "kind_attached": "Ответвление / противовес (автостык)",
        "kind_parasitic": "Пассивный директор / рефлектор",
        "kind_stepped": "Ступенчатая трубка (автостык)",
        "desc_simple": (
            "Одиночный прямой проводник с автоподбором размеров под текущую "
            "антенну (или рабочую частоту)."
        ),
        "desc_attached": (
            "Проводник, присоединённый к концу существующего провода через "
            "точный XYZ-узел."
        ),
        "desc_parasitic": (
            "Пассивный директор или рефлектор параллельно текущей антенне с "
            "рекомендуемым шагом по буму."
        ),
        "desc_stepped": (
            "Телескопическая трубка переменного диаметра с автоматическими "
            "точными XYZ-стыками секций."
        ),
        "unit_lbl": "Единицы",
        "len_lbl": "Длина",
        "diam_lbl": "Диаметр Ø [мм]",
        "orient_lbl": "Ориентация",
        "attach_lbl": "Привязать к концу",
        "pos_lbl": "Позиция (X, Y, Z)",
        "az_lbl": "Азим. [°]",
        "el_lbl": "Угол [°]",
        "sym_chk": "Симметрично (зеркалить обе половины от центра)",
        "snap_chk": "Автосоединение близких концов",
        "hdr_sec": "Секция",
        "hdr_len": "Длина",
        "hdr_diam": "Ø [мм]",
        "hdr_seg": "Сег.",
        "btn_add_sec": "+ Секция",
        "btn_del_sec": "− Секция",
        "tpl_offset_lbl": "Смещение [м]",
        "btn_cancel": "Отмена",
        "btn_commit_append": "Добавить к антенне",
        "btn_commit_replace": "Создать антенну",
        "err_no_ep": "Выберите конец существующего провода для привязки.",
        "err_bad": "Проверьте размеры (все длины и Ø должны быть > 0).",
        "err_guard": "Отклонено валидатором документа (см. вкладку журнала).",
        "warn_thin": "Предупреждение: тонкопроводное отношение Δ/a < 8.",
    },
}


def _seed_doc_dict(freq_hz: float, zref_ohm: float = 50.0) -> dict[str, Any]:
    """Minimal blank document dict for building standalone basic elements."""
    return {
        "schema": SCHEMA_ID,
        "meta": {
            "name": "Custom wire antenna",
            "freq_hz": float(freq_hz),
            "unit_mode": "m",
            "emfieldbench_version": __version__,
        },
        "ground": {"mode": "free", "layers": [], "add_height_m": 0.0,
                   "virtual_ground": False},
        "setup": {"zref_ohm": float(zref_ohm), "fb_rear_sector_deg": 60.0},
        "antennas": [{
            "name": "main",
            "wires": [],
            "sources": [],
            "loads": [],
        }],
        "results": [],
        "optimizer_history": [],
    }


def _bbox_summary(wires: list[dict[str, Any]], lam: float, ru: bool) -> str:
    if not wires:
        return ""
    xs = [float(w[pt]["x"]) for w in wires for pt in ("p1", "p2")]
    ys = [float(w[pt]["y"]) for w in wires for pt in ("p1", "p2")]
    zs = [float(w[pt]["z"]) for w in wires for pt in ("p1", "p2")]
    dx = max(xs) - min(xs)
    dy = max(ys) - min(ys)
    dz = max(zs) - min(zs)
    span = max(dx, dy, dz)
    u = "м" if ru else "m"
    if ru:
        return (
            f"{len(wires)} провод(ов) · {dx:.2f}×{dy:.2f}×{dz:.2f} {u} "
            f"({span / max(lam, 1e-9):.2f} λ)"
        )
    return (
        f"{len(wires)} wire(s) · {dx:.2f}×{dy:.2f}×{dz:.2f} {u} "
        f"({span / max(lam, 1e-9):.2f} λ)"
    )


class AddElementDialog(QDialog):
    """Single merged Add / Build Antenna Element wizard with left-side live
    interactive 3D / 2D preview and top Append / Create New action switcher."""

    def __init__(
        self,
        win,
        *,
        lang: str = "en",
        palette: dict[str, Any] | None = None,
        initial_kind: str = "simple",
        initial_action: str | None = None,
    ) -> None:
        super().__init__(win)
        self._win = win
        self._lang = lang if lang in _TEXTS else "en"
        self._ru = self._lang == "ru"
        self._pal = palette or getattr(win, "_pal", DARK_PALETTE)
        self._tr = _TEXTS[self._lang]
        self._defaults = (
            suggest_element_defaults(win.doc)
            if getattr(win, "doc", None) is not None
            else suggest_element_defaults({})
        )
        self.added_ids: list[int] = []
        self._syncing = False

        has_doc = (
            getattr(win, "doc", None) is not None
            and any(a.wires for a in win.doc.antennas)
        )
        if initial_action in ("append", "replace"):
            self._action = initial_action if (initial_action == "replace" or has_doc) else "replace"
        else:
            self._action = "append" if has_doc else "replace"
        self._preferred_action: str = self._action

        self.setWindowTitle(self._tr["title"])
        ic_col = self._pal.get("text", "#F5F5F7")
        self.fullscreen_btn, self.toggle_fill_screen = attach_dialog_fullscreen_button(
            self,
            parent=win,
            target_w=1100,
            target_h=700,
            color=ic_col,
            ru=self._ru,
        )
        self.setMinimumSize(940, 600)
        self.setStyleSheet(build_qss(self._pal))

        root = QHBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(14)

        # ---- LEFT PANE: Interactive Live 3D / 2D Preview ----
        self.preview_widget = ElementPreviewWidget(
            self, palette=self._pal, lang=self._lang
        )
        self.preview_widget.add_toolbar_widget(self.fullscreen_btn)
        self.preview_widget.setMinimumWidth(420)
        root.addWidget(self.preview_widget, 5)

        # ---- RIGHT PANE: Unified Action + Merged List + Typed Controls ----
        right_w = QWidget(self)
        right_w.setObjectName("RowWrap")
        right_w.setMinimumWidth(460)
        rlay = QVBoxLayout(right_w)
        rlay.setContentsMargins(0, 0, 0, 0)
        rlay.setSpacing(8)
        root.addWidget(right_w, 6)

        # 1. TOP ROW: Action switcher — Add to current antenna (default) | Create new antenna
        act_seg = QFrame(right_w)
        act_seg.setObjectName("SegTrack")
        act_seg.setFixedHeight(32)
        alay = QHBoxLayout(act_seg)
        alay.setContentsMargins(3, 3, 3, 3)
        alay.setSpacing(2)
        self.act_append_btn = QPushButton(self._tr["act_append"], act_seg)
        self.act_append_btn.setObjectName("SegButton")
        self.act_append_btn.setCheckable(True)
        self.act_replace_btn = QPushButton(self._tr["act_replace"], act_seg)
        self.act_replace_btn.setObjectName("SegButton")
        self.act_replace_btn.setCheckable(True)
        alay.addWidget(self.act_append_btn, 1)
        alay.addWidget(self.act_replace_btn, 1)
        rlay.addWidget(act_seg)

        # 2. SECOND ROW: Single merged categorized dropdown (34 unique items) + Defaults
        pick_row = QHBoxLayout()
        pick_row.setSpacing(6)
        pick_row.addWidget(QLabel(self._tr["kind_lbl"]))
        self.kind_combo = CheckedCategoryComboBox(
            min_popup_width=340, palette=self._pal
        )
        self._populate_merged_combo()
        pick_row.addWidget(self.kind_combo, 1)
        self.defaults_btn = QPushButton(self._tr["btn_defaults"], right_w)
        self.defaults_btn.setObjectName("ToolButton")
        self.defaults_btn.setFixedHeight(28)
        self.defaults_btn.clicked.connect(self._reset_active_defaults)
        pick_row.addWidget(self.defaults_btn)
        rlay.addLayout(pick_row)

        # 3. ADAPTIVE PARAMETER STACK (Page 0 = 4 basic wire elements, Page 1 = 30 templates)
        self._param_stack = QStackedWidget(right_w)
        rlay.addWidget(self._param_stack, 1)

        # ---- Page 0: Basic Context-Aware Wire Elements ----
        page_basic = QWidget(self._param_stack)
        page_basic.setObjectName("TabPage")
        blay = QVBoxLayout(page_basic)
        blay.setContentsMargins(0, 0, 0, 0)
        blay.setSpacing(8)

        self.basic_desc_lbl = QLabel("", page_basic)
        self.basic_desc_lbl.setWordWrap(True)
        self.basic_desc_lbl.setObjectName("MutedLabel")
        blay.addWidget(self.basic_desc_lbl)

        b_scroll = QScrollArea(page_basic)
        b_scroll.setWidgetResizable(True)
        b_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        b_scroll.setFrameShape(QFrame.Shape.NoFrame)
        b_host = QWidget()
        b_host.setObjectName("TabPage")
        bh_lay = QVBoxLayout(b_host)
        bh_lay.setContentsMargins(2, 2, 6, 4)
        bh_lay.setSpacing(8)

        self._form = QFormLayout()
        self._form.setSpacing(7)
        self._form.setLabelAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self._form.setFormAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        self._form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow
        )

        # Unit selector row
        self.unit_combo = CleanComboBox()
        for u in ("m", "cm", "mm"):
            self.unit_combo.addItem(u, u)
        u_idx = self.unit_combo.findData(self._defaults["unit"])
        if u_idx >= 0:
            self.unit_combo.setCurrentIndex(u_idx)
        self.unit_combo.setMaximumWidth(84)
        self._form.addRow(self._tr["unit_lbl"], self.unit_combo)

        # Attach endpoint selector (visible for "attached" in append mode)
        self.attach_combo = CleanComboBox()
        self._populate_attach_endpoints()
        self._row_attach = self._add_form_row("attach_lbl", self.attach_combo)

        # Length + Ø [mm]
        ld_w = QWidget()
        ld_w.setObjectName("RowWrap")
        ld_lay = QHBoxLayout(ld_w)
        ld_lay.setContentsMargins(0, 0, 0, 0)
        ld_lay.setSpacing(6)
        self.len_spin = self._spin(1.0, 0.001, 1e5, 3)
        self.len_spin.setMinimumWidth(72)
        self.diam_spin = self._spin(self._defaults["diameter_mm"], 0.05, 500.0, 2)
        self.diam_spin.setMinimumWidth(64)
        ld_lay.addWidget(self.len_spin, 1)
        ld_lay.addWidget(QLabel(self._tr["diam_lbl"]))
        ld_lay.addWidget(self.diam_spin)
        self._len_row_lbl = QLabel(self._tr["len_lbl"])
        self._form.addRow(self._len_row_lbl, ld_w)
        self._row_len_w = ld_w

        # Orientation + Az/El
        or_w = QWidget()
        or_w.setObjectName("RowWrap")
        or_lay = QHBoxLayout(or_w)
        or_lay.setContentsMargins(0, 0, 0, 0)
        or_lay.setSpacing(6)
        self.orient_combo = CleanComboBox()
        for ax in ("Y", "X", "Z", "custom"):
            self.orient_combo.addItem(ax, ax)
        o_idx = self.orient_combo.findData(self._defaults["orientation"])
        if o_idx >= 0:
            self.orient_combo.setCurrentIndex(o_idx)
        self.az_spin = self._spin(0.0, -360.0, 360.0, 1)
        self.az_spin.setMinimumWidth(64)
        self.el_spin = self._spin(0.0, -90.0, 90.0, 1)
        self.el_spin.setMinimumWidth(64)
        or_lay.addWidget(self.orient_combo)
        or_lay.addWidget(QLabel(self._tr["az_lbl"]))
        or_lay.addWidget(self.az_spin)
        or_lay.addWidget(QLabel(self._tr["el_lbl"]))
        or_lay.addWidget(self.el_spin)
        or_lay.addStretch(1)
        self._row_orient = self._add_form_row("orient_lbl", or_w)

        # Position (X, Y, Z) in active unit
        pos_w = QWidget()
        pos_w.setObjectName("RowWrap")
        pos_lay = QHBoxLayout(pos_w)
        pos_lay.setContentsMargins(0, 0, 0, 0)
        pos_lay.setSpacing(5)
        self.pos_x = self._spin(0.0, -1e5, 1e5, 3)
        self.pos_y = self._spin(0.0, -1e5, 1e5, 3)
        self.pos_z = self._spin(0.0, -1e5, 1e5, 3)
        self.st_x = self.pos_x
        for sp in (self.pos_x, self.pos_y, self.pos_z):
            sp.setMinimumWidth(68)
            pos_lay.addWidget(sp, 1)
        self._row_pos = self._add_form_row("pos_lbl", pos_w)

        bh_lay.addLayout(self._form)

        # Stepped tube section panel (visible ONLY when kind == "stepped")
        self._step_box = QWidget(b_host)
        self._step_box.setObjectName("RowWrap")
        slay = QVBoxLayout(self._step_box)
        slay.setContentsMargins(0, 2, 0, 0)
        slay.setSpacing(6)
        self.sym_chk = QCheckBox(self._tr["sym_chk"])
        self.sym_chk.setChecked(True)
        slay.addWidget(self.sym_chk)
        self.sec_table = QTableWidget(0, 4)
        polish_data_table(self.sec_table, row_height=26, alternating=True)
        self.sec_table.setHorizontalHeaderLabels([
            self._tr["hdr_sec"], self._tr["hdr_len"],
            self._tr["hdr_diam"], self._tr["hdr_seg"],
        ])
        self.sec_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.sec_table.setMinimumHeight(148)
        slay.addWidget(self.sec_table, 1)
        sbar = QHBoxLayout()
        b_add_s = QPushButton(self._tr["btn_add_sec"])
        b_add_s.setObjectName("ToolButton")
        b_add_s.setFixedHeight(26)
        b_add_s.clicked.connect(self._add_section_row)
        b_del_s = QPushButton(self._tr["btn_del_sec"])
        b_del_s.setObjectName("ToolButton")
        b_del_s.setFixedHeight(26)
        b_del_s.clicked.connect(self._del_section_row)
        sbar.addWidget(b_add_s)
        sbar.addWidget(b_del_s)
        sbar.addStretch(1)
        slay.addLayout(sbar)
        bh_lay.addWidget(self._step_box, 1)

        self.snap_chk = QCheckBox(self._tr["snap_chk"])
        self.snap_chk.setChecked(True)
        bh_lay.addWidget(self.snap_chk)
        bh_lay.addStretch(1)
        b_scroll.setWidget(b_host)
        blay.addWidget(b_scroll, 1)

        # Basic element summary card
        b_card = QFrame(page_basic)
        b_card.setObjectName("InfoCard")
        b_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        bclay = QHBoxLayout(b_card)
        bclay.setContentsMargins(10, 6, 10, 6)
        self.preview_lbl = QLabel("", b_card)
        self.preview_lbl.setObjectName("HudValue")
        self.preview_lbl.setWordWrap(True)
        bclay.addWidget(self.preview_lbl, 1)
        blay.addWidget(b_card)
        self._param_stack.addWidget(page_basic)

        # ---- Page 1: All 30 Parametric Antenna Templates ----
        page_tpl = QWidget(self._param_stack)
        page_tpl.setObjectName("TabPage")
        tlay = QVBoxLayout(page_tpl)
        tlay.setContentsMargins(0, 0, 0, 0)
        tlay.setSpacing(6)

        self.antenna_builder = AntennaBuilderWidget(
            page_tpl,
            lang=self._lang,
            initial_freq_hz=self._freq_hz(),
            show_template_selector=False,
        )
        # Compatibility alias for BuildAntennaDialog callers/tests
        self.builder = self.antenna_builder
        tlay.addWidget(self.antenna_builder, 1)

        # Compact 2-row placement offset card (visible ONLY in "append" mode)
        self._tpl_place_card = QFrame(page_tpl)
        self._tpl_place_card.setObjectName("InfoCard")
        pv_lay = QVBoxLayout(self._tpl_place_card)
        pv_lay.setContentsMargins(10, 7, 10, 7)
        pv_lay.setSpacing(5)
        play = QHBoxLayout()
        play.setSpacing(6)
        play.addWidget(QLabel(self._tr["tpl_offset_lbl"]))
        self.tpl_off_x = self._spin(0.0, -1e4, 1e4, 3)
        self.tpl_off_y = self._spin(0.0, -1e4, 1e4, 3)
        self.tpl_off_z = self._spin(0.0, -1e4, 1e4, 3)
        for ax, sp in (("X", self.tpl_off_x), ("Y", self.tpl_off_y),
                       ("Z", self.tpl_off_z)):
            play.addWidget(QLabel(ax))
            sp.setMinimumWidth(68)
            play.addWidget(sp, 1)
        pv_lay.addLayout(play)
        self.tpl_snap_chk = QCheckBox(self._tr["snap_chk"])
        self.tpl_snap_chk.setChecked(True)
        pv_lay.addWidget(self.tpl_snap_chk)
        tlay.addWidget(self._tpl_place_card)
        self._param_stack.addWidget(page_tpl)

        # ---- Page 2: Solid 3D Metallic Surfaces & Patch Antennas (RWG) ----
        page_surf = QWidget(self._param_stack)
        page_surf.setObjectName("TabPage")
        sflay = QVBoxLayout(page_surf)
        sflay.setContentsMargins(0, 0, 0, 0)
        sflay.setSpacing(8)
        self._surf_desc_lbl = QLabel(
            CATALOG[self._lang]["s3d_note_surface"], page_surf
        )
        self._surf_desc_lbl.setObjectName("MutedLabel")
        self._surf_desc_lbl.setWordWrap(True)
        sflay.addWidget(self._surf_desc_lbl)

        sf_freq_row = QHBoxLayout()
        sf_freq_row.setSpacing(6)
        sf_freq_row.addWidget(QLabel(CATALOG[self._lang]["lbl_freq"], page_surf))
        self.surf_freq_spin = self._spin(2450.0, 1.0, 100000.0, 3)
        self.surf_freq_spin.setSingleStep(10.0)
        self.surf_freq_spin.setMinimumWidth(120)
        self.surf_freq_spin.valueChanged.connect(
            lambda _v: self._update_live_preview()
        )
        sf_freq_row.addWidget(self.surf_freq_spin)
        sf_freq_row.addStretch(1)
        sflay.addLayout(sf_freq_row)

        sf_card = QFrame(page_surf)
        sf_card.setObjectName("InfoCard")
        self._surf_form = QFormLayout(sf_card)
        self._surf_form.setContentsMargins(12, 10, 12, 10)
        self._surf_form.setSpacing(8)
        self._surf_form.setFormAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        self._surf_form.setLabelAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        sf_scroll = QScrollArea(page_surf)
        sf_scroll.setWidgetResizable(True)
        sf_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        sf_scroll.setFrameShape(QFrame.Shape.NoFrame)
        sf_scroll.setWidget(sf_card)
        sflay.addWidget(sf_scroll, 1)
        self._surf_spins: dict[str, QDoubleSpinBox] = {}
        self._surf_tpl_loaded: str = ""
        self._param_stack.addWidget(page_surf)

        # 4. FOOTER: status/error readout + Cancel + dynamic primary commit
        self.err_lbl = QLabel("", right_w)
        self.err_lbl.setWordWrap(True)
        self.err_lbl.setObjectName("MutedLabel")
        self.err_lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        self.status_lbl = self.err_lbl
        rlay.addWidget(self.err_lbl)

        foot = QHBoxLayout()
        foot.setSpacing(8)
        foot.addStretch(1)
        self.btn_cancel = QPushButton(self._tr["btn_cancel"], right_w)
        self.btn_cancel.setObjectName("ToolButton")
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_add = QPushButton(self._tr["btn_commit_append"], right_w)
        self.btn_add.setObjectName("PrimaryButton")
        self.btn_add.setDefault(True)
        self.btn_add.clicked.connect(self._on_commit)
        self.build_btn = self.btn_add
        foot.addWidget(self.btn_cancel)
        foot.addWidget(self.btn_add)
        rlay.addLayout(foot)

        # Wire signals
        self.act_append_btn.clicked.connect(
            lambda _=False: self.set_action_mode("append"))
        self.act_replace_btn.clicked.connect(
            lambda _=False: self.set_action_mode("replace"))
        self._last_unit = str(self.unit_combo.currentData() or "m")
        self.kind_combo.currentIndexChanged.connect(self._on_kind_changed)
        self.unit_combo.currentIndexChanged.connect(self._on_unit_changed)
        self.orient_combo.currentIndexChanged.connect(self._sync_orient_fields)
        self.attach_combo.currentIndexChanged.connect(
            lambda _i: self._update_live_preview())
        for sp in (self.len_spin, self.diam_spin, self.pos_x, self.pos_y,
                   self.pos_z, self.az_spin, self.el_spin,
                   self.tpl_off_x, self.tpl_off_y, self.tpl_off_z):
            sp.valueChanged.connect(lambda _v: self._update_live_preview())
        self.sym_chk.toggled.connect(lambda _v: self._update_live_preview())
        self.snap_chk.toggled.connect(lambda _v: self._update_live_preview())
        self.tpl_snap_chk.toggled.connect(lambda _v: self._update_live_preview())
        self.sec_table.itemChanged.connect(
            lambda _it: self._update_live_preview())
        self.antenna_builder.preview_changed.connect(self._update_live_preview)

        # Initial selection
        init_key = initial_kind if initial_kind in ALL_UNIFIED_KEYS else "simple"
        self.select_item(init_key)
        self.set_action_mode(self._action)
        self._populate_defaults_for_basic()
        self._sync_ui_for_selection()
        disable_wheel_scroll(self)

    # -- merged dropdown helpers -------------------------------------------

    def _populate_merged_combo(self) -> None:
        model = QStandardItemModel(self.kind_combo)
        hdr_font = QFont()
        hdr_font.setBold(True)
        is_dark = bool(self._pal.get("is_dark", True))
        hdr_fg = QColor("#8E98AC" if is_dark else "#5E687B")
        hdr_bg = QColor("#20242E" if is_dark else "#EEF1F6")

        for grp_en, grp_ru, keys in UNIFIED_GROUPS:
            hdr = QStandardItem(grp_ru if self._ru else grp_en)
            hdr.setFlags(Qt.ItemFlag.NoItemFlags)
            hdr.setData(None, Qt.ItemDataRole.UserRole)
            hdr.setFont(hdr_font)
            hdr.setForeground(hdr_fg)
            hdr.setBackground(hdr_bg)
            model.appendRow(hdr)
            for key in keys:
                if key in BASIC_ELEMENT_KINDS:
                    lbl = self._tr[f"kind_{key}"]
                elif key in SURFACE_ELEMENT_MAP:
                    lbl = CATALOG[self._lang][f"s3d_tpl_{SURFACE_ELEMENT_MAP[key]}"]
                else:
                    spec = TEMPLATE_SPEC_MAP[key]
                    lbl = spec.ru_name if self._ru else spec.en_name
                it = QStandardItem(f"  {lbl}")
                it.setData(key, Qt.ItemDataRole.UserRole)
                model.appendRow(it)

        self.kind_combo.setModel(model)

    def current_key(self) -> str:
        val = self.kind_combo.currentData()
        if isinstance(val, str) and val in ALL_UNIFIED_KEYS:
            return val
        return "simple"

    def select_item(self, key: str) -> bool:
        idx = self.kind_combo.findData(key)
        if idx < 0:
            return False
        self.kind_combo.setCurrentIndex(idx)
        return True

    def is_basic_element(self, key: str | None = None) -> bool:
        k = self.current_key() if key is None else key
        return k in BASIC_ELEMENT_KINDS

    def is_surface_element(self, key: str | None = None) -> bool:
        k = self.current_key() if key is None else key
        return k in SURFACE_ELEMENT_MAP

    def action_mode(self) -> str:
        return self._action

    def set_action_mode(self, action: str, *, user_explicit: bool = True) -> None:
        doc = getattr(self._win, "doc", None)
        has_wire_doc = bool(
            doc is not None and any(a.wires for a in doc.antennas)
        )
        if user_explicit and action in ("append", "replace"):
            self._preferred_action = (
                action if (action == "replace" or has_wire_doc) else "replace"
            )
        can_append = has_wire_doc and not self.is_surface_element()
        norm = "replace" if (action == "replace" or not can_append) else "append"
        self._action = norm
        self.act_append_btn.setEnabled(can_append)
        self.act_append_btn.setToolTip(
            self._tr["surf_replace_only_tip"]
            if (has_wire_doc and self.is_surface_element())
            else ""
        )
        self.act_append_btn.setChecked(norm == "append")
        self.act_replace_btn.setChecked(norm == "replace")
        self.btn_add.setText(
            self._tr["btn_commit_append"]
            if norm == "append"
            else self._tr["btn_commit_replace"]
        )
        self.preview_widget.set_existing_toggle_visible(
            norm == "append" and can_append
        )
        self._sync_ui_for_selection()

    def sync_from_doc(self) -> None:
        """Refresh defaults, endpoints, frequency, and action availability."""
        doc = getattr(self._win, "doc", None)
        has_wires = bool(
            doc is not None and any(a.wires for a in doc.antennas)
        )
        self._defaults = (
            suggest_element_defaults(doc)
            if has_wires
            else suggest_element_defaults({})
        )
        self._populate_attach_endpoints()
        if doc is not None:
            self.antenna_builder.set_frequency_hz(float(doc.meta.freq_hz))
        self._preferred_action = "append" if has_wires else "replace"
        self.set_action_mode(self._preferred_action, user_explicit=False)
        self.err_lbl.setText("")
        self._update_live_preview()

    def apply_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self.setStyleSheet(build_qss(palette))
        self.preview_widget.set_palette(palette)
        self.kind_combo.set_palette(palette)

    # -- widget helpers ----------------------------------------------------

    @staticmethod
    def _spin(val: float, lo: float, hi: float, dec: int) -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setLocale(QLocale.c())
        sp.setRange(lo, hi)
        sp.setDecimals(dec)
        sp.setValue(val)
        return sp

    def _add_form_row(self, lbl_key: str, widget: QWidget):
        lbl = QLabel(self._tr[lbl_key])
        self._form.addRow(lbl, widget)
        return lbl, widget

    def _set_row_visible(self, pair, visible: bool) -> None:
        lbl, w = pair
        lbl.setVisible(visible)
        w.setVisible(visible)

    def _freq_hz(self) -> float:
        doc = getattr(self._win, "doc", None)
        return float(doc.meta.freq_hz) if doc is not None else 14.05e6

    def _unit_mult(self) -> float:
        return LENGTH_UNIT_TO_M[str(self.unit_combo.currentData() or "m")]

    def _populate_attach_endpoints(self) -> None:
        self.attach_combo.blockSignals(True)
        self.attach_combo.clear()
        doc = getattr(self._win, "doc", None)
        if doc is not None:
            for a in doc.antennas:
                for w in a.wires:
                    self.attach_combo.addItem(
                        f"#{w.id} p1 ({w.p1.x:g}, {w.p1.y:g}, {w.p1.z:g})",
                        (w.id, 1),
                    )
                    self.attach_combo.addItem(
                        f"#{w.id} p2 ({w.p2.x:g}, {w.p2.y:g}, {w.p2.z:g})",
                        (w.id, 2),
                    )
        self.attach_combo.blockSignals(False)

    # -- selection & defaults ----------------------------------------------

    def _populate_surface_form(self, tpl: str, *, reset_freq: bool = True) -> None:
        self._syncing = True
        try:
            if reset_freq:
                self.surf_freq_spin.setValue(
                    float(SURFACE_DEFAULT_FREQ_MHZ.get(tpl, 2450.0))
                )
            freq_hz = float(self.surf_freq_spin.value()) * 1e6
            if self._surf_tpl_loaded != tpl:
                while self._surf_form.rowCount() > 0:
                    self._surf_form.removeRow(0)
                self._surf_spins.clear()
                self._surf_tpl_loaded = tpl
                cat = CATALOG[self._lang]
                for key, lbl_key, uk, lo_d, hi_d, dec, step_d, _fn in (
                    SURFACE_PARAM_SPECS[tpl]
                ):
                    sp = self._spin(
                        lo_d, lo_d, hi_d, 0 if uk == "int" else dec
                    )
                    sp.setSingleStep(float(step_d))
                    sp.setMinimumWidth(120)
                    sp.valueChanged.connect(
                        lambda _v: self._update_live_preview()
                    )
                    disable_wheel_scroll(sp)
                    self._surf_form.addRow(QLabel(cat[lbl_key]), sp)
                    self._surf_spins[key] = sp
            defs = default_surface_params(tpl, freq_hz)
            for key, _lk, uk, _lo, _hi, _dec, _st, _fn in SURFACE_PARAM_SPECS[tpl]:
                sp = self._surf_spins.get(key)
                if sp is not None:
                    val = float(defs[key])
                    if uk == "mm":
                        sp.setValue(val * 1e3)
                    elif uk == "int":
                        sp.setValue(float(int(round(val))))
                    else:
                        sp.setValue(val)
        finally:
            self._syncing = False

    def _collect_surface_params(self) -> tuple[str, float, dict[str, float]]:
        tpl = SURFACE_ELEMENT_MAP[self.current_key()]
        freq_hz = float(self.surf_freq_spin.value()) * 1e6
        params: dict[str, float] = {}
        for key, _lk, uk, _lo, _hi, dec, _st, _fn in SURFACE_PARAM_SPECS[tpl]:
            sp = self._surf_spins.get(key)
            if sp is not None:
                v = float(sp.value())
                if uk == "mm":
                    params[key] = round(v * 1e-3, dec + 3)
                elif uk == "int":
                    params[key] = float(int(round(v)))
                else:
                    params[key] = round(v, dec)
        return tpl, freq_hz, params

    def _on_kind_changed(self) -> None:
        key = self.current_key()
        if self._win is not None:
            self._win._last_element_kind = key
        if key in BASIC_ELEMENT_KINDS:
            self._populate_defaults_for_basic()
        elif key in SURFACE_ELEMENT_MAP:
            self._populate_surface_form(SURFACE_ELEMENT_MAP[key], reset_freq=True)
        else:
            self.antenna_builder.set_template(key)
        self._sync_ui_for_selection()

    def _reset_active_defaults(self) -> None:
        if self.is_basic_element():
            self._populate_defaults_for_basic()
            self._update_live_preview()
        elif self.is_surface_element():
            self._populate_surface_form(
                SURFACE_ELEMENT_MAP[self.current_key()], reset_freq=False
            )
            self._update_live_preview()
        else:
            self.antenna_builder.reset_template_defaults()
            self.tpl_off_x.setValue(0.0)
            self.tpl_off_y.setValue(0.0)
            self.tpl_off_z.setValue(0.0)
            self._update_live_preview()

    def _sync_ui_for_selection(self) -> None:
        key = self.current_key()
        is_basic = key in BASIC_ELEMENT_KINDS
        is_surf = key in SURFACE_ELEMENT_MAP
        doc = getattr(self._win, "doc", None)
        has_wire_doc = bool(
            doc is not None and any(a.wires for a in doc.antennas)
        )
        self.act_append_btn.setEnabled(has_wire_doc and not is_surf)
        self.act_append_btn.setToolTip(
            self._tr["surf_replace_only_tip"]
            if (has_wire_doc and is_surf)
            else ""
        )
        # Never overwrite user's preferred action when browsing 3D surfaces:
        # temporarily display Create New on surfaces, restore preferred on wires.
        desired = (
            "replace"
            if (is_surf or not has_wire_doc)
            else self._preferred_action
        )
        self._action = desired
        self.act_append_btn.setChecked(desired == "append")
        self.act_replace_btn.setChecked(desired == "replace")
        self.btn_add.setText(
            self._tr["btn_commit_append"]
            if desired == "append"
            else self._tr["btn_commit_replace"]
        )
        self.preview_widget.set_existing_toggle_visible(
            desired == "append" and has_wire_doc and not is_surf
        )
        is_append = self._action == "append"
        self._param_stack.setCurrentIndex(
            0 if is_basic else (2 if is_surf else 1)
        )

        if is_basic:
            self.basic_desc_lbl.setText(self._tr[f"desc_{key}"])
            show_attach = key == "attached" and is_append and self.attach_combo.count() > 0
            self._set_row_visible(self._row_attach, show_attach)
            show_len = key != "stepped"
            self._len_row_lbl.setVisible(show_len)
            self._row_len_w.setVisible(show_len)
            self._set_row_visible(self._row_orient, True)
            self._set_row_visible(self._row_pos, not show_attach)
            self._step_box.setVisible(key == "stepped")
            self.snap_chk.setVisible(is_append and key != "attached")
            self._sync_orient_fields()
        elif is_surf:
            tpl = SURFACE_ELEMENT_MAP[key]
            if self._surf_tpl_loaded != tpl:
                self._populate_surface_form(tpl, reset_freq=True)
        else:
            if self.antenna_builder.template_key() != key:
                self.antenna_builder.set_template(key)
            self._tpl_place_card.setVisible(is_append)

        self.err_lbl.setText("")
        self._update_live_preview()

    def _populate_defaults_for_basic(self) -> None:
        d = self._defaults
        key = self.current_key()
        if key not in BASIC_ELEMENT_KINDS:
            return
        mult = self._unit_mult()
        self._syncing = True
        try:
            self.diam_spin.setValue(d["diameter_mm"])
            cx, cy, cz = d["center_m"]
            if key == "parasitic":
                self.len_spin.setValue(
                    max(d["director_length_m"] / mult, 0.001))
                self.pos_x.setValue(cx / mult)
                self.pos_y.setValue(cy / mult)
                self.pos_z.setValue(cz / mult)
            elif key == "attached":
                self.len_spin.setValue(max(d["branch_length_m"] / mult, 0.001))
                self.pos_x.setValue(cx / mult)
                self.pos_y.setValue(cy / mult)
                self.pos_z.setValue(cz / mult)
            else:
                self.len_spin.setValue(max(d["length_m"] / mult, 0.001))
                self.pos_x.setValue(cx / mult)
                self.pos_y.setValue(cy / mult)
                self.pos_z.setValue(cz / mult)

            if key == "stepped" and self.sec_table.rowCount() == 0:
                self.sec_table.blockSignals(True)
                for sec in d["stepped_sections"]:
                    length_m = float(sec["length_m"])
                    diam_mm = float(sec["diameter_mm"])
                    seg = int(sec.get(
                        "seg",
                        auto_segment_count(length_m, diam_mm, self._freq_hz()),
                    ))
                    r = self.sec_table.rowCount()
                    self.sec_table.insertRow(r)
                    for c, txt in enumerate((
                        str(r + 1), f"{length_m / mult:.4g}",
                        f"{diam_mm:g}", str(seg),
                    )):
                        it = QTableWidgetItem(txt)
                        if c == 0:
                            it.setFlags(
                                Qt.ItemFlag.ItemIsEnabled
                                | Qt.ItemFlag.ItemIsSelectable
                            )
                        self.sec_table.setItem(r, c, it)
                self.sec_table.blockSignals(False)
        finally:
            self._syncing = False

    def _sync_orient_fields(self) -> None:
        custom = self.orient_combo.currentData() == "custom"
        self.az_spin.setEnabled(custom)
        self.el_spin.setEnabled(custom)
        self._update_live_preview()

    def _on_unit_changed(self) -> None:
        new_u = str(self.unit_combo.currentData() or "m")
        old_mult = LENGTH_UNIT_TO_M[self._last_unit]
        new_mult = LENGTH_UNIT_TO_M[new_u]
        ratio = old_mult / new_mult
        self._last_unit = new_u
        self._syncing = True
        try:
            for sp in (self.len_spin, self.pos_x, self.pos_y, self.pos_z):
                sp.setValue(sp.value() * ratio)
            self.sec_table.blockSignals(True)
            for r in range(self.sec_table.rowCount()):
                it = self.sec_table.item(r, 1)
                if it is not None:
                    with contextlib.suppress(ValueError):
                        it.setText(f"{float(it.text()) * ratio:.4g}")
            self.sec_table.blockSignals(False)
        finally:
            self._syncing = False
        self._update_live_preview()

    def _add_section_row(self) -> None:
        r = self.sec_table.rowCount()
        mult = self._unit_mult()
        d = self._defaults
        prev_len = (
            float(self.sec_table.item(r - 1, 1).text())
            if r > 0 and self.sec_table.item(r - 1, 1) is not None
            else (d["length_m"] * 0.2 / mult)
        )
        prev_diam = (
            float(self.sec_table.item(r - 1, 2).text())
            if r > 0 and self.sec_table.item(r - 1, 2) is not None
            else d["diameter_mm"]
        )
        self.sec_table.insertRow(r)
        for c, txt in enumerate((
            str(r + 1),
            f"{max(prev_len * 0.85, 0.001):.4g}",
            f"{max(prev_diam * 0.75, 0.5):.3g}",
            "5",
        )):
            it = QTableWidgetItem(txt)
            if c == 0:
                it.setFlags(
                    Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                )
            self.sec_table.setItem(r, c, it)
        self._update_live_preview()

    def _del_section_row(self) -> None:
        if self.sec_table.rowCount() <= 1:
            return
        r = self.sec_table.currentRow()
        self.sec_table.removeRow(r if r >= 0 else self.sec_table.rowCount() - 1)
        for i in range(self.sec_table.rowCount()):
            it = self.sec_table.item(i, 0)
            if it is not None:
                it.setText(str(i + 1))
        self._update_live_preview()

    def _read_sections(self) -> list[dict[str, Any]] | None:
        mult = self._unit_mult()
        out: list[dict[str, Any]] = []
        for r in range(self.sec_table.rowCount()):
            try:
                lm = float(self.sec_table.item(r, 1).text()) * mult
                dm = float(self.sec_table.item(r, 2).text())
                sg = int(float(self.sec_table.item(r, 3).text()))
            except (AttributeError, ValueError):
                return None
            if lm <= 0 or dm <= 0 or sg < 0:
                return None
            out.append({"length_m": lm, "diameter_mm": dm, "seg": sg})
        return out or None

    # -- candidate builder (used by BOTH live preview and commit!) ---------

    def _build_basic_candidate(
        self, *, append: bool
    ) -> tuple[dict[str, Any], list[int], str]:
        """Build candidate ``(doc_dict, new_wire_ids, action_label)`` for any
        of the 4 basic wire elements in either append or create-new mode."""
        key = self.current_key()
        mult = self._unit_mult()
        center_m = (
            float(self.pos_x.value()) * mult,
            float(self.pos_y.value()) * mult,
            float(self.pos_z.value()) * mult,
        )
        orient = str(self.orient_combo.currentData() or "Y")
        az = float(self.az_spin.value())
        el = float(self.el_spin.value())
        dm = float(self.diam_spin.value())
        tol = (
            self._defaults["snap_tol_m"]
            if (append and self.snap_chk.isChecked())
            else 0.0
        )

        if append and getattr(self._win, "doc", None) is not None:
            dd0 = self._win.doc.to_dict()
        else:
            zref = (
                float(self._win.doc.setup.zref_ohm)
                if getattr(self._win, "doc", None) is not None
                else 50.0
            )
            dd0 = _seed_doc_dict(self._freq_hz(), zref_ohm=zref)

        if key == "stepped":
            secs = self._read_sections()
            if not secs:
                raise ValueError(self._tr["err_bad"])
            new_dd, ids = add_stepped_element(
                dd0,
                secs,
                center_m=center_m,
                orientation=orient,
                az_deg=az,
                el_deg=el,
                symmetric=bool(self.sym_chk.isChecked()),
                auto_connect_tol_m=tol,
            )
            action = f"stepped element ({len(ids)} auto-connected wires)"
        elif key == "attached" and append and getattr(self._win, "doc", None) is not None:
            ep = self.attach_combo.currentData()
            if ep is None:
                raise ValueError(self._tr["err_no_ep"])
            wid_a, end_a = ep
            new_dd, ids = add_attached_wire(
                dd0,
                attach_wire_id=int(wid_a),
                attach_end=int(end_a),
                length_m=float(self.len_spin.value()) * mult,
                diameter_mm=dm,
                orientation=orient,
                az_deg=az,
                el_deg=el,
            )
            action = f"wire {ids[0]} attached to #{wid_a} (exact-XYZ junction)"
        else:
            lm = float(self.len_spin.value()) * mult
            new_dd, ids = add_straight_element(
                dd0,
                length_m=lm,
                diameter_mm=dm,
                center_m=center_m,
                orientation=orient,
                az_deg=az,
                el_deg=el,
                auto_connect_tol_m=tol,
            )
            action = f"element #{ids[0]} ({lm:.4g} m, Ø {dm:g} mm)"

        # When creating a brand-new standalone antenna, attach feed source C0 on first wire
        if not append and ids:
            new_dd["antennas"][0]["sources"] = [{
                "wire": int(ids[0]),
                "pulse": "C0",
                "voltage_v": 1.0,
                "phase_deg": 0.0,
            }]
        return new_dd, list(ids), action

    # -- live left-side 3D/2D preview & text readout -----------------------

    def _update_live_preview(self) -> None:
        if self._syncing:
            return
        doc = getattr(self._win, "doc", None)
        existing_wires: list[dict[str, Any]] = []
        existing_feeds: list[tuple[float, float, float]] = []
        existing_gnd = "free"
        if self._action == "append" and doc is not None:
            dd_ex = doc.to_dict()
            existing_wires = [
                w for a in dd_ex["antennas"] for w in a["wires"]
            ]
            existing_feeds = feed_points_from_doc_dict(dd_ex)
            existing_gnd = str(dd_ex.get("ground", {}).get("mode", "free"))

        key = self.current_key()
        self.err_lbl.setText("")

        if key in BASIC_ELEMENT_KINDS:
            lam = C_M_PER_S / max(self._freq_hz(), 1.0)
            self._update_basic_text_readout(lam)
            try:
                cand_dd, new_ids, _ = self._build_basic_candidate(
                    append=(self._action == "append")
                )
                id_set = set(new_ids)
                new_wires = [
                    w for a in cand_dd["antennas"] for w in a["wires"]
                    if int(w["id"]) in id_set
                ]
                feeds = (
                    existing_feeds
                    if self._action == "append"
                    else feed_points_from_doc_dict(cand_dd)
                )
                info = _bbox_summary(new_wires, lam, self._ru)
                self.preview_widget.update_preview(
                    new_wires=new_wires,
                    existing_wires=existing_wires,
                    feed_points=feeds,
                    ground_mode=existing_gnd if self._action == "append" else "free",
                    info_text=info,
                )
            except Exception as exc:  # noqa: BLE001 — live preview
                self.preview_widget.update_preview(
                    new_wires=[],
                    existing_wires=existing_wires,
                    feed_points=existing_feeds,
                    ground_mode=existing_gnd,
                    error_text=str(exc),
                )
            return

        if key in SURFACE_ELEMENT_MAP:
            try:
                tpl, freq_hz, params = self._collect_surface_params()
                spec = SurfaceSpec(template=tpl, params=params)
                verts, tris, edges, feeds, _meta = build_surface_mesh_from_spec(
                    spec, freq_hz
                )
                # Deduplicate triangle mesh edges for fast live 3D/2D preview
                seen_e: set[tuple[int, int]] = set()
                tri_wires: list[dict[str, Any]] = []
                for t in tris:
                    for a_i, b_i in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                        ek = (int(min(a_i, b_i)), int(max(a_i, b_i)))
                        if ek in seen_e:
                            continue
                        seen_e.add(ek)
                        pa, pb = verts[ek[0]], verts[ek[1]]
                        tri_wires.append({
                            "p1": {"x": float(pa[0]), "y": float(pa[1]), "z": float(pa[2])},
                            "p2": {"x": float(pb[0]), "y": float(pb[1]), "z": float(pb[2])},
                            "radius_mm": 0.5,
                        })
                feed_pts = []
                for e_idx, _v in feeds:
                    e = edges[e_idx]
                    mid = 0.5 * (verts[e.u] + verts[e.v])
                    feed_pts.append((float(mid[0]), float(mid[1]), float(mid[2])))
                span = verts.max(axis=0) - verts.min(axis=0)
                if float(span.max()) < 0.5:
                    sz = (
                        f"{span[0] * 1e3:.1f}×{span[1] * 1e3:.1f}×"
                        f"{span[2] * 1e3:.1f} {'мм' if self._ru else 'mm'}"
                    )
                else:
                    sz = (
                        f"{span[0]:.2f}×{span[1]:.2f}×{span[2]:.2f} "
                        f"{'м' if self._ru else 'm'}"
                    )
                info = (
                    f"{len(tris)} треуг. · {len(edges)} рёбер RWG · {sz}"
                    if self._ru
                    else f"{len(tris)} tri · {len(edges)} RWG edges · {sz}"
                )
                self.preview_widget.update_preview(
                    new_wires=tri_wires,
                    existing_wires=[],
                    feed_points=feed_pts,
                    ground_mode="free",
                    info_text=info,
                )
            except Exception as exc:  # noqa: BLE001 — live preview
                self.preview_widget.update_preview(
                    new_wires=[],
                    existing_wires=[],
                    feed_points=[],
                    ground_mode="free",
                    error_text=str(exc),
                )
            return

        # Template mode (all 32 parametric builders)
        tpl_doc = self.antenna_builder.last_preview_doc()
        tpl_err = self.antenna_builder.last_preview_error()
        if tpl_doc is None:
            self.preview_widget.update_preview(
                new_wires=[],
                existing_wires=existing_wires,
                feed_points=existing_feeds,
                ground_mode=existing_gnd,
                error_text=tpl_err,
            )
            return

        tpl_dd = tpl_doc.to_dict()
        raw_wires = [w for a in tpl_dd["antennas"] for w in a["wires"]]
        lam = C_M_PER_S / max(self.antenna_builder.frequency_hz(), 1.0)
        if self._action == "append":
            ox = float(self.tpl_off_x.value())
            oy = float(self.tpl_off_y.value())
            oz = float(self.tpl_off_z.value())
            shifted = []
            for w in raw_wires:
                w2 = dict(w)
                w2["p1"] = {
                    "x": float(w["p1"]["x"]) + ox,
                    "y": float(w["p1"]["y"]) + oy,
                    "z": float(w["p1"]["z"]) + oz,
                }
                w2["p2"] = {
                    "x": float(w["p2"]["x"]) + ox,
                    "y": float(w["p2"]["y"]) + oy,
                    "z": float(w["p2"]["z"]) + oz,
                }
                shifted.append(w2)
            info = _bbox_summary(shifted, lam, self._ru)
            self.preview_widget.update_preview(
                new_wires=shifted,
                existing_wires=existing_wires,
                feed_points=existing_feeds,
                ground_mode=existing_gnd,
                info_text=info,
            )
        else:
            feeds = feed_points_from_doc_dict(tpl_dd)
            gnd = str(tpl_dd.get("ground", {}).get("mode", "free"))
            info = _bbox_summary(raw_wires, lam, self._ru)
            self.preview_widget.update_preview(
                new_wires=raw_wires,
                existing_wires=[],
                feed_points=feeds,
                ground_mode=gnd,
                info_text=info,
            )

    def _update_basic_text_readout(self, lam: float) -> None:
        key = self.current_key()
        if key == "stepped":
            secs = self._read_sections()
            if not secs:
                self.preview_lbl.setText(self._tr["err_bad"])
                return
            sym = self.sym_chk.isChecked()
            if sym:
                tot = secs[0]["length_m"] + 2.0 * sum(
                    s["length_m"] for s in secs[1:])
                n_w = 1 + 2 * (len(secs) - 1)
            else:
                tot = sum(s["length_m"] for s in secs)
                n_w = len(secs)
            min_ratio = min(
                (s["length_m"] / max(
                    s["seg"] or auto_segment_count(
                        s["length_m"], s["diameter_mm"], self._freq_hz()), 1))
                / (s["diameter_mm"] * 0.5e-3)
                for s in secs
            )
            if min_ratio < 8.0:
                self.err_lbl.setText(self._tr["warn_thin"])
            if self._ru:
                self.preview_lbl.setText(
                    f"Длина: {tot:.4g} м ({tot / lam:.3f} λ) · "
                    f"{n_w} провод(ов) · {max(0, n_w - 1)} автостыков · "
                    f"min Δ/a = {min_ratio:.1f}"
                )
            else:
                self.preview_lbl.setText(
                    f"Total: {tot:.4g} m ({tot / lam:.3f} λ) · "
                    f"{n_w} wires · {max(0, n_w - 1)} auto-junctions · "
                    f"min Δ/a = {min_ratio:.1f}"
                )
            return

        mult = self._unit_mult()
        lm = float(self.len_spin.value()) * mult
        dm = float(self.diam_spin.value())
        r_m = dm * 0.5e-3
        seg = auto_segment_count(lm, dm, self._freq_hz(), force_odd=True)
        ratio = (lm / max(seg, 1)) / max(r_m, 1e-12)
        if ratio < 8.0:
            self.err_lbl.setText(self._tr["warn_thin"])
        if self._ru:
            self.preview_lbl.setText(
                f"Длина: {lm:.4g} м ({lm / lam:.3f} λ) · "
                f"Ø {dm:g} мм · авто {seg} сегм. · Δ/a = {ratio:.1f}"
            )
        else:
            self.preview_lbl.setText(
                f"Length: {lm:.4g} m ({lm / lam:.3f} λ) · "
                f"Ø {dm:g} mm · auto {seg} segs · Δ/a = {ratio:.1f}"
            )

    # -- commit (append OR create new) -------------------------------------

    def _on_commit(self) -> None:
        key = self.current_key()
        if self._win is not None:
            self._win._last_element_kind = key
        append = self._action == "append" and getattr(self._win, "doc", None) is not None

        if key in SURFACE_ELEMENT_MAP:
            try:
                tpl, freq_hz, params = self._collect_surface_params()
            except (ValueError, TypeError) as exc:
                self.err_lbl.setText(str(exc))
                return
            ok = self._win.build_antenna(
                "surface",
                f"{freq_hz:.12g}",
                json.dumps({"kind": tpl, "params": params}, sort_keys=True),
            )
            if ok:
                self.accept()
            else:
                self.err_lbl.setText(self._tr["err_guard"])
            return

        if key not in BASIC_ELEMENT_KINDS:
            try:
                tpl_key, freq_hz, params = self.antenna_builder.collect_build_args()
            except (ValueError, TypeError) as exc:
                self.err_lbl.setText(str(exc))
                return
            if not append:
                ok = self._win.build_antenna(
                    tpl_key, f"{freq_hz:.12g}", json.dumps(params, sort_keys=True)
                )
                if ok:
                    if self._win.doc is not None and self._win.doc.antennas:
                        self.added_ids = [
                            int(w.id) for w in self._win.doc.antennas[0].wires
                        ]
                    self.accept()
                else:
                    self.err_lbl.setText(self._tr["err_guard"])
                return

            dd0 = self._win.doc.to_dict()
            center_m = (
                float(self.tpl_off_x.value()),
                float(self.tpl_off_y.value()),
                float(self.tpl_off_z.value()),
            )
            tol = (
                self._defaults["snap_tol_m"]
                if self.tpl_snap_chk.isChecked()
                else 0.0
            )
            try:
                new_dd, ids = add_template_element(
                    dd0,
                    tpl_key,
                    freq_hz,
                    params,
                    center_m=center_m,
                    auto_connect_tol_m=tol,
                )
            except (ValueError, TypeError) as exc:
                self.err_lbl.setText(str(exc))
                return
            action = f"template {tpl_key} added ({len(ids)} wires)"
            if self._win.apply_candidate(new_dd, action):
                self.added_ids = list(ids)
                self.accept()
            else:
                self.err_lbl.setText(self._tr["err_guard"])
            return

        # Basic wire elements (simple / attached / parasitic / stepped)
        try:
            new_dd, ids, action = self._build_basic_candidate(append=append)
        except (ValueError, TypeError) as exc:
            self.err_lbl.setText(str(exc))
            return

        if append:
            if self._win.apply_candidate(new_dd, f"{action} added"):
                self.added_ids = list(ids)
                self.accept()
            else:
                self.err_lbl.setText(self._tr["err_guard"])
            return

        # Create brand-new standalone project from basic wire element
        try:
            new_doc = self._win._guard_candidate(new_dd)
        except (ValueError, TypeError) as exc:
            self._win.log(f"error: build {key}: {exc}")
            self.err_lbl.setText(str(exc))
            return
        self._win._adopt(
            new_doc,
            None,
            f"emfieldbench check <unsaved> (built {action})",
        )
        self._win._set_last_applied_preset(None)
        self.added_ids = list(ids)
        self.accept()


__all__ = [
    "ALL_UNIFIED_KEYS",
    "BASIC_ELEMENT_KINDS",
    "UNIFIED_GROUPS",
    "AddElementDialog",
]
