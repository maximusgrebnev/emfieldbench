"""Unified Add Antenna Element dialog with context-aware real-world sizing.

Presents a single common element list (simplest first) that dynamically
adapts its fields to the chosen element type and auto-adjusts suggested
lengths, units (m/cm/mm), tube diameters Ø, height, boom offset, and
stepped-tube sections from the elements already present in the antenna.
"""
from __future__ import annotations

import contextlib
from typing import Any

from PySide6.QtCore import QLocale, Qt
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
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..model.builders import C_M_PER_S
from ..model.elements import (
    LENGTH_UNIT_TO_M,
    add_attached_wire,
    add_loop_element,
    add_stepped_element,
    add_straight_element,
    auto_segment_count,
    suggest_element_defaults,
)
from .controls import CleanComboBox, disable_wheel_scroll
from .theme import DARK_PALETTE, build_qss

ELEMENT_KINDS = ("simple", "attached", "parasitic", "stepped", "loop")

_TEXTS: dict[str, dict[str, str]] = {
    "en": {
        "title": "Add Antenna Element",
        "kind_lbl": "Element type",
        "kind_simple": "1. Simple Wire (Straight)",
        "kind_attached": "2. Attached Branch / Radial (Auto-Connect)",
        "kind_parasitic": "3. Parasitic Director / Reflector",
        "kind_stepped": "4. Stepped / Telescoping Tube (Auto-Connect)",
        "kind_loop": "5. Closed Wire Loop (Square / Delta)",
        "unit_lbl": "Unit",
        "len_lbl": "Length",
        "side_lbl": "Side length",
        "diam_lbl": "Diameter Ø [mm]",
        "orient_lbl": "Orientation",
        "plane_lbl": "Loop plane / shape",
        "attach_lbl": "Attach to endpoint",
        "pos_lbl": "Position (X, Y, Z)",
        "az_lbl": "Az [°]",
        "el_lbl": "El [°]",
        "sym_chk": "Symmetric (mirror both halves around center)",
        "snap_chk": "Auto-connect nearby endpoints",
        "hdr_sec": "Section",
        "hdr_len": "Length",
        "hdr_diam": "Ø [mm]",
        "hdr_seg": "Segs (0=auto)",
        "btn_add_sec": "+ Section",
        "btn_del_sec": "− Section",
        "btn_add": "Add Element",
        "btn_cancel": "Cancel",
        "shape_sq": "Square (4 wires)",
        "shape_delta": "Delta (3 wires)",
        "err_bad": "Check numeric fields — lengths & diameters must be > 0.",
        "err_no_doc": "No project loaded.",
        "err_no_ep": "Select an endpoint to attach.",
        "err_guard": "Guard refused element — see transcript log.",
        "warn_thin": "Warning: thick tube vs length (Δ/a < 8) — reduce Ø or increase length",
    },
    "ru": {
        "title": "Добавить элемент антенны",
        "kind_lbl": "Тип элемента",
        "kind_simple": "1. Простой провод (прямой)",
        "kind_attached": "2. Присоединённый луч / противовес (автостык)",
        "kind_parasitic": "3. Пассивный директор / рефлектор",
        "kind_stepped": "4. Ступенчатая / телескопическая трубка (автостык)",
        "kind_loop": "5. Замкнутая рамка (квадрат / дельта)",
        "unit_lbl": "Ед.",
        "len_lbl": "Длина",
        "side_lbl": "Сторона",
        "diam_lbl": "Диаметр Ø [мм]",
        "orient_lbl": "Ось",
        "plane_lbl": "Плоскость / форма",
        "attach_lbl": "Точка присоединения",
        "pos_lbl": "Позиция (X, Y, Z)",
        "az_lbl": "Азимут [°]",
        "el_lbl": "Угол места [°]",
        "sym_chk": "Симметрично от центра",
        "snap_chk": "Автостык близких концов",
        "hdr_sec": "Секция",
        "hdr_len": "Длина",
        "hdr_diam": "Ø [мм]",
        "hdr_seg": "Сегм. (0=авто)",
        "btn_add_sec": "+ Секция",
        "btn_del_sec": "− Секция",
        "btn_add": "Добавить элемент",
        "btn_cancel": "Отмена",
        "shape_sq": "Квадрат (4 провода)",
        "shape_delta": "Дельта (3 провода)",
        "err_bad": "Проверьте поля — длины и диаметры должны быть > 0.",
        "err_no_doc": "Проект не открыт.",
        "err_no_ep": "Выберите точку присоединения.",
        "err_guard": "Валидатор отклонил элемент — подробности в журнале.",
        "warn_thin": "Внимание: слишком большой Ø для этой длины (Δ/a < 8)",
    },
}


class AddElementDialog(QDialog):
    """Unified context-aware real-world element builder."""

    def __init__(
        self,
        win,
        *,
        lang: str = "en",
        palette: dict[str, Any] | None = None,
        initial_kind: str = "simple",
    ) -> None:
        super().__init__(win)
        self._win = win
        self._lang = lang if lang in _TEXTS else "en"
        self._pal = palette or getattr(win, "_pal", DARK_PALETTE)
        self._tr = _TEXTS[self._lang]
        self._defaults = (suggest_element_defaults(win.doc)
                          if win.doc is not None
                          else suggest_element_defaults({}))
        self.added_ids: list[int] = []

        self.setWindowTitle(self._tr["title"])
        self.resize(520, 470)
        self.setStyleSheet(build_qss(self._pal))

        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(8)

        # Common Element Type list (simplest first!) + Unit selector
        top_row = QHBoxLayout()
        top_row.setSpacing(6)
        top_row.addWidget(QLabel(self._tr["kind_lbl"]))
        self.kind_combo = CleanComboBox()
        for k in ELEMENT_KINDS:
            self.kind_combo.addItem(self._tr[f"kind_{k}"], k)
        top_row.addWidget(self.kind_combo, 1)
        top_row.addWidget(QLabel(self._tr["unit_lbl"]))
        self.unit_combo = CleanComboBox()
        for u in ("m", "cm", "mm"):
            self.unit_combo.addItem(u, u)
        u_idx = self.unit_combo.findData(self._defaults["unit"])
        if u_idx >= 0:
            self.unit_combo.setCurrentIndex(u_idx)
        top_row.addWidget(self.unit_combo)
        outer.addLayout(top_row)

        # Adaptive parameters form
        self._form = QFormLayout()
        self._form.setSpacing(6)

        # Attach endpoint selector (visible for "attached")
        self.attach_combo = CleanComboBox()
        self._populate_attach_endpoints()
        self._row_attach = self._add_form_row("attach_lbl", self.attach_combo)

        # Scalar Length + Diameter (visible for simple/attached/parasitic/loop)
        ld_w = QWidget()
        ld_lay = QHBoxLayout(ld_w)
        ld_lay.setContentsMargins(0, 0, 0, 0)
        ld_lay.setSpacing(6)
        self.len_spin = self._spin(1.0, 0.001, 1e5, 3)
        self.diam_spin = self._spin(
            self._defaults["diameter_mm"], 0.05, 500.0, 2)
        ld_lay.addWidget(self.len_spin, 1)
        ld_lay.addWidget(QLabel(self._tr["diam_lbl"]))
        ld_lay.addWidget(self.diam_spin)
        self._len_row_lbl = QLabel(self._tr["len_lbl"])
        self._form.addRow(self._len_row_lbl, ld_w)
        self._row_len_w = ld_w

        # Orientation + Az/El (visible for simple/attached/parasitic/stepped)
        or_w = QWidget()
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
        self.el_spin = self._spin(0.0, -90.0, 90.0, 1)
        or_lay.addWidget(self.orient_combo)
        or_lay.addWidget(QLabel(self._tr["az_lbl"]))
        or_lay.addWidget(self.az_spin)
        or_lay.addWidget(QLabel(self._tr["el_lbl"]))
        or_lay.addWidget(self.el_spin)
        self._row_orient = self._add_form_row("orient_lbl", or_w)

        # Loop plane + shape (visible for "loop")
        lp_w = QWidget()
        lp_lay = QHBoxLayout(lp_w)
        lp_lay.setContentsMargins(0, 0, 0, 0)
        lp_lay.setSpacing(6)
        self.plane_combo = CleanComboBox()
        for pl in ("YZ", "XY", "XZ"):
            self.plane_combo.addItem(pl, pl)
        self.shape_combo = CleanComboBox()
        self.shape_combo.addItem(self._tr["shape_sq"], "square")
        self.shape_combo.addItem(self._tr["shape_delta"], "delta")
        lp_lay.addWidget(self.plane_combo)
        lp_lay.addWidget(self.shape_combo, 1)
        self._row_loop = self._add_form_row("plane_lbl", lp_w)

        # Position X, Y, Z in active unit (visible for non-attached)
        pos_w = QWidget()
        pos_lay = QHBoxLayout(pos_w)
        pos_lay.setContentsMargins(0, 0, 0, 0)
        pos_lay.setSpacing(5)
        self.pos_x = self._spin(0.0, -1e5, 1e5, 3)
        self.pos_y = self._spin(0.0, -1e5, 1e5, 3)
        self.pos_z = self._spin(0.0, -1e5, 1e5, 3)
        # Backwards-compatible alias
        self.st_x = self.pos_x
        for sp in (self.pos_x, self.pos_y, self.pos_z):
            pos_lay.addWidget(sp)
        self._row_pos = self._add_form_row("pos_lbl", pos_w)

        outer.addLayout(self._form)

        # Stepped tube section panel (visible ONLY when kind == "stepped")
        self._step_box = QWidget()
        slay = QVBoxLayout(self._step_box)
        slay.setContentsMargins(0, 2, 0, 0)
        slay.setSpacing(6)
        self.sym_chk = QCheckBox(self._tr["sym_chk"])
        self.sym_chk.setChecked(True)
        slay.addWidget(self.sym_chk)
        self.sec_table = QTableWidget(0, 4)
        self.sec_table.setHorizontalHeaderLabels([
            self._tr["hdr_sec"], self._tr["hdr_len"],
            self._tr["hdr_diam"], self._tr["hdr_seg"]])
        self.sec_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.Stretch)
        slay.addWidget(self.sec_table, 1)
        sbar = QHBoxLayout()
        b_add_s = QPushButton(self._tr["btn_add_sec"])
        b_add_s.setObjectName("ToolButton")
        b_add_s.clicked.connect(self._add_section_row)
        b_del_s = QPushButton(self._tr["btn_del_sec"])
        b_del_s.setObjectName("ToolButton")
        b_del_s.clicked.connect(self._del_section_row)
        sbar.addWidget(b_add_s)
        sbar.addWidget(b_del_s)
        sbar.addStretch(1)
        slay.addLayout(sbar)
        outer.addWidget(self._step_box, 1)

        # Auto-connect option (always ON by default!)
        self.snap_chk = QCheckBox(self._tr["snap_chk"])
        self.snap_chk.setChecked(True)
        outer.addWidget(self.snap_chk)

        # Live physical preview + size check bar
        card = QFrame(self)
        card.setObjectName("InfoCard")
        card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        clay = QHBoxLayout(card)
        clay.setContentsMargins(10, 6, 10, 6)
        self.preview_lbl = QLabel("", card)
        self.preview_lbl.setObjectName("HudValue")
        self.preview_lbl.setWordWrap(True)
        clay.addWidget(self.preview_lbl, 1)
        outer.addWidget(card)

        self.err_lbl = QLabel("", self)
        self.err_lbl.setWordWrap(True)
        self.err_lbl.setObjectName("MutedLabel")
        self.err_lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        outer.addWidget(self.err_lbl)

        self._spacer_w = QWidget(self)
        self._spacer_w.setSizePolicy(QSizePolicy.Expanding,
                                     QSizePolicy.Expanding)
        outer.addWidget(self._spacer_w, 1)

        foot = QHBoxLayout()
        foot.addStretch(1)
        self.btn_cancel = QPushButton(self._tr["btn_cancel"], self)
        self.btn_cancel.setObjectName("ToolButton")
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_add = QPushButton(self._tr["btn_add"], self)
        self.btn_add.setObjectName("PrimaryButton")
        self.btn_add.setDefault(True)
        self.btn_add.clicked.connect(self._on_commit)
        foot.addWidget(self.btn_cancel)
        foot.addWidget(self.btn_add)
        outer.addLayout(foot)

        # Wire live updates
        self._last_unit = str(self.unit_combo.currentData() or "m")
        self.kind_combo.currentIndexChanged.connect(self._on_kind_changed)
        self.unit_combo.currentIndexChanged.connect(self._on_unit_changed)
        self.orient_combo.currentIndexChanged.connect(self._sync_orient_fields)
        for sp in (self.len_spin, self.diam_spin, self.pos_x, self.pos_y,
                   self.pos_z, self.az_spin, self.el_spin):
            sp.valueChanged.connect(lambda _v: self._update_preview())
        self.sym_chk.toggled.connect(lambda _v: self._update_preview())
        self.shape_combo.currentIndexChanged.connect(
            lambda _i: self._update_preview())
        self.sec_table.itemChanged.connect(lambda _it: self._update_preview())

        k_idx = self.kind_combo.findData(
            initial_kind if initial_kind in ELEMENT_KINDS else "simple")
        self.kind_combo.setCurrentIndex(max(k_idx, 0))
        self._populate_defaults_for_kind()
        disable_wheel_scroll(self)

    def _add_form_row(self, key: str, widget: QWidget):
        lbl = QLabel(self._tr[key])
        self._form.addRow(lbl, widget)
        return (lbl, widget)

    @staticmethod
    def _set_row_visible(pair, visible: bool) -> None:
        lbl, w = pair
        lbl.setVisible(visible)
        w.setVisible(visible)

    @staticmethod
    def _spin(val: float, lo: float, hi: float, dec: int) -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setLocale(QLocale.c())
        sp.setDecimals(dec)
        sp.setRange(lo, hi)
        sp.setValue(val)
        return sp

    def _freq_hz(self) -> float:
        if self._win.doc is not None:
            return float(self._win.doc.meta.freq_hz)
        return 14.05e6

    def _unit_mult(self) -> float:
        return LENGTH_UNIT_TO_M.get(
            str(self.unit_combo.currentData() or "m"), 1.0)

    def _populate_attach_endpoints(self) -> None:
        self.attach_combo.clear()
        if self._win.doc is None:
            return
        for a in self._win.doc.to_dict().get("antennas", []):
            for w in a.get("wires", []):
                wid = int(w["id"])
                for idx, pk in ((0, "p1"), (1, "p2")):
                    pt = w[pk]
                    lbl = (f"#{wid} {pk} "
                           f"({pt['x']:g}, {pt['y']:g}, {pt['z']:g})")
                    self.attach_combo.addItem(lbl, (wid, idx))

    def _load_scaled_sections(self) -> None:
        mult = self._unit_mult()
        secs = self._defaults["stepped_sections"]
        self.sec_table.blockSignals(True)
        self.sec_table.setRowCount(0)
        for i, s in enumerate(secs):
            self.sec_table.insertRow(i)
            it0 = QTableWidgetItem(f"#{i + 1}")
            it0.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.sec_table.setItem(i, 0, it0)
            self.sec_table.setItem(
                i, 1, QTableWidgetItem(f"{s['length_m'] / mult:.4g}"))
            self.sec_table.setItem(
                i, 2, QTableWidgetItem(f"{s['diameter_mm']:g}"))
            self.sec_table.setItem(i, 3, QTableWidgetItem("0"))
        self.sec_table.blockSignals(False)

    def _populate_defaults_for_kind(self) -> None:
        kind = str(self.kind_combo.currentData() or "simple")
        mult = self._unit_mult()
        d = self._defaults

        # Adapt visible fields to selected element type
        is_att = kind == "attached"
        is_step = kind == "stepped"
        is_loop = kind == "loop"

        self._set_row_visible(self._row_attach, is_att)
        self._set_row_visible((self._len_row_lbl, self._row_len_w), not is_step)
        self._set_row_visible(self._row_orient, not is_loop)
        self._set_row_visible(self._row_loop, is_loop)
        self._set_row_visible(self._row_pos, not is_att)
        self._step_box.setVisible(is_step)
        self._spacer_w.setVisible(not is_step)
        self.snap_chk.setVisible(not is_att)

        self._len_row_lbl.setText(
            self._tr["side_lbl"] if is_loop else self._tr["len_lbl"])

        # Adapt suggested sizes from existing elements!
        if kind == "parasitic":
            sug_len = d["director_length_m"]
        elif kind == "attached":
            sug_len = d["branch_length_m"]
        elif kind == "loop":
            sug_len = d["loop_side_m"]
        else:
            sug_len = d["length_m"]

        self.len_spin.blockSignals(True)
        self.len_spin.setValue(sug_len / mult)
        self.len_spin.blockSignals(False)

        cx, cy, cz = d["center_m"]
        for sp, val in ((self.pos_x, cx), (self.pos_y, cy), (self.pos_z, cz)):
            sp.blockSignals(True)
            sp.setValue(val / mult)
            sp.blockSignals(False)

        if is_step:
            self._load_scaled_sections()

        self._sync_orient_fields()
        self._update_preview()

    def _on_kind_changed(self) -> None:
        self._populate_defaults_for_kind()

    def _on_unit_changed(self) -> None:
        old_mult = LENGTH_UNIT_TO_M.get(self._last_unit, 1.0)
        new_u = str(self.unit_combo.currentData() or "m")
        new_mult = LENGTH_UNIT_TO_M.get(new_u, 1.0)
        ratio = old_mult / new_mult
        self._last_unit = new_u
        for sp in (self.len_spin, self.pos_x, self.pos_y, self.pos_z):
            sp.blockSignals(True)
            sp.setValue(sp.value() * ratio)
            sp.blockSignals(False)
        self.sec_table.blockSignals(True)
        for r in range(self.sec_table.rowCount()):
            it = self.sec_table.item(r, 1)
            if it is not None:
                with contextlib.suppress(ValueError):
                    it.setText(f"{float(it.text()) * ratio:.4g}")
        self.sec_table.blockSignals(False)
        self._update_preview()

    def _sync_orient_fields(self) -> None:
        custom = str(self.orient_combo.currentData() or "Y") == "custom"
        self.az_spin.setEnabled(custom)
        self.el_spin.setEnabled(custom)
        self._update_preview()

    def _add_section_row(self) -> None:
        r = self.sec_table.rowCount()
        mult = self._unit_mult()
        d = self._defaults
        default_l = (d["length_m"] * 0.15) / mult
        default_d = max(0.3, round(d["diameter_mm"] * 0.6, 2))
        self.sec_table.blockSignals(True)
        self.sec_table.insertRow(r)
        it0 = QTableWidgetItem(f"#{r + 1}")
        it0.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        self.sec_table.setItem(r, 0, it0)
        self.sec_table.setItem(r, 1, QTableWidgetItem(f"{default_l:.4g}"))
        self.sec_table.setItem(r, 2, QTableWidgetItem(f"{default_d:g}"))
        self.sec_table.setItem(r, 3, QTableWidgetItem("0"))
        self.sec_table.blockSignals(False)
        self._update_preview()

    def _del_section_row(self) -> None:
        r = self.sec_table.currentRow()
        if r < 0:
            r = self.sec_table.rowCount() - 1
        if self.sec_table.rowCount() > 1 and r >= 0:
            self.sec_table.removeRow(r)
            for i in range(self.sec_table.rowCount()):
                it = self.sec_table.item(i, 0)
                if it is not None:
                    it.setText(f"#{i + 1}")
            self._update_preview()

    def _read_sections(self) -> list[dict[str, Any]] | None:
        mult = self._unit_mult()
        out = []
        for r in range(self.sec_table.rowCount()):
            try:
                it_l = self.sec_table.item(r, 1)
                it_d = self.sec_table.item(r, 2)
                it_s = self.sec_table.item(r, 3)
                lm = float(it_l.text()) * mult if it_l else 0.0
                dm = float(it_d.text()) if it_d else 0.0
                sg = (int(float(it_s.text()))
                      if (it_s and it_s.text().strip()) else 0)
            except ValueError:
                return None
            if lm <= 0 or dm <= 0 or sg < 0:
                return None
            out.append({
                "length_m": lm,
                "diameter_mm": dm,
                "seg": sg if sg > 0 else None,
            })
        return out if out else None

    def _update_preview(self) -> None:
        if not hasattr(self, "preview_lbl"):
            return
        lam = C_M_PER_S / max(self._freq_hz(), 1.0)
        ru = self._lang == "ru"
        kind = str(self.kind_combo.currentData() or "simple")
        self.err_lbl.setText("")

        if kind == "stepped":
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
            if ru:
                self.preview_lbl.setText(
                    f"Длина: {tot:.4g} м ({tot / lam:.3f} λ) · "
                    f"{n_w} провод(ов) · {max(0, n_w - 1)} автостыков · "
                    f"min Δ/a = {min_ratio:.1f}")
            else:
                self.preview_lbl.setText(
                    f"Total: {tot:.4g} m ({tot / lam:.3f} λ) · "
                    f"{n_w} wires · {max(0, n_w - 1)} auto-junctions · "
                    f"min Δ/a = {min_ratio:.1f}")
            return

        mult = self._unit_mult()
        lm = float(self.len_spin.value()) * mult
        dm = float(self.diam_spin.value())
        seg = auto_segment_count(lm, dm, self._freq_hz(), force_odd=True)
        ratio = (lm / max(seg, 1)) / (dm * 0.5e-3)
        if ratio < 8.0:
            self.err_lbl.setText(self._tr["warn_thin"])

        if kind == "loop":
            n_sides = 3 if self.shape_combo.currentData() == "delta" else 4
            perim = lm * n_sides
            if ru:
                self.preview_lbl.setText(
                    f"Периметр: {perim:.4g} м ({perim / lam:.3f} λ) · "
                    f"{n_sides} проводов · Ø {dm:g} мм · Δ/a = {ratio:.1f}")
            else:
                self.preview_lbl.setText(
                    f"Perimeter: {perim:.4g} m ({perim / lam:.3f} λ) · "
                    f"{n_sides} wires · Ø {dm:g} mm · Δ/a = {ratio:.1f}")
        else:
            if ru:
                self.preview_lbl.setText(
                    f"Длина: {lm:.4g} м ({lm / lam:.3f} λ) · "
                    f"Ø {dm:g} мм · авто {seg} сегм. · Δ/a = {ratio:.1f}")
            else:
                self.preview_lbl.setText(
                    f"Length: {lm:.4g} m ({lm / lam:.3f} λ) · "
                    f"Ø {dm:g} mm · auto {seg} segs · Δ/a = {ratio:.1f}")

    def _on_commit(self) -> None:
        if self._win.doc is None:
            self.err_lbl.setText(self._tr["err_no_doc"])
            return
        dd0 = self._win.doc.to_dict()
        kind = str(self.kind_combo.currentData() or "simple")
        mult = self._unit_mult()
        center_m = (
            self.pos_x.value() * mult,
            self.pos_y.value() * mult,
            self.pos_z.value() * mult,
        )
        tol = self._defaults["snap_tol_m"] if self.snap_chk.isChecked() else 0.0
        orient = str(self.orient_combo.currentData() or "Y")

        try:
            if kind == "stepped":
                secs = self._read_sections()
                if not secs:
                    self.err_lbl.setText(self._tr["err_bad"])
                    return
                new_dd, ids = add_stepped_element(
                    dd0, secs, center_m=center_m, orientation=orient,
                    az_deg=float(self.az_spin.value()),
                    el_deg=float(self.el_spin.value()),
                    symmetric=bool(self.sym_chk.isChecked()),
                    auto_connect_tol_m=tol,
                )
                action = (f"stepped element added ({len(ids)} auto-connected "
                          "wires)")
            elif kind == "attached":
                ep = self.attach_combo.currentData()
                if ep is None:
                    self.err_lbl.setText(self._tr["err_no_ep"])
                    return
                wid_a, end_a = ep
                new_dd, ids = add_attached_wire(
                    dd0,
                    attach_wire_id=int(wid_a),
                    attach_end=int(end_a),
                    length_m=float(self.len_spin.value()) * mult,
                    diameter_mm=float(self.diam_spin.value()),
                    orientation=orient,
                    az_deg=float(self.az_spin.value()),
                    el_deg=float(self.el_spin.value()),
                )
                action = (f"wire {ids[0]} attached to #{wid_a} "
                          "(exact-XYZ junction)")
            elif kind == "loop":
                new_dd, ids = add_loop_element(
                    dd0,
                    side_m=float(self.len_spin.value()) * mult,
                    diameter_mm=float(self.diam_spin.value()),
                    center_m=center_m,
                    plane=str(self.plane_combo.currentData() or "YZ"),
                    shape=str(self.shape_combo.currentData() or "square"),
                )
                action = f"wire loop added ({len(ids)} connected wires)"
            else:  # simple or parasitic
                lm = float(self.len_spin.value()) * mult
                dm = float(self.diam_spin.value())
                new_dd, ids = add_straight_element(
                    dd0,
                    length_m=lm,
                    diameter_mm=dm,
                    center_m=center_m,
                    orientation=orient,
                    az_deg=float(self.az_spin.value()),
                    el_deg=float(self.el_spin.value()),
                    auto_connect_tol_m=tol,
                )
                action = f"element #{ids[0]} added ({lm:.4g} m, Ø {dm:g} mm)"
        except ValueError as exc:
            self.err_lbl.setText(str(exc))
            return

        if self._win.apply_candidate(new_dd, action):
            self.added_ids = list(ids)
            self.accept()
        else:
            self.err_lbl.setText(self._tr["err_guard"])
