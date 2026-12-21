"""Real-world Add Element & Auto-Connected Stepped Tube dialog (EN/RU).

Lets users add physical antenna elements using real-world dimensions
(length in m/cm/mm, tube outer diameter Ø in mm, boom/height position,
orientation or exact endpoint attachment) — including telescoping
stepped-diameter elements whose sections auto-connect with exact-XYZ
KCL junctions through the workbench's guarded undoable commit path.
"""
from __future__ import annotations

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
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..model.builders import C_M_PER_S
from ..model.elements import (
    LENGTH_UNIT_TO_M,
    add_attached_wire,
    add_stepped_element,
    add_straight_element,
    auto_segment_count,
)
from .controls import CleanComboBox, disable_wheel_scroll
from .theme import DARK_PALETTE, build_qss

_TEXTS: dict[str, dict[str, str]] = {
    "en": {
        "title": "Add Antenna Element (Real-World Dimensions)",
        "tab_stepped": "Stepped / Telescoping Tube",
        "tab_straight": "Straight / Attached Wire",
        "preset_lbl": "Quick tube profile",
        "preset_yagi3": "3-Step Yagi Tube (Ø 20 → 16 → 12 mm)",
        "preset_whip2": "2-Step Vertical Whip (Ø 12 → 6 mm)",
        "preset_dx4": "4-Step HF Beam (Ø 28 → 22 → 16 → 10 mm)",
        "unit_lbl": "Length unit",
        "orient_lbl": "Orientation",
        "sym_chk": "Symmetric (mirror both halves around center)",
        "snap_chk": "Auto-connect nearby endpoints (≤ 5 cm)",
        "pos_lbl": "Center / Base [m] (X, Y, Z)",
        "hdr_sec": "Section",
        "hdr_len": "Length",
        "hdr_diam": "Diameter Ø [mm]",
        "hdr_seg": "Segs (0 = auto)",
        "btn_add_sec": "+ Section",
        "btn_del_sec": "− Section",
        "mode_free": "Free / Parasitic element (center + length)",
        "mode_attach": "Attach branch to existing wire endpoint (auto-connect)",
        "attach_lbl": "Attach to endpoint",
        "len_lbl": "Length",
        "diam_lbl": "Diameter Ø [mm]",
        "az_lbl": "Azimuth [°]",
        "el_lbl": "Elevation [°]",
        "btn_add": "Add Element to Antenna",
        "btn_cancel": "Cancel",
        "err_bad": "Check numeric fields — lengths & diameters must be > 0.",
    },
    "ru": {
        "title": "Добавить элемент антенны (реальные размеры)",
        "tab_stepped": "Ступенчатый / телескопический элемент",
        "tab_straight": "Прямой / присоединённый провод",
        "preset_lbl": "Профиль трубок",
        "preset_yagi3": "3 ступени Яги (Ø 20 → 16 → 12 мм)",
        "preset_whip2": "2 ступени штырь (Ø 12 → 6 мм)",
        "preset_dx4": "4 ступени КВ-бим (Ø 28 → 22 → 16 → 10 мм)",
        "unit_lbl": "Единицы длины",
        "orient_lbl": "Ориентация",
        "sym_chk": "Симметрично (зеркально от центра)",
        "snap_chk": "Автосоединение близких концов (≤ 5 см)",
        "pos_lbl": "Центр / основание [м] (X, Y, Z)",
        "hdr_sec": "Секция",
        "hdr_len": "Длина",
        "hdr_diam": "Диаметр Ø [мм]",
        "hdr_seg": "Сегм. (0 = авто)",
        "btn_add_sec": "+ Секция",
        "btn_del_sec": "− Секция",
        "mode_free": "Свободный / пассивный элемент (центр + длина)",
        "mode_attach": "Присоединить к концу провода (автостык XYZ)",
        "attach_lbl": "Точка присоединения",
        "len_lbl": "Длина",
        "diam_lbl": "Диаметр Ø [мм]",
        "az_lbl": "Азимут [°]",
        "el_lbl": "Угол места [°]",
        "btn_add": "Добавить элемент в антенну",
        "btn_cancel": "Отмена",
        "err_bad": "Проверьте поля — длины и диаметры должны быть > 0.",
    },
}

_STEPPED_PROFILES: dict[str, tuple[bool, str, list[tuple[float, float]]]] = {
    # key -> (symmetric, orientation, [(length_m, diameter_mm), ...])
    "yagi3": (True, "Y", [(2.2, 20.0), (1.8, 16.0), (2.1, 12.0)]),
    "whip2": (False, "Z", [(2.6, 12.0), (2.4, 6.0)]),
    "dx4": (True, "Y", [(2.0, 28.0), (1.6, 22.0), (1.4, 16.0), (1.1, 10.0)]),
}


class AddElementDialog(QDialog):
    """Real-world element & stepped-tube generator attached to a workbench."""

    def __init__(
        self,
        win,
        *,
        lang: str = "en",
        palette: dict[str, Any] | None = None,
        initial_tab: int = 0,
    ) -> None:
        super().__init__(win)
        self._win = win
        self._lang = lang if lang in _TEXTS else "en"
        self._pal = palette or getattr(win, "_pal", DARK_PALETTE)
        self._tr = _TEXTS[self._lang]

        self.setWindowTitle(self._tr["title"])
        self.resize(560, 490)
        self.setStyleSheet(build_qss(self._pal))

        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 14, 14, 12)
        outer.setSpacing(10)

        self.tabs = QTabWidget(self)
        self._build_stepped_tab()
        self._build_straight_tab()
        self.tabs.setCurrentIndex(initial_tab)
        outer.addWidget(self.tabs, 1)

        # Live physical preview bar
        card = QFrame(self)
        card.setObjectName("InfoCard")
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
        outer.addWidget(self.err_lbl)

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

        self.tabs.currentChanged.connect(lambda _i: self._update_preview())
        disable_wheel_scroll(self)
        self._update_preview()

    def _freq_hz(self) -> float:
        if self._win.doc is not None:
            return float(self._win.doc.meta.freq_hz)
        return 14.05e6

    # -- Tab 1: Stepped / Telescoping Tube ------------------------------
    def _build_stepped_tab(self) -> None:
        tr = self._tr
        w = QWidget()
        w.setObjectName("TabPage")
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        prow = QHBoxLayout()
        prow.addWidget(QLabel(tr["preset_lbl"]))
        self.st_profile = CleanComboBox()
        self.st_profile.addItem(tr["preset_yagi3"], "yagi3")
        self.st_profile.addItem(tr["preset_whip2"], "whip2")
        self.st_profile.addItem(tr["preset_dx4"], "dx4")
        self.st_profile.currentIndexChanged.connect(self._load_stepped_profile)
        prow.addWidget(self.st_profile, 1)
        prow.addWidget(QLabel(tr["unit_lbl"]))
        self.st_unit = CleanComboBox()
        for u in ("m", "cm", "mm"):
            self.st_unit.addItem(u, u)
        self.st_unit.currentIndexChanged.connect(
            lambda _i: self._update_preview())
        prow.addWidget(self.st_unit)
        lay.addLayout(prow)

        orow = QHBoxLayout()
        orow.addWidget(QLabel(tr["orient_lbl"]))
        self.st_orient = CleanComboBox()
        for ax in ("Y", "X", "Z"):
            self.st_orient.addItem(ax, ax)
        orow.addWidget(self.st_orient)
        self.st_sym = QCheckBox(tr["sym_chk"])
        self.st_sym.setChecked(True)
        self.st_sym.toggled.connect(lambda _v: self._update_preview())
        orow.addWidget(self.st_sym, 1)
        lay.addLayout(orow)

        pos_row = QHBoxLayout()
        pos_row.addWidget(QLabel(tr["pos_lbl"]))
        self.st_x = self._spin(0.0, -500.0, 500.0, 3)
        self.st_y = self._spin(0.0, -500.0, 500.0, 3)
        self.st_z = self._spin(0.0, -500.0, 500.0, 3)
        for sp in (self.st_x, self.st_y, self.st_z):
            sp.valueChanged.connect(lambda _v: self._update_preview())
            pos_row.addWidget(sp)
        lay.addLayout(pos_row)

        self.sec_table = QTableWidget(0, 4)
        self.sec_table.setHorizontalHeaderLabels([
            tr["hdr_sec"], tr["hdr_len"], tr["hdr_diam"], tr["hdr_seg"]])
        self.sec_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.Stretch)
        self.sec_table.itemChanged.connect(lambda _it: self._update_preview())
        lay.addWidget(self.sec_table, 1)

        sbar = QHBoxLayout()
        b_add = QPushButton(tr["btn_add_sec"])
        b_add.setObjectName("ToolButton")
        b_add.clicked.connect(self._add_section_row)
        b_del = QPushButton(tr["btn_del_sec"])
        b_del.setObjectName("ToolButton")
        b_del.clicked.connect(self._del_section_row)
        self.st_snap = QCheckBox(tr["snap_chk"])
        self.st_snap.setChecked(True)
        sbar.addWidget(b_add)
        sbar.addWidget(b_del)
        sbar.addStretch(1)
        sbar.addWidget(self.st_snap)
        lay.addLayout(sbar)

        self.tabs.addTab(w, tr["tab_stepped"])
        self._load_stepped_profile()

    def _load_stepped_profile(self) -> None:
        key = self.st_profile.currentData() or "yagi3"
        sym, orient, rows = _STEPPED_PROFILES.get(
            key, _STEPPED_PROFILES["yagi3"])
        self.st_sym.setChecked(sym)
        idx = self.st_orient.findData(orient)
        if idx >= 0:
            self.st_orient.setCurrentIndex(idx)
        mult = LENGTH_UNIT_TO_M.get(self.st_unit.currentData() or "m", 1.0)
        self.sec_table.blockSignals(True)
        self.sec_table.setRowCount(0)
        for i, (lm, dm) in enumerate(rows):
            self.sec_table.insertRow(i)
            it0 = QTableWidgetItem(f"#{i + 1}")
            it0.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.sec_table.setItem(i, 0, it0)
            self.sec_table.setItem(i, 1, QTableWidgetItem(f"{lm / mult:g}"))
            self.sec_table.setItem(i, 2, QTableWidgetItem(f"{dm:g}"))
            self.sec_table.setItem(i, 3, QTableWidgetItem("0"))
        self.sec_table.blockSignals(False)
        self._update_preview()

    def _add_section_row(self) -> None:
        r = self.sec_table.rowCount()
        self.sec_table.blockSignals(True)
        self.sec_table.insertRow(r)
        it0 = QTableWidgetItem(f"#{r + 1}")
        it0.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        self.sec_table.setItem(r, 0, it0)
        self.sec_table.setItem(r, 1, QTableWidgetItem("1.0"))
        self.sec_table.setItem(r, 2, QTableWidgetItem("10"))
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
        mult = LENGTH_UNIT_TO_M.get(self.st_unit.currentData() or "m", 1.0)
        out = []
        for r in range(self.sec_table.rowCount()):
            try:
                it_l = self.sec_table.item(r, 1)
                it_d = self.sec_table.item(r, 2)
                it_s = self.sec_table.item(r, 3)
                lm = float(it_l.text()) * mult if it_l else 0.0
                dm = float(it_d.text()) if it_d else 0.0
                sg = int(float(it_s.text())) if (it_s and it_s.text().strip()) else 0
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

    # -- Tab 2: Straight / Attached Wire --------------------------------
    def _build_straight_tab(self) -> None:
        tr = self._tr
        w = QWidget()
        w.setObjectName("TabPage")
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        self.w_mode = CleanComboBox()
        self.w_mode.addItem(tr["mode_free"], "free")
        self.w_mode.addItem(tr["mode_attach"], "attach")
        self.w_mode.currentIndexChanged.connect(self._sync_straight_mode)
        lay.addWidget(self.w_mode)

        form = QFormLayout()
        form.setSpacing(7)

        self.w_attach = CleanComboBox()
        self._populate_attach_endpoints()
        form.addRow(tr["attach_lbl"], self.w_attach)

        lrow = QHBoxLayout()
        lam = C_M_PER_S / max(self._freq_hz(), 1.0)
        self.w_len = self._spin(round(0.4745 * lam, 3), 0.001, 1e4, 4)
        self.w_unit = CleanComboBox()
        for u in ("m", "cm", "mm"):
            self.w_unit.addItem(u, u)
        self.w_len.valueChanged.connect(lambda _v: self._update_preview())
        self.w_unit.currentIndexChanged.connect(
            lambda _i: self._update_preview())
        lrow.addWidget(self.w_len, 1)
        lrow.addWidget(self.w_unit)
        form.addRow(tr["len_lbl"], lrow)

        self.w_diam = self._spin(4.0, 0.05, 500.0, 2)
        self.w_diam.valueChanged.connect(lambda _v: self._update_preview())
        form.addRow(tr["diam_lbl"], self.w_diam)

        self.w_orient = CleanComboBox()
        for ax in ("Y", "X", "Z", "custom"):
            self.w_orient.addItem(ax, ax)
        self.w_orient.currentIndexChanged.connect(self._sync_straight_mode)
        form.addRow(tr["orient_lbl"], self.w_orient)

        arow = QHBoxLayout()
        self.w_az = self._spin(0.0, -360.0, 360.0, 1)
        self.w_el = self._spin(0.0, -90.0, 90.0, 1)
        arow.addWidget(QLabel(tr["az_lbl"]))
        arow.addWidget(self.w_az)
        arow.addWidget(QLabel(tr["el_lbl"]))
        arow.addWidget(self.w_el)
        form.addRow("", arow)

        prow = QHBoxLayout()
        self.w_cx = self._spin(round(0.15 * lam, 3), -500.0, 500.0, 3)
        self.w_cy = self._spin(0.0, -500.0, 500.0, 3)
        self.w_cz = self._spin(0.0, -500.0, 500.0, 3)
        for sp in (self.w_cx, self.w_cy, self.w_cz):
            prow.addWidget(sp)
        form.addRow(tr["pos_lbl"], prow)

        lay.addLayout(form)
        lay.addStretch(1)
        self.tabs.addTab(w, tr["tab_straight"])
        self._sync_straight_mode()

    def _populate_attach_endpoints(self) -> None:
        self.w_attach.clear()
        if self._win.doc is None:
            return
        dd = self._win.doc.to_dict()
        for a in dd.get("antennas", []):
            for w in a.get("wires", []):
                wid = int(w["id"])
                for idx, pk in ((0, "p1"), (1, "p2")):
                    pt = w[pk]
                    lbl = (f"Wire {wid} {pk} "
                           f"({pt['x']:g}, {pt['y']:g}, {pt['z']:g})")
                    self.w_attach.addItem(lbl, (wid, idx))

    def _sync_straight_mode(self) -> None:
        attach = (self.w_mode.currentData() == "attach")
        custom = (self.w_orient.currentData() == "custom")
        self.w_attach.setEnabled(attach)
        for sp in (self.w_cx, self.w_cy, self.w_cz):
            sp.setEnabled(not attach)
        self.w_az.setEnabled(custom)
        self.w_el.setEnabled(custom)
        self._update_preview()

    @staticmethod
    def _spin(val: float, lo: float, hi: float, dec: int) -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setLocale(QLocale.c())
        sp.setDecimals(dec)
        sp.setRange(lo, hi)
        sp.setValue(val)
        return sp

    def _update_preview(self) -> None:
        if not hasattr(self, "preview_lbl"):
            return
        lam = C_M_PER_S / max(self._freq_hz(), 1.0)
        ru = self._lang == "ru"
        if self.tabs.currentIndex() == 0:
            secs = self._read_sections()
            if not secs:
                self.preview_lbl.setText(self._tr["err_bad"])
                return
            sym = self.st_sym.isChecked()
            if sym:
                tot = secs[0]["length_m"] + 2.0 * sum(
                    s["length_m"] for s in secs[1:])
                n_w = 1 + 2 * (len(secs) - 1)
            else:
                tot = sum(s["length_m"] for s in secs)
                n_w = len(secs)
            n_j = max(0, n_w - 1)
            if ru:
                self.preview_lbl.setText(
                    f"Общая длина: {tot:.3f} м ({tot / lam:.3f} λ) · "
                    f"{n_w} провод(ов) · {n_j} автостыков XYZ")
            else:
                self.preview_lbl.setText(
                    f"Total length: {tot:.3f} m ({tot / lam:.3f} λ) · "
                    f"{n_w} wires · {n_j} auto-connected exact junctions")
        else:
            mult = LENGTH_UNIT_TO_M.get(self.w_unit.currentData() or "m", 1.0)
            lm = float(self.w_len.value()) * mult
            dm = float(self.w_diam.value())
            seg = auto_segment_count(lm, dm, self._freq_hz(), force_odd=True)
            ratio = (lm / max(seg, 1)) / (dm * 0.5e-3)
            if ru:
                self.preview_lbl.setText(
                    f"Длина: {lm:.3f} м ({lm / lam:.3f} λ) · "
                    f"Ø {dm:g} мм (r = {dm / 2:g} мм) · "
                    f"авто {seg} сегм. (Δ/a = {ratio:.1f})")
            else:
                self.preview_lbl.setText(
                    f"Length: {lm:.3f} m ({lm / lam:.3f} λ) · "
                    f"Ø {dm:g} mm (r = {dm / 2:g} mm) · "
                    f"auto {seg} segs (Δ/a = {ratio:.1f})")

    def _on_commit(self) -> None:
        if self._win.doc is None:
            self.err_lbl.setText("No project loaded.")
            return
        dd0 = self._win.doc.to_dict()
        try:
            if self.tabs.currentIndex() == 0:
                secs = self._read_sections()
                if not secs:
                    self.err_lbl.setText(self._tr["err_bad"])
                    return
                tol = 0.05 if self.st_snap.isChecked() else 0.0
                new_dd, ids = add_stepped_element(
                    dd0,
                    secs,
                    center_m=(self.st_x.value(), self.st_y.value(),
                              self.st_z.value()),
                    orientation=str(self.st_orient.currentData() or "Y"),
                    symmetric=bool(self.st_sym.isChecked()),
                    auto_connect_tol_m=tol,
                )
                action = (f"stepped element added ({len(ids)} auto-connected "
                          f"wires)")
            else:
                mult = LENGTH_UNIT_TO_M.get(
                    self.w_unit.currentData() or "m", 1.0)
                lm = float(self.w_len.value()) * mult
                dm = float(self.w_diam.value())
                orient = str(self.w_orient.currentData() or "Y")
                if self.w_mode.currentData() == "attach":
                    ep = self.w_attach.currentData()
                    if ep is None:
                        self.err_lbl.setText("Select an endpoint to attach.")
                        return
                    wid_a, end_a = ep
                    new_dd, ids = add_attached_wire(
                        dd0,
                        attach_wire_id=int(wid_a),
                        attach_end=int(end_a),
                        length_m=lm,
                        diameter_mm=dm,
                        orientation=orient,
                        az_deg=float(self.w_az.value()),
                        el_deg=float(self.w_el.value()),
                    )
                    action = (f"wire {ids[0]} attached to wire {wid_a} "
                              "(exact-XYZ junction)")
                else:
                    new_dd, ids = add_straight_element(
                        dd0,
                        length_m=lm,
                        diameter_mm=dm,
                        center_m=(self.w_cx.value(), self.w_cy.value(),
                                  self.w_cz.value()),
                        orientation=orient,
                        az_deg=float(self.w_az.value()),
                        el_deg=float(self.w_el.value()),
                    )
                    action = (f"element wire {ids[0]} added "
                              f"({lm:.3f} m, Ø {dm:g} mm)")
        except ValueError as exc:
            self.err_lbl.setText(str(exc))
            return

        if self._win.apply_candidate(new_dd, action):
            self.accept()
        else:
            self.err_lbl.setText("Guard refused element — see transcript log.")
