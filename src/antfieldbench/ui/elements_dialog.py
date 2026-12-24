"""Typed, zero-JSON Source & Lumped Load editor dialogs for the Elements tab.

Provides :class:`SourceEditDialog` (feed wire, pulse anchor/offset, voltage,
phase) and :class:`LoadEditDialog` (typed dependent fields for ``rjx``,
``rlc``, ``trap``, and ``laplace`` loads with live resonance / reactance
readouts) so users never have to hand-type JSON load parameters.
"""
from __future__ import annotations

import math
import re
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..model.document import AntennaDocument
from ..model.elements import wire_real_dimensions
from .controls import CleanComboBox, disable_wheel_scroll
from .theme import DARK_PALETTE, build_qss

_PULSE_PARSE_RE = re.compile(r"^([CBE])(-?[0-9]+)$")

_TR: dict[str, dict[str, str]] = {
    "en": {
        "src_add_title": "Add Feed Source",
        "src_edit_title": "Edit Feed Source",
        "ld_add_title": "Add Lumped Load",
        "ld_edit_title": "Edit Lumped Load",
        "wire": "Wire",
        "position": "Position",
        "offset": "Offset [seg]",
        "voltage": "Voltage [V]",
        "phase": "Phase [°]",
        "load_type": "Load Type",
        "anc_C": "Center (C)",
        "anc_B": "Begin (B)",
        "anc_E": "End (E)",
        "kind_rjx": "R + jX — Fixed Impedance / Matching",
        "kind_rlc": "Series R-L-C — Loading Coil / Capacitor",
        "kind_trap": "Parallel LC Trap — Multi-Band Trap",
        "kind_laplace": "Laplace Z(s) = A(s)/B(s) — Rational Network",
        "r_ohm": "Resistance R [Ω]",
        "x_ohm": "Reactance X [Ω]",
        "l_uh": "Inductance L [µH]",
        "c_pf": "Capacitance C [pF]",
        "q_factor": "Quality factor Q (0 = lossless)",
        "lap_a": "Numerator a (a0, a1, …)",
        "lap_b": "Denominator b (b0, b1, …)",
        "pulse_badge": "Pulse: {pulse}",
        "err_v_zero": "Voltage must be non-zero.",
        "err_rlc_zero": "Set at least one non-zero R, L, or C value.",
        "err_trap_pos": "Trap L and C must both be > 0.",
        "err_laplace": "Enter comma-separated finite numbers for a and b.",
        "rlc_info": "At {f:.3f} MHz: Z = {r:g} {x:+.2f}j Ω{extra}",
        "trap_info": "Parallel resonance: f₀ = {f0:.3f} MHz  ·  X₀ = {x0:.1f} Ω",
        "btn_cancel": "Cancel",
        "btn_add": "Add",
        "btn_save": "Save",
    },
    "ru": {
        "src_add_title": "Добавить источник питания",
        "src_edit_title": "Изменить источник питания",
        "ld_add_title": "Добавить сосредоточенную нагрузку",
        "ld_edit_title": "Изменить сосредоточенную нагрузку",
        "wire": "Провод",
        "position": "Позиция",
        "offset": "Смещ. [сег.]",
        "voltage": "Напряжение [В]",
        "phase": "Фаза [°]",
        "load_type": "Тип нагрузки",
        "anc_C": "Центр (C)",
        "anc_B": "Начало (B)",
        "anc_E": "Конец (E)",
        "kind_rjx": "R + jX — Фикс. импеданс / согласование",
        "kind_rlc": "Посл. R-L-C — Катушка / конденсатор",
        "kind_trap": "Паралл. LC-трап — Многодиапазонный",
        "kind_laplace": "Лаплас Z(s) = A(s)/B(s) — Рациональная цепь",
        "r_ohm": "Сопротивление R [Ом]",
        "x_ohm": "Реактивность X [Ом]",
        "l_uh": "Индуктивность L [мкГн]",
        "c_pf": "Ёмкость C [пФ]",
        "q_factor": "Добротность Q (0 = без потерь)",
        "lap_a": "Числитель a (a0, a1, …)",
        "lap_b": "Знаменатель b (b0, b1, …)",
        "pulse_badge": "Импульс: {pulse}",
        "err_v_zero": "Напряжение не должно быть равно нулю.",
        "err_rlc_zero": "Задайте хотя бы одно ненулевое значение R, L или C.",
        "err_trap_pos": "Для трапа значения L и C должны быть > 0.",
        "err_laplace": "Введите конечные числа через запятую для a и b.",
        "rlc_info": "На {f:.3f} МГц: Z = {r:g} {x:+.2f}j Ом{extra}",
        "trap_info": "Резонанс трапа: f₀ = {f0:.3f} МГц  ·  X₀ = {x0:.1f} Ом",
        "btn_cancel": "Отмена",
        "btn_add": "Добавить",
        "btn_save": "Сохранить",
    },
}


def parse_pulse_code(pulse: str) -> tuple[str, int]:
    """Split a canonical MMANA pulse string (e.g. ``'C-2'``) into ``(anchor, offset)``."""
    m = _PULSE_PARSE_RE.fullmatch(str(pulse or "").strip())
    if not m:
        return "C", 0
    return m.group(1), int(m.group(2))


def format_pulse_code(anchor: str, offset: int) -> str:
    """Format ``(anchor, offset)`` into a schema-valid pulse string (``^[CBE]-?[0-9]+$``)."""
    anc = anchor if anchor in ("C", "B", "E") else "C"
    return f"{anc}{int(offset)}"


def _wire_choices(doc: AntennaDocument | None, lang: str) -> list[tuple[str, int]]:
    if doc is None:
        return [("#1", 1)]
    umode = str(doc.meta.unit_mode)
    freq_hz = float(doc.meta.freq_hz)
    out: list[tuple[str, int]] = []
    prefix = "Провод" if lang == "ru" else "Wire"
    unit_m = "м" if lang == "ru" else "m"
    seg_s = "сег." if lang == "ru" else "seg"
    for a in doc.antennas:
        for w in a.wires:
            info = wire_real_dimensions(
                {"p1": {"x": w.p1.x, "y": w.p1.y, "z": w.p1.z},
                 "p2": {"x": w.p2.x, "y": w.p2.y, "z": w.p2.z},
                 "radius_mm": w.radius_mm, "seg": int(w.seg)},
                unit_mode=umode, freq_hz=freq_hz,
            )
            lbl = (
                f"{prefix} #{w.id}  ({info['length_m']:.2f} {unit_m}, "
                f"{int(w.seg)} {seg_s})"
            )
            out.append((lbl, int(w.id)))
    return out or [(f"{prefix} #1", 1)]


def _make_dspin(
    lo: float, hi: float, val: float, *, decimals: int = 3, step: float = 1.0
) -> QDoubleSpinBox:
    sb = QDoubleSpinBox()
    sb.setRange(lo, hi)
    sb.setDecimals(decimals)
    sb.setSingleStep(step)
    sb.setValue(val)
    return sb


def _parse_coeff_list(text: str) -> list[float] | None:
    parts = [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]
    if not parts:
        return None
    out: list[float] = []
    for p in parts:
        try:
            v = float(p)
        except ValueError:
            return None
        if not math.isfinite(v):
            return None
        out.append(v)
    return out


class SourceEditDialog(QDialog):
    """Typed dialog for adding or editing an antenna feed source."""

    def __init__(
        self,
        doc: AntennaDocument | None,
        *,
        initial: dict[str, Any] | None = None,
        default_wire: int | None = None,
        default_pulse: str = "C0",
        lang: str = "en",
        palette: dict[str, Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._lang = lang if lang in _TR else "en"
        self._tr = _TR[self._lang]
        self._pal = palette or DARK_PALETTE
        is_edit = initial is not None
        self.setWindowTitle(
            self._tr["src_edit_title" if is_edit else "src_add_title"]
        )
        self.setMinimumWidth(420)
        self.setStyleSheet(build_qss(self._pal))

        init = initial or {
            "wire": (
                int(default_wire)
                if default_wire is not None
                else _wire_choices(doc, self._lang)[0][1]
            ),
            "pulse": str(default_pulse or "C0"),
            "voltage_v": 1.0,
            "phase_deg": 0.0,
        }
        anc, off = parse_pulse_code(str(init.get("pulse", "C0")))

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        form = QFormLayout()
        form.setSpacing(8)
        form.setLabelAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        form.setFormAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        self.wire_combo = CleanComboBox(self)
        for lbl, wid in _wire_choices(doc, self._lang):
            self.wire_combo.addItem(lbl, wid)
        widx = self.wire_combo.findData(int(init.get("wire", 1)))
        if widx >= 0:
            self.wire_combo.setCurrentIndex(widx)
        form.addRow(self._tr["wire"], self.wire_combo)

        pos_row = QHBoxLayout()
        pos_row.setSpacing(6)
        self.anchor_combo = CleanComboBox(self)
        for code in ("C", "B", "E"):
            self.anchor_combo.addItem(self._tr[f"anc_{code}"], code)
        aidx = self.anchor_combo.findData(anc)
        if aidx >= 0:
            self.anchor_combo.setCurrentIndex(aidx)
        self.offset_spin = QSpinBox(self)
        self.offset_spin.setRange(-500, 500)
        self.offset_spin.setValue(off)
        self.offset_spin.setMaximumWidth(78)
        self.pulse_lbl = QLabel("", self)
        self.pulse_lbl.setObjectName("MutedLabel")
        pos_row.addWidget(self.anchor_combo, 1)
        pos_row.addWidget(QLabel(self._tr["offset"], self))
        pos_row.addWidget(self.offset_spin)
        pos_row.addWidget(self.pulse_lbl)
        form.addRow(self._tr["position"], pos_row)

        self.voltage_spin = _make_dspin(
            -1e6, 1e6, float(init.get("voltage_v", 1.0)),
            decimals=4, step=0.5,
        )
        form.addRow(self._tr["voltage"], self.voltage_spin)

        self.phase_spin = _make_dspin(
            -360.0, 360.0, float(init.get("phase_deg", 0.0)),
            decimals=2, step=15.0,
        )
        form.addRow(self._tr["phase"], self.phase_spin)
        lay.addLayout(form)

        self.status_lbl = QLabel("", self)
        self.status_lbl.setObjectName("MutedLabel")
        self.status_lbl.setWordWrap(True)
        lay.addWidget(self.status_lbl)

        btns = QHBoxLayout()
        btns.addStretch(1)
        self.cancel_btn = QPushButton(self._tr["btn_cancel"], self)
        self.cancel_btn.setObjectName("ToolButton")
        self.cancel_btn.clicked.connect(self.reject)
        self.ok_btn = QPushButton(
            self._tr["btn_save" if is_edit else "btn_add"], self
        )
        self.ok_btn.setObjectName("PrimaryButton")
        self.ok_btn.setDefault(True)
        self.ok_btn.clicked.connect(self._on_accept)
        btns.addWidget(self.cancel_btn)
        btns.addWidget(self.ok_btn)
        lay.addLayout(btns)

        self.anchor_combo.currentIndexChanged.connect(self._refresh_state)
        self.offset_spin.valueChanged.connect(self._refresh_state)
        self.voltage_spin.valueChanged.connect(self._refresh_state)
        self._refresh_state()
        disable_wheel_scroll(self)

    def _refresh_state(self) -> None:
        pulse = format_pulse_code(
            str(self.anchor_combo.currentData() or "C"),
            int(self.offset_spin.value()),
        )
        self.pulse_lbl.setText(self._tr["pulse_badge"].format(pulse=pulse))
        v = float(self.voltage_spin.value())
        valid = abs(v) > 1e-12
        self.ok_btn.setEnabled(valid)
        self.status_lbl.setText("" if valid else self._tr["err_v_zero"])

    def _on_accept(self) -> None:
        if abs(float(self.voltage_spin.value())) <= 1e-12:
            self.status_lbl.setText(self._tr["err_v_zero"])
            return
        self.accept()

    def result_source(self) -> dict[str, Any]:
        return {
            "wire": int(self.wire_combo.currentData() or 1),
            "pulse": format_pulse_code(
                str(self.anchor_combo.currentData() or "C"),
                int(self.offset_spin.value()),
            ),
            "voltage_v": float(self.voltage_spin.value()),
            "phase_deg": float(self.phase_spin.value()),
        }


class LoadEditDialog(QDialog):
    """Typed dependent-fields dialog for adding or editing a lumped load."""

    _KIND_ORDER = ("rjx", "rlc", "trap", "laplace")

    def __init__(
        self,
        doc: AntennaDocument | None,
        *,
        freq_hz: float | None = None,
        initial: dict[str, Any] | None = None,
        default_wire: int | None = None,
        default_pulse: str = "C0",
        default_kind: str | None = None,
        default_params: dict[str, Any] | None = None,
        lang: str = "en",
        palette: dict[str, Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._lang = lang if lang in _TR else "en"
        self._tr = _TR[self._lang]
        self._pal = palette or DARK_PALETTE
        self._freq_hz = (
            float(freq_hz)
            if freq_hz is not None and freq_hz > 0
            else (float(doc.meta.freq_hz) if doc is not None else 14.05e6)
        )
        is_edit = initial is not None
        self.setWindowTitle(
            self._tr["ld_edit_title" if is_edit else "ld_add_title"]
        )
        self.setMinimumWidth(470)
        self.setStyleSheet(build_qss(self._pal))

        init = initial or {
            "kind": str(default_kind or "rjx"),
            "wire": (
                int(default_wire)
                if default_wire is not None
                else _wire_choices(doc, self._lang)[0][1]
            ),
            "pulse": str(default_pulse or "C0"),
            "params": (
                dict(default_params)
                if default_params is not None
                else {"r_ohm": 50.0, "x_ohm": 0.0}
            ),
        }
        kind = str(init.get("kind", "rjx"))
        if kind not in self._KIND_ORDER:
            kind = "rjx"
        params = dict(init.get("params") or {})
        anc, off = parse_pulse_code(str(init.get("pulse", "C0")))

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        top_form = QFormLayout()
        top_form.setSpacing(8)
        top_form.setLabelAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        top_form.setFormAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        top_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        self.kind_combo = CleanComboBox(self)
        for k in self._KIND_ORDER:
            self.kind_combo.addItem(self._tr[f"kind_{k}"], k)
        kidx = self.kind_combo.findData(kind)
        if kidx >= 0:
            self.kind_combo.setCurrentIndex(kidx)
        top_form.addRow(self._tr["load_type"], self.kind_combo)

        self.wire_combo = CleanComboBox(self)
        for lbl, wid in _wire_choices(doc, self._lang):
            self.wire_combo.addItem(lbl, wid)
        widx = self.wire_combo.findData(int(init.get("wire", 1)))
        if widx >= 0:
            self.wire_combo.setCurrentIndex(widx)
        top_form.addRow(self._tr["wire"], self.wire_combo)

        pos_row = QHBoxLayout()
        pos_row.setSpacing(6)
        self.anchor_combo = CleanComboBox(self)
        for code in ("C", "B", "E"):
            self.anchor_combo.addItem(self._tr[f"anc_{code}"], code)
        aidx = self.anchor_combo.findData(anc)
        if aidx >= 0:
            self.anchor_combo.setCurrentIndex(aidx)
        self.offset_spin = QSpinBox(self)
        self.offset_spin.setRange(-500, 500)
        self.offset_spin.setValue(off)
        self.offset_spin.setMaximumWidth(78)
        self.pulse_lbl = QLabel("", self)
        self.pulse_lbl.setObjectName("MutedLabel")
        pos_row.addWidget(self.anchor_combo, 1)
        pos_row.addWidget(QLabel(self._tr["offset"], self))
        pos_row.addWidget(self.offset_spin)
        pos_row.addWidget(self.pulse_lbl)
        top_form.addRow(self._tr["position"], pos_row)
        lay.addLayout(top_form)

        # Dependent parameter pages
        param_card = QFrame(self)
        param_card.setObjectName("InfoCard")
        p_lay = QVBoxLayout(param_card)
        p_lay.setContentsMargins(12, 10, 12, 10)
        self.param_stack = QStackedWidget(param_card)
        self.param_stack.setObjectName("RowWrap")
        p_lay.addWidget(self.param_stack)
        lay.addWidget(param_card)

        def _make_page() -> tuple[QWidget, QFormLayout]:
            pg = QWidget(param_card)
            pg.setObjectName("RowWrap")
            fm = QFormLayout(pg)
            fm.setContentsMargins(0, 0, 0, 0)
            fm.setSpacing(8)
            fm.setLabelAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            fm.setFormAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            fm.setFieldGrowthPolicy(
                QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
            return pg, fm

        # Page 0: rjx
        p_rjx, f_rjx = _make_page()
        self.rjx_r = _make_dspin(
            -1e6, 1e6,
            float(params.get("r_ohm", 50.0)) if kind == "rjx" else 50.0,
            decimals=3, step=5.0,
        )
        self.rjx_x = _make_dspin(
            -1e6, 1e6,
            float(params.get("x_ohm", 0.0)) if kind == "rjx" else 0.0,
            decimals=3, step=5.0,
        )
        f_rjx.addRow(self._tr["r_ohm"], self.rjx_r)
        f_rjx.addRow(self._tr["x_ohm"], self.rjx_x)
        self.param_stack.addWidget(p_rjx)

        # Page 1: rlc (L in µH, C in pF -> converted to l_h, c_f)
        p_rlc, f_rlc = _make_page()
        self.rlc_r = _make_dspin(
            0.0, 1e6,
            float(params.get("r_ohm", 0.0)) if kind == "rlc" else 0.0,
            decimals=3, step=1.0,
        )
        self.rlc_l_uh = _make_dspin(
            0.0, 1e6,
            float(params.get("l_h", 0.0)) * 1e6 if kind == "rlc" else 2.0,
            decimals=4, step=0.5,
        )
        self.rlc_c_pf = _make_dspin(
            0.0, 1e9,
            float(params.get("c_f", 0.0)) * 1e12 if kind == "rlc" else 0.0,
            decimals=3, step=5.0,
        )
        f_rlc.addRow(self._tr["r_ohm"], self.rlc_r)
        f_rlc.addRow(self._tr["l_uh"], self.rlc_l_uh)
        f_rlc.addRow(self._tr["c_pf"], self.rlc_c_pf)
        self.param_stack.addWidget(p_rlc)

        # Page 2: trap (parallel L || C with Q)
        p_trap, f_trap = _make_page()
        self.trap_l_uh = _make_dspin(
            0.0, 1e6,
            float(params.get("l_uh", 3.0)) if kind == "trap" else 3.0,
            decimals=4, step=0.5,
        )
        self.trap_c_pf = _make_dspin(
            0.0, 1e9,
            float(params.get("c_pf", 42.0)) if kind == "trap" else 42.0,
            decimals=3, step=5.0,
        )
        self.trap_q = _make_dspin(
            0.0, 1e6,
            float(params.get("q", 150.0)) if kind == "trap" else 150.0,
            decimals=1, step=10.0,
        )
        f_trap.addRow(self._tr["l_uh"], self.trap_l_uh)
        f_trap.addRow(self._tr["c_pf"], self.trap_c_pf)
        f_trap.addRow(self._tr["q_factor"], self.trap_q)
        self.param_stack.addWidget(p_trap)

        # Page 3: laplace
        p_lap, f_lap = _make_page()
        a_init = (
            ", ".join(f"{float(v):g}" for v in params.get("a", [50.0]))
            if kind == "laplace" and isinstance(params.get("a"), list)
            else "50"
        )
        b_init = (
            ", ".join(f"{float(v):g}" for v in params.get("b", [1.0]))
            if kind == "laplace" and isinstance(params.get("b"), list)
            else "1"
        )
        self.lap_a = QLineEdit(a_init, p_lap)
        self.lap_a.setPlaceholderText("50, 0")
        self.lap_b = QLineEdit(b_init, p_lap)
        self.lap_b.setPlaceholderText("1")
        f_lap.addRow(self._tr["lap_a"], self.lap_a)
        f_lap.addRow(self._tr["lap_b"], self.lap_b)
        self.param_stack.addWidget(p_lap)

        self.info_lbl = QLabel("", self)
        self.info_lbl.setObjectName("MutedLabel")
        self.info_lbl.setWordWrap(True)
        lay.addWidget(self.info_lbl)

        btns = QHBoxLayout()
        btns.addStretch(1)
        self.cancel_btn = QPushButton(self._tr["btn_cancel"], self)
        self.cancel_btn.setObjectName("ToolButton")
        self.cancel_btn.clicked.connect(self.reject)
        self.ok_btn = QPushButton(
            self._tr["btn_save" if is_edit else "btn_add"], self
        )
        self.ok_btn.setObjectName("PrimaryButton")
        self.ok_btn.setDefault(True)
        self.ok_btn.clicked.connect(self._on_accept)
        btns.addWidget(self.cancel_btn)
        btns.addWidget(self.ok_btn)
        lay.addLayout(btns)

        self.kind_combo.currentIndexChanged.connect(self._on_kind_changed)
        self.anchor_combo.currentIndexChanged.connect(self._refresh_state)
        self.offset_spin.valueChanged.connect(self._refresh_state)
        for sb in (
            self.rjx_r, self.rjx_x, self.rlc_r, self.rlc_l_uh, self.rlc_c_pf,
            self.trap_l_uh, self.trap_c_pf, self.trap_q,
        ):
            sb.valueChanged.connect(self._refresh_state)
        self.lap_a.textChanged.connect(self._refresh_state)
        self.lap_b.textChanged.connect(self._refresh_state)

        self._on_kind_changed()
        disable_wheel_scroll(self)

    def _active_kind(self) -> str:
        return str(self.kind_combo.currentData() or "rjx")

    def _on_kind_changed(self) -> None:
        k = self._active_kind()
        self.param_stack.setCurrentIndex(self._KIND_ORDER.index(k))
        self._refresh_state()

    def _validate(self) -> tuple[bool, str]:
        k = self._active_kind()
        if k == "rjx":
            return True, ""
        if k == "rlc":
            r = float(self.rlc_r.value())
            l_h = float(self.rlc_l_uh.value()) * 1e-6
            c_f = float(self.rlc_c_pf.value()) * 1e-12
            if r == 0.0 and l_h == 0.0 and c_f == 0.0:
                return False, self._tr["err_rlc_zero"]
            omega = 2.0 * math.pi * self._freq_hz
            xl = omega * l_h
            xc = (-1.0 / (omega * c_f)) if c_f > 0.0 else 0.0
            extra = ""
            if l_h > 0.0 and c_f > 0.0:
                f0 = 1.0 / (2.0 * math.pi * math.sqrt(l_h * c_f)) / 1e6
                extra = f"  ·  f₀ = {f0:.3f} MHz"
            return True, self._tr["rlc_info"].format(
                f=self._freq_hz / 1e6, r=r, x=xl + xc, extra=extra
            )
        if k == "trap":
            l_uh = float(self.trap_l_uh.value())
            c_pf = float(self.trap_c_pf.value())
            if l_uh <= 0.0 or c_pf <= 0.0:
                return False, self._tr["err_trap_pos"]
            l_h, c_f = l_uh * 1e-6, c_pf * 1e-12
            f0_hz = 1.0 / (2.0 * math.pi * math.sqrt(l_h * c_f))
            x0 = math.sqrt(l_h / c_f)
            return True, self._tr["trap_info"].format(
                f0=f0_hz / 1e6, x0=x0
            )
        # laplace
        a = _parse_coeff_list(self.lap_a.text())
        b = _parse_coeff_list(self.lap_b.text())
        if a is None or b is None:
            return False, self._tr["err_laplace"]
        return True, ""

    def _refresh_state(self) -> None:
        pulse = format_pulse_code(
            str(self.anchor_combo.currentData() or "C"),
            int(self.offset_spin.value()),
        )
        self.pulse_lbl.setText(self._tr["pulse_badge"].format(pulse=pulse))
        ok, msg = self._validate()
        self.ok_btn.setEnabled(ok)
        self.info_lbl.setText(msg)

    def _on_accept(self) -> None:
        ok, msg = self._validate()
        if not ok:
            self.info_lbl.setText(msg)
            return
        self.accept()

    def result_load(self) -> dict[str, Any]:
        k = self._active_kind()
        if k == "rjx":
            params: dict[str, Any] = {
                "r_ohm": float(self.rjx_r.value()),
                "x_ohm": float(self.rjx_x.value()),
            }
        elif k == "rlc":
            params = {
                "r_ohm": float(self.rlc_r.value()),
                "l_h": float(self.rlc_l_uh.value()) * 1e-6,
                "c_f": float(self.rlc_c_pf.value()) * 1e-12,
            }
        elif k == "trap":
            params = {
                "l_uh": float(self.trap_l_uh.value()),
                "c_pf": float(self.trap_c_pf.value()),
                "q": float(self.trap_q.value()),
            }
        else:
            params = {
                "a": _parse_coeff_list(self.lap_a.text()) or [50.0],
                "b": _parse_coeff_list(self.lap_b.text()) or [1.0],
            }
        return {
            "kind": k,
            "wire": int(self.wire_combo.currentData() or 1),
            "pulse": format_pulse_code(
                str(self.anchor_combo.currentData() or "C"),
                int(self.offset_spin.value()),
            ),
            "params": params,
        }


__all__ = [
    "LoadEditDialog",
    "SourceEditDialog",
    "format_pulse_code",
    "parse_pulse_code",
]
