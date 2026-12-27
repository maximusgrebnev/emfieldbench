"""AFB-04 Dynamic Parameter Scrub bar."""
from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QKeyEvent
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
)

from ..analysis.param_scrub import (
    ParametricCache,
    ParamTarget,
    enumerate_doc_targets,
    format_param_target,
    get_param_value,
)
from .controls import CleanComboBox
from .i18n import CATALOG
from .theme import get_palette

__all__ = [
    "WheelScrubSlider",
    "ParamScrubBarWidget",
    "suggest_param_bounds",
    "display_unit_for_target",
    "format_scrub_value",
    "format_param_target_label",
]


def display_unit_for_target(
    target: ParamTarget, ref_si: float
) -> tuple[float, str, int, float]:
    """Return ``(scale_to_display, suffix, decimals, step)`` for user-friendly UI input."""
    v = abs(float(ref_si)) if math.isfinite(float(ref_si)) else 0.0
    if target.kind == "frequency":
        if v >= 1e9:
            return (1e-9, " GHz", 4, 0.05)
        if v >= 1e6 or v == 0.0:
            return (1e-6, " MHz", 3, 0.1)
        if v >= 1e3:
            return (1e-3, " kHz", 2, 1.0)
        return (1.0, " Hz", 1, 10.0)
    if target.kind in ("height_z", "wire_coord"):
        if 0.0 < v < 0.1:
            return (1e3, " mm", 2, 0.5)
        return (1.0, " m", 3, 0.1)
    if target.kind == "source_value":
        if target.param == "phase_deg":
            return (1.0, "°", 1, 5.0)
        return (1.0, " V", 3, 0.1)
    if target.kind == "load_value":
        if target.param == "c_f":
            if v == 0.0 or v < 1e-9:
                return (1e12, " pF", 2, 1.0)
            if v < 1e-6:
                return (1e9, " nF", 2, 0.5)
            return (1e6, " µF", 3, 0.1)
        if target.param == "l_h":
            if v == 0.0 or v < 1e-6:
                return (1e9, " nH", 2, 5.0)
            if v < 1e-3:
                return (1e6, " µH", 3, 0.1)
            return (1e3, " mH", 3, 0.1)
        if target.param == "l_uh":
            return (1.0, " µH", 3, 0.1)
        if target.param == "c_pf":
            return (1.0, " pF", 2, 1.0)
        if target.param == "q":
            return (1.0, "", 1, 5.0)
        return (1.0, " Ω", 2, 1.0)
    unit = target.unit()
    return (1.0, f" {unit}" if unit else "", 3, 0.1)


def format_param_target_label(
    target: ParamTarget,
    *,
    lang: str = "en",
    ref_si: float | None = None,
) -> str:
    """Human-friendly bilingual label for a scrub :class:`ParamTarget`."""
    ru = lang == "ru"
    unit_str = ""
    if ref_si is not None:
        _sc, suf, _dec, _st = display_unit_for_target(target, ref_si)
        unit_str = suf.strip()
    else:
        _sc, suf, _dec, _st = display_unit_for_target(target, 0.0)
        unit_str = suf.strip()
    if ru:
        unit_map = {
            "GHz": "ГГц",
            "MHz": "МГц",
            "kHz": "кГц",
            "Hz": "Гц",
            "mm": "мм",
            "m": "м",
            "V": "В",
            "Ω": "Ом",
            "pF": "пФ",
            "nF": "нФ",
            "µF": "мкФ",
            "nH": "нГн",
            "µH": "мкГн",
            "mH": "мГн",
        }
        unit_disp = unit_map.get(unit_str, unit_str)
    else:
        unit_disp = unit_str
    u_tag = f" [{unit_disp}]" if unit_disp else ""

    if target.kind == "frequency":
        return f"{'Частота' if ru else 'Frequency'}{u_tag}"
    if target.kind == "height_z":
        return f"{'Высота над землёй (Z)' if ru else 'Height above ground (Z)'}{u_tag}"
    if target.kind == "wire_coord":
        wid = target.wire_id
        w_lbl = f"Провод #{wid}" if ru else f"Wire #{wid}"
        if target.axis == "length":
            return f"{w_lbl} — {'Длина' if ru else 'Length'}{u_tag}"
        ep = (
            ("Начало" if target.endpoint == "p1" else "Конец")
            if ru
            else ("Start" if target.endpoint == "p1" else "End")
        )
        ax = str(target.axis or "").upper()
        return f"{w_lbl} — {ep} {ax}{u_tag}"
    if target.kind == "source_value":
        s_idx = (target.source_index or 0) + 1
        s_lbl = f"Источник #{s_idx}" if ru else f"Source #{s_idx}"
        if target.param == "phase_deg":
            return f"{s_lbl} — {'Фаза' if ru else 'Phase'}{u_tag}"
        return f"{s_lbl} — {'Амплитуда' if ru else 'Amplitude'}{u_tag}"
    if target.kind == "load_value":
        l_idx = (target.load_index or 0) + 1
        l_lbl = f"Нагрузка #{l_idx}" if ru else f"Load #{l_idx}"
        names = {
            "r_ohm": ("Сопротивление R", "Resistance R"),
            "x_ohm": ("Реактивность X", "Reactance X"),
            "l_h": ("Индуктивность L", "Inductance L"),
            "l_uh": ("Индуктивность L", "Inductance L"),
            "c_f": ("Ёмкость C", "Capacitance C"),
            "c_pf": ("Ёмкость C", "Capacitance C"),
            "q": ("Добротность Q", "Q-Factor"),
        }
        p_ru, p_en = names.get(
            str(target.param or ""), (str(target.param or ""), str(target.param or ""))
        )
        return f"{l_lbl} — {p_ru if ru else p_en}{u_tag}"
    return format_param_target(target)


def _group_scrub_targets(
    targets: list[ParamTarget], *, lang: str = "en"
) -> list[tuple[str, list[ParamTarget]]]:
    """Order targets into engineer-friendly groups (most commonly tuned first)."""
    ru = lang == "ru"
    general: list[ParamTarget] = []
    lengths: list[ParamTarget] = []
    src_loads: list[ParamTarget] = []
    endpoints: list[ParamTarget] = []

    # Place Frequency first, Height second inside General
    for t in targets:
        if t.kind == "frequency":
            general.insert(0, t)
        elif t.kind == "height_z":
            general.append(t)
        elif t.kind == "wire_coord" and t.axis == "length":
            lengths.append(t)
        elif t.kind in ("source_value", "load_value"):
            src_loads.append(t)
        else:
            endpoints.append(t)

    groups: list[tuple[str, list[ParamTarget]]] = []
    if general:
        groups.append(("Общие" if ru else "General", general))
    if lengths:
        groups.append(("Длины элементов" if ru else "Element Lengths", lengths))
    if src_loads:
        groups.append(("Источники и нагрузки" if ru else "Sources & Loads", src_loads))
    if endpoints:
        groups.append(("Концы проводов" if ru else "Wire Endpoints", endpoints))
    return groups


def format_scrub_value(target: ParamTarget, value_si: float) -> str:
    """Format an SI scrub parameter value in crisp engineering units."""
    scale, suffix, decimals, _step = display_unit_for_target(target, value_si)
    scaled = float(value_si) * scale
    if not math.isfinite(scaled):
        return "—"
    num = f"{scaled:.{decimals}f}".rstrip("0").rstrip(".")
    if num in ("", "-0"):
        num = "0"
    return f"{num}{suffix}"


def suggest_param_bounds(target: ParamTarget, current: float) -> tuple[float, float]:
    """Compute sensible (v_min, v_max) around a target's current SI value."""
    v = float(current)
    if target.kind == "frequency":
        lo = max(1e3, v * 0.90)
        hi = v * 1.10
        return lo, hi
    if target.kind == "wire_coord" and target.axis == "length":
        lo = max(1e-4, v * 0.85)
        hi = max(lo + 1e-3, v * 1.15)
        return lo, hi
    if target.kind == "height_z":
        span = max(0.5, abs(v) * 0.40)
        return v - span, v + span
    if target.kind == "source_value" and target.param == "phase_deg":
        return v - 90.0, v + 90.0
    if target.kind == "source_value":
        lo = max(0.0, v * 0.5)
        hi = max(lo + 0.5, v * 1.5)
        return lo, hi
    if target.kind == "load_value":
        if abs(v) > 1e-18:
            span = abs(v) * 0.30
            lo = v - span if target.param == "x_ohm" else max(0.0, v - span)
            hi = v + span
            return (lo, hi) if hi > lo else (lo, lo + 1.0)
        return (0.0, 100.0) if target.param != "x_ohm" else (-100.0, 100.0)
    span = max(0.1, abs(v) * 0.25)
    return v - span, v + span


class WheelScrubSlider(QSlider):
    """Horizontal slider that explicitly accepts mouse-wheel notches (+-1 frame)."""

    def __init__(self, parent=None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._allow_wheel_scrub = True
        self._wheel_accum = 0.0

    def wheelEvent(self, event) -> None:  # noqa: N802
        delta = 0.0
        try:
            pd = event.pixelDelta()
            delta = (
                float(pd.y())
                if pd and pd.y() != 0
                else float(event.angleDelta().y())
            )
        except Exception:
            delta = 0.0
        if delta == 0:
            event.ignore()
            return
        self._wheel_accum += delta
        threshold = 120.0 if abs(delta) >= 10 else 20.0
        if abs(self._wheel_accum) >= threshold:
            step = 1 if self._wheel_accum > 0 else -1
            self._wheel_accum = 0.0
            self.setValue(self.value() + step)
            event.accept()
        else:
            event.ignore()


class ParamScrubBarWidget(QFrame):
    """Collapsible parameter scrub toolbar (AFB-04)."""

    precompute_requested = Signal(object, float, float, int)
    cancel_requested = Signal()
    frame_selected = Signal(int)
    apply_requested = Signal(int)
    close_requested = Signal()

    def __init__(
        self, parent=None, *, lang: str = "en", pal: dict | None = None
    ) -> None:
        super().__init__(parent)
        self.setObjectName("InfoCard")
        self._lang = lang if lang in CATALOG else "en"
        self._pal = pal or get_palette("dark")
        self._doc = None
        self._cache: ParametricCache | None = None
        self._current_idx = 0
        self._busy = False
        self._unit_scale = 1.0
        self._unit_suffix = ""
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 6, 10, 6)
        root.setSpacing(4)

        # Row 1: target + bounds + actions
        row1 = QHBoxLayout()
        row1.setSpacing(6)
        self._param_lbl = QLabel(self)
        self.param_combo = CleanComboBox(self)
        self.param_combo.setMinimumWidth(205)
        self.param_combo.setMaxVisibleItems(16)
        self.param_combo.view().setMinimumWidth(255)
        self._min_lbl = QLabel(self)
        self.min_spin = QDoubleSpinBox(self)
        self.min_spin.setRange(-1e12, 1e12)
        self.min_spin.setDecimals(3)
        self.min_spin.setMinimumWidth(116)
        self._max_lbl = QLabel(self)
        self.max_spin = QDoubleSpinBox(self)
        self.max_spin.setRange(-1e12, 1e12)
        self.max_spin.setDecimals(3)
        self.max_spin.setMinimumWidth(116)
        self._steps_lbl = QLabel(self)
        self.steps_spin = QSpinBox(self)
        self.steps_spin.setRange(3, 101)
        self.steps_spin.setSingleStep(2)
        self.steps_spin.setValue(21)
        self.precompute_btn = QPushButton(self)
        self.precompute_btn.setObjectName("PrimaryButton")
        self.cancel_btn = QPushButton(self)
        self.cancel_btn.setObjectName("ToolButton")
        self.cancel_btn.setVisible(False)
        self.apply_btn = QPushButton(self)
        self.apply_btn.setObjectName("PrimaryButton")
        self.apply_btn.setEnabled(False)
        self.close_btn = QPushButton("×", self)
        self.close_btn.setObjectName("ToolButton")
        self.close_btn.setFixedSize(26, 26)
        for w in (
            self._param_lbl,
            self.param_combo,
            self._min_lbl,
            self.min_spin,
            self._max_lbl,
            self.max_spin,
            self._steps_lbl,
            self.steps_spin,
            self.precompute_btn,
            self.cancel_btn,
            self.apply_btn,
        ):
            row1.addWidget(w)
        row1.addStretch(1)
        row1.addWidget(self.close_btn)
        root.addLayout(row1)

        # Row 2: scrub slider + stepping + readouts
        row2 = QHBoxLayout()
        row2.setSpacing(6)
        self.prev_btn = QPushButton("<", self)
        self.prev_btn.setObjectName("ToolButton")
        self.prev_btn.setFixedWidth(28)
        self.slider = WheelScrubSlider(self)
        self.slider.setMinimumWidth(140)
        self.slider.setEnabled(False)
        self.next_btn = QPushButton(">", self)
        self.next_btn.setObjectName("ToolButton")
        self.next_btn.setFixedWidth(28)
        self.best_btn = QPushButton(self)
        self.best_btn.setObjectName("ToolButton")
        self.best_btn.setEnabled(False)
        self.value_lbl = QLabel("—", self)
        self.value_lbl.setObjectName("HudValue")
        self.metrics_lbl = QLabel("—", self)
        self.metrics_lbl.setObjectName("HudValue")
        row2.addWidget(self.prev_btn)
        row2.addWidget(self.slider, 1)
        row2.addWidget(self.next_btn)
        row2.addWidget(self.best_btn)
        row2.addWidget(self.value_lbl)
        row2.addWidget(self.metrics_lbl)
        root.addLayout(row2)

        self.refusal_lbl = QLabel(self)
        self.refusal_lbl.setVisible(False)
        self.refusal_lbl.setWordWrap(True)
        root.addWidget(self.refusal_lbl)

        self.param_combo.currentIndexChanged.connect(self._on_target_changed)
        self.precompute_btn.clicked.connect(self._on_precompute)
        self.cancel_btn.clicked.connect(lambda: self.cancel_requested.emit())
        self.apply_btn.clicked.connect(
            lambda: self.apply_requested.emit(self._current_idx)
        )
        self.close_btn.clicked.connect(lambda: self.close_requested.emit())
        self.prev_btn.clicked.connect(lambda: self.step_frame(-1))
        self.next_btn.clicked.connect(lambda: self.step_frame(+1))
        self.best_btn.clicked.connect(self._on_best)
        self.slider.valueChanged.connect(self._on_slider)
        self._retranslate()
        self._apply_palette()

    def _tr(self, key: str, fallback: str) -> str:
        return CATALOG.get(self._lang, CATALOG["en"]).get(
            key, CATALOG["en"].get(key, fallback)
        )

    def set_lang(self, lang: str) -> None:
        self._lang = lang if lang in CATALOG else "en"
        if self._doc is not None:
            self.set_document(self._doc)
        self._retranslate()

    def set_palette(self, pal: dict) -> None:
        self._pal = pal
        self._apply_palette()
        if self._doc is not None:
            self.set_document(self._doc)

    def _retranslate(self) -> None:
        self._param_lbl.setText(self._tr("scrub_param", "Parameter"))
        self._min_lbl.setText(self._tr("scrub_min", "Min"))
        self._max_lbl.setText(self._tr("scrub_max", "Max"))
        self._steps_lbl.setText(self._tr("scrub_steps", "Steps"))
        self.param_combo.setToolTip(self._tr("scrub_param", "Parameter"))
        self.min_spin.setToolTip(self._tr("scrub_min", "Min"))
        self.max_spin.setToolTip(self._tr("scrub_max", "Max"))
        self.steps_spin.setToolTip(self._tr("scrub_steps", "Steps"))
        self.precompute_btn.setText(self._tr("scrub_precompute", "Precompute Grid"))
        self.cancel_btn.setText(self._tr("scrub_cancel", "Cancel"))
        self.apply_btn.setText(self._tr("scrub_apply", "Apply Value"))
        self.best_btn.setText(self._tr("scrub_best", "Best SWR"))
        self.close_btn.setToolTip(self._tr("scrub_close_tip", "Close scrub mode"))
        self._refresh()

    def _apply_palette(self) -> None:
        pal = self._pal
        self.refusal_lbl.setStyleSheet(
            f"background-color: {pal['card_bg']}; "
            f"color: {pal['warn_fg']}; "
            f"border: 1px solid {pal['warn_fg']}; "
            "border-radius: 6px; padding: 4px 8px;"
        )

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        self.precompute_btn.setEnabled(not self._busy)
        self.param_combo.setEnabled(not self._busy)
        self.min_spin.setEnabled(not self._busy)
        self.max_spin.setEnabled(not self._busy)
        self.steps_spin.setEnabled(not self._busy)
        self.cancel_btn.setVisible(self._busy)
        self._sync_frame_controls()

    def _add_param_group_header(self, title: str) -> None:
        self.param_combo.addItem(f"── {title} ──", None)
        idx = self.param_combo.count() - 1
        model = self.param_combo.model()
        if hasattr(model, "item"):
            it = model.item(idx)
            if it is not None:
                it.setFlags(Qt.ItemFlag.NoItemFlags)
                fnt = QFont(it.font())
                fnt.setBold(True)
                it.setFont(fnt)
                acc = str(self._pal.get("accent", "#2E8BFF"))
                it.setForeground(QColor(acc))

    def _find_target_index(self, target: ParamTarget) -> int:
        want = format_param_target(target)
        for i in range(self.param_combo.count()):
            data = self.param_combo.itemData(i)
            if isinstance(data, ParamTarget) and format_param_target(data) == want:
                return i
        return -1

    def set_document(self, doc) -> None:
        self._doc = doc
        prev_target = self.param_combo.currentData()
        self.param_combo.blockSignals(True)
        self.param_combo.clear()
        first_selectable = -1
        if doc is not None and not getattr(doc, "has_surface", False):
            raw_targets = enumerate_doc_targets(doc)
            for grp_title, grp_items in _group_scrub_targets(
                raw_targets, lang=self._lang
            ):
                self._add_param_group_header(grp_title)
                for t in grp_items:
                    try:
                        ref_si = get_param_value(doc, t)
                    except Exception:
                        ref_si = None
                    lbl = format_param_target_label(
                        t, lang=self._lang, ref_si=ref_si
                    )
                    self.param_combo.addItem(lbl, t)
                    if first_selectable < 0:
                        first_selectable = self.param_combo.count() - 1
        sel_idx = (
            self._find_target_index(prev_target)
            if isinstance(prev_target, ParamTarget)
            else -1
        )
        if sel_idx >= 0:
            self.param_combo.setCurrentIndex(sel_idx)
        elif first_selectable >= 0:
            self.param_combo.setCurrentIndex(first_selectable)
        self.param_combo.blockSignals(False)
        self._populate_bounds_for_current()

    def select_target(self, target: ParamTarget, doc=None) -> bool:
        if doc is not None:
            self.set_document(doc)
        idx = self._find_target_index(target)
        if idx < 0:
            return False
        self.param_combo.blockSignals(True)
        self.param_combo.setCurrentIndex(idx)
        self.param_combo.blockSignals(False)
        self._populate_bounds_for_current()
        return True

    def _on_target_changed(self, _idx: int) -> None:
        self._populate_bounds_for_current()

    def _configure_spin_units(self, target: ParamTarget, ref_si: float) -> None:
        scale, suffix, decimals, step = display_unit_for_target(target, ref_si)
        self._unit_scale = float(scale)
        self._unit_suffix = str(suffix)
        for sp in (self.min_spin, self.max_spin):
            sp.blockSignals(True)
            sp.setDecimals(int(decimals))
            sp.setSingleStep(float(step))
            sp.setSuffix(self._unit_suffix)
            sp.blockSignals(False)

    def _populate_bounds_for_current(self) -> None:
        target = self.param_combo.currentData()
        if target is None or self._doc is None:
            return
        try:
            cur = get_param_value(self._doc, target)
            lo, hi = suggest_param_bounds(target, cur)
            ref = max(abs(cur), abs(lo), abs(hi))
            self._configure_spin_units(target, ref)
            self.min_spin.setValue(lo * self._unit_scale)
            self.max_spin.setValue(hi * self._unit_scale)
        except Exception:
            return

    def clear_cache(self) -> None:
        self._cache = None
        self._current_idx = 0
        self.slider.blockSignals(True)
        self.slider.setRange(0, 0)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self._refresh()

    def set_cache(self, cache: ParametricCache) -> None:
        self._cache = cache
        n = len(cache.frames)
        mid = n // 2 if n > 0 else 0
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, n - 1))
        self.slider.setValue(mid)
        self.slider.blockSignals(False)
        self._current_idx = mid
        self._refresh()

    def step_frame(self, delta: int) -> None:
        self.set_frame(self._current_idx + int(delta))

    def set_frame(self, idx: int) -> None:
        if self._cache is None or not self._cache.frames:
            return
        idx = max(0, min(len(self._cache.frames) - 1, int(idx)))
        self._current_idx = idx
        self.slider.blockSignals(True)
        self.slider.setValue(idx)
        self.slider.blockSignals(False)
        self._refresh()
        self.frame_selected.emit(idx)

    def _on_slider(self, value: int) -> None:
        self._current_idx = int(value)
        self._refresh()
        self.frame_selected.emit(self._current_idx)

    def _on_best(self) -> None:
        if self._cache is not None and self._cache.best_swr_idx is not None:
            self.set_frame(self._cache.best_swr_idx)

    def _on_precompute(self) -> None:
        target = self.param_combo.currentData()
        if target is None:
            return
        steps = int(self.steps_spin.value())
        if steps % 2 == 0:
            steps += 1
            self.steps_spin.setValue(steps)
        scale = self._unit_scale if self._unit_scale > 0 else 1.0
        self.precompute_requested.emit(
            target,
            float(self.min_spin.value()) / scale,
            float(self.max_spin.value()) / scale,
            steps,
        )

    def _sync_frame_controls(self) -> None:
        has_cache = (
            not self._busy
            and self._cache is not None
            and len(self._cache.frames) > 0
        )
        self.slider.setEnabled(has_cache)
        self.prev_btn.setEnabled(has_cache and self._current_idx > 0)
        self.next_btn.setEnabled(
            has_cache and self._current_idx < len(self._cache.frames) - 1
        )
        self.best_btn.setEnabled(
            has_cache and self._cache.best_swr_idx is not None
        )
        can_apply = (
            has_cache
            and self._cache.frames[self._current_idx].status == "ok"
        )
        self.apply_btn.setEnabled(can_apply)

    def _refresh(self) -> None:
        self._sync_frame_controls()
        if self._cache is None or not self._cache.frames:
            self.value_lbl.setText("—")
            self.metrics_lbl.setText("—")
            self.refusal_lbl.setVisible(False)
            return
        frame = self._cache.frames[self._current_idx]
        self.value_lbl.setText(format_scrub_value(self._cache.target, frame.value))
        if frame.status == "refused":
            self.metrics_lbl.setText("Zin —  SWR —  Ga —  F/B —")
            self.refusal_lbl.setText(
                frame.reason or self._tr("scrub_refused", "Refused")
            )
            self.refusal_lbl.setVisible(True)
        else:
            zin = frame.zin_ohm
            zin_s = (
                f"{zin.real:.3f}{zin.imag:+.3f}j Ω" if zin is not None else "—"
            )

            def _fmt(val: float | None) -> str:
                return (
                    f"{float(val):.3f}"
                    if val is not None and math.isfinite(float(val))
                    else "—"
                )

            self.metrics_lbl.setText(
                f"Zin {zin_s}  SWR {_fmt(frame.swr)}  "
                f"Ga {_fmt(frame.max_gain_dbi)}  F/B {_fmt(frame.fb_db)}"
            )
            self.refusal_lbl.setVisible(False)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        key = event.key()
        if key == Qt.Key.Key_Left:
            self.set_frame(self._current_idx - 1)
            event.accept()
        elif key == Qt.Key.Key_Right:
            self.set_frame(self._current_idx + 1)
            event.accept()
        elif key == Qt.Key.Key_Home:
            self.set_frame(0)
            event.accept()
        elif key == Qt.Key.Key_End:
            self.set_frame(len(self._cache.frames) - 1 if self._cache else 0)
            event.accept()
        elif key == Qt.Key.Key_B:
            self._on_best()
            event.accept()
        else:
            super().keyPressEvent(event)
