"""AFB-04 Dynamic Parameter Scrub bar."""
from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeyEvent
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

__all__ = ["WheelScrubSlider", "ParamScrubBarWidget", "suggest_param_bounds"]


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
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 6, 10, 6)
        root.setSpacing(4)

        # Row 1: target + bounds + actions
        row1 = QHBoxLayout()
        row1.setSpacing(6)
        self._param_lbl = QLabel(self)
        self.param_combo = CleanComboBox(self)
        self.param_combo.setMinimumWidth(140)
        self._min_lbl = QLabel(self)
        self.min_spin = QDoubleSpinBox(self)
        self.min_spin.setRange(-1e12, 1e12)
        self.min_spin.setDecimals(6)
        self.min_spin.setMinimumWidth(96)
        self._max_lbl = QLabel(self)
        self.max_spin = QDoubleSpinBox(self)
        self.max_spin.setRange(-1e12, 1e12)
        self.max_spin.setDecimals(6)
        self.max_spin.setMinimumWidth(96)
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
        self._retranslate()

    def set_palette(self, pal: dict) -> None:
        self._pal = pal
        self._apply_palette()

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

    def set_document(self, doc) -> None:
        self._doc = doc
        prev_spec = (
            format_param_target(self.param_combo.currentData())
            if self.param_combo.currentData() is not None
            else None
        )
        self.param_combo.blockSignals(True)
        self.param_combo.clear()
        if doc is not None and not getattr(doc, "has_surface", False):
            for t in enumerate_doc_targets(doc):
                self.param_combo.addItem(format_param_target(t), t)
        if prev_spec is not None:
            idx = self.param_combo.findText(prev_spec)
            if idx >= 0:
                self.param_combo.setCurrentIndex(idx)
        self.param_combo.blockSignals(False)
        self._populate_bounds_for_current()

    def select_target(self, target: ParamTarget, doc=None) -> bool:
        if doc is not None:
            self.set_document(doc)
        spec = format_param_target(target)
        idx = self.param_combo.findText(spec)
        if idx < 0:
            return False
        self.param_combo.blockSignals(True)
        self.param_combo.setCurrentIndex(idx)
        self.param_combo.blockSignals(False)
        self._populate_bounds_for_current()
        return True

    def _on_target_changed(self, _idx: int) -> None:
        self._populate_bounds_for_current()

    def _populate_bounds_for_current(self) -> None:
        target = self.param_combo.currentData()
        if target is None or self._doc is None:
            return
        try:
            cur = get_param_value(self._doc, target)
            lo, hi = suggest_param_bounds(target, cur)
            self.min_spin.setValue(lo)
            self.max_spin.setValue(hi)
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
        self.precompute_requested.emit(
            target, float(self.min_spin.value()), float(self.max_spin.value()), steps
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
        unit = self._cache.target.unit()
        self.value_lbl.setText(f"{frame.value:g} {unit}".strip())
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
