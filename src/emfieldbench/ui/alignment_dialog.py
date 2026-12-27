"""Interactive vector phasing / beam steering dialog (AFB-09 §4).

The short-circuit basis is built exactly once in ``__init__``; every
slider/spinbox/checkbox change afterwards only calls
``AlignmentBasis.evaluate`` on the cached per-port fields — zero solver
calls while dragging.
"""
from __future__ import annotations

import contextlib
from typing import Any

import numpy as np
from PySide6.QtCore import QLocale, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..analysis.alignment import (
    AlignmentBasis,
    SourcePhase,
    SuperposedField,
    apply_phases_to_document,
    build_alignment_basis,
)
from .controls import CleanComboBox, disable_wheel_scroll
from .pattern_view import PatternPlot
from .theme import DARK_PALETTE, build_qss

__all__ = ["AlignmentDialog"]

_CAVEAT_EN = (
    "Apply converts coax delay to an equivalent phase at the design "
    "frequency only — a true delay is frequency-dependent."
)
_CAVEAT_RU = (
    "Кнопка «Применить» переводит задержку кабеля в эквивалентную фазу "
    "только на расчётной частоте — истинная задержка зависит от частоты."
)


class AlignmentDialog(QDialog):
    """Per-source phasing controls with a live cached-field preview."""

    apply_requested = Signal(object, str)

    def __init__(
        self,
        doc,
        freq_hz: float,
        *,
        basis: AlignmentBasis | None = None,
        backend_name: str = "galerkin_pws",
        palette: dict | None = None,
        lang: str = "en",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.doc = doc
        self.freq_hz = float(freq_hz)
        self.backend_name = backend_name
        self._pal: dict[str, Any] = dict(palette) if palette else DARK_PALETTE
        self._lang = lang if lang in ("en", "ru") else "en"

        if basis is None:
            basis = build_alignment_basis(
                doc, self.freq_hz, backend_name=backend_name, step_deg=5.0
            )
        self.basis: AlignmentBasis = basis
        self.last_superposed: SuperposedField | None = None
        self.source_controls: list[dict[str, Any]] = []

        self.setWindowTitle(
            self._tr("Vector Phasing & Beam Steering", "Векторное фазирование и управление лучом")
        )
        self.resize(1100, 640)
        self.setMinimumSize(820, 480)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setChildrenCollapsible(False)
        root.addWidget(splitter, 1)

        # --- Left: live pattern + cut selector + summary pill ----------
        left = QWidget(splitter)
        left_lay = QVBoxLayout(left)
        left_lay.setContentsMargins(0, 0, 0, 0)
        left_lay.setSpacing(8)

        self.pattern_plot = PatternPlot(left, palette=self._pal)
        self.pattern_plot.setMinimumSize(360, 360)
        left_lay.addWidget(self.pattern_plot, 1)

        cut_row = QHBoxLayout()
        cut_row.setSpacing(6)
        self.cut_combo = CleanComboBox(left)
        self.cut_combo.setObjectName("CompactCombo")
        self.cut_combo.setFixedHeight(26)
        self.cut_combo.addItem(self._tr("Azimuth (el=0°)", "Азимут (el=0°)"), "azimuth")
        self.cut_combo.addItem(self._tr("Elevation (az=0°)", "Высота (az=0°)"), "elevation")
        self.cut_combo.currentIndexChanged.connect(self._recompute_from_cache)
        cut_row.addWidget(self.cut_combo)
        cut_row.addStretch(1)
        left_lay.addLayout(cut_row)

        self.summary_lbl = QLabel(left)
        self.summary_lbl.setObjectName("MutedLabel")
        self.summary_lbl.setWordWrap(True)
        left_lay.addWidget(self.summary_lbl)

        # --- Right: scrollable per-source controls ----------------------
        right = QWidget(splitter)
        right_lay = QVBoxLayout(right)
        right_lay.setContentsMargins(0, 0, 0, 0)
        right_lay.setSpacing(8)

        scroll = QScrollArea(right)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll_content = QWidget(scroll)
        scroll_lay = QVBoxLayout(scroll_content)
        scroll_lay.setContentsMargins(0, 0, 0, 0)
        scroll_lay.setSpacing(6)
        scroll.setWidget(scroll_content)
        right_lay.addWidget(scroll, 1)

        for k, label in enumerate(self.basis.source_labels):
            scroll_lay.addWidget(self._build_source_row(k, label, scroll_content))
        scroll_lay.addStretch(1)

        self.caveat_lbl = QLabel(right)
        self.caveat_lbl.setObjectName("MutedLabel")
        self.caveat_lbl.setWordWrap(True)
        right_lay.addWidget(self.caveat_lbl)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.reset_btn = QPushButton(right)
        self.reset_btn.setObjectName("ToolButton")
        self.reset_btn.setFixedHeight(28)
        self.reset_btn.clicked.connect(self._on_reset)
        self.apply_btn = QPushButton(right)
        self.apply_btn.setObjectName("PrimaryButton")
        self.apply_btn.setFixedHeight(28)
        self.apply_btn.clicked.connect(self._on_apply)
        self.close_btn = QPushButton(right)
        self.close_btn.setObjectName("ToolButton")
        self.close_btn.setFixedHeight(28)
        self.close_btn.clicked.connect(self.accept)
        btn_row.addWidget(self.reset_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self.apply_btn)
        btn_row.addWidget(self.close_btn)
        right_lay.addLayout(btn_row)

        splitter.setSizes([560, 520])

        self.set_palette(self._pal)
        self.set_lang(self._lang)
        self._recompute_from_cache()
        disable_wheel_scroll(self)

    # ------------------------------------------------------------------
    # Localization / palette
    # ------------------------------------------------------------------
    def _tr(self, en: str, ru: str) -> str:
        return ru if self._lang == "ru" else en

    def set_lang(self, lang: str) -> None:
        self._lang = lang if lang in ("en", "ru") else "en"
        self.setWindowTitle(
            self._tr("Vector Phasing & Beam Steering", "Векторное фазирование и управление лучом")
        )
        self.cut_combo.setItemText(0, self._tr("Azimuth (el=0°)", "Азимут (el=0°)"))
        self.cut_combo.setItemText(1, self._tr("Elevation (az=0°)", "Высота (az=0°)"))
        self.reset_btn.setText(self._tr("Reset", "Сброс"))
        self.apply_btn.setText(self._tr("Apply Weights to Sources", "Применить веса к источникам"))
        self.close_btn.setText(self._tr("Close", "Закрыть"))
        self.caveat_lbl.setText(_CAVEAT_RU if self._lang == "ru" else _CAVEAT_EN)
        if self.last_superposed is not None:
            self._update_summary(self.last_superposed)

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = dict(palette) if palette else DARK_PALETTE
        with contextlib.suppress(Exception):
            self.setStyleSheet(build_qss(self._pal))
        self.pattern_plot.set_palette(self._pal)

    # ------------------------------------------------------------------
    # Per-source rows
    # ------------------------------------------------------------------
    def _build_source_row(self, k: int, label: str, parent: QWidget) -> QWidget:
        card = QFrame(parent)
        card.setObjectName("InfoCard")
        outer = QVBoxLayout(card)
        outer.setContentsMargins(10, 8, 10, 8)
        outer.setSpacing(6)

        # Row 1: source label + coax ΔL, Vf, explicit Δt, and Ø 180° invert
        r1 = QHBoxLayout()
        r1.setContentsMargins(0, 0, 0, 0)
        r1.setSpacing(6)

        name_lbl = QLabel(label, card)
        name_lbl.setStyleSheet("font-weight: 600;")
        name_lbl.setMinimumWidth(68)
        r1.addWidget(name_lbl)

        lbl_dl = QLabel("ΔL", card)
        lbl_dl.setObjectName("MutedLabel")
        delay_m_spin = QDoubleSpinBox(card)
        delay_m_spin.setObjectName("CompactSpin")
        delay_m_spin.setLocale(QLocale.c())
        delay_m_spin.setFixedHeight(26)
        delay_m_spin.setRange(-100.0, 100.0)
        delay_m_spin.setDecimals(3)
        delay_m_spin.setSingleStep(0.05)
        delay_m_spin.setSuffix(" m")
        delay_m_spin.setValue(0.0)
        delay_m_spin.setMinimumWidth(86)

        lbl_vf = QLabel("Vf", card)
        lbl_vf.setObjectName("MutedLabel")
        vf_spin = QDoubleSpinBox(card)
        vf_spin.setObjectName("CompactSpin")
        vf_spin.setLocale(QLocale.c())
        vf_spin.setFixedHeight(26)
        vf_spin.setRange(0.10, 1.00)
        vf_spin.setDecimals(2)
        vf_spin.setSingleStep(0.01)
        vf_spin.setValue(0.66)
        vf_spin.setMinimumWidth(64)

        lbl_dt = QLabel("Δt", card)
        lbl_dt.setObjectName("MutedLabel")
        delay_ns_spin = QDoubleSpinBox(card)
        delay_ns_spin.setObjectName("CompactSpin")
        delay_ns_spin.setLocale(QLocale.c())
        delay_ns_spin.setFixedHeight(26)
        delay_ns_spin.setRange(-500.0, 500.0)
        delay_ns_spin.setDecimals(2)
        delay_ns_spin.setSingleStep(0.5)
        delay_ns_spin.setSuffix(" ns")
        delay_ns_spin.setValue(0.0)
        delay_ns_spin.setMinimumWidth(84)

        invert_chk = QCheckBox("Ø 180°", card)
        invert_chk.setChecked(False)

        r1.addWidget(lbl_dl)
        r1.addWidget(delay_m_spin)
        r1.addWidget(lbl_vf)
        r1.addWidget(vf_spin)
        r1.addWidget(lbl_dt)
        r1.addWidget(delay_ns_spin)
        r1.addStretch(1)
        r1.addWidget(invert_chk)
        outer.addLayout(r1)

        # Row 2: full-width phase slider synced with phase spinbox
        r2 = QHBoxLayout()
        r2.setContentsMargins(0, 0, 0, 0)
        r2.setSpacing(6)

        lbl_ph = QLabel("Δφ", card)
        lbl_ph.setObjectName("MutedLabel")
        phase_slider = QSlider(Qt.Orientation.Horizontal, card)
        phase_slider.setRange(-180, 180)
        phase_slider.setValue(0)
        phase_slider.setMinimumWidth(140)

        phase_spin = QDoubleSpinBox(card)
        phase_spin.setObjectName("CompactSpin")
        phase_spin.setLocale(QLocale.c())
        phase_spin.setFixedHeight(26)
        phase_spin.setRange(-180.0, 180.0)
        phase_spin.setDecimals(1)
        phase_spin.setSingleStep(1.0)
        phase_spin.setSuffix("°")
        phase_spin.setValue(0.0)
        phase_spin.setMinimumWidth(78)

        r2.addWidget(lbl_ph)
        r2.addWidget(phase_slider, 1)
        r2.addWidget(phase_spin)
        outer.addLayout(r2)

        controls: dict[str, Any] = {
            "label": label,
            "delay_m_spin": delay_m_spin,
            "vf_spin": vf_spin,
            "delay_ns_spin": delay_ns_spin,
            "phase_slider": phase_slider,
            "phase_spin": phase_spin,
            "invert_chk": invert_chk,
        }
        self.source_controls.append(controls)

        # Bidirectional slider <-> spin sync, then live recompute.
        def _slider_to_spin(value: int, _spin=phase_spin) -> None:
            _spin.blockSignals(True)
            _spin.setValue(float(value))
            _spin.blockSignals(False)
            self._recompute_from_cache()

        def _spin_to_slider(value: float, _slider=phase_slider) -> None:
            _slider.blockSignals(True)
            _slider.setValue(int(round(value)))
            _slider.blockSignals(False)
            self._recompute_from_cache()

        phase_slider.valueChanged.connect(_slider_to_spin)
        phase_spin.valueChanged.connect(_spin_to_slider)
        delay_m_spin.valueChanged.connect(self._recompute_from_cache)
        vf_spin.valueChanged.connect(self._recompute_from_cache)
        delay_ns_spin.valueChanged.connect(self._recompute_from_cache)
        invert_chk.toggled.connect(self._recompute_from_cache)
        return card

    # ------------------------------------------------------------------
    # State / live preview (cache only — no solver calls)
    # ------------------------------------------------------------------
    def current_phases(self) -> list[SourcePhase]:
        phases: list[SourcePhase] = []
        for ctl in self.source_controls:
            phases.append(
                SourcePhase(
                    delay_m=float(ctl["delay_m_spin"].value()),
                    vf=float(ctl["vf_spin"].value()),
                    delay_s=float(ctl["delay_ns_spin"].value()) * 1.0e-9,
                    phase_deg=float(ctl["phase_spin"].value()),
                    invert=bool(ctl["invert_chk"].isChecked()),
                )
            )
        return phases

    def _extract_cut(self, sup: SuperposedField) -> tuple[list[float], list[float], str]:
        zen = np.asarray(self.basis.zenith_deg, dtype=float)
        az = np.asarray(self.basis.azimuth_deg, dtype=float)
        gain = np.asarray(sup.gain_dbi, dtype=float) if sup.gain_dbi is not None else None
        if gain is None or gain.shape != zen.shape:
            return [], [], ""
        cut = str(self.cut_combo.currentData() or "azimuth")
        if cut == "elevation":
            mask = np.isclose(az % 360.0, 0.0, atol=1e-6)
            order = np.argsort(zen[mask], kind="stable")
            angles = zen[mask][order]
            values = gain[mask][order]
            title = self._tr("Elevation (az=0°)", "Высота (az=0°)")
        else:
            mask = np.isclose(zen, 0.0, atol=1e-6)
            order = np.argsort(az[mask], kind="stable")
            angles = az[mask][order]
            values = gain[mask][order]
            title = self._tr("Azimuth (el=0°)", "Азимут (el=0°)")
        return [float(a) for a in angles], [float(v) for v in values], title

    def _update_summary(self, sup: SuperposedField) -> None:
        if sup.max_gain_dbi is None or sup.max_zenith_deg is None or sup.max_azimuth_deg is None:
            self.summary_lbl.setText("—")
            return
        p_acc = "—" if sup.p_acc_w is None else f"{sup.p_acc_w:.3f} W"
        self.summary_lbl.setText(
            f"Gmax: {sup.max_gain_dbi:.2f} dBi @ θ={sup.max_zenith_deg:.0f}°, "
            f"φ={sup.max_azimuth_deg:.0f}° · P_acc: {p_acc}"
        )

    def _recompute_from_cache(self, *_args: Any) -> None:
        sup = self.basis.evaluate(self.current_phases())
        self.last_superposed = sup
        angles, values, title = self._extract_cut(sup)
        if angles:
            self.pattern_plot.set_cut(angles, values, title)
        else:
            self.pattern_plot.clear(title)
        self._update_summary(sup)

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def _on_reset(self) -> None:
        for ctl in self.source_controls:
            for w in (
                ctl["delay_m_spin"],
                ctl["vf_spin"],
                ctl["delay_ns_spin"],
                ctl["phase_slider"],
                ctl["phase_spin"],
                ctl["invert_chk"],
            ):
                w.blockSignals(True)
            ctl["delay_m_spin"].setValue(0.0)
            ctl["vf_spin"].setValue(0.66)
            ctl["delay_ns_spin"].setValue(0.0)
            ctl["phase_slider"].setValue(0)
            ctl["phase_spin"].setValue(0.0)
            ctl["invert_chk"].setChecked(False)
            for w in (
                ctl["delay_m_spin"],
                ctl["vf_spin"],
                ctl["delay_ns_spin"],
                ctl["phase_slider"],
                ctl["phase_spin"],
                ctl["invert_chk"],
            ):
                w.blockSignals(False)
        self._recompute_from_cache()

    def _on_apply(self) -> None:
        new_doc = apply_phases_to_document(self.doc, self.current_phases(), self.freq_hz)
        self.apply_requested.emit(new_doc, self.summary_lbl.text())
