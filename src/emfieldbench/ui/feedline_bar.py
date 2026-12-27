"""Reference-plane Feedline / Balun setup card (AFB-03 §3).

Hosted once in the Left ``Solve / Sweep`` panel as the single source of truth
for Smith, Sweep (Impedance/SWR), and TDR. Collapses to a slim single row when
``Antenna Terminals`` is selected, and expands in-place to reveal Balun, Cable,
Length, and live line-loss / delivered-power readout when ``Shack End`` is
active. Never mutates ``Solution.zin`` — display-plane post-processing only.
"""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..analysis.feedline import (
    BALUN_RATIOS,
    CABLE_PRESETS,
    FeedlineResult,
    FeedlineSpec,
)
from .controls import CleanComboBox, disable_wheel_scroll
from .i18n import CATALOG

__all__ = ["FeedlineBarWidget"]


class FeedlineBarWidget(QFrame):
    """Collapsible Reference Plane (Antenna Terminals vs Transceiver End) card."""

    state_changed = Signal()

    def __init__(
        self,
        *,
        lang: str = "en",
        pal: dict[str, str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("InfoCard")
        self._lang = lang
        self._pal = pal or {}
        self._last_result: FeedlineResult | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 6, 10, 6)
        root.setSpacing(5)

        row1 = QHBoxLayout()
        row1.setContentsMargins(0, 0, 0, 0)
        row1.setSpacing(6)

        self.plane_lbl = QLabel(self)
        self.plane_combo = CleanComboBox(self)
        self.plane_combo.setObjectName("CompactCombo")
        self.plane_combo.setFixedHeight(26)
        self.plane_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        self.plane_combo.addItem("", "antenna")
        self.plane_combo.addItem("", "shack")
        self.plane_combo.setMinimumWidth(160)

        self.balun_lbl = QLabel(self)
        self.balun_combo = CleanComboBox(self)
        self.balun_combo.setObjectName("CompactCombo")
        self.balun_combo.setFixedHeight(26)
        self.balun_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        for ratio in BALUN_RATIOS:
            self.balun_combo.addItem(ratio, ratio)
        self.balun_combo.setMinimumWidth(64)

        row1.addWidget(self.plane_lbl)
        row1.addWidget(self.plane_combo)
        row1.addWidget(self.balun_lbl)
        row1.addWidget(self.balun_combo)
        row1.addStretch(1)
        root.addLayout(row1)

        self._shack_details = QWidget(self)
        self._shack_details.setObjectName("RowWrap")
        row2 = QHBoxLayout(self._shack_details)
        row2.setContentsMargins(0, 0, 0, 0)
        row2.setSpacing(6)

        self.cable_lbl = QLabel(self._shack_details)
        self.cable_combo = CleanComboBox(self._shack_details)
        self.cable_combo.setObjectName("CompactCombo")
        self.cable_combo.setFixedHeight(26)
        self.cable_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        for key, preset in CABLE_PRESETS.items():
            self.cable_combo.addItem(preset.label, key)
        self.cable_combo.setMinimumWidth(160)

        self.length_lbl = QLabel(self._shack_details)
        self.length_spin = QDoubleSpinBox(self._shack_details)
        self.length_spin.setObjectName("CompactSpin")
        self.length_spin.setFixedHeight(26)
        self.length_spin.setRange(0.0, 500.0)
        self.length_spin.setSingleStep(1.0)
        self.length_spin.setDecimals(2)
        self.length_spin.setValue(0.0)
        self.length_spin.setSuffix(" m")
        self.length_spin.setMinimumWidth(88)
        self.length_spin.setMaximumWidth(112)

        row2.addWidget(self.cable_lbl)
        row2.addWidget(self.cable_combo)
        row2.addWidget(self.length_lbl)
        row2.addWidget(self.length_spin)
        row2.addStretch(1)
        root.addWidget(self._shack_details)

        self.badge_lbl = QLabel(self)
        self.badge_lbl.setObjectName("MutedLabel")
        self.badge_lbl.setWordWrap(True)
        self.badge_lbl.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        root.addWidget(self.badge_lbl)

        self.plane_combo.currentIndexChanged.connect(self._on_any_change)
        self.balun_combo.currentIndexChanged.connect(self._on_any_change)
        self.cable_combo.currentIndexChanged.connect(self._on_any_change)
        self.length_spin.valueChanged.connect(self._on_any_change)

        disable_wheel_scroll(self)
        self._sync_enabled()
        self.retranslate_ui(self._lang)
        self.apply_palette(self._pal)

    def _tr(self, key: str, fallback: str) -> str:
        return CATALOG.get(self._lang, CATALOG["en"]).get(key, fallback)

    def _sync_enabled(self) -> None:
        shack = self.is_shack_plane()
        self.balun_combo.setEnabled(shack)
        self.cable_combo.setEnabled(shack)
        self.length_spin.setEnabled(shack)
        self.balun_lbl.setVisible(shack)
        self.balun_combo.setVisible(shack)
        self._shack_details.setVisible(shack)
        self.badge_lbl.setVisible(shack)

    def _on_any_change(self, *_args) -> None:
        self._sync_enabled()
        if not self.is_shack_plane():
            self._last_result = None
            self._refresh_badge()
        self.state_changed.emit()

    def is_shack_plane(self) -> bool:
        return str(self.plane_combo.currentData() or "antenna") == "shack"

    def current_spec(self, *, zref_ohm: float = 50.0) -> FeedlineSpec:
        return FeedlineSpec(
            cable=str(self.cable_combo.currentData() or "ideal_50"),
            length_m=float(self.length_spin.value()),
            balun_ratio=str(self.balun_combo.currentData() or "1:1"),
            zref_ohm=float(zref_ohm),
        )

    def short_chip_text(self) -> str:
        """Compact one-line chip text shown on Right Smith/Sweep when Shack is active."""
        if not self.is_shack_plane():
            return ""
        spec = self.current_spec()
        preset = CABLE_PRESETS.get(spec.cable)
        c_lbl = preset.label if preset is not None else spec.cable
        u = "м" if self._lang == "ru" else "m"
        prefix = "Передатчик" if self._lang == "ru" else "Shack"
        return f"{prefix}: {c_lbl} · {spec.length_m:g} {u} · {spec.balun_ratio}"

    def set_state(
        self,
        *,
        shack: bool,
        cable: str,
        length_m: float,
        balun_ratio: str,
    ) -> None:
        """Synchronize controls silently."""
        for w in (
            self.plane_combo,
            self.balun_combo,
            self.cable_combo,
            self.length_spin,
        ):
            w.blockSignals(True)
        try:
            idx_p = self.plane_combo.findData("shack" if shack else "antenna")
            if idx_p >= 0:
                self.plane_combo.setCurrentIndex(idx_p)
            idx_b = self.balun_combo.findData(str(balun_ratio))
            if idx_b >= 0:
                self.balun_combo.setCurrentIndex(idx_b)
            idx_c = self.cable_combo.findData(str(cable))
            if idx_c >= 0:
                self.cable_combo.setCurrentIndex(idx_c)
            self.length_spin.setValue(float(length_m))
        finally:
            for w in (
                self.plane_combo,
                self.balun_combo,
                self.cable_combo,
                self.length_spin,
            ):
                w.blockSignals(False)
        self._sync_enabled()
        if not shack:
            self._last_result = None
        self._refresh_badge()

    def set_result_badge(self, result: FeedlineResult | None) -> None:
        self._last_result = result
        self._refresh_badge()

    def _refresh_badge(self) -> None:
        if not self.is_shack_plane():
            self.badge_lbl.setText(
                self._tr("fl_badge_antenna", "Plane: Antenna Terminals")
            )
            return
        res = self._last_result
        if res is None:
            self.badge_lbl.setText(
                self._tr("fl_badge_shack_idle", "Plane: Transceiver End")
            )
            return
        tpl = self._tr(
            "fl_badge_shack",
            "Transceiver End · Line Loss: {loss:.2f} dB · Power to Antenna: {pwr:.1f}%",
        )
        self.badge_lbl.setText(
            tpl.format(
                loss=float(res.line_loss_db),
                pwr=float(res.delivered_power_fraction) * 100.0,
            )
        )

    def apply_palette(self, pal: dict[str, str]) -> None:
        self._pal = pal or {}
        muted = self._pal.get("muted", "#6E7380")
        accent = self._pal.get("accent", "#007AFF")
        col = accent if self.is_shack_plane() else muted
        self.badge_lbl.setStyleSheet(f"color: {col}; font-weight: 600;")

    def retranslate_ui(self, lang: str) -> None:
        self._lang = lang
        self.plane_lbl.setText(self._tr("fl_plane_lbl", "Plane:"))
        self.plane_combo.blockSignals(True)
        self.plane_combo.setItemText(
            0, self._tr("fl_plane_antenna", "Antenna Terminals")
        )
        self.plane_combo.setItemText(
            1, self._tr("fl_plane_shack", "Transceiver End (Shack)")
        )
        self.plane_combo.blockSignals(False)
        self.balun_lbl.setText(self._tr("fl_balun", "Balun:"))
        self.cable_lbl.setText(self._tr("fl_cable", "Cable:"))
        self.length_lbl.setText(self._tr("fl_length", "L:"))
        self._refresh_badge()
