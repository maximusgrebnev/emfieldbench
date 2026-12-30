from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .i18n import CATALOG
from .theme import DARK_PALETTE

__all__ = ["ChartLegendStrip"]


def _tr(lang: str, key: str) -> str:
    catalog: Any = CATALOG
    try:
        entry = catalog.get(lang, {})
        if isinstance(entry, dict) and key in entry:
            return str(entry[key])
    except AttributeError:
        pass
    try:
        entry = catalog[lang]
        if isinstance(entry, dict) and key in entry:
            return str(entry[key])
    except (KeyError, TypeError):
        pass
    return key


class ChartLegendStrip(QFrame):
    """Compact legend / crosshair readout strip for a chart."""

    visibility_changed = Signal(dict)
    band_strip_toggled = Signal(bool)

    _TRACE_DEFS: tuple[tuple[str, str, str, bool], ...] = (
        ("unmatched", "rew_leg_unmatched", "accent", False),
        ("mask", "rew_leg_mask", "err_color", True),
        ("matched", "rew_leg_matched", "swr_trace", False),
        ("reference", "rew_leg_ref", "smith_gold", True),
    )

    def __init__(
        self,
        *,
        lang: str = "en",
        palette: dict[str, Any] | None = None,
        show_band_toggle: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("InfoCard")
        self._lang = lang
        self._palette: dict[str, Any] = dict(
            palette if palette is not None else DARK_PALETTE
        )
        self._design_readout = ""
        self._crosshair_active = False

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 4, 8, 4)
        root.setSpacing(4)

        # Compact 2-row grid for trace toggles so labels never clip on narrow panes.
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(2)
        self.trace_checks: dict[str, QCheckBox] = {}
        self._swatches: dict[str, QFrame] = {}
        for idx, (key, i18n_key, _color_key, _dashed) in enumerate(self._TRACE_DEFS):
            cell = QHBoxLayout()
            cell.setContentsMargins(0, 0, 0, 0)
            cell.setSpacing(5)
            swatch = QFrame()
            swatch.setFixedSize(16, 3)
            self._swatches[key] = swatch
            cell.addWidget(swatch)
            check = QCheckBox(_tr(lang, i18n_key))
            check.setChecked(True)
            check.toggled.connect(self._on_trace_toggled)
            self.trace_checks[key] = check
            cell.addWidget(check)
            cell.addStretch(1)
            grid.addLayout(cell, idx // 2, idx % 2)

        if show_band_toggle:
            self.band_strip_check: QCheckBox | None = QCheckBox(
                _tr(lang, "rew_leg_bands")
            )
            self.band_strip_check.setChecked(True)
            self.band_strip_check.toggled.connect(
                lambda checked: self.band_strip_toggled.emit(checked)
            )
            grid.addWidget(self.band_strip_check, 0, 2, Qt.AlignmentFlag.AlignRight)
        else:
            self.band_strip_check = None
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        root.addLayout(grid)

        # Row 2: pill badge + monospace readout.
        row2 = QHBoxLayout()
        row2.setContentsMargins(0, 0, 0, 0)
        row2.setSpacing(8)
        self.pill_label = QLabel(_tr(lang, "rew_leg_design"))
        self.pill_label.setFixedHeight(20)
        row2.addWidget(self.pill_label, 0, Qt.AlignmentFlag.AlignVCenter)
        self.readout_label = QLabel()
        from .theme import MONO_FONT_FAMILY

        mono = QFont(MONO_FONT_FAMILY)
        mono.setStyleHint(QFont.StyleHint.Monospace)
        self.readout_label.setFont(mono)
        self.readout_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.readout_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        row2.addWidget(self.readout_label, 1)
        root.addLayout(row2)

        self.apply_palette(self._palette)
        self._style_pill(accent=False)

    # -- internal helpers -------------------------------------------------
    def _on_trace_toggled(self, _checked: bool) -> None:
        self.visibility_changed.emit(self.trace_visibility())

    def _color(self, key: str, fallback: str) -> str:
        value = self._palette.get(key, fallback)
        return str(value) if value else fallback

    def _style_swatch(self, key: str, color_key: str, dashed: bool) -> None:
        color = self._color(color_key, "#888888")
        style = (
            f"border: none; border-bottom: 2px dashed {color};"
            if dashed
            else f"border: none; border-bottom: 2px solid {color};"
        )
        self._swatches[key].setStyleSheet(style)

    def _style_pill(self, *, accent: bool) -> None:
        inst = bool(self._palette.get("instrument_mode", False))
        if accent:
            bg = self._color("accent", "#0A84FF")
            fg = self._color("accent_fg", "#FFFFFF")
            border = bg
        else:
            bg = self._color("pill_bg", "#2C2C2E")
            fg = self._color("muted", "#98989D")
            border = self._color("border", "#38383A")
        rad = "2px" if inst else "6px"
        self.pill_label.setStyleSheet(
            f"QLabel {{ background-color: {bg}; color: {fg}; border: 1px solid {border};"
            f" border-radius: {rad}; padding: 2px 8px; font-size: 11px; font-weight: 700; }}"
        )

    # -- public API -------------------------------------------------------
    def trace_visibility(self) -> dict[str, bool]:
        return {key: check.isChecked() for key, check in self.trace_checks.items()}

    def trace_visible(self, key: str) -> bool:
        check = self.trace_checks.get(key)
        return bool(check.isChecked()) if check is not None else False

    def set_trace_visible(self, key: str, visible: bool) -> None:
        check = self.trace_checks.get(key)
        if check is not None and check.isChecked() != visible:
            check.setChecked(visible)

    def set_trace_available(self, key: str, available: bool) -> None:
        check = self.trace_checks.get(key)
        if check is not None:
            check.setEnabled(available)

    def set_design_readout(self, text: str) -> None:
        self._design_readout = text
        if not self._crosshair_active:
            self.readout_label.setText(text)

    def set_crosshair_readout(
        self, text: str | None, *, pill_text: str = ""
    ) -> None:
        if text is None:
            self._crosshair_active = False
            self.readout_label.setText(self._design_readout)
            self.pill_label.setText(_tr(self._lang, "rew_leg_design"))
            self._style_pill(accent=False)
        else:
            self._crosshair_active = True
            self.readout_label.setText(text)
            self.pill_label.setText(pill_text)
            self._style_pill(accent=True)

    def is_crosshair_active(self) -> bool:
        return self._crosshair_active

    def apply_palette(self, palette: dict[str, Any]) -> None:
        self._palette = dict(palette)
        for key, _i18n, color_key, dashed in self._TRACE_DEFS:
            if key in self._swatches:
                self._style_swatch(key, color_key, dashed)
        self._style_pill(accent=self._crosshair_active)

    def retranslate_ui(self, lang: str) -> None:
        self._lang = lang
        for key, i18n_key, _color_key, _dashed in self._TRACE_DEFS:
            check = self.trace_checks.get(key)
            if check is not None:
                check.setText(_tr(lang, i18n_key))
        if self.band_strip_check is not None:
            self.band_strip_check.setText(_tr(lang, "rew_leg_bands"))
        if not self._crosshair_active:
            self.pill_label.setText(_tr(self._lang, "rew_leg_design"))
