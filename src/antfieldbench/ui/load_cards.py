from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..formulation.loads import load_impedance, trap_self_resonance_hz
from ..model.errors import ModelGuardError
from .i18n import CATALOG
from .theme import DARK_PALETTE

__all__ = [
    "LoadCardWidget",
    "LoadCardsStrip",
    "MiniReactanceWidget",
    "load_reactance_curve",
    "step_load_param",
]

_KIND_COLORS = {
    "rlc": "#0A84FF",
    "trap": "#FF9F0A",
    "rjx": "#30D158",
    "laplace": "#BF5AF2",
}


def _as_dict(load: Any) -> dict[str, Any]:
    if hasattr(load, "to_dict"):
        return dict(load.to_dict())
    return dict(load)


def load_reactance_curve(
    load_dict: dict[str, Any],
    f_center_hz: float,
    *,
    span_frac: float = 0.20,
    n_pts: int = 41,
) -> tuple[np.ndarray, np.ndarray]:
    d = _as_dict(load_dict)
    freqs_hz = np.linspace(
        f_center_hz * (1.0 - span_frac),
        f_center_hz * (1.0 + span_frac),
        max(int(n_pts), 5),
    ).astype(np.float64)
    freqs_hz = np.maximum(freqs_hz, 1.0 + 1e-9)
    # Ensure strictly > 1.0
    freqs_hz = np.where(freqs_hz <= 1.0, 1.0 + 1e-9, freqs_hz)
    kind = d.get("kind", "")
    params = d.get("params", {}) or {}
    x_ohm = np.full(freqs_hz.shape, np.nan, dtype=np.float64)
    for i, f in enumerate(freqs_hz):
        try:
            z = load_impedance(kind, params, 2.0 * math.pi * float(f))
            x_ohm[i] = float(np.imag(z))
        except (ModelGuardError, ZeroDivisionError, ValueError, TypeError):
            x_ohm[i] = np.nan
    return freqs_hz.astype(np.float64), x_ohm.astype(np.float64)


def step_load_param(
    load_dict: dict[str, Any], field: str, delta: float
) -> dict[str, Any]:
    if hasattr(load_dict, "to_dict"):
        d = copy.deepcopy(load_dict.to_dict())
    else:
        d = copy.deepcopy(load_dict)
    kind = d["kind"]
    p = d["params"]
    if kind == "laplace":
        raise ModelGuardError("laplace loads are read-only in tuning cards")
    if kind == "rlc":
        if field == "l_uh":
            p["l_h"] = max(0.0, float(p.get("l_h", 0.0)) + float(delta) * 1e-6)
        elif field == "c_pf":
            p["c_f"] = max(0.0, float(p.get("c_f", 0.0)) + float(delta) * 1e-12)
        elif field == "r_ohm":
            p["r_ohm"] = max(0.0, float(p.get("r_ohm", 0.0)) + float(delta))
        else:
            return d
        if (
            float(p.get("r_ohm", 0.0)) <= 0.0
            and float(p.get("l_h", 0.0)) <= 0.0
            and float(p.get("c_f", 0.0)) <= 0.0
        ):
            scale = 1e-6 if field == "l_uh" else 1e-12 if field == "c_pf" else 1.0
            floor = max(1e-12, abs(float(delta)) * scale)
            if field == "l_uh":
                p["l_h"] = floor
            elif field == "c_pf":
                p["c_f"] = floor
            else:
                p["r_ohm"] = floor
    elif kind == "trap":
        if field == "l_uh":
            p["l_uh"] = max(0.01, float(p["l_uh"]) + float(delta))
        elif field == "c_pf":
            p["c_pf"] = max(0.5, float(p["c_pf"]) + float(delta))
        elif field == "f0_mhz":
            f0_mhz = trap_self_resonance_hz(
                float(p["l_uh"]), float(p["c_pf"])
            ) / 1e6
            new_f0_hz = max(0.1, f0_mhz + float(delta)) * 1e6
            l_h = float(p["l_uh"]) * 1e-6
            c_f = 1.0 / ((2.0 * math.pi * new_f0_hz) ** 2 * l_h)
            p["c_pf"] = max(0.5, c_f * 1e12)
    elif kind == "rjx":
        if field == "r_ohm":
            p["r_ohm"] = max(0.0, float(p.get("r_ohm", 0.0)) + float(delta))
        elif field == "x_ohm":
            p["x_ohm"] = float(p.get("x_ohm", 0.0)) + float(delta)
    return d


def _tr(lang: str, key: str, default: str) -> str:
    try:
        return CATALOG.get(lang, {}).get(key, CATALOG.get("en", {}).get(key, default))
    except Exception:
        return default


class MiniReactanceWidget(QWidget):
    def __init__(
        self,
        freqs_hz: np.ndarray | None = None,
        x_ohm: np.ndarray | None = None,
        f_center_hz: float = 0.0,
        accent_color: str = "#0A84FF",
        palette: dict[str, Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setFixedHeight(34)
        self.setMinimumWidth(150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.freqs_hz = (
            np.asarray(freqs_hz, dtype=np.float64)
            if freqs_hz is not None
            else np.array([], dtype=np.float64)
        )
        self.x_ohm = (
            np.asarray(x_ohm, dtype=np.float64)
            if x_ohm is not None
            else np.array([], dtype=np.float64)
        )
        self.f_center_hz = float(f_center_hz)
        self.accent_color = str(accent_color)
        self.palette = dict(palette) if palette else dict(DARK_PALETTE)

    def set_data(
        self,
        freqs_hz: np.ndarray,
        x_ohm: np.ndarray,
        f_center_hz: float,
        accent_color: str | None = None,
    ) -> None:
        self.freqs_hz = np.asarray(freqs_hz, dtype=np.float64)
        self.x_ohm = np.asarray(x_ohm, dtype=np.float64)
        self.f_center_hz = float(f_center_hz)
        if accent_color:
            self.accent_color = str(accent_color)
        self.update()

    def paintEvent(self, event: Any) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self.rect()
        bg = self.palette.get("axes_bg", self.palette.get("plot_bg", "#1C1C1E"))
        painter.fillRect(rect, QColor(str(bg)))
        border_col = QColor(str(self.palette.get("border", "#38383A")))
        painter.setPen(QPen(border_col, 1))
        painter.drawRect(rect.adjusted(0, 0, -1, -1))
        # Zero line
        zero_y = rect.height() // 2
        pen = QPen(QColor(128, 128, 128, 160))
        pen.setStyle(Qt.PenStyle.DashLine)
        pen.setWidth(1)
        painter.setPen(pen)
        painter.drawLine(rect.left() + 4, zero_y, rect.right() - 4, zero_y)
        # Center freq line
        if self.freqs_hz.size >= 2 and self.f_center_hz > 0:
            f0 = float(self.freqs_hz[0])
            f1 = float(self.freqs_hz[-1])
            if f1 > f0:
                cx = int(rect.left() + 4 + (self.f_center_hz - f0) / (f1 - f0) * (rect.width() - 8))
                painter.drawLine(cx, rect.top() + 2, cx, rect.bottom() - 2)
        finite = np.isfinite(self.x_ohm)
        if self.x_ohm.size < 2 or not np.any(finite):
            return
        vals = np.where(finite, self.x_ohm, np.nan)
        vmax = float(np.nanmax(np.abs(vals))) if np.any(finite) else 0.0
        if not math.isfinite(vmax) or vmax <= 0:
            vmax = 1.0
        vmax = max(vmax, 1.0)
        path = QPainterPath()
        started = False
        prev_x_val = 0.0
        for f, x in zip(self.freqs_hz, self.x_ohm, strict=False):
            if not math.isfinite(float(x)) or not math.isfinite(float(f)):
                started = False
                continue
            span = max(float(self.freqs_hz[-1]) - float(self.freqs_hz[0]), 1e-12)
            px = rect.left() + 4 + (float(f) - float(self.freqs_hz[0])) / span * (rect.width() - 8)
            py = zero_y - float(x) / vmax * (rect.height() / 2 - 4)
            if not started:
                path.moveTo(px, py)
                started = True
            elif abs(float(x) - prev_x_val) > 4.0 * vmax:  # huge jump break
                path.moveTo(px, py)
            else:
                path.lineTo(px, py)
            prev_x_val = float(x)
        pen2 = QPen(QColor(self.accent_color))
        pen2.setWidth(2)
        painter.setPen(pen2)
        painter.drawPath(path)


class LoadCardWidget(QFrame):
    param_stepped = Signal(int, dict)
    bypass_toggled = Signal(str, bool)

    def __init__(
        self,
        load_dict: dict[str, Any],
        load_index: int,
        slot_key: str,
        f_center_hz: float,
        bypassed: bool = False,
        lang: str = "en",
        palette: dict[str, Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.load_dict = _as_dict(load_dict)
        self.load_index = int(load_index)
        self.slot_key = str(slot_key)
        self.f_center_hz = float(f_center_hz)
        self.bypassed = bool(bypassed)
        self.lang = lang
        self.palette = dict(palette) if palette else dict(DARK_PALETTE)
        self.stepper_buttons: dict[str, tuple[QPushButton, QPushButton]] = {}
        self._value_labels: dict[str, QLabel] = {}
        self._step_defs: list[tuple[str, str, float]] = []
        self.setObjectName("InfoCard")
        self.setMinimumWidth(226)
        self.setMaximumWidth(252)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        self._build()

    def _build(self) -> None:
        kind = str(self.load_dict.get("kind", ""))
        color = _KIND_COLORS.get(kind, "#888888")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 2, 8, 6)
        layout.setSpacing(3)
        bar = QFrame(self)
        bar.setFixedHeight(3)
        bar.setStyleSheet(f"background-color: {color}; border: none;")
        layout.addWidget(bar)
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        title = QLabel(
            f"W{self.load_dict.get('wire', '?')} "
            f"P{self.load_dict.get('pulse', '?')} · {kind.upper()}"
        )
        font = title.font()
        font.setBold(True)
        title.setFont(font)
        header.addWidget(title)
        header.addStretch(1)
        self.bypass_chk = QCheckBox(_tr(self.lang, "lc_bypass", "Bypass"))
        self.bypass_chk.setChecked(self.bypassed)
        self.bypass_chk.toggled.connect(self._on_bypass)
        header.addWidget(self.bypass_chk)
        layout.addLayout(header)
        freqs, xs = load_reactance_curve(self.load_dict, self.f_center_hz)
        self.mini_plot = MiniReactanceWidget(
            freqs, xs, self.f_center_hz, color, self.palette, self
        )
        layout.addWidget(self.mini_plot)
        self._build_steppers(layout)
        self._apply_bypass_state()

    def _build_steppers(self, layout: QVBoxLayout) -> None:
        kind = str(self.load_dict.get("kind", ""))
        if kind == "rlc":
            self._step_defs = [
                ("l_uh", "L [µH]", 0.1),
                ("c_pf", "C [pF]", 1.0),
                ("r_ohm", "R [Ω]", 1.0),
            ]
        elif kind == "trap":
            self._step_defs = [
                ("f0_mhz", "f₀ [MHz]", 0.05),
                ("l_uh", "L [µH]", 0.1),
                ("c_pf", "C [pF]", 1.0),
            ]
        elif kind == "rjx":
            self._step_defs = [
                ("r_ohm", "R [Ω]", 1.0),
                ("x_ohm", "X [Ω]", 2.0),
            ]
        elif kind == "laplace":
            note = QLabel(_tr(self.lang, "lc_laplace_ro", "Laplace loads are read-only."))
            note.setWordWrap(True)
            layout.addWidget(note)
            return
        step_qss = "padding: 0px; font-weight: 700; font-size: 13px;"
        for field, label_text, delta in self._step_defs:
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(4)
            lbl = QLabel(label_text)
            row.addWidget(lbl)
            row.addStretch(1)
            minus = QPushButton("−")
            minus.setObjectName("ToolButton")
            minus.setStyleSheet(step_qss)
            minus.setFixedSize(24, 21)
            plus = QPushButton("+")
            plus.setObjectName("ToolButton")
            plus.setStyleSheet(step_qss)
            plus.setFixedSize(24, 21)
            val = QLabel(self._format_value(field))
            val.setAlignment(Qt.AlignmentFlag.AlignCenter)
            val.setMinimumWidth(52)
            row.addWidget(minus)
            row.addWidget(val)
            row.addWidget(plus)
            layout.addLayout(row)
            self.stepper_buttons[field] = (minus, plus)
            self._value_labels[field] = val
            minus.clicked.connect(lambda _=False, f=field, d=delta: self._step(f, -d))
            plus.clicked.connect(lambda _=False, f=field, d=delta: self._step(f, d))

    def _format_value(self, field: str) -> str:
        p = self.load_dict.get("params", {}) or {}
        try:
            if field == "l_uh":
                if "l_h" in p:
                    return f"{float(p['l_h']) * 1e6:.2f}"
                return f"{float(p.get('l_uh', 0.0)):.2f}"
            if field == "c_pf":
                if "c_f" in p:
                    return f"{float(p['c_f']) * 1e12:.1f}"
                return f"{float(p.get('c_pf', 0.0)):.1f}"
            if field == "f0_mhz":
                return f"{trap_self_resonance_hz(float(p['l_uh']), float(p['c_pf'])) / 1e6:.3f}"
            return f"{float(p.get(field, 0.0)):.2f}"
        except Exception:
            return "—"

    def _step(self, field: str, delta: float) -> None:
        try:
            updated = step_load_param(self.load_dict, field, delta)
        except ModelGuardError:
            return
        self.load_dict = updated
        for f, lbl in self._value_labels.items():
            lbl.setText(self._format_value(f))
        freqs, xs = load_reactance_curve(self.load_dict, self.f_center_hz)
        self.mini_plot.set_data(freqs, xs, self.f_center_hz)
        self.param_stepped.emit(self.load_index, updated)

    def _on_bypass(self, checked: bool) -> None:
        self.bypassed = bool(checked)
        self._apply_bypass_state()
        self.bypass_toggled.emit(self.slot_key, bool(checked))

    def _apply_bypass_state(self) -> None:
        for minus, plus in self.stepper_buttons.values():
            minus.setEnabled(not self.bypassed)
            plus.setEnabled(not self.bypassed)
        if self.bypassed:
            muted = str(self.palette.get("muted", "#8E8E93"))
            bg = str(self.palette.get("panel_bg", "#1C1C1E"))
            self.setStyleSheet(
                f"QFrame#InfoCard {{ background: {bg}; border: 1px dashed {muted}; }}"
                f" QLabel {{ color: {muted}; }}"
            )
        else:
            self.setStyleSheet("")

    def apply_palette(self, palette: dict[str, Any]) -> None:
        self.palette = dict(palette)
        self.mini_plot.palette = dict(palette)
        self.mini_plot.update()

    def retranslate_ui(self, lang: str) -> None:
        self.lang = lang
        self.bypass_chk.setText(_tr(lang, "lc_bypass", "Bypass"))


class LoadCardsStrip(QWidget):
    load_stepped = Signal(int, dict)
    load_bypass_toggled = Signal(str, bool)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        lang: str = "en",
        palette: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(parent)
        self.lang = lang
        self.palette = dict(palette) if palette else dict(DARK_PALETTE)
        self.cards: list[LoadCardWidget] = []
        self._f_center_hz = 0.0
        self._active_loads: list[dict[str, Any]] = []
        self._bypassed_map: dict[str, dict[str, Any]] | None = None
        self._is_surface = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._content = QWidget(self.scroll)
        self._row = QHBoxLayout(self._content)
        self._row.setContentsMargins(0, 0, 0, 0)
        self._row.setSpacing(6)
        self._row.addStretch(1)
        self.scroll.setWidget(self._content)
        layout.addWidget(self.scroll)
        self.empty_label = QLabel(_tr(lang, "lc_empty", "No lumped loads."))
        self.empty_label.setObjectName("MutedLabel")
        self.empty_label.setWordWrap(True)
        self.empty_label.setVisible(False)
        layout.addWidget(self.empty_label)

    def set_loads(
        self,
        active_loads: list[dict[str, Any]],
        *,
        f_center_hz: float,
        bypassed_map: dict[str, dict[str, Any]] | None = None,
        is_surface: bool = False,
    ) -> None:
        self._active_loads = list(active_loads)
        self._f_center_hz = float(f_center_hz)
        self._bypassed_map = bypassed_map
        self._is_surface = bool(is_surface)
        self._rebuild()

    def _rebuild(self) -> None:
        for card in self.cards:
            self._row.removeWidget(card)
            card.hide()
            card.setParent(None)
            card.deleteLater()
        self.cards = []
        if self._is_surface:
            self.setVisible(False)
            return
        self.setVisible(True)
        entries: list[tuple[dict[str, Any], int, str, bool]] = []
        for idx, ld in enumerate(self._active_loads):
            d = _as_dict(ld)
            key = f"{d.get('wire')}:{d.get('pulse')}:{d.get('kind')}"
            entries.append((d, idx, key, False))
        if self._bypassed_map:
            for key, ld in self._bypassed_map.items():
                d = _as_dict(ld)
                entries.append((d, len(entries), str(key), True))
        # Remove stretch before adding cards
        while self._row.count():
            item = self._row.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self.empty_label.setVisible(not entries)
        self.scroll.setVisible(bool(entries))
        for d, idx, key, bypassed in entries:
            card = LoadCardWidget(
                d, idx, key, self._f_center_hz, bypassed=bypassed,
                lang=self.lang, palette=self.palette,
            )
            card.param_stepped.connect(self.load_stepped.emit)
            card.bypass_toggled.connect(self.load_bypass_toggled.emit)
            self._row.addWidget(card)
            self.cards.append(card)
        self._row.addStretch(1)

    def apply_palette(self, palette: dict[str, Any]) -> None:
        self.palette = dict(palette)
        for card in self.cards:
            card.apply_palette(palette)

    def retranslate_ui(self, lang: str) -> None:
        self.lang = lang
        self.empty_label.setText(_tr(lang, "lc_empty", "No lumped loads."))
        for card in self.cards:
            card.retranslate_ui(lang)
