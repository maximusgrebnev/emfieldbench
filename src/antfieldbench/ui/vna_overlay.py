"""Compact NanoVNA ``.s1p`` overlay bar (AFB-09 §3/§5).

Embeddable two-row strip for Sweep / Smith tabs: import a Touchstone
1-port file, optionally watch it for rewrites (opt-in, off by default),
show a simulated-vs-measured delta readout, and pick trace-math
operations.  Parsing stays headless in :mod:`antfieldbench.io.touchstone`;
this widget only owns the GUI state and the ``QFileSystemWatcher``.
"""
from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Any

from PySide6.QtCore import QFileSystemWatcher, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..analysis.trace_math import VnaSimDelta
from ..io.touchstone import Touchstone1Port, read_s1p
from ..model.document import ProjectFileError
from .controls import CleanComboBox, disable_wheel_scroll
from .theme import DARK_PALETTE, build_qss

__all__ = ["VnaOverlayBarWidget"]

# (data value, EN label, RU label)
_MATH_OPS: tuple[tuple[str, str, str], ...] = (
    ("off", "Off", "Выкл"),
    ("diff", "A − B (SWR / dB)", "A − B (КСВ / дБ)"),
    ("z_err", "|Z_A − Z_B| [Ω]", "|Z_A − Z_B| [Ом]"),
    ("xpd", "XPD (Co − Cross)", "XPD (Осн. − Кросс)"),
)
_MATH_SOURCES: tuple[tuple[str, str, str], ...] = (
    ("sim", "Simulated", "Расчёт"),
    ("vna", "Measured (.s1p)", "Измерение (.s1p)"),
    ("matched", "Matched / Feedline", "Согласовано / Фидер"),
    ("ref", "Reference Rev", "Эталон (ревизия)"),
)


class VnaOverlayBarWidget(QFrame):
    """Two-row VNA import / watch / trace-math bar."""

    vna_data_changed = Signal(object)
    trace_math_changed = Signal(dict)
    error_occurred = Signal(str)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        lang: str = "en",
        palette: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("InfoCard")
        self._lang = lang if lang in ("en", "ru") else "en"
        self._pal: dict[str, Any] = palette or DARK_PALETTE

        self.vna_data: Touchstone1Port | None = None
        self.vna_path: str | None = None
        self.last_error: str = ""
        self._zref_ohm: float = 50.0
        self._delta: VnaSimDelta | None = None
        self._has_error: bool = False

        self.watcher = QFileSystemWatcher(self)
        self.watcher.fileChanged.connect(self.reload_watched)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 6, 10, 6)
        root.setSpacing(5)

        # --- Row 1: import / clear / watch / status ---------------------
        row1 = QHBoxLayout()
        row1.setContentsMargins(0, 0, 0, 0)
        row1.setSpacing(6)

        self.import_btn = QPushButton(self)
        self.import_btn.setObjectName("ToolButton")
        self.import_btn.setFixedHeight(26)
        self.import_btn.clicked.connect(self._on_import_clicked)

        self.clear_btn = QPushButton(self)
        self.clear_btn.setObjectName("ToolButton")
        self.clear_btn.setFixedHeight(26)
        self.clear_btn.setEnabled(False)
        self.clear_btn.clicked.connect(self.clear_vna)

        self.watch_chk = QCheckBox(self)
        self.watch_chk.setChecked(False)
        self.watch_chk.toggled.connect(self.set_watch_enabled)

        self.status_lbl = QLabel(self)
        self.status_lbl.setObjectName("MutedLabel")
        self.status_lbl.setWordWrap(True)
        self.status_lbl.setSizePolicy(
            self.status_lbl.sizePolicy().horizontalPolicy(),
            self.status_lbl.sizePolicy().verticalPolicy(),
        )
        row1.addWidget(self.import_btn)
        row1.addWidget(self.clear_btn)
        row1.addWidget(self.watch_chk)
        row1.addWidget(self.status_lbl, 1)
        root.addLayout(row1)

        # --- Row 2: trace math ------------------------------------------
        row2 = QHBoxLayout()
        row2.setContentsMargins(0, 0, 0, 0)
        row2.setSpacing(6)

        self.math_op_combo = CleanComboBox(self)
        self.math_op_combo.setObjectName("CompactCombo")
        self.math_op_combo.setFixedHeight(26)
        self.math_op_combo.setMinimumWidth(170)
        self.math_op_combo.currentIndexChanged.connect(self._on_math_changed)

        self.math_a_combo = CleanComboBox(self)
        self.math_a_combo.setObjectName("CompactCombo")
        self.math_a_combo.setFixedHeight(26)
        self.math_a_combo.setMinimumWidth(150)
        self.math_a_combo.currentIndexChanged.connect(self._on_math_changed)

        self.math_b_combo = CleanComboBox(self)
        self.math_b_combo.setObjectName("CompactCombo")
        self.math_b_combo.setFixedHeight(26)
        self.math_b_combo.setMinimumWidth(150)
        self.math_b_combo.currentIndexChanged.connect(self._on_math_changed)

        row2.addWidget(self.math_op_combo)
        row2.addWidget(self.math_a_combo)
        row2.addWidget(self.math_b_combo)
        row2.addStretch(1)
        root.addLayout(row2)

        self._populate_combos()
        self._sync_math_enabled()
        self._refresh_status()
        self.set_palette(self._pal)
        self.set_lang(self._lang)
        disable_wheel_scroll(self)

    # ------------------------------------------------------------------
    # Localization / palette
    # ------------------------------------------------------------------
    def _tr(self, en: str, ru: str) -> str:
        return ru if self._lang == "ru" else en

    def set_lang(self, lang: str) -> None:
        self._lang = lang if lang in ("en", "ru") else "en"
        self.import_btn.setText(self._tr("Import .s1p…", "Импорт .s1p…"))
        self.clear_btn.setText(self._tr("Clear VNA", "Очистить VNA"))
        self.watch_chk.setText(
            self._tr("Live VNA Watch", "Авто-обновление VNA")
        )
        self._populate_combos()
        self._sync_math_enabled()
        self._refresh_status()

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = dict(palette) if palette else DARK_PALETTE
        with contextlib.suppress(Exception):
            self.setStyleSheet(build_qss(self._pal))
        self._refresh_status()

    # ------------------------------------------------------------------
    # Combo helpers
    # ------------------------------------------------------------------
    def _populate_combos(self) -> None:
        idx = self._lang == "ru"  # 1 -> RU label, 0 -> EN label
        for combo, items in (
            (self.math_op_combo, _MATH_OPS),
            (self.math_a_combo, _MATH_SOURCES),
            (self.math_b_combo, _MATH_SOURCES),
        ):
            current = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            for value, en, ru in items:
                combo.addItem((ru if idx else en), value)
            if current is not None:
                pos = combo.findData(current)
                if pos >= 0:
                    combo.setCurrentIndex(pos)
            elif combo is self.math_b_combo:
                pos = combo.findData("vna")
                if pos >= 0:
                    combo.setCurrentIndex(pos)
            combo.blockSignals(False)

    def _sync_math_enabled(self) -> None:
        op = str(self.math_op_combo.currentData() or "off")
        enabled = op not in ("off", "xpd")
        self.math_a_combo.setEnabled(enabled)
        self.math_b_combo.setEnabled(enabled)

    def _on_math_changed(self, *_args: Any) -> None:
        self._sync_math_enabled()
        self.trace_math_changed.emit(self.trace_math_state())

    def trace_math_state(self) -> dict[str, str]:
        return {
            "op": str(self.math_op_combo.currentData() or "off"),
            "a": str(self.math_a_combo.currentData() or "sim"),
            "b": str(self.math_b_combo.currentData() or "vna"),
        }

    # ------------------------------------------------------------------
    # Status display
    # ------------------------------------------------------------------
    def _format_delta(self, delta: VnaSimDelta) -> str:
        dzin = delta.dzin_ohm
        if dzin is None:
            dzin_txt = "—"
        else:
            sign = "+" if dzin.imag >= 0 else ""
            dzin_txt = f"{dzin.real:+.2f}{sign}{dzin.imag:.2f}j Ω"
        return (
            f"Δf₀ = {delta.df0_mhz:+.3f} MHz · "
            f"ΔSWR_min = {delta.dswr_min:+.3f} · "
            f"ΔZ_in = {dzin_txt}"
        )

    def _refresh_status(self) -> None:
        if self._has_error and self.last_error:
            self.status_lbl.setText(self.last_error)
            err = str(self._pal.get("err_color", "#FF453A"))
            self.status_lbl.setStyleSheet(f"color: {err};")
            return
        self.status_lbl.setStyleSheet("")
        if self._delta is not None:
            self.status_lbl.setText(self._format_delta(self._delta))
        elif self.vna_data is not None:
            name = Path(self.vna_path or "").name or "?"
            n = int(self.vna_data.freqs_hz.size)
            self.status_lbl.setText(
                self._tr(
                    f"{name} · {n} points",
                    f"{name} · {n} точек",
                )
            )
        else:
            self.status_lbl.setText(
                self._tr("No VNA file loaded", "Файл VNA не загружен")
            )

    def set_delta_summary(self, delta: VnaSimDelta | None) -> None:
        self._delta = delta
        if delta is not None:
            self._has_error = False
        self._refresh_status()

    # ------------------------------------------------------------------
    # File loading / watching
    # ------------------------------------------------------------------
    def _on_import_clicked(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            self._tr("Import Touchstone .s1p", "Импорт Touchstone .s1p"),
            "",
            "Touchstone (*.s1p);;All files (*)",
        )
        if path:
            self.load_file(path)

    def load_file(self, path: str, *, zref_ohm: float | None = None) -> bool:
        if zref_ohm is not None:
            self._zref_ohm = float(zref_ohm)
        try:
            data = read_s1p(path, zref_ohm=self._zref_ohm)
        except (ProjectFileError, OSError, ValueError) as exc:
            # Keep last good curve untouched; never crash.
            self.last_error = str(exc)
            self._has_error = True
            self._refresh_status()
            self.error_occurred.emit(str(exc))
            return False
        self.vna_data = data
        self.vna_path = str(path)
        self.last_error = ""
        self._has_error = False
        self.clear_btn.setEnabled(True)
        self._update_watcher()
        self._refresh_status()
        self.vna_data_changed.emit(self.vna_data)
        return True

    def _update_watcher(self) -> None:
        for watched in list(self.watcher.files()):
            self.watcher.removePath(watched)
        if self.watch_chk.isChecked() and self.vna_path:
            self.watcher.addPath(self.vna_path)

    def reload_watched(self) -> bool:
        if not self.vna_path:
            return False
        ok = self.load_file(self.vna_path)
        # Atomic save/rename drops the path from QFileSystemWatcher;
        # re-add it so the next rewrite is still observed.
        if (
            self.watch_chk.isChecked()
            and self.vna_path not in self.watcher.files()
            and os.path.exists(self.vna_path)
        ):
            self.watcher.addPath(self.vna_path)
        return ok

    def set_watch_enabled(self, enabled: bool) -> None:
        if self.watch_chk.isChecked() != bool(enabled):
            self.watch_chk.blockSignals(True)
            self.watch_chk.setChecked(bool(enabled))
            self.watch_chk.blockSignals(False)
        self._update_watcher()

    def set_zref(self, zref_ohm: float) -> None:
        self._zref_ohm = float(zref_ohm)
        if self.vna_path:
            self.load_file(self.vna_path)

    def clear_vna(self) -> None:
        for watched in list(self.watcher.files()):
            self.watcher.removePath(watched)
        self.vna_data = None
        self.vna_path = None
        self._delta = None
        self.last_error = ""
        self._has_error = False
        self.clear_btn.setEnabled(False)
        self._refresh_status()
        self.vna_data_changed.emit(None)
