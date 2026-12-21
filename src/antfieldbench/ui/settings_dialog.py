"""Grouped-card Settings dialog for AntFieldBench.

Features a FilterBench-grade grouped-card Preferences UI:
- Section headers above rounded cards with 1px hairline dividers
- Primary title + muted description on the left
- Pill ToggleSwitch controls and clean chevron pickers on the right
- Live EN/RU localization and live theme preview

Adapted from FilterBench ``ui/settings_dialog.py`` (Apache-2.0).
"""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..settings import (
    VALID_BACKENDS,
    VALID_DEFAULT_ZREF,
    VALID_LANGUAGES,
    AppSettings,
    default_settings,
)
from .controls import CleanComboBox, ToggleSwitch, disable_wheel_scroll
from .theme import DARK_PALETTE, THEME_ORDER, build_qss

_STRINGS: dict[str, dict[str, str]] = {
    "en": {
        "title": "AntFieldBench Settings",
        "sec_appearance": "Appearance & Workspace",
        "sec_solver": "Solver & Project Defaults",
        "lbl_lang": "Interface Language",
        "desc_lang": ("Switch menus, tabs, panels, dialogs, and in-app "
                      "documentation between English and Russian. "
                      "The CLI-parity transcript stays English."),
        "lbl_theme": "Color Theme",
        "desc_theme": "Switch between Dark, Dark Gray, Light, and Light Gray.",
        "lbl_layout": "Default Panel Layout",
        "desc_layout": ("Arrange Model & Solve beside Results (Split) or "
                        "above Results (Stacked)."),
        "lbl_transcript": "Show Transcript Panel",
        "desc_transcript": ("Display the bottom CLI-parity action transcript "
                            "and diagnostics log."),
        "lbl_auto_compute": "Auto-Compute Charts on Preset Load",
        "desc_auto_compute": ("Automatically run solve, 2D/3D patterns, "
                              "Smith chart, and sweep when selecting a "
                              "preset. Heavy models run a fast preview first "
                              "and prompt for the full sweep."),
        "lbl_backend": "Default Solver Backend",
        "desc_backend": ("Backend selected automatically for new sessions "
                         "('auto' picks the best verified solver by size)."),
        "lbl_zref": "Default Reference Impedance Zref",
        "desc_zref": ("Reference impedance used for SWR and Smith chart "
                      "normalization on new projects."),
        "theme_dark": "Dark",
        "theme_dark_gray": "Dark Gray",
        "theme_light": "Light",
        "theme_light_gray": "Light Gray",
        "lay_split": "Split (Model | Results)",
        "lay_stack": "Stacked (Model / Results)",
        "btn_reset": "Reset to Defaults",
        "btn_done": "Done",
    },
    "ru": {
        "title": "Настройки AntFieldBench",
        "sec_appearance": "Оформление и рабочее пространство",
        "sec_solver": "Решатель и значения по умолчанию",
        "lbl_lang": "Язык интерфейса",
        "desc_lang": ("Переключение меню, вкладок, панелей, диалогов и "
                      "встроенной справки между английским и русским. "
                      "Журнал команд CLI остаётся на английском."),
        "lbl_theme": "Цветовая тема",
        "desc_theme": ("Выбор между Тёмной, Тёмно-серой, Светлой и "
                       "Светло-серой темой."),
        "lbl_layout": "Компоновка панелей по умолчанию",
        "desc_layout": ("Расположение «Модель и расчёт» рядом с «Результатами» "
                        "(Разделить) или друг над другом (Стопка)."),
        "lbl_transcript": "Показывать панель журнала",
        "desc_transcript": ("Отображать нижнюю панель журнала команд CLI и "
                            "диагностики решателя."),
        "lbl_auto_compute": "Авторасчёт графиков при выборе пресета",
        "desc_auto_compute": ("Автоматически рассчитывать импеданс, 2D/3D ДН, "
                              "диаграмму Смита и развёртку при загрузке "
                              "пресета. Для тяжёлых моделей сначала строится "
                              "быстрое превью с предложением полной развёртки."),
        "lbl_backend": "Решатель по умолчанию",
        "desc_backend": ("Метод расчёта для новых сеансов («auto» выбирает "
                         "проверенный решатель по числу сегментов)."),
        "lbl_zref": "Опорный импеданс Zref по умолчанию",
        "desc_zref": ("Опорный импеданс для расчёта КСВ и нормировки "
                      "диаграммы Смита в новых проектах."),
        "theme_dark": "Тёмная",
        "theme_dark_gray": "Тёмно-серая",
        "theme_light": "Светлая",
        "theme_light_gray": "Светло-серая",
        "lay_split": "Разделить (Модель | Результаты)",
        "lay_stack": "Стопка (Модель / Результаты)",
        "btn_reset": "Сбросить по умолчанию",
        "btn_done": "Готово",
    },
}

_LANG_LABELS = {"en": "English", "ru": "Русский"}


class SettingsDialog(QDialog):
    """Modern grouped-card Settings dialog with live apply."""

    settings_changed = Signal(object)

    def __init__(
        self,
        settings: AppSettings,
        palette: dict[str, Any] | None = None,
        parent: QWidget | None = None,
        *,
        lang: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._pal: dict[str, Any] = palette or DARK_PALETTE
        self._lang = lang if lang in _STRINGS else settings.language
        self._loading = False
        self._last_export_dir = str(settings.last_export_dir or "")
        self._switches: list[ToggleSwitch] = []
        self._section_labels: list[tuple[QLabel, str]] = []
        self._row_labels: list[tuple[QLabel, str]] = []
        self._combo_specs: list[tuple[CleanComboBox, list[tuple[str, Any]], bool]] = []

        self.resize(600, 585)
        self.setMinimumSize(520, 480)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 16, 18, 14)
        outer.setSpacing(12)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        inner = QWidget(scroll)
        inner.setObjectName("SidebarInner")
        self._body = QVBoxLayout(inner)
        self._body.setContentsMargins(2, 2, 10, 6)
        self._body.setSpacing(14)
        scroll.setWidget(inner)
        outer.addWidget(scroll, 1)

        # ---- Section 1: Appearance & Workspace ----
        self.cb_language = self._make_combo(
            [(_LANG_LABELS[k], k) for k in VALID_LANGUAGES],
            translate=False,
        )
        self.cb_theme = self._make_combo(
            [(f"theme_{k}", k) for k in THEME_ORDER],
            translate=True,
        )
        self.cb_layout = self._make_combo(
            [("lay_split", "side_by_side"), ("lay_stack", "stacked")],
            translate=True,
        )
        self.sw_transcript = self._make_switch()
        self._add_section("sec_appearance", [
            ("lbl_lang", "desc_lang", self.cb_language),
            ("lbl_theme", "desc_theme", self.cb_theme),
            ("lbl_layout", "desc_layout", self.cb_layout),
            ("lbl_transcript", "desc_transcript", self.sw_transcript),
        ])

        # ---- Section 2: Solver & Project Defaults ----
        self.cb_backend = self._make_combo(
            [(b, b) for b in VALID_BACKENDS],
            translate=False,
        )
        self.cb_zref = self._make_combo(
            [(f"{z:g} Ω", float(z)) for z in VALID_DEFAULT_ZREF],
            translate=False,
        )
        self.sw_auto_compute = self._make_switch()
        self._add_section("sec_solver", [
            ("lbl_backend", "desc_backend", self.cb_backend),
            ("lbl_zref", "desc_zref", self.cb_zref),
            ("lbl_auto_compute", "desc_auto_compute", self.sw_auto_compute),
        ])

        self._body.addStretch(1)

        # Bottom action bar
        foot = QHBoxLayout()
        foot.setSpacing(8)
        self.btn_reset = QPushButton("", self)
        self.btn_reset.setObjectName("ToolButton")
        self.btn_reset.clicked.connect(self._on_reset)
        foot.addWidget(self.btn_reset)
        foot.addStretch(1)
        self.btn_done = QPushButton("", self)
        self.btn_done.setObjectName("PrimaryButton")
        self.btn_done.setDefault(True)
        self.btn_done.clicked.connect(self.accept)
        foot.addWidget(self.btn_done)
        outer.addLayout(foot)

        self.apply_palette(self._pal)
        self.load_from_settings(settings)
        self.retranslate_ui(self._lang)

        for cb in (self.cb_language, self.cb_theme, self.cb_layout,
                   self.cb_backend, self.cb_zref):
            cb.currentIndexChanged.connect(self._emit_changed)
        for sw in self._switches:
            sw.toggled.connect(self._emit_changed)
        disable_wheel_scroll(self)

    def _tr(self, key: str, lang: str | None = None) -> str:
        active = self._lang if lang is None else lang
        return _STRINGS.get(active, _STRINGS["en"]).get(key, key)

    def _make_combo(self, items: list[tuple[str, Any]], *,
                    translate: bool = True) -> CleanComboBox:
        cb = CleanComboBox(self)
        cb.setObjectName("SettingsCombo")
        for lbl, val in items:
            cb.addItem(self._tr(lbl) if translate else lbl, val)
        self._combo_specs.append((cb, list(items), translate))
        return cb

    def _make_switch(self) -> ToggleSwitch:
        sw = ToggleSwitch("", self, palette=self._pal, compact=False)
        self._switches.append(sw)
        return sw

    def _add_section(self, title_key: str,
                     rows: list[tuple[str, str, QWidget]]) -> None:
        sec_lbl = QLabel("", self)
        sec_lbl.setObjectName("SettingsSectionTitle")
        self._section_labels.append((sec_lbl, title_key))
        self._body.addWidget(sec_lbl)

        card = QFrame(self)
        card.setObjectName("SettingsCard")
        clay = QVBoxLayout(card)
        clay.setContentsMargins(14, 6, 14, 6)
        clay.setSpacing(0)

        for idx, (name_k, desc_k, control) in enumerate(rows):
            if idx > 0:
                div = QFrame(card)
                div.setObjectName("SettingsDivider")
                clay.addWidget(div)
            row_w = QWidget(card)
            row_w.setObjectName("RowWrap")
            rlay = QHBoxLayout(row_w)
            rlay.setContentsMargins(0, 9, 0, 9)
            rlay.setSpacing(14)

            txt_col = QVBoxLayout()
            txt_col.setContentsMargins(0, 0, 0, 0)
            txt_col.setSpacing(2)
            lbl_t = QLabel("", row_w)
            lbl_t.setObjectName("SettingsTitle")
            self._row_labels.append((lbl_t, name_k))
            txt_col.addWidget(lbl_t)
            if desc_k:
                lbl_d = QLabel("", row_w)
                lbl_d.setObjectName("SettingsDesc")
                lbl_d.setWordWrap(True)
                self._row_labels.append((lbl_d, desc_k))
                txt_col.addWidget(lbl_d)
            rlay.addLayout(txt_col, 1)
            rlay.addWidget(control, 0, Qt.AlignRight | Qt.AlignVCenter)
            clay.addWidget(row_w)

        self._body.addWidget(card)

    def retranslate_ui(self, lang: str | None = None) -> None:
        active = lang if lang in _STRINGS else self._lang
        self._lang = active
        self.setWindowTitle(self._tr("title", active))
        for lbl, key in self._section_labels:
            lbl.setText(self._tr(key, active))
        for lbl, key in self._row_labels:
            lbl.setText(self._tr(key, active))
        for cb, items, do_tr in self._combo_specs:
            if not do_tr:
                continue
            cb.blockSignals(True)
            try:
                cur_val = cb.currentData()
                for idx, (raw_k, _val) in enumerate(items):
                    if idx < cb.count():
                        cb.setItemText(idx, self._tr(raw_k, active))
                pos = cb.findData(cur_val)
                if pos >= 0:
                    cb.setCurrentIndex(pos)
            finally:
                cb.blockSignals(False)
        self.btn_reset.setText(self._tr("btn_reset", active))
        self.btn_done.setText(self._tr("btn_done", active))

    def apply_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self.setStyleSheet(build_qss(palette))
        for sw in self._switches:
            sw.set_palette(palette)

    def load_from_settings(self, s: AppSettings) -> None:
        self._loading = True
        self._last_export_dir = str(s.last_export_dir or "")
        try:
            for cb, val in (
                (self.cb_language, s.language),
                (self.cb_theme, s.theme),
                (self.cb_layout, s.default_layout),
                (self.cb_backend, s.default_backend),
                (self.cb_zref, float(s.default_zref_ohm)),
            ):
                idx = cb.findData(val)
                if idx >= 0:
                    cb.setCurrentIndex(idx)
            self.sw_transcript.setChecked(bool(s.show_transcript))
            self.sw_auto_compute.setChecked(bool(s.auto_compute_on_preset))
        finally:
            self._loading = False
        self.retranslate_ui(s.language)

    def current_settings(self) -> AppSettings:
        return AppSettings(
            language=str(self.cb_language.currentData() or "en"),
            theme=str(self.cb_theme.currentData() or "dark"),
            default_layout=str(self.cb_layout.currentData() or "side_by_side"),
            default_backend=str(self.cb_backend.currentData() or "auto"),
            default_zref_ohm=float(self.cb_zref.currentData() or 50.0),
            show_transcript=bool(self.sw_transcript.isChecked()),
            auto_compute_on_preset=bool(self.sw_auto_compute.isChecked()),
            last_export_dir=self._last_export_dir,
        ).normalized()

    def _emit_changed(self) -> None:
        if self._loading:
            return
        cur = self.current_settings()
        if cur.language != self._lang:
            self.retranslate_ui(cur.language)
        self.settings_changed.emit(cur)

    def _on_reset(self) -> None:
        self.load_from_settings(default_settings())
        self._emit_changed()
