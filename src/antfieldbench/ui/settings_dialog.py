"""Grouped-card Settings dialog for AntFieldBench.

Features a FilterBench-grade grouped-card Preferences UI:
- Section headers above rounded cards with 1px hairline dividers
- Primary title + muted description on the left
- Pill ToggleSwitch controls and clean chevron pickers on the right
- Live EN/RU localization and live theme preview

Adapted from FilterBench ``ui/settings_dialog.py`` (Apache-2.0).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..settings import (
    BEST_DEFAULT_BACKEND,
    EXPERIMENTAL_BACKENDS,
    VALID_DEFAULT_ZREF,
    VALID_LANGUAGES,
    AppSettings,
    default_settings,
    visible_backend_groups,
)
from ..solver.gpu_dense import is_cuda_available
from ..solver.gpu_metal import is_metal_available
from ..solver.nec2c import (
    configure_tool_paths,
    engine_status,
    install_nec2c,
    remove_nec2c,
    resolve_tool_path,
)
from .controls import (
    BackendComboBox,
    CleanComboBox,
    ToggleSwitch,
    disable_wheel_scroll,
)
from .theme import DARK_PALETTE, THEME_ORDER, build_qss

_STRINGS: dict[str, dict[str, str]] = {
    "en": {
        "title": "AntFieldBench Settings",
        "sec_appearance": "Appearance & Workspace",
        "sec_solver": "Solver & Project Defaults",
        "sec_tools": "External Solvers & Tool Paths",
        "lbl_lang": "Interface Language",
        "desc_lang": ("Switch menus, tabs, panels, dialogs, and in-app "
                      "documentation between English and Russian. "
                      "The CLI-parity transcript stays English."),
        "lbl_theme": "Color Theme",
        "desc_theme": "Switch between Dark, Dark Gray, Light, and Light Gray.",
        "lbl_layout": "Default Panel Layout",
        "desc_layout": ("Arrange Model & Solve beside Results (Split) or "
                        "above Results (Stacked)."),
        "lbl_transcript": "Show Logs Tab",
        "desc_transcript": ("Display the Logs & CLI Command tab inside the "
                            "Model & Solve panel."),
        "lbl_auto_compute": "Auto-Compute Charts on Preset Load",
        "desc_auto_compute": ("Automatically run solve, 2D/3D patterns, "
                              "Smith chart, and sweep at the active 3D angular "
                              "step when selecting a preset."),
        "lbl_backend": "Default Solver Method",
        "desc_backend": ("Calculation method selected for new sessions "
                         "(PWS Exact-Kernel is the default high-accuracy "
                         "wire solver; RWG solves full 3D metallic surfaces; "
                         "NEC-2 provides external cross-verification)."),
        "lbl_show_experimental": "Show experimental solvers",
        "desc_show_experimental": (
            "Display experimental PWS iterative solvers (Matrix-Free GMRES), "
            "hierarchical matrix accelerators (H-Matrix ACA), and CUDA "
            "solvers in the solver menu."
        ),
        "backend_grp_internal": "Internal Solvers",
        "backend_grp_experimental": "Experimental Solvers",
        "backend_grp_external": "External Solvers",
        "backend_galerkin_pws": "PWS Exact-Kernel MoM (FP64)",
        "backend_rwg_surface": "Full-Wave 3D Surface MoM — RWG (FP64)",
        "backend_auto": "Auto — Pulse v1 Policy (Experimental)",
        "backend_galerkin_dense": "Galerkin MoM — Linear Rooftop (FP64)",
        "backend_reference_dense": "Dense MoM — Direct LU (Experimental)",
        "backend_mixed_dense": "Mixed-Precision MoM — FP32+FP64 (Experimental)",
        "backend_matrix_free": "PWS Matrix-Free MoM — GMRES (Experimental)",
        "backend_hmat": "PWS Hierarchical MoM — H-Matrix ACA (Experimental)",
        "backend_gpu_metal": "GPU Dense MoM — Metal (MPS / Accelerate)",
        "backend_gpu_dense": "GPU Dense MoM — CUDA (FP64) (Experimental)",
        "backend_nec2c": "NEC-2 / nec2c (External)",
        "backend_not_installed": " — Not installed",
        "backend_not_installed_tip": (
            "Install nec2c or set Custom nec2c Path below to enable the "
            "external NEC-2 engine."
        ),
        "backend_metal_unavailable": " — Metal unavailable",
        "backend_metal_unavailable_tip": (
            "Requires macOS with Apple Silicon Metal / Accelerate."
        ),
        "backend_cuda_unavailable": " — CUDA unavailable",
        "backend_cuda_unavailable_tip": (
            "Requires an NVIDIA GPU with CUDA + CuPy (unavailable on macOS "
            "or systems without NVIDIA CUDA)."
        ),
        "lbl_nec2c": "NEC-2 / nec2c (External)",
        "nec2c_desc_missing": (
            "Not installed — click Install to download and compile nec2c "
            "locally (no sudo required), or set Custom nec2c Path below."
        ),
        "nec2c_desc_missing_win": (
            "Not installed — install MSYS2 MinGW-w64 gcc for 1-click Install, "
            "or install MSYS2 nec2c.exe and point Custom nec2c Path below."
        ),
        "nec2c_desc_managed": "Installed ({ver}) — {path}",
        "nec2c_desc_external": "Installed externally ({ver}) — {path}",
        "nec2c_desc_custom": "Using custom path ({ver}) — {path}",
        "nec2c_desc_custom_missing": (
            "Custom path not found — {path} (fix or clear Custom nec2c Path below)"
        ),
        "nec2c_desc_installing": "Installing nec2c: {stage}",
        "nec2c_desc_error": "Install failed: {err}",
        "nec2c_tip_external": (
            "Detected outside AntFieldBench (PATH or ANTFIELDBENCH_NEC2C); "
            "manage via your system package manager or environment."
        ),
        "nec2c_tip_custom": (
            "Resolved from Custom nec2c Path below. Clear that field to use "
            "auto-detection or AntFieldBench's managed installer."
        ),
        "btn_install": "Install",
        "btn_installing": "Installing…",
        "btn_remove": "Remove",
        "btn_external": "External",
        "btn_custom": "Custom",
        "lbl_nec2c_path": "Custom nec2c Path",
        "ph_nec2c_path": "Auto-detect (PATH / managed)",
        "lbl_brew_path": "Homebrew (brew) Path",
        "ph_brew_path": "Auto-detect (e.g. /opt/homebrew/bin/brew)",
        "lbl_git_path": "Git (git) Path",
        "ph_git_path": "Auto-detect (PATH / system git)",
        "btn_browse": "Browse…",
        "dlg_pick_nec2c": "Select nec2c Executable",
        "dlg_pick_brew": "Select brew Executable",
        "dlg_pick_git": "Select git Executable",
        "tool_status_custom_ok": "Configured: {path}",
        "tool_status_custom_missing": "Path not found: {path}",
        "tool_status_auto_ok": "Auto-detected: {path}",
        "tool_status_missing": "Not found on PATH — enter path or click Browse…",
        "lbl_zref": "Default Reference Impedance Zref",
        "desc_zref": ("Reference impedance used for SWR and Smith chart "
                      "normalization on new projects."),
        "theme_dark": "Dark",
        "theme_dark_gray": "Dark Gray",
        "theme_light": "Light",
        "theme_light_gray": "Light Gray",
        "lay_split": "Split (Model | Results)",
        "lay_stack": "Stacked (Model / Results)",
        "lay_model": "Model Only",
        "lay_chart": "Chart Only",
        "btn_reset": "Reset to Defaults",
        "btn_done": "Done",
    },
    "ru": {
        "title": "Настройки AntFieldBench",
        "sec_appearance": "Оформление и рабочее пространство",
        "sec_solver": "Решатель и значения по умолчанию",
        "sec_tools": "Внешние решатели и пути к утилитам",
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
        "lbl_transcript": "Показывать вкладку журнала",
        "desc_transcript": ("Отображать вкладку журнала команд CLI и "
                            "диагностики в панели «Модель и расчёт»."),
        "lbl_auto_compute": "Авторасчёт графиков при выборе пресета",
        "desc_auto_compute": ("Автоматически рассчитывать импеданс, 2D/3D ДН, "
                              "диаграмму Смита и развёртку с текущим шагом 3D "
                              "при загрузке пресета."),
        "lbl_backend": "Метод расчёта по умолчанию",
        "desc_backend": ("Метод расчёта для новых сеансов (PWS с точным "
                         "цилиндрическим ядром — основной высокоточный решатель; "
                         "RWG решает полные 3D-поверхности; NEC-2 — внешний эталон)."),
        "lbl_show_experimental": "Показывать экспериментальные решатели",
        "desc_show_experimental": (
            "Отображать экспериментальные итерационные PWS-решатели "
            "(безматричный GMRES), иерархические ускорители (H-матрица ACA) "
            "и решатель CUDA в списке методов."
        ),
        "backend_grp_internal": "Внутренние решатели",
        "backend_grp_experimental": "Экспериментальные решатели",
        "backend_grp_external": "Внешние решатели",
        "backend_galerkin_pws": "Точный MoM — PWS + цилиндр. ядро (FP64)",
        "backend_rwg_surface": "3D поверхностный MoM — RWG (FP64)",
        "backend_auto": "Авто — политика Pulse v1 (экспериментальный)",
        "backend_galerkin_dense": "MoM Галёркина — линейный базис (FP64)",
        "backend_reference_dense": "Прямой MoM — LU (экспериментальный)",
        "backend_mixed_dense": "Смешанная точность MoM — FP32+FP64 (экспериментальный)",
        "backend_matrix_free": "PWS безматричный MoM — GMRES (экспериментальный)",
        "backend_hmat": "PWS иерархический MoM — H-матрица ACA (экспериментальный)",
        "backend_gpu_metal": "GPU плотный MoM — Metal (MPS / Accelerate)",
        "backend_gpu_dense": "GPU плотный MoM — CUDA (FP64) (экспериментальный)",
        "backend_nec2c": "NEC-2 / nec2c (внешний)",
        "backend_not_installed": " — не установлен",
        "backend_not_installed_tip": (
            "Установите nec2c или укажите путь к nec2c ниже, чтобы включить "
            "внешний решатель NEC-2."
        ),
        "backend_metal_unavailable": " — Metal недоступен",
        "backend_metal_unavailable_tip": (
            "Требуется macOS с поддержкой Apple Silicon Metal / Accelerate."
        ),
        "backend_cuda_unavailable": " — CUDA недоступна",
        "backend_cuda_unavailable_tip": (
            "Требуется видеокарта NVIDIA с CUDA и CuPy (недоступно на macOS "
            "и системах без NVIDIA CUDA)."
        ),
        "lbl_nec2c": "NEC-2 / nec2c (внешний)",
        "nec2c_desc_missing": (
            "Не установлен — нажмите «Установить», чтобы загрузить и собрать "
            "nec2c локально (без прав администратора), или укажите путь ниже."
        ),
        "nec2c_desc_missing_win": (
            "Не установлен — установите MSYS2 MinGW-w64 gcc для сборки в один "
            "клик или укажите путь к nec2c.exe ниже."
        ),
        "nec2c_desc_managed": "Установлен ({ver}) — {path}",
        "nec2c_desc_external": "Установлен в системе ({ver}) — {path}",
        "nec2c_desc_custom": "Используется указанный путь ({ver}) — {path}",
        "nec2c_desc_custom_missing": (
            "Указанный путь не найден — {path} (исправьте или очистите поле ниже)"
        ),
        "nec2c_desc_installing": "Установка nec2c: {stage}",
        "nec2c_desc_error": "Ошибка установки: {err}",
        "nec2c_tip_external": (
            "Найден вне AntFieldBench (PATH или ANTFIELDBENCH_NEC2C); "
            "управляется через системный менеджер пакетов или окружение."
        ),
        "nec2c_tip_custom": (
            "Используется путь из поля «Путь к nec2c». Очистите поле для "
            "автопоиска или встроенной установки."
        ),
        "btn_install": "Установить",
        "btn_installing": "Установка…",
        "btn_remove": "Удалить",
        "btn_external": "Внешний",
        "btn_custom": "Свой путь",
        "lbl_nec2c_path": "Путь к nec2c",
        "ph_nec2c_path": "Автопоиск (PATH / встроенный)",
        "lbl_brew_path": "Путь к Homebrew (brew)",
        "ph_brew_path": "Автопоиск (напр. /opt/homebrew/bin/brew)",
        "lbl_git_path": "Путь к Git (git)",
        "ph_git_path": "Автопоиск (PATH / системный git)",
        "btn_browse": "Обзор…",
        "dlg_pick_nec2c": "Выберите исполняемый файл nec2c",
        "dlg_pick_brew": "Выберите исполняемый файл brew",
        "dlg_pick_git": "Выберите исполняемый файл git",
        "tool_status_custom_ok": "Задан вручную: {path}",
        "tool_status_custom_missing": "Путь не найден: {path}",
        "tool_status_auto_ok": "Найден автоматически: {path}",
        "tool_status_missing": "Не найден в PATH — введите путь или нажмите «Обзор…»",
        "lbl_zref": "Опорный импеданс Zref по умолчанию",
        "desc_zref": ("Опорный импеданс для расчёта КСВ и нормировки "
                      "диаграммы Смита в новых проектах."),
        "theme_dark": "Тёмная",
        "theme_dark_gray": "Тёмно-серая",
        "theme_light": "Светлая",
        "theme_light_gray": "Светло-серая",
        "lay_split": "Разделить (Модель | Результаты)",
        "lay_stack": "Стопка (Модель / Результаты)",
        "lay_model": "Только модель",
        "lay_chart": "Только графики",
        "btn_reset": "Сбросить по умолчанию",
        "btn_done": "Готово",
    },
}

_LANG_LABELS = {"en": "English", "ru": "Русский"}


def _shorten_path(path: str | None) -> str:
    if not path:
        return ""
    try:
        home = str(Path.home())
        if path.startswith(home):
            return "~" + path[len(home):]
    except Exception:  # noqa: BLE001
        pass
    return path


class _Nec2cInstallWorker(QThread):
    """Background downloader/compiler for the user-managed ``nec2c`` binary."""

    progress = Signal(str)
    succeeded = Signal(str)
    failed = Signal(str)

    def __init__(self, parent: QWidget | None = None, *,
                 git_path: str | None = None) -> None:
        super().__init__(parent)
        self._git_path = git_path

    def run(self) -> None:
        try:
            path = install_nec2c(
                git_path=self._git_path,
                progress_cb=self.progress.emit,
            )
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))
            return
        self.succeeded.emit(str(path))


class SettingsDialog(QDialog):
    """Modern grouped-card Settings dialog with live apply."""

    settings_changed = Signal(object)
    engines_changed = Signal()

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
        self._browse_buttons: list[QPushButton] = []
        self._path_edits: list[tuple[QLineEdit, str]] = []
        self._nec2c_worker: _Nec2cInstallWorker | None = None
        self._nec2c_busy: bool = False
        self._nec2c_stage: str = ""
        self._nec2c_error: str | None = None
        self._nec2c_status: dict[str, Any] = {}
        self._browsing_file: bool = False

        self.resize(720, 740)
        self.setMinimumSize(600, 560)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 16, 18, 14)
        outer.setSpacing(12)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        inner = QWidget(scroll)
        inner.setObjectName("SidebarInner")
        self._inner = inner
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
            [("lay_split", "side_by_side"), ("lay_stack", "stacked"),
             ("lay_model", "model"), ("lay_chart", "chart")],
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
        self.sw_show_experimental = self._make_switch()
        self.cb_backend = self._make_backend_combo()
        self.cb_zref = self._make_combo(
            [(f"{z:g} Ω", float(z)) for z in VALID_DEFAULT_ZREF],
            translate=False,
        )
        self.sw_auto_compute = self._make_switch()
        self._add_section("sec_solver", [
            ("lbl_backend", "desc_backend", self.cb_backend),
            ("lbl_show_experimental", "desc_show_experimental",
             self.sw_show_experimental),
            ("lbl_zref", "desc_zref", self.cb_zref),
            ("lbl_auto_compute", "desc_auto_compute", self.sw_auto_compute),
        ])

        # ---- Section 3: External Solvers & Tool Paths ----
        self.lbl_nec2c_status = QLabel("", self)
        self.lbl_nec2c_status.setObjectName("SettingsDesc")
        self.lbl_nec2c_status.setWordWrap(True)
        self.btn_nec2c = QPushButton("", self)
        self.btn_nec2c.setObjectName("PrimaryButton")
        self.btn_nec2c.setFixedHeight(28)
        self.btn_nec2c.setMinimumWidth(96)
        self.btn_nec2c.setAutoDefault(False)
        self.btn_nec2c.clicked.connect(self._on_nec2c_action)

        (
            self.lbl_nec2c_path_status,
            self.ed_nec2c_path,
            self.btn_browse_nec2c,
            nec2c_path_ctrl,
        ) = self._make_path_control("nec2c", "ph_nec2c_path", "dlg_pick_nec2c")
        (
            self.lbl_brew_path_status,
            self.ed_brew_path,
            self.btn_browse_brew,
            brew_path_ctrl,
        ) = self._make_path_control("brew", "ph_brew_path", "dlg_pick_brew")
        (
            self.lbl_git_path_status,
            self.ed_git_path,
            self.btn_browse_git,
            git_path_ctrl,
        ) = self._make_path_control("git", "ph_git_path", "dlg_pick_git")

        self._add_section("sec_tools", [
            ("lbl_nec2c", self.lbl_nec2c_status, self.btn_nec2c),
            ("lbl_nec2c_path", self.lbl_nec2c_path_status, nec2c_path_ctrl),
            ("lbl_brew_path", self.lbl_brew_path_status, brew_path_ctrl),
            ("lbl_git_path", self.lbl_git_path_status, git_path_ctrl),
        ])

        self._body.addStretch(1)

        # Bottom action bar
        foot = QHBoxLayout()
        foot.setSpacing(8)
        self.btn_reset = QPushButton("", self)
        self.btn_reset.setObjectName("ToolButton")
        self.btn_reset.setAutoDefault(False)
        self.btn_reset.clicked.connect(self._on_reset)
        foot.addWidget(self.btn_reset)
        foot.addStretch(1)
        self.btn_done = QPushButton("", self)
        self.btn_done.setObjectName("PrimaryButton")
        self.btn_done.setAutoDefault(False)
        self.btn_done.setDefault(False)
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
            if sw is self.sw_show_experimental:
                sw.toggled.connect(self._on_show_experimental_toggled)
            else:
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

    def _make_backend_combo(self) -> BackendComboBox:
        cb = BackendComboBox(self, min_popup_width=400)
        cb.setObjectName("SettingsCombo")
        cb.setSizeAdjustPolicy(
            CleanComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        cb.setMinimumContentsLength(25)
        cb.setFixedWidth(270)
        self._populate_backend_combo(cb, self._lang)
        return cb

    def _populate_backend_combo(
        self,
        cb: BackendComboBox,
        lang: str | None = None,
        *,
        preferred: str | None = None,
    ) -> None:
        cur = preferred or cb.current_backend() or BEST_DEFAULT_BACKEND
        show_exp = (
            bool(self.sw_show_experimental.isChecked())
            if hasattr(self, "sw_show_experimental")
            else False
        )
        cuda_ok = bool(is_cuda_available())
        metal_ok = bool(is_metal_available())
        if not show_exp and (
            cur in EXPERIMENTAL_BACKENDS or (cur == "gpu_dense" and not cuda_ok)
        ):
            cur = BEST_DEFAULT_BACKEND
        pinned = cur if (not show_exp and cur not in EXPERIMENTAL_BACKENDS) else None
        groups = visible_backend_groups(
            show_experimental=show_exp,
            cuda_available=cuda_ok,
            metal_available=metal_ok,
            pinned_backend=pinned,
        )
        cb.blockSignals(True)
        try:
            cb.clear()
            for grp_key, codes in groups:
                cb.add_group_header(self._tr(grp_key, lang), self._pal)
                for code in codes:
                    cb.addItem(self._tr(f"backend_{code}", lang), code)
            cb.reset_base_labels()
            pos = cb.findData(cur)
            if pos < 0:
                pos = cb.findData(BEST_DEFAULT_BACKEND)
            if pos >= 0:
                cb.setCurrentIndex(pos)
        finally:
            cb.blockSignals(False)

    def _on_show_experimental_toggled(self, checked: bool = False) -> None:
        pref = (
            BEST_DEFAULT_BACKEND
            if (
                not checked
                and self.cb_backend.current_backend() in EXPERIMENTAL_BACKENDS
            )
            else None
        )
        self._populate_backend_combo(self.cb_backend, self._lang, preferred=pref)
        self.refresh_engine_status()
        self._emit_changed()

    def _make_path_control(
        self, tool_key: str, placeholder_key: str, dlg_title_key: str
    ) -> tuple[QLabel, QLineEdit, QPushButton, QWidget]:
        status_lbl = QLabel("", self)
        status_lbl.setObjectName("SettingsDesc")
        status_lbl.setWordWrap(True)

        wrap = QWidget(self)
        wrap.setObjectName("RowWrap")
        hlay = QHBoxLayout(wrap)
        hlay.setContentsMargins(0, 0, 0, 0)
        hlay.setSpacing(6)

        ed = QLineEdit(wrap)
        ed.setFixedHeight(28)
        ed.setMinimumWidth(215)
        ed.setMaximumWidth(255)
        ed.setClearButtonEnabled(True)
        ed.returnPressed.connect(self._on_tool_paths_committed)
        ed.editingFinished.connect(self._on_tool_paths_committed)
        ed.textEdited.connect(
            lambda txt: self._on_tool_paths_committed() if not txt.strip() else None
        )
        self._path_edits.append((ed, placeholder_key))
        hlay.addWidget(ed)

        btn = QPushButton("", wrap)
        btn.setObjectName("ToolButton")
        btn.setFixedHeight(28)
        btn.setMinimumWidth(72)
        btn.setAutoDefault(False)
        btn.clicked.connect(
            lambda _=False, e=ed, tk=dlg_title_key, t=tool_key: (
                self._browse_tool_path(e, tk, t)
            )
        )
        self._browse_buttons.append(btn)
        hlay.addWidget(btn)
        return status_lbl, ed, btn, wrap

    def _restore_window_focus(self) -> None:
        if not self.isVisible():
            self.show()
        if self.isMinimized():
            self.showNormal()
        self.raise_()
        self.activateWindow()

    def _raise_if_visible(self) -> None:
        if self.isVisible():
            self.raise_()
            self.activateWindow()

    def reject(self) -> None:  # noqa: N802
        if self._browsing_file:
            return
        super().reject()

    def _browse_tool_path(
        self, edit: QLineEdit, title_key: str, tool_key: str
    ) -> None:
        if self._browsing_file:
            return
        cur = edit.text().strip() or resolve_tool_path(tool_key) or ""
        start_dir = str(Path(cur).parent) if cur else str(Path.home())
        filt = (
            "Executables (*.exe *.cmd *.bat);;All files (*)"
            if os.name == "nt"
            else "All files (*)"
        )
        self._browsing_file = True
        picked = ""
        try:
            picked, _ = QFileDialog.getOpenFileName(
                self, self._tr(title_key), start_dir, filt
            )
        finally:
            self._browsing_file = False
            # macOS AppKit returns key focus to the main window when an
            # NSOpenPanel closes, burying a non-modal QDialog behind it.
            self._restore_window_focus()
            QTimer.singleShot(0, self._raise_if_visible)
            QTimer.singleShot(80, self._raise_if_visible)
        if not picked:
            return
        edit.setText(picked)
        self._on_tool_paths_committed()

    def _sync_runtime_tool_paths(self) -> None:
        configure_tool_paths(
            nec2c_path=self.ed_nec2c_path.text().strip(),
            brew_path=self.ed_brew_path.text().strip(),
            git_path=self.ed_git_path.text().strip(),
        )

    def _refresh_tool_path_labels(self) -> None:
        pairs = (
            ("nec2c", self.ed_nec2c_path, self.lbl_nec2c_path_status),
            ("brew", self.ed_brew_path, self.lbl_brew_path_status),
            ("git", self.ed_git_path, self.lbl_git_path_status),
        )
        for tool, edit, lbl in pairs:
            raw = edit.text().strip()
            if raw:
                resolved = resolve_tool_path(tool, raw)
                if resolved:
                    lbl.setText(
                        self._tr("tool_status_custom_ok").format(
                            path=_shorten_path(resolved)
                        )
                    )
                    lbl.setToolTip(str(resolved))
                else:
                    lbl.setText(
                        self._tr("tool_status_custom_missing").format(
                            path=_shorten_path(raw)
                        )
                    )
                    lbl.setToolTip(raw)
            else:
                resolved = (
                    (self._nec2c_status.get("path") if tool == "nec2c" else None)
                    or resolve_tool_path(tool, "")
                )
                if resolved:
                    lbl.setText(
                        self._tr("tool_status_auto_ok").format(
                            path=_shorten_path(resolved)
                        )
                    )
                    lbl.setToolTip(str(resolved))
                else:
                    lbl.setText(self._tr("tool_status_missing"))
                    lbl.setToolTip("")

    def _on_tool_paths_committed(self) -> None:
        if self._loading:
            return
        prev_backend = self.cb_backend.current_backend()
        self._sync_runtime_tool_paths()
        self.refresh_engine_status()
        self.engines_changed.emit()
        if self.cb_backend.current_backend() != prev_backend or not self._loading:
            self._emit_changed()

    def _make_switch(self) -> ToggleSwitch:
        sw = ToggleSwitch("", self, palette=self._pal, compact=False)
        self._switches.append(sw)
        return sw

    def _add_section(
        self,
        title_key: str,
        rows: list[tuple[str, str | QLabel, QWidget]],
    ) -> None:
        sec_lbl = QLabel("", self)
        sec_lbl.setObjectName("SettingsSectionTitle")
        self._section_labels.append((sec_lbl, title_key))
        self._body.addWidget(sec_lbl)

        card = QFrame(self)
        card.setObjectName("SettingsCard")
        clay = QVBoxLayout(card)
        clay.setContentsMargins(14, 8, 14, 10)
        clay.setSpacing(0)

        for idx, (name_k, desc_spec, control) in enumerate(rows):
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
            if isinstance(desc_spec, QLabel):
                desc_spec.setParent(row_w)
                txt_col.addWidget(desc_spec)
            elif desc_spec:
                lbl_d = QLabel("", row_w)
                lbl_d.setObjectName("SettingsDesc")
                lbl_d.setWordWrap(True)
                self._row_labels.append((lbl_d, desc_spec))
                txt_col.addWidget(lbl_d)
            rlay.addLayout(txt_col, 1)
            rlay.addWidget(control, 0, Qt.AlignRight | Qt.AlignVCenter)
            clay.addWidget(row_w)

        self._body.addWidget(card)

    def _set_nec2c_button_style(self, obj_name: str) -> None:
        if self.btn_nec2c.objectName() == obj_name:
            return
        self.btn_nec2c.setObjectName(obj_name)
        st = self.btn_nec2c.style()
        if st is not None:
            st.unpolish(self.btn_nec2c)
            st.polish(self.btn_nec2c)

    def refresh_engine_status(self) -> dict[str, Any]:
        """Re-probe external solver engines & CUDA and update status + controls."""
        status = engine_status()
        self._nec2c_status = status
        installed = bool(status.get("installed"))
        removable = bool(status.get("removable"))
        source = str(status.get("source") or "none")
        ver = str(status.get("version") or "nec2c")
        full_path = str(status.get("path") or "")
        short_path = _shorten_path(full_path)
        cuda_ok = bool(is_cuda_available())
        metal_ok = bool(is_metal_available())

        self.cb_backend.blockSignals(True)
        try:
            self.cb_backend.set_backend_availability(
                {
                    "nec2c": installed,
                    "gpu_dense": cuda_ok,
                    "gpu_metal": metal_ok,
                },
                unavailable_suffix=self._tr("backend_not_installed"),
                unavailable_tooltip=self._tr("backend_not_installed_tip"),
                per_backend_suffix={
                    "nec2c": self._tr("backend_not_installed"),
                    "gpu_dense": self._tr("backend_cuda_unavailable"),
                    "gpu_metal": self._tr("backend_metal_unavailable"),
                },
                per_backend_tooltip={
                    "nec2c": self._tr("backend_not_installed_tip"),
                    "gpu_dense": self._tr("backend_cuda_unavailable_tip"),
                    "gpu_metal": self._tr("backend_metal_unavailable_tip"),
                },
            )
        finally:
            self.cb_backend.blockSignals(False)

        if self._nec2c_busy:
            stage = self._nec2c_stage or "…"
            self.lbl_nec2c_status.setText(
                self._tr("nec2c_desc_installing").format(stage=stage)
            )
            self.lbl_nec2c_status.setToolTip("")
            self.btn_nec2c.setText(self._tr("btn_installing"))
            self.btn_nec2c.setEnabled(False)
            self.btn_nec2c.setToolTip("")
            self._set_nec2c_button_style("ToolButton")
        elif installed:
            self._nec2c_error = None
            if removable:
                self.lbl_nec2c_status.setText(
                    self._tr("nec2c_desc_managed").format(
                        ver=ver, path=short_path
                    )
                )
                self.lbl_nec2c_status.setToolTip(full_path)
                self.btn_nec2c.setText(self._tr("btn_remove"))
                self.btn_nec2c.setEnabled(True)
                self.btn_nec2c.setToolTip(full_path)
                self._set_nec2c_button_style("ToolButton")
            elif source == "custom":
                self.lbl_nec2c_status.setText(
                    self._tr("nec2c_desc_custom").format(
                        ver=ver, path=short_path
                    )
                )
                self.lbl_nec2c_status.setToolTip(full_path)
                self.btn_nec2c.setText(self._tr("btn_custom"))
                self.btn_nec2c.setEnabled(False)
                self.btn_nec2c.setToolTip(self._tr("nec2c_tip_custom"))
                self._set_nec2c_button_style("ToolButton")
            else:
                self.lbl_nec2c_status.setText(
                    self._tr("nec2c_desc_external").format(
                        ver=ver, path=short_path
                    )
                )
                self.lbl_nec2c_status.setToolTip(full_path)
                self.btn_nec2c.setText(self._tr("btn_external"))
                self.btn_nec2c.setEnabled(False)
                self.btn_nec2c.setToolTip(self._tr("nec2c_tip_external"))
                self._set_nec2c_button_style("ToolButton")
        elif source == "custom_missing":
            raw_custom = self.ed_nec2c_path.text().strip()
            self.lbl_nec2c_status.setText(
                self._tr("nec2c_desc_custom_missing").format(
                    path=_shorten_path(raw_custom)
                )
            )
            self.lbl_nec2c_status.setToolTip(raw_custom)
            self.btn_nec2c.setText(self._tr("btn_custom"))
            self.btn_nec2c.setEnabled(False)
            self.btn_nec2c.setToolTip(self._tr("nec2c_tip_custom"))
            self._set_nec2c_button_style("ToolButton")
        else:
            if self._nec2c_error:
                self.lbl_nec2c_status.setText(
                    self._tr("nec2c_desc_error").format(err=self._nec2c_error)
                )
                self.lbl_nec2c_status.setToolTip(self._nec2c_error)
            else:
                desc_key = (
                    "nec2c_desc_missing_win"
                    if os.name == "nt"
                    else "nec2c_desc_missing"
                )
                self.lbl_nec2c_status.setText(self._tr(desc_key))
                self.lbl_nec2c_status.setToolTip("")
            self.btn_nec2c.setText(self._tr("btn_install"))
            self.btn_nec2c.setEnabled(True)
            self.btn_nec2c.setToolTip("")
            self._set_nec2c_button_style("PrimaryButton")
        self._refresh_tool_path_labels()
        self.lbl_nec2c_status.updateGeometry()
        if self.lbl_nec2c_status.parentWidget() is not None:
            self.lbl_nec2c_status.parentWidget().updateGeometry()
        self._body.invalidate()
        self._body.activate()
        self._inner.adjustSize()
        return status

    def _on_nec2c_action(self) -> None:
        if self._nec2c_busy:
            return
        status = engine_status()
        if status.get("installed") and status.get("removable"):
            prev_backend = self.cb_backend.current_backend()
            try:
                remove_nec2c()
            except OSError as exc:
                self._nec2c_error = str(exc)
            else:
                self._nec2c_error = None
            self.refresh_engine_status()
            self.engines_changed.emit()
            if self.cb_backend.current_backend() != prev_backend:
                self._emit_changed()
            return
        if status.get("installed"):
            self.refresh_engine_status()
            return

        # Start asynchronous download + compile in a background QThread.
        self._nec2c_busy = True
        self._nec2c_error = None
        self._nec2c_stage = "…"
        self.refresh_engine_status()

        worker = _Nec2cInstallWorker(
            self, git_path=self.ed_git_path.text().strip() or None
        )
        worker.progress.connect(self._on_nec2c_progress)
        worker.succeeded.connect(self._on_nec2c_succeeded)
        worker.failed.connect(self._on_nec2c_failed)
        worker.finished.connect(worker.deleteLater)
        self._nec2c_worker = worker
        worker.start()

    def _on_nec2c_progress(self, stage: str) -> None:
        self._nec2c_stage = stage
        self.lbl_nec2c_status.setText(
            self._tr("nec2c_desc_installing").format(stage=stage)
        )

    def _on_nec2c_succeeded(self, _path: str) -> None:
        self._nec2c_busy = False
        self._nec2c_error = None
        self._nec2c_worker = None
        self.refresh_engine_status()
        self.engines_changed.emit()

    def _on_nec2c_failed(self, err: str) -> None:
        self._nec2c_busy = False
        self._nec2c_error = err.splitlines()[0] if err else "unknown error"
        self._nec2c_worker = None
        self.refresh_engine_status()

    def retranslate_ui(self, lang: str | None = None) -> None:
        active = lang if lang in _STRINGS else self._lang
        self._lang = active
        lang_idx = self.cb_language.findData(active)
        if lang_idx >= 0 and self.cb_language.currentIndex() != lang_idx:
            self.cb_language.blockSignals(True)
            try:
                self.cb_language.setCurrentIndex(lang_idx)
            finally:
                self.cb_language.blockSignals(False)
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
                if isinstance(cb, BackendComboBox):
                    cb.reset_base_labels()
                pos = cb.findData(cur_val)
                if pos >= 0:
                    cb.setCurrentIndex(pos)
            finally:
                cb.blockSignals(False)
        self._populate_backend_combo(self.cb_backend, active)
        for btn in self._browse_buttons:
            btn.setText(self._tr("btn_browse", active))
        for ed, ph_key in self._path_edits:
            ed.setPlaceholderText(self._tr(ph_key, active))
        self.btn_reset.setText(self._tr("btn_reset", active))
        self.btn_done.setText(self._tr("btn_done", active))
        self.refresh_engine_status()

    def apply_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self.setStyleSheet(build_qss(palette))
        self.cb_backend.set_palette(palette)
        for sw in self._switches:
            sw.set_palette(palette)

    def load_from_settings(self, s: AppSettings) -> None:
        self._loading = True
        self._last_export_dir = str(s.last_export_dir or "")
        try:
            for ed, val in (
                (self.ed_nec2c_path, str(s.nec2c_path or "")),
                (self.ed_brew_path, str(s.brew_path or "")),
                (self.ed_git_path, str(s.git_path or "")),
            ):
                ed.blockSignals(True)
                ed.setText(val)
                ed.blockSignals(False)
            self._sync_runtime_tool_paths()
            self.sw_show_experimental.setChecked(
                bool(s.show_experimental_solvers)
            )
            self._populate_backend_combo(
                self.cb_backend, s.language, preferred=s.default_backend
            )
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
            default_backend=str(self.cb_backend.currentData() or "galerkin_pws"),
            default_zref_ohm=float(self.cb_zref.currentData() or 50.0),
            show_transcript=bool(self.sw_transcript.isChecked()),
            auto_compute_on_preset=bool(self.sw_auto_compute.isChecked()),
            show_experimental_solvers=bool(
                self.sw_show_experimental.isChecked()
            ),
            last_export_dir=self._last_export_dir,
            nec2c_path=self.ed_nec2c_path.text().strip(),
            brew_path=self.ed_brew_path.text().strip(),
            git_path=self.ed_git_path.text().strip(),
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
        self.engines_changed.emit()
        self._emit_changed()
