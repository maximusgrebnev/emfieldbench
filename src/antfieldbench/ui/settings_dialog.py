"""Grouped-card Settings dialog for AntFieldBench.

Features a FilterBench-grade grouped-card Preferences UI:
- Section headers above rounded cards with 1px hairline dividers
- Primary title + muted description on the left
- Pill ToggleSwitch controls and clean chevron pickers on the right
- Live EN/RU localization and live theme preview

Adapted from FilterBench ``ui/settings_dialog.py`` (Apache-2.0).
"""
from __future__ import annotations

import contextlib
import os
import re
import sys
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..ai.config import (
    DEFAULT_OPENCODE_CONFIG_JSON,
    build_claude_cursor_mcp_snippet,
    build_opencode_mcp_snippet,
    default_opencode_config_paths,
    parse_opencode_config,
)
from ..ai.permissions import normalize_ai_permissions
from ..core.parallel import cpu_count as _cpu_count
from ..settings import (
    BEST_DEFAULT_BACKEND,
    DEFAULT_MAX_SURFACE_RWG_EDGES,
    EXPERIMENTAL_BACKENDS,
    HARD_MAX_SURFACE_RWG_EDGES,
    MIN_SURFACE_RWG_EDGES,
    VALID_DEFAULT_ZREF,
    VALID_LANGUAGES,
    AppSettings,
    default_ai_workspace_dir,
    default_settings,
    detect_system_ram_gb,
    estimate_rwg_dense_ram_gb,
    recommended_max_surface_rwg_edges,
    visible_backend_groups,
)
from ..solver.gpu_dense import cuda_setup_diagnosis, is_cuda_available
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
        "sec_ai": "AI Copilot & MCP Connector",
        "lbl_left_panel": "Left Sidebar Panel",
        "desc_left_panel": (
            "Choose which panel appears on the left side of the workspace "
            "(selecting the same panel as the right side switches them automatically)."
        ),
        "lbl_right_panel": "Right Sidebar Panel",
        "desc_right_panel": (
            "Choose which panel appears on the right side of the workspace "
            "(selecting the same panel as the left side switches them automatically)."
        ),
        "rp_none": "None (Hidden)",
        "rp_help": "Context Help",
        "rp_copilot": "AI Copilot",
        "lbl_ai_workspace_dir": "AI Projects Folder",
        "desc_ai_workspace_dir": (
            "Root folder where AI Copilot saves per-thread project folders, "
            "generated antennas, and exported artifacts."
        ),
        "ph_ai_workspace_dir": "Default ({path})",
        "btn_ai_ws_new": "New Folder…",
        "btn_ai_ws_open": "Open",
        "dlg_pick_ai_ws": "Select AI Projects Folder",
        "dlg_new_ai_ws_title": "New AI Projects Folder",
        "dlg_new_ai_ws_prompt": "New folder name inside {path}:",
        "lbl_ai_perm_workspace": "Permission: Thread Folder Files",
        "desc_ai_perm_workspace": (
            "Create and update antenna designs or exports inside the active "
            "thread's AI project folder."
        ),
        "lbl_ai_perm_external": "Permission: External Files & Folders",
        "desc_ai_perm_external": (
            "Read or modify files and folders outside the active thread folder "
            "(asks inline in chat when set to Ask)."
        ),
        "lbl_ai_perm_local_net": "Permission: Local Network (LAN / localhost)",
        "desc_ai_perm_local_net": (
            "Connect to local AI servers (localhost, 127.0.0.1, LAN / *.local)."
        ),
        "lbl_ai_perm_internet": "Permission: Internet & External APIs",
        "desc_ai_perm_internet": (
            "Send prompts or requests to public cloud APIs and external Internet hosts."
        ),
        "perm_auto": "Allow",
        "perm_ask": "Ask",
        "perm_deny": "Deny",
        "lbl_ai_max_steps": "Max Agent Tool Steps",
        "desc_ai_max_steps": (
            "Maximum tool-call iterations the AI Copilot may run per turn "
            "while building, solving, matching, or optimizing an antenna."
        ),
        "lbl_ai_opencode_json": "OpenCode Models JSON",
        "desc_ai_opencode_json": (
            "OpenCode-compatible provider/model config (baseURL, apiKey, "
            "{env:VAR} expansion, and models). Changes apply live to the "
            "AI Copilot panel."
        ),
        "ai_json_ok": "✓ {n} model(s) ready",
        "ai_json_err": "⚠ {err}",
        "btn_ai_import": "Import opencode.json…",
        "btn_ai_reset": "Reset Default JSON",
        "btn_ai_copy_mcp": "Copy OpenCode MCP JSON",
        "btn_ai_copy_claude": "Copy Claude/Cursor MCP",
        "ai_mcp_copied_opencode": "✓ Copied OpenCode MCP JSON to clipboard",
        "ai_mcp_copied_claude": "✓ Copied Claude/Cursor MCP JSON to clipboard",
        "dlg_pick_opencode": "Import opencode.json Configuration",
        "lbl_ai_mcp_hint": (
            "External harnesses (OpenCode, Cursor, Claude Desktop) connect "
            "to the same 19 antenna tools via `antfieldbench mcp` over stdio."
        ),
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
        "lbl_auto_save": "Auto-Save Saved Projects",
        "desc_auto_save": ("Automatically save changes after a brief pause "
                           "once a project has been saved to disk (never "
                           "prompts for unsaved projects)."),
        "lbl_backend": "Default Solver Method",
        "desc_backend": ("Calculation method selected for new sessions "
                         "(PWS Exact-Kernel is the default high-accuracy "
                         "wire solver; RWG solves full 3D metallic surfaces; "
                         "NEC-2 provides external cross-verification)."),
        "lbl_show_experimental": "Show experimental solvers",
        "desc_show_experimental": (
            "Display experimental PWS iterative solvers (Matrix-Free GMRES) "
            "and hierarchical matrix accelerators (H-Matrix ACA) in the "
            "solver menu."
        ),
        "lbl_cpu_threads": "CPU Parallel Threads",
        "desc_cpu_threads": (
            "Worker threads for multi-core CPU matrix assembly, 3D far-field "
            "patterns, sweeps, and parameter scrubs (Auto uses all CPU cores)."
        ),
        "cpu_threads_auto": "Auto ({n} cores)",
        "cpu_threads_single": "1 (Single-threaded)",
        "cpu_threads_n": "{n} threads",
        "lbl_max_rwg_edges": "Max 3D Surface RWG Edges",
        "rwg_ram_meta": (
            "Dense FP64 matrix ≈ {mat:.2f} GB (~{peak:.2f} GB peak) · "
            "Machine limit: {cap:,} edges ({ram})"
        ),
        "rwg_ram_gb": "{gb:.0f} GB RAM",
        "rwg_ram_unknown": "auto-detected limit",
        "rwg_note_safe": (
            "Default safe range — solves up to 5×5 arrays at subdiv 4, "
            "6×6 at subdiv 3, and 8×8 at subdiv 2."
        ),
        "rwg_note_caution": (
            "⚠ Caution: dense RWG scales as O(N²) memory and O(N³) time. "
            "Values above 8,000 increase RAM use and solve time per frequency."
        ),
        "rwg_note_high": (
            "⚠ High memory & time warning: above 16,000 edges, dense solves "
            "need 6–20+ GB peak RAM (24 GB GPUs cap near ~25,000) and can "
            "take tens of seconds to minutes per frequency point."
        ),
        "backend_grp_internal": "Internal Solvers",
        "backend_grp_experimental": "Experimental Solvers",
        "backend_grp_external": "External Solvers",
        "backend_galerkin_pws": "[CPU] PWS Exact-Kernel MoM (FP64)",
        "backend_rwg_surface": "[CPU] Full-Wave 3D Surface MoM — RWG (FP64)",
        "backend_auto": "[CPU] Auto — Pulse v1 Policy (Experimental)",
        "backend_galerkin_dense": "[CPU] Galerkin MoM — Linear Rooftop (FP64)",
        "backend_reference_dense": "[CPU] Dense MoM — Direct LU (Experimental)",
        "backend_mixed_dense": "[CPU] Mixed-Precision MoM — FP32+FP64 (Experimental)",
        "backend_matrix_free": "[CPU] PWS Matrix-Free MoM — GMRES (Experimental)",
        "backend_hmat": "[CPU] PWS Hierarchical MoM — H-Matrix ACA (Experimental)",
        "backend_gpu_metal": "[GPU] Dense MoM — Metal (MPS / Accelerate)",
        "backend_gpu_dense": "[GPU] Dense MoM — CUDA (FP64)",
        "backend_nec2c": "[CPU] NEC-2 / nec2c (External)",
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
        "lbl_cuda_gpu": "NVIDIA CUDA GPU",
        "cuda_desc_ready": "Ready ({gpu}) — [GPU] Dense MoM — CUDA (FP64) enabled.",
        "cuda_desc_missing_toolkit": (
            "Detected {gpu} — CUDA Toolkit 12 not installed. Click Setup to "
            "install or download CUDA 12."
        ),
        "cuda_desc_cpu_only": (
            "Detected {gpu} — CUDA runtime unavailable in this build. Click "
            "Setup for installation options."
        ),
        "cuda_desc_no_gpu": "No NVIDIA CUDA GPU detected on this system.",
        "btn_cuda_setup": "Setup CUDA…",
        "btn_cuda_ready": "Ready",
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
        "sec_ai": "ИИ-помощник и MCP-коннектор",
        "lbl_left_panel": "Левая боковая панель",
        "desc_left_panel": (
            "Выберите панель для левой стороны рабочего пространства "
            "(при совпадении с правой панелью стороны меняются автоматически)."
        ),
        "lbl_right_panel": "Правая боковая панель",
        "desc_right_panel": (
            "Выберите панель для правой стороны рабочего пространства "
            "(при совпадении с левой панелью стороны меняются автоматически)."
        ),
        "rp_none": "Нет (скрыта)",
        "rp_help": "Контекстная справка",
        "rp_copilot": "ИИ-помощник",
        "lbl_ai_workspace_dir": "Папка проектов ИИ",
        "desc_ai_workspace_dir": (
            "Корневая папка, в которой ИИ-помощник создаёт подпапки по "
            "диалогам для проектов антенн и экспортируемых артефактов."
        ),
        "ph_ai_workspace_dir": "По умолчанию ({path})",
        "btn_ai_ws_new": "Создать…",
        "btn_ai_ws_open": "Открыть",
        "dlg_pick_ai_ws": "Выбрать папку проектов ИИ",
        "dlg_new_ai_ws_title": "Новая папка проектов ИИ",
        "dlg_new_ai_ws_prompt": "Имя новой папки в {path}:",
        "lbl_ai_perm_workspace": "Доступ: файлы папки диалога",
        "desc_ai_perm_workspace": (
            "Создание и изменение проектов антенн и экспортов внутри "
            "папки текущего диалога ИИ."
        ),
        "lbl_ai_perm_external": "Доступ: внешние файлы и папки",
        "desc_ai_perm_external": (
            "Чтение и изменение файлов и папок вне папки текущего диалога "
            "(запрашивает подтверждение в чате при выборе «Спрашивать»)."
        ),
        "lbl_ai_perm_local_net": "Доступ: локальная сеть (LAN / localhost)",
        "desc_ai_perm_local_net": (
            "Подключение к локальным серверам ИИ (localhost, 127.0.0.1, LAN / *.local)."
        ),
        "lbl_ai_perm_internet": "Доступ: интернет и внешние API",
        "desc_ai_perm_internet": (
            "Отправка запросов во внешние облачные API и интернет-сервисы."
        ),
        "perm_auto": "Разрешить",
        "perm_ask": "Спрашивать",
        "perm_deny": "Запретить",
        "lbl_ai_max_steps": "Макс. шагов агента",
        "desc_ai_max_steps": (
            "Максимальное число вызовов инструментов ИИ-помощником за один "
            "запрос при проектировании, расчёте, согласовании и оптимизации."
        ),
        "lbl_ai_opencode_json": "JSON моделей OpenCode",
        "desc_ai_opencode_json": (
            "Конфигурация провайдеров и моделей в формате OpenCode "
            "(baseURL, apiKey, {env:VAR}, models). Изменения применяются "
            "сразу к панели ИИ-помощника."
        ),
        "ai_json_ok": "✓ Готово моделей: {n}",
        "ai_json_err": "⚠ {err}",
        "btn_ai_import": "Импорт opencode.json…",
        "btn_ai_reset": "Сбросить JSON",
        "btn_ai_copy_mcp": "Копировать MCP (OpenCode)",
        "btn_ai_copy_claude": "Копировать MCP (Claude/Cursor)",
        "ai_mcp_copied_opencode": "✓ MCP-конфиг OpenCode скопирован в буфер",
        "ai_mcp_copied_claude": "✓ MCP-конфиг Claude/Cursor скопирован в буфер",
        "dlg_pick_opencode": "Импорт конфигурации opencode.json",
        "lbl_ai_mcp_hint": (
            "Внешние агенты (OpenCode, Cursor, Claude Desktop) подключаются "
            "к тем же 19 инструментам через команду `antfieldbench mcp` (stdio)."
        ),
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
        "lbl_auto_save": "Автосохранение сохранённых проектов",
        "desc_auto_save": ("Автоматически сохранять изменения после короткой "
                           "паузы, если проект уже был сохранён на диск "
                           "(без диалогов для новых проектов)."),
        "lbl_backend": "Метод расчёта по умолчанию",
        "desc_backend": ("Метод расчёта для новых сеансов (PWS с точным "
                         "цилиндрическим ядром — основной высокоточный решатель; "
                         "RWG решает полные 3D-поверхности; NEC-2 — внешний эталон)."),
        "lbl_show_experimental": "Показывать экспериментальные решатели",
        "desc_show_experimental": (
            "Отображать экспериментальные итерационные PWS-решатели "
            "(Matrix-Free GMRES) и иерархические ускорители (H-Matrix ACA) "
            "в списке методов."
        ),
        "lbl_cpu_threads": "Потоки CPU (многоядерность)",
        "desc_cpu_threads": (
            "Число рабочих потоков для многоядерной сборки матриц, 3D ДН, "
            "частотных развёрток и параметрического сканирования (Авто — все ядра)."
        ),
        "cpu_threads_auto": "Авто ({n} ядер)",
        "cpu_threads_single": "1 (однопоточный)",
        "cpu_threads_n": "{n} потоков",
        "lbl_max_rwg_edges": "Макс. рёбер RWG (3D-поверхности)",
        "rwg_ram_meta": (
            "Плотная матрица FP64 ≈ {mat:.2f} ГБ (~{peak:.2f} ГБ пик) · "
            "Лимит ПК: {cap:,} рёбер ({ram})"
        ),
        "rwg_ram_gb": "{gb:.0f} ГБ ОЗУ",
        "rwg_ram_unknown": "автолимит",
        "rwg_note_safe": (
            "Безопасный диапазон по умолчанию — решает массивы до 5×5 (subdiv 4), "
            "6×6 (subdiv 3) и 8×8 (subdiv 2)."
        ),
        "rwg_note_caution": (
            "⚠ Осторожно: плотный RWG растёт как O(N²) по памяти и O(N³) по "
            "времени. Значения выше 8 000 увеличивают расход ОЗУ и время расчёта."
        ),
        "rwg_note_high": (
            "⚠ Высокая нагрузка на ОЗУ и CPU: выше 16 000 рёбер плотный расчёт "
            "требует 6–20+ ГБ пиковой памяти (GPU 24 ГБ ограничен ~25 000) и может "
            "занимать десятки секунд и минуты на одну частоту."
        ),
        "backend_grp_internal": "Внутренние решатели",
        "backend_grp_experimental": "Экспериментальные решатели",
        "backend_grp_external": "Внешние решатели",
        "backend_galerkin_pws": "[CPU] PWS Exact-Kernel MoM (FP64)",
        "backend_rwg_surface": "[CPU] Full-Wave 3D Surface MoM — RWG (FP64)",
        "backend_auto": "[CPU] Auto — Pulse v1 Policy (Experimental)",
        "backend_galerkin_dense": "[CPU] Galerkin MoM — Linear Rooftop (FP64)",
        "backend_reference_dense": "[CPU] Dense MoM — Direct LU (Experimental)",
        "backend_mixed_dense": "[CPU] Mixed-Precision MoM — FP32+FP64 (Experimental)",
        "backend_matrix_free": "[CPU] PWS Matrix-Free MoM — GMRES (Experimental)",
        "backend_hmat": "[CPU] PWS Hierarchical MoM — H-Matrix ACA (Experimental)",
        "backend_gpu_metal": "[GPU] Dense MoM — Metal (MPS / Accelerate)",
        "backend_gpu_dense": "[GPU] Dense MoM — CUDA (FP64)",
        "backend_nec2c": "[CPU] NEC-2 / nec2c (External)",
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
        "lbl_cuda_gpu": "NVIDIA CUDA GPU",
        "cuda_desc_ready": "Готово ({gpu}) — [GPU] Dense MoM — CUDA (FP64) активен.",
        "cuda_desc_missing_toolkit": (
            "Обнаружена {gpu} — CUDA Toolkit 12 не установлен. Нажмите "
            "«Настроить», чтобы установить или скачать CUDA 12."
        ),
        "cuda_desc_cpu_only": (
            "Обнаружена {gpu} — CUDA недоступна в этой сборке. Нажмите "
            "«Настроить» для выбора способа установки."
        ),
        "cuda_desc_no_gpu": "Видеокарта NVIDIA с поддержкой CUDA не обнаружена.",
        "btn_cuda_setup": "Настроить CUDA…",
        "btn_cuda_ready": "Готово",
        "lbl_nec2c": "NEC-2 / nec2c (External)",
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
        self._suppress_cuda_prompt = bool(settings.suppress_cuda_prompt)
        self._ai_active_model = str(settings.ai_active_model or "")
        self._prev_left_panel = str(settings.left_panel_mode or "help")
        self._prev_right_panel = str(settings.right_panel_mode or "copilot")
        self._show_left_sidebar = bool(settings.show_left_sidebar)
        self._ai_json_timer = QTimer(self)
        self._ai_json_timer.setSingleShot(True)
        self._ai_json_timer.setInterval(300)
        self._ai_json_timer.timeout.connect(self._on_ai_json_debounced)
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

        self.resize(800, 740)
        self.setMinimumSize(680, 560)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 16, 18, 14)
        outer.setSpacing(12)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        self._scroll = scroll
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
        self.cb_left_panel = self._make_combo(
            [("rp_none", "none"), ("rp_help", "help"), ("rp_copilot", "copilot")],
            translate=True,
        )
        self.cb_right_panel = self._make_combo(
            [("rp_none", "none"), ("rp_help", "help"), ("rp_copilot", "copilot")],
            translate=True,
        )
        self.sw_transcript = self._make_switch()
        self._add_section("sec_appearance", [
            ("lbl_lang", "desc_lang", self.cb_language),
            ("lbl_theme", "desc_theme", self.cb_theme),
            ("lbl_layout", "desc_layout", self.cb_layout),
            ("lbl_left_panel", "desc_left_panel", self.cb_left_panel),
            ("lbl_right_panel", "desc_right_panel", self.cb_right_panel),
            ("lbl_transcript", "desc_transcript", self.sw_transcript),
        ])

        # ---- Section 2: Solver & Project Defaults ----
        self.sw_show_experimental = self._make_switch()
        self.cb_backend = self._make_backend_combo()
        self.cb_cpu_threads = self._make_cpu_threads_combo()
        self._sys_ram_gb = detect_system_ram_gb()
        self._rwg_machine_max = recommended_max_surface_rwg_edges(self._sys_ram_gb)
        (
            self.lbl_rwg_limit_desc,
            self.sl_max_rwg_edges,
            self.sp_max_rwg_edges,
            self._rwg_limit_wrap,
        ) = self._make_rwg_limit_control()
        self.cb_zref = self._make_combo(
            [(f"{z:g} Ω", float(z)) for z in VALID_DEFAULT_ZREF],
            translate=False,
        )
        self.sw_auto_compute = self._make_switch()
        self.sw_auto_save = self._make_switch()
        self._add_section("sec_solver", [
            ("lbl_backend", "desc_backend", self.cb_backend),
            ("lbl_cpu_threads", "desc_cpu_threads", self.cb_cpu_threads),
            ("lbl_max_rwg_edges", self.lbl_rwg_limit_desc, self._rwg_limit_wrap),
            ("lbl_show_experimental", "desc_show_experimental",
             self.sw_show_experimental),
            ("lbl_zref", "desc_zref", self.cb_zref),
            ("lbl_auto_compute", "desc_auto_compute", self.sw_auto_compute),
            ("lbl_auto_save", "desc_auto_save", self.sw_auto_save),
        ])

        # ---- Section 3: External Solvers & Tool Paths ----
        self.lbl_cuda_status = QLabel("", self)
        self.lbl_cuda_status.setObjectName("SettingsDesc")
        self.lbl_cuda_status.setWordWrap(True)
        self.btn_cuda_setup = QPushButton("", self)
        self.btn_cuda_setup.setObjectName("ToolButton")
        self.btn_cuda_setup.setFixedHeight(28)
        self.btn_cuda_setup.setMinimumWidth(116)
        self.btn_cuda_setup.setAutoDefault(False)
        self.btn_cuda_setup.clicked.connect(self._on_cuda_setup_clicked)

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

        tool_rows: list[tuple[str, Any, QWidget]] = []
        if sys.platform != "darwin":
            tool_rows.append(("lbl_cuda_gpu", self.lbl_cuda_status, self.btn_cuda_setup))
        else:
            self.lbl_cuda_status.hide()
            self.btn_cuda_setup.hide()
        tool_rows.extend([
            ("lbl_nec2c", self.lbl_nec2c_status, self.btn_nec2c),
            ("lbl_nec2c_path", self.lbl_nec2c_path_status, nec2c_path_ctrl),
            ("lbl_brew_path", self.lbl_brew_path_status, brew_path_ctrl),
            ("lbl_git_path", self.lbl_git_path_status, git_path_ctrl),
        ])
        self._add_section("sec_tools", tool_rows)

        # ---- Section 4: AI Copilot & MCP Connector ----
        self._build_ai_section()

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
                   self.cb_backend, self.cb_cpu_threads, self.cb_zref):
            cb.currentIndexChanged.connect(self._emit_changed)
        self.cb_left_panel.currentIndexChanged.connect(self._on_left_panel_changed)
        self.cb_right_panel.currentIndexChanged.connect(self._on_right_panel_changed)
        self.sl_max_rwg_edges.valueChanged.connect(self._on_rwg_slider_changed)
        self.sp_max_rwg_edges.valueChanged.connect(self._on_rwg_spin_changed)
        self.sp_ai_max_steps.valueChanged.connect(self._emit_changed)
        self.ed_opencode_json.textChanged.connect(self._on_ai_json_text_changed)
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
        cb = CleanComboBox(self, align_right=True)
        cb.setObjectName("SettingsCombo")
        cb.setSizeAdjustPolicy(CleanComboBox.SizeAdjustPolicy.AdjustToContents)
        for lbl, val in items:
            cb.addItem(self._tr(lbl) if translate else lbl, val)
        self._combo_specs.append((cb, list(items), translate))
        return cb

    def _make_rwg_limit_control(
        self,
    ) -> tuple[QLabel, QSlider, QSpinBox, QWidget]:
        desc = QLabel("", self)
        desc.setObjectName("SettingsDesc")
        desc.setTextFormat(Qt.TextFormat.RichText)
        desc.setWordWrap(True)

        wrap = QWidget(self)
        wrap.setObjectName("RowWrap")
        hlay = QHBoxLayout(wrap)
        hlay.setContentsMargins(0, 0, 0, 0)
        hlay.setSpacing(10)

        sl = QSlider(Qt.Orientation.Horizontal, wrap)
        sl.setRange(MIN_SURFACE_RWG_EDGES, self._rwg_machine_max)
        sl.setSingleStep(500)
        sl.setPageStep(1000)
        sl.setFixedWidth(160)
        sl.setFixedHeight(28)
        sl.setValue(DEFAULT_MAX_SURFACE_RWG_EDGES)
        hlay.addWidget(sl, 0, Qt.AlignmentFlag.AlignVCenter)

        sp = QSpinBox(wrap)
        sp.setRange(MIN_SURFACE_RWG_EDGES, self._rwg_machine_max)
        sp.setSingleStep(500)
        sp.setFixedHeight(28)
        sp.setFixedWidth(92)
        sp.setAlignment(Qt.AlignmentFlag.AlignRight)
        sp.setValue(DEFAULT_MAX_SURFACE_RWG_EDGES)
        hlay.addWidget(sp, 0, Qt.AlignmentFlag.AlignVCenter)
        return desc, sl, sp, wrap

    def _on_rwg_slider_changed(self, value: int) -> None:
        snapped = int(round(int(value) / 100.0) * 100)
        lo_v = self.sp_max_rwg_edges.minimum()
        hi_v = self.sp_max_rwg_edges.maximum()
        snapped = max(lo_v, min(hi_v, snapped))
        if self.sp_max_rwg_edges.value() != snapped:
            self.sp_max_rwg_edges.blockSignals(True)
            self.sp_max_rwg_edges.setValue(snapped)
            self.sp_max_rwg_edges.blockSignals(False)
        self._refresh_rwg_limit_desc()
        self._emit_changed()

    def _on_rwg_spin_changed(self, value: int) -> None:
        val = max(self.sl_max_rwg_edges.minimum(), min(self.sl_max_rwg_edges.maximum(), int(value)))
        if self.sl_max_rwg_edges.value() != val:
            self.sl_max_rwg_edges.blockSignals(True)
            self.sl_max_rwg_edges.setValue(val)
            self.sl_max_rwg_edges.blockSignals(False)
        self._refresh_rwg_limit_desc()
        self._emit_changed()

    def _refresh_rwg_limit_desc(self, lang: str | None = None) -> None:
        if not hasattr(self, "lbl_rwg_limit_desc"):
            return
        active = self._lang if lang is None else lang
        val = int(self.sp_max_rwg_edges.value())
        mat_gb, peak_gb = estimate_rwg_dense_ram_gb(val)
        cap = int(self.sp_max_rwg_edges.maximum())
        if self._sys_ram_gb is not None and self._sys_ram_gb > 0:
            ram_txt = self._tr("rwg_ram_gb", active).format(gb=self._sys_ram_gb)
        else:
            ram_txt = self._tr("rwg_ram_unknown", active)
        meta = self._tr("rwg_ram_meta", active).format(
            mat=mat_gb, peak=peak_gb, cap=cap, ram=ram_txt
        )
        muted = self._pal.get("muted", "#8E929E")
        if val >= 16000:
            note = self._tr("rwg_note_high", active)
            note_color = self._pal.get("err_color", "#FF5A52")
            weight = "600"
        elif val > DEFAULT_MAX_SURFACE_RWG_EDGES:
            note = self._tr("rwg_note_caution", active)
            note_color = self._pal.get("warn_fg", "#FFD60A")
            weight = "600"
        else:
            note = self._tr("rwg_note_safe", active)
            note_color = muted
            weight = "400"
        self.lbl_rwg_limit_desc.setText(
            f"<span style='color:{muted};'>{meta}</span><br/>"
            f"<span style='color:{note_color}; font-weight:{weight};'>{note}</span>"
        )

    def _make_cpu_threads_combo(self) -> CleanComboBox:
        cb = CleanComboBox(self, align_right=True)
        cb.setObjectName("SettingsCombo")
        cb.setSizeAdjustPolicy(CleanComboBox.SizeAdjustPolicy.AdjustToContents)
        self._populate_cpu_threads_combo(cb, self._lang)
        return cb

    def _populate_cpu_threads_combo(
        self, cb: CleanComboBox, lang: str | None = None
    ) -> None:
        ncpu = _cpu_count()
        cur_val = cb.currentData()
        choices = [0, 1]
        for v in (2, 4, 6, 8, 12, 16, 24, 32, 64):
            if v < ncpu:
                choices.append(v)
        if ncpu > 1 and ncpu not in choices:
            choices.append(ncpu)
        cb.blockSignals(True)
        try:
            cb.clear()
            for v in choices:
                if v == 0:
                    txt = self._tr("cpu_threads_auto", lang).format(n=ncpu)
                elif v == 1:
                    txt = self._tr("cpu_threads_single", lang)
                else:
                    txt = self._tr("cpu_threads_n", lang).format(n=v)
                cb.addItem(txt, int(v))
            if cur_val is not None:
                pos = cb.findData(int(cur_val))
                if pos >= 0:
                    cb.setCurrentIndex(pos)
        finally:
            cb.blockSignals(False)
        cb.updateGeometry()

    def _make_backend_combo(self) -> BackendComboBox:
        cb = BackendComboBox(self, min_popup_width=450, align_right=True)
        cb.setObjectName("SettingsCombo")
        cb.setSizeAdjustPolicy(
            CleanComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        cb.setMinimumContentsLength(34)
        cb.setFixedWidth(360)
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

    def _build_ai_section(self) -> None:
        """Build Section 4: OpenCode Models JSON, Max Steps & MCP Connector."""
        sec_lbl = QLabel("", self)
        sec_lbl.setObjectName("SettingsSectionTitle")
        self._section_labels.append((sec_lbl, "sec_ai"))
        self._ai_section_label = sec_lbl
        self._body.addWidget(sec_lbl)

        card = QFrame(self)
        card.setObjectName("SettingsCard")
        self._ai_section_card = card
        clay = QVBoxLayout(card)
        clay.setContentsMargins(14, 8, 14, 12)
        clay.setSpacing(0)

        # Row 0: AI Projects / Artifacts Folder
        ws_wrap = QWidget(card)
        ws_wrap.setObjectName("RowWrap")
        wlay = QVBoxLayout(ws_wrap)
        wlay.setContentsMargins(0, 9, 0, 9)
        wlay.setSpacing(6)

        lbl_ws_t = QLabel("", ws_wrap)
        lbl_ws_t.setObjectName("SettingsTitle")
        self._row_labels.append((lbl_ws_t, "lbl_ai_workspace_dir"))
        lbl_ws_d = QLabel("", ws_wrap)
        lbl_ws_d.setObjectName("SettingsDesc")
        lbl_ws_d.setWordWrap(True)
        self._row_labels.append((lbl_ws_d, "desc_ai_workspace_dir"))
        wlay.addWidget(lbl_ws_t)
        wlay.addWidget(lbl_ws_d)

        ws_ctrl = QHBoxLayout()
        ws_ctrl.setContentsMargins(0, 2, 0, 0)
        ws_ctrl.setSpacing(6)
        self.ed_ai_workspace_dir = QLineEdit(ws_wrap)
        self.ed_ai_workspace_dir.setFixedHeight(28)
        self.ed_ai_workspace_dir.setClearButtonEnabled(True)
        self.ed_ai_workspace_dir.returnPressed.connect(self._emit_changed)
        self.ed_ai_workspace_dir.editingFinished.connect(self._emit_changed)
        self.ed_ai_workspace_dir.textEdited.connect(
            lambda txt: self._emit_changed() if not txt.strip() else None
        )
        ws_ctrl.addWidget(self.ed_ai_workspace_dir, 1)

        self.btn_browse_ai_ws = QPushButton("", ws_wrap)
        self.btn_browse_ai_ws.setObjectName("ToolButton")
        self.btn_browse_ai_ws.setFixedHeight(28)
        self.btn_browse_ai_ws.setAutoDefault(False)
        self.btn_browse_ai_ws.clicked.connect(self._on_browse_ai_workspace)
        self._browse_buttons.append(self.btn_browse_ai_ws)
        ws_ctrl.addWidget(self.btn_browse_ai_ws)

        self.btn_new_ai_ws = QPushButton("", ws_wrap)
        self.btn_new_ai_ws.setObjectName("ToolButton")
        self.btn_new_ai_ws.setFixedHeight(28)
        self.btn_new_ai_ws.setAutoDefault(False)
        self.btn_new_ai_ws.clicked.connect(self._on_new_ai_workspace)
        ws_ctrl.addWidget(self.btn_new_ai_ws)

        self.btn_open_ai_ws = QPushButton("", ws_wrap)
        self.btn_open_ai_ws.setObjectName("ToolButton")
        self.btn_open_ai_ws.setFixedHeight(28)
        self.btn_open_ai_ws.setAutoDefault(False)
        self.btn_open_ai_ws.clicked.connect(self._on_open_ai_workspace)
        ws_ctrl.addWidget(self.btn_open_ai_ws)
        wlay.addLayout(ws_ctrl)
        clay.addWidget(ws_wrap)

        div_ws = QFrame(card)
        div_ws.setObjectName("SettingsDivider")
        clay.addWidget(div_ws)

        # Row 0b: AI Access Permissions (Files / Folders / LAN / Internet)
        perm_items = [
            ("perm_auto", "auto"),
            ("perm_ask", "ask"),
            ("perm_deny", "deny"),
        ]
        self.cb_perm_workspace = self._make_combo(perm_items, translate=True)
        self.cb_perm_external = self._make_combo(perm_items, translate=True)
        self.cb_perm_local_net = self._make_combo(perm_items, translate=True)
        self.cb_perm_internet = self._make_combo(perm_items, translate=True)
        self._perm_combos: dict[str, CleanComboBox] = {
            "workspace_write": self.cb_perm_workspace,
            "external_files": self.cb_perm_external,
            "local_network": self.cb_perm_local_net,
            "internet": self.cb_perm_internet,
        }
        perm_specs = [
            ("lbl_ai_perm_workspace", "desc_ai_perm_workspace", self.cb_perm_workspace),
            ("lbl_ai_perm_external", "desc_ai_perm_external", self.cb_perm_external),
            ("lbl_ai_perm_local_net", "desc_ai_perm_local_net", self.cb_perm_local_net),
            ("lbl_ai_perm_internet", "desc_ai_perm_internet", self.cb_perm_internet),
        ]
        for idx_p, (tk_p, dk_p, cb_p) in enumerate(perm_specs):
            cb_p.currentIndexChanged.connect(self._emit_changed)
            if idx_p > 0:
                div_p = QFrame(card)
                div_p.setObjectName("SettingsDivider")
                clay.addWidget(div_p)
            prow = QWidget(card)
            prow.setObjectName("RowWrap")
            play = QHBoxLayout(prow)
            play.setContentsMargins(0, 8, 0, 8)
            play.setSpacing(14)
            ptxt = QVBoxLayout()
            ptxt.setContentsMargins(0, 0, 0, 0)
            ptxt.setSpacing(2)
            lbl_pt = QLabel("", prow)
            lbl_pt.setObjectName("SettingsTitle")
            self._row_labels.append((lbl_pt, tk_p))
            lbl_pd = QLabel("", prow)
            lbl_pd.setObjectName("SettingsDesc")
            lbl_pd.setWordWrap(True)
            self._row_labels.append((lbl_pd, dk_p))
            ptxt.addWidget(lbl_pt)
            ptxt.addWidget(lbl_pd)
            play.addLayout(ptxt, 1)
            play.addWidget(cb_p, 0, Qt.AlignRight | Qt.AlignVCenter)
            clay.addWidget(prow)

        div_perm = QFrame(card)
        div_perm.setObjectName("SettingsDivider")
        clay.addWidget(div_perm)

        # Row 1: Max Agent Tool Steps
        self.sp_ai_max_steps = QSpinBox(card)
        self.sp_ai_max_steps.setRange(1, 30)
        self.sp_ai_max_steps.setValue(12)
        self.sp_ai_max_steps.setFixedSize(84, 28)

        row1 = QWidget(card)
        row1.setObjectName("RowWrap")
        r1lay = QHBoxLayout(row1)
        r1lay.setContentsMargins(0, 9, 0, 9)
        r1lay.setSpacing(14)
        t1 = QVBoxLayout()
        t1.setContentsMargins(0, 0, 0, 0)
        t1.setSpacing(2)
        lbl_steps_t = QLabel("", row1)
        lbl_steps_t.setObjectName("SettingsTitle")
        self._row_labels.append((lbl_steps_t, "lbl_ai_max_steps"))
        lbl_steps_d = QLabel("", row1)
        lbl_steps_d.setObjectName("SettingsDesc")
        lbl_steps_d.setWordWrap(True)
        self._row_labels.append((lbl_steps_d, "desc_ai_max_steps"))
        t1.addWidget(lbl_steps_t)
        t1.addWidget(lbl_steps_d)
        r1lay.addLayout(t1, 1)
        r1lay.addWidget(self.sp_ai_max_steps, 0, Qt.AlignRight | Qt.AlignVCenter)
        clay.addWidget(row1)

        div = QFrame(card)
        div.setObjectName("SettingsDivider")
        clay.addWidget(div)

        # Row 2: OpenCode Models JSON editor + status + Import / Reset / MCP Copy
        json_wrap = QWidget(card)
        json_wrap.setObjectName("RowWrap")
        jlay = QVBoxLayout(json_wrap)
        jlay.setContentsMargins(0, 10, 0, 4)
        jlay.setSpacing(6)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.setSpacing(10)
        hdr_txt = QVBoxLayout()
        hdr_txt.setContentsMargins(0, 0, 0, 0)
        hdr_txt.setSpacing(2)
        lbl_jt = QLabel("", json_wrap)
        lbl_jt.setObjectName("SettingsTitle")
        self._row_labels.append((lbl_jt, "lbl_ai_opencode_json"))
        lbl_jd = QLabel("", json_wrap)
        lbl_jd.setObjectName("SettingsDesc")
        lbl_jd.setWordWrap(True)
        self._row_labels.append((lbl_jd, "desc_ai_opencode_json"))
        hdr_txt.addWidget(lbl_jt)
        hdr_txt.addWidget(lbl_jd)
        hdr.addLayout(hdr_txt, 1)

        self.lbl_ai_json_status = QLabel("", json_wrap)
        self.lbl_ai_json_status.setObjectName("SettingsDesc")
        self.lbl_ai_json_status.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        hdr.addWidget(self.lbl_ai_json_status, 0, Qt.AlignRight | Qt.AlignTop)
        jlay.addLayout(hdr)

        self.ed_opencode_json = QPlainTextEdit(json_wrap)
        self.ed_opencode_json.setObjectName("OpenCodeJsonEdit")
        from .theme import MONO_FONT_FAMILY

        mono = QFont(MONO_FONT_FAMILY)
        mono.setStyleHint(QFont.StyleHint.Monospace)
        mono.setPointSize(11)
        self.ed_opencode_json.setFont(mono)
        self.ed_opencode_json.setMinimumHeight(168)
        self.ed_opencode_json.setMaximumHeight(220)
        self.ed_opencode_json.setTabStopDistance(24)
        jlay.addWidget(self.ed_opencode_json)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 2, 0, 0)
        btn_row.setSpacing(6)
        self.btn_ai_import = QPushButton("", json_wrap)
        self.btn_ai_import.setObjectName("ToolButton")
        self.btn_ai_import.setFixedHeight(27)
        self.btn_ai_import.setAutoDefault(False)
        self.btn_ai_import.clicked.connect(self._on_import_opencode_json)
        btn_row.addWidget(self.btn_ai_import)

        self.btn_ai_reset = QPushButton("", json_wrap)
        self.btn_ai_reset.setObjectName("ToolButton")
        self.btn_ai_reset.setFixedHeight(27)
        self.btn_ai_reset.setAutoDefault(False)
        self.btn_ai_reset.clicked.connect(self._on_reset_opencode_json)
        btn_row.addWidget(self.btn_ai_reset)

        btn_row.addStretch(1)

        self.btn_ai_copy_mcp = QPushButton("", json_wrap)
        self.btn_ai_copy_mcp.setObjectName("PrimaryButton")
        self.btn_ai_copy_mcp.setFixedHeight(27)
        self.btn_ai_copy_mcp.setAutoDefault(False)
        self.btn_ai_copy_mcp.clicked.connect(
            lambda _=False: self._copy_mcp_snippet("opencode")
        )
        btn_row.addWidget(self.btn_ai_copy_mcp)

        self.btn_ai_copy_claude = QPushButton("", json_wrap)
        self.btn_ai_copy_claude.setObjectName("ToolButton")
        self.btn_ai_copy_claude.setFixedHeight(27)
        self.btn_ai_copy_claude.setAutoDefault(False)
        self.btn_ai_copy_claude.clicked.connect(
            lambda _=False: self._copy_mcp_snippet("claude")
        )
        btn_row.addWidget(self.btn_ai_copy_claude)
        jlay.addLayout(btn_row)

        self.lbl_ai_mcp_hint = QLabel("", json_wrap)
        self.lbl_ai_mcp_hint.setObjectName("SettingsDesc")
        self.lbl_ai_mcp_hint.setWordWrap(True)
        jlay.addWidget(self.lbl_ai_mcp_hint)

        clay.addWidget(json_wrap)
        self._body.addWidget(card)

    def scroll_to_ai_section(self) -> None:
        """Scroll Settings dialog down to the AI Copilot & MCP section."""
        if hasattr(self, "_scroll") and hasattr(self, "_ai_section_card"):
            QTimer.singleShot(
                0, lambda: self._scroll.ensureWidgetVisible(self._ai_section_card, 0, 24)
            )

    def _on_left_panel_changed(self) -> None:
        if self._loading:
            return
        new_left = str(self.cb_left_panel.currentData() or "none")
        cur_right = str(self.cb_right_panel.currentData() or "none")
        if new_left != "none" and new_left == cur_right:
            swap_to = self._prev_left_panel if self._prev_left_panel != new_left else "none"
            idx = self.cb_right_panel.findData(swap_to)
            if idx >= 0:
                self.cb_right_panel.blockSignals(True)
                self.cb_right_panel.setCurrentIndex(idx)
                self.cb_right_panel.blockSignals(False)
                cur_right = swap_to
        self._prev_left_panel = new_left
        self._prev_right_panel = cur_right
        if new_left != "none":
            self._show_left_sidebar = True
        self._emit_changed()

    def _on_right_panel_changed(self) -> None:
        if self._loading:
            return
        new_right = str(self.cb_right_panel.currentData() or "none")
        cur_left = str(self.cb_left_panel.currentData() or "none")
        if new_right != "none" and new_right == cur_left:
            swap_to = self._prev_right_panel if self._prev_right_panel != new_right else "none"
            idx = self.cb_left_panel.findData(swap_to)
            if idx >= 0:
                self.cb_left_panel.blockSignals(True)
                self.cb_left_panel.setCurrentIndex(idx)
                self.cb_left_panel.blockSignals(False)
                cur_left = swap_to
        self._prev_left_panel = cur_left
        self._prev_right_panel = new_right
        if new_right != "none":
            self._show_context_help = True
        self._emit_changed()

    def _refresh_ai_json_status(self) -> None:
        raw = self.ed_opencode_json.toPlainText().strip()
        parsed = parse_opencode_config(raw or DEFAULT_OPENCODE_CONFIG_JSON)
        if parsed.error:
            err_short = parsed.error.splitlines()[0][:72]
            self.lbl_ai_json_status.setText(
                self._tr("ai_json_err").format(err=err_short)
            )
            self.lbl_ai_json_status.setStyleSheet(
                f"color: {self._pal.get('err_color', '#ef4444')}; font-weight: 600;"
            )
        else:
            self.lbl_ai_json_status.setText(
                self._tr("ai_json_ok").format(n=len(parsed.models))
            )
            self.lbl_ai_json_status.setStyleSheet(
                f"color: {self._pal.get('sync_fg', '#22c55e')}; font-weight: 600;"
            )

    def _on_ai_json_text_changed(self) -> None:
        self._refresh_ai_json_status()
        if not self._loading:
            self._ai_json_timer.start()

    def _on_ai_json_debounced(self) -> None:
        if not self._loading:
            self._emit_changed()

    def _on_browse_ai_workspace(self) -> None:
        if self._browsing_file:
            return
        cur_raw = self.ed_ai_workspace_dir.text().strip()
        cur = Path(cur_raw).expanduser() if cur_raw else default_ai_workspace_dir()
        start_dir = str(cur if cur.exists() else cur.parent if cur.parent.exists() else Path.home())
        self._browsing_file = True
        picked = ""
        try:
            picked = QFileDialog.getExistingDirectory(
                self, self._tr("dlg_pick_ai_ws"), start_dir
            )
        finally:
            self._browsing_file = False
            self._restore_window_focus()
            QTimer.singleShot(0, self._raise_if_visible)
            QTimer.singleShot(80, self._raise_if_visible)
        if not picked:
            return
        self.ed_ai_workspace_dir.setText(str(Path(picked).expanduser()))
        self._emit_changed()

    def _on_new_ai_workspace(self) -> None:
        cur_raw = self.ed_ai_workspace_dir.text().strip()
        base = Path(cur_raw).expanduser() if cur_raw else default_ai_workspace_dir()
        raw_name, ok = QInputDialog.getText(
            self,
            self._tr("dlg_new_ai_ws_title"),
            self._tr("dlg_new_ai_ws_prompt").format(path=_shorten_path(str(base))),
        )
        if not ok:
            return
        cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "-", raw_name.strip()).strip(" .")
        if not cleaned:
            return
        dest = base / cleaned
        with contextlib.suppress(OSError):
            dest.mkdir(parents=True, exist_ok=True)
        self.ed_ai_workspace_dir.setText(str(dest))
        self._emit_changed()

    def _on_open_ai_workspace(self) -> None:
        cur_raw = self.ed_ai_workspace_dir.text().strip()
        target = Path(cur_raw).expanduser() if cur_raw else default_ai_workspace_dir()
        with contextlib.suppress(OSError):
            target.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    def _on_import_opencode_json(self) -> None:
        if self._browsing_file:
            return
        start_dir = str(Path.home())
        for cand in default_opencode_config_paths():
            if cand.exists():
                start_dir = str(cand.parent)
                break
            if cand.parent.exists():
                start_dir = str(cand.parent)
                break
        self._browsing_file = True
        picked = ""
        try:
            picked, _ = QFileDialog.getOpenFileName(
                self,
                self._tr("dlg_pick_opencode"),
                start_dir,
                "JSON files (*.json);;All files (*)",
            )
        finally:
            self._browsing_file = False
            self._restore_window_focus()
            QTimer.singleShot(0, self._raise_if_visible)
            QTimer.singleShot(80, self._raise_if_visible)
        if not picked:
            return
        try:
            text = Path(picked).read_text(encoding="utf-8")
        except OSError as exc:
            self.lbl_ai_json_status.setText(
                self._tr("ai_json_err").format(err=str(exc))
            )
            return
        self.ed_opencode_json.setPlainText(text)
        self._refresh_ai_json_status()
        self._emit_changed()

    def _on_reset_opencode_json(self) -> None:
        self.ed_opencode_json.setPlainText(DEFAULT_OPENCODE_CONFIG_JSON)
        self._refresh_ai_json_status()
        self._emit_changed()

    def _copy_mcp_snippet(self, target: str) -> None:
        snippet = (
            build_opencode_mcp_snippet(resolve_command=True)
            if target == "opencode"
            else build_claude_cursor_mcp_snippet(resolve_command=True)
        )
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(snippet)
        msg_key = (
            "ai_mcp_copied_opencode"
            if target == "opencode"
            else "ai_mcp_copied_claude"
        )
        self.lbl_ai_mcp_hint.setText(self._tr(msg_key))
        QTimer.singleShot(
            3500,
            lambda: self.lbl_ai_mcp_hint.setText(self._tr("lbl_ai_mcp_hint")),
        )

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
        if sys.platform != "darwin":
            diag = cuda_setup_diagnosis()
            gpu_lbl = str(diag.get("gpu_name") or "NVIDIA GPU")
            if cuda_ok:
                self.lbl_cuda_status.setText(
                    self._tr("cuda_desc_ready").format(gpu=gpu_lbl)
                )
                self.btn_cuda_setup.setText(self._tr("btn_cuda_ready"))
                self.btn_cuda_setup.setEnabled(False)
            elif diag.get("has_nvidia_gpu"):
                key = (
                    "cuda_desc_missing_toolkit"
                    if diag.get("needs_cuda_toolkit")
                    else "cuda_desc_cpu_only"
                )
                self.lbl_cuda_status.setText(self._tr(key).format(gpu=gpu_lbl))
                self.btn_cuda_setup.setText(self._tr("btn_cuda_setup"))
                self.btn_cuda_setup.setEnabled(True)
            else:
                self.lbl_cuda_status.setText(self._tr("cuda_desc_no_gpu"))
                self.btn_cuda_setup.setText(self._tr("btn_cuda_setup"))
                self.btn_cuda_setup.setEnabled(True)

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
            cb.updateGeometry()
        self._populate_backend_combo(self.cb_backend, active)
        self._populate_cpu_threads_combo(self.cb_cpu_threads, active)
        self._refresh_rwg_limit_desc(active)
        for btn in self._browse_buttons:
            btn.setText(self._tr("btn_browse", active))
        for ed, ph_key in self._path_edits:
            ed.setPlaceholderText(self._tr(ph_key, active))
        self.ed_ai_workspace_dir.setPlaceholderText(
            self._tr("ph_ai_workspace_dir", active).format(
                path=_shorten_path(str(default_ai_workspace_dir()))
            )
        )
        self.btn_new_ai_ws.setText(self._tr("btn_ai_ws_new", active))
        self.btn_open_ai_ws.setText(self._tr("btn_ai_ws_open", active))
        self.btn_ai_import.setText(self._tr("btn_ai_import", active))
        self.btn_ai_reset.setText(self._tr("btn_ai_reset", active))
        self.btn_ai_copy_mcp.setText(self._tr("btn_ai_copy_mcp", active))
        self.btn_ai_copy_claude.setText(self._tr("btn_ai_copy_claude", active))
        self.lbl_ai_mcp_hint.setText(self._tr("lbl_ai_mcp_hint", active))
        self._refresh_ai_json_status()
        self.btn_reset.setText(self._tr("btn_reset", active))
        self.btn_done.setText(self._tr("btn_done", active))
        self.refresh_engine_status()

    def apply_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self.setStyleSheet(build_qss(palette))
        self.cb_backend.set_palette(palette)
        for sw in self._switches:
            sw.set_palette(palette)
        if hasattr(self, "ed_opencode_json"):
            self._refresh_ai_json_status()
        if hasattr(self, "lbl_rwg_limit_desc"):
            self._refresh_rwg_limit_desc()

    def _on_cuda_setup_clicked(self) -> None:
        from .cuda_setup_dialog import CudaSetupDialog

        dlg = CudaSetupDialog(
            cuda_setup_diagnosis(),
            palette=self._pal,
            lang=self._lang,
            parent=self,
            show_dont_ask=False,
        )
        dlg.exec()

    def load_from_settings(self, s: AppSettings) -> None:
        self._loading = True
        self._last_export_dir = str(s.last_export_dir or "")
        self._suppress_cuda_prompt = bool(s.suppress_cuda_prompt)
        self._show_context_help = bool(s.show_context_help)
        self._show_left_sidebar = bool(s.show_left_sidebar)
        self._show_history_panel = bool(s.show_history_panel)
        self._collapsed_preset_groups = list(s.collapsed_preset_groups or [])
        self._ai_active_model = str(s.ai_active_model or "")
        self._prev_left_panel = str(s.left_panel_mode or "help")
        self._prev_right_panel = str(s.right_panel_mode or "copilot")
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
                (self.cb_left_panel, s.left_panel_mode),
                (self.cb_right_panel, s.right_panel_mode),
                (self.cb_backend, s.default_backend),
                (self.cb_cpu_threads, int(s.cpu_threads)),
                (self.cb_zref, float(s.default_zref_ohm)),
            ):
                idx = cb.findData(val)
                if idx >= 0:
                    cb.setCurrentIndex(idx)
                elif cb is self.cb_cpu_threads and int(s.cpu_threads) > 0:
                    cb.addItem(
                        self._tr("cpu_threads_n", s.language).format(n=int(s.cpu_threads)),
                        int(s.cpu_threads),
                    )
                    cb.setCurrentIndex(cb.count() - 1)
            self.sw_transcript.setChecked(bool(s.show_transcript))
            self.sw_auto_compute.setChecked(bool(s.auto_compute_on_preset))
            self.sw_auto_save.setChecked(bool(s.auto_save_project))
            rwg_val = max(
                MIN_SURFACE_RWG_EDGES,
                min(HARD_MAX_SURFACE_RWG_EDGES, int(s.max_surface_rwg_edges)),
            )
            eff_max = max(self._rwg_machine_max, rwg_val)
            self.sl_max_rwg_edges.blockSignals(True)
            self.sp_max_rwg_edges.blockSignals(True)
            self.sl_max_rwg_edges.setRange(MIN_SURFACE_RWG_EDGES, eff_max)
            self.sp_max_rwg_edges.setRange(MIN_SURFACE_RWG_EDGES, eff_max)
            self.sl_max_rwg_edges.setValue(rwg_val)
            self.sp_max_rwg_edges.setValue(rwg_val)
            self.sl_max_rwg_edges.blockSignals(False)
            self.sp_max_rwg_edges.blockSignals(False)
            self._refresh_rwg_limit_desc(s.language)
            self.ed_ai_workspace_dir.blockSignals(True)
            self.ed_ai_workspace_dir.setText(str(s.ai_workspace_dir or ""))
            self.ed_ai_workspace_dir.blockSignals(False)
            norm_perms = normalize_ai_permissions(s.ai_permissions)
            for scope, cb_p in self._perm_combos.items():
                cb_p.blockSignals(True)
                pidx = cb_p.findData(norm_perms.get(scope, "ask"))
                if pidx >= 0:
                    cb_p.setCurrentIndex(pidx)
                cb_p.blockSignals(False)
            self.sp_ai_max_steps.blockSignals(True)
            self.sp_ai_max_steps.setValue(int(s.ai_max_steps))
            self.sp_ai_max_steps.blockSignals(False)
            self.ed_opencode_json.blockSignals(True)
            self.ed_opencode_json.setPlainText(
                s.ai_opencode_config.strip() or DEFAULT_OPENCODE_CONFIG_JSON
            )
            self.ed_opencode_json.blockSignals(False)
            self._refresh_ai_json_status()
        finally:
            self._loading = False
        self.retranslate_ui(s.language)

    def current_settings(self) -> AppSettings:
        return AppSettings(
            language=str(self.cb_language.currentData() or "en"),
            theme=str(self.cb_theme.currentData() or "dark"),
            default_layout=str(self.cb_layout.currentData() or "side_by_side"),
            default_backend=str(self.cb_backend.currentData() or "galerkin_pws"),
            cpu_threads=int(self.cb_cpu_threads.currentData() or 0),
            max_surface_rwg_edges=int(self.sp_max_rwg_edges.value()),
            default_zref_ohm=float(self.cb_zref.currentData() or 50.0),
            show_transcript=bool(self.sw_transcript.isChecked()),
            show_context_help=bool(getattr(self, "_show_context_help", True)),
            show_left_sidebar=bool(getattr(self, "_show_left_sidebar", False)),
            left_panel_mode=str(self.cb_left_panel.currentData() or "help"),
            right_panel_mode=str(self.cb_right_panel.currentData() or "copilot"),
            show_history_panel=bool(getattr(self, "_show_history_panel", False)),
            auto_compute_on_preset=bool(self.sw_auto_compute.isChecked()),
            auto_save_project=bool(self.sw_auto_save.isChecked()),
            show_experimental_solvers=bool(
                self.sw_show_experimental.isChecked()
            ),
            last_export_dir=self._last_export_dir,
            collapsed_preset_groups=list(
                getattr(self, "_collapsed_preset_groups", [])
            ),
            nec2c_path=self.ed_nec2c_path.text().strip(),
            brew_path=self.ed_brew_path.text().strip(),
            git_path=self.ed_git_path.text().strip(),
            suppress_cuda_prompt=bool(self._suppress_cuda_prompt),
            ai_opencode_config=self.ed_opencode_json.toPlainText().strip(),
            ai_active_model=self._ai_active_model,
            ai_max_steps=int(self.sp_ai_max_steps.value()),
            ai_workspace_dir=self.ed_ai_workspace_dir.text().strip(),
            ai_permissions={
                scope: str(cb_p.currentData() or "ask")
                for scope, cb_p in self._perm_combos.items()
            },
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
