"""Desktop workbench window for EMFieldBench (PySide6).

Provides a calibrated FilterBench-grade multi-pane workbench with:
- Unified frosted HeaderBar (Solve, New/Open/Save, Undo/Redo, ActivityPill,
  Split/Stack layout toggle, bilingual Docs dialog, Settings preferences)
- Always-visible sync/pending/error banner strip
- 4 calibrated color themes (Dark, Dark Gray, Light, Light Gray)
- Live EN/RU chrome localization (action transcript stays English for exact
  CLI parity, enforced by the i18n leak-scan gate)
- Guarded Geometry, Ground, Elements, Solve/Sweep, and Presets editors
- Live Pattern (2D polar), 3D View (PyVista/VTK), Smith chart, and Sweep
  (R / jX / SWR) visualizations

Visual architecture, header bar, theme integration, and controls adapted
from FilterBench (Apache-2.0). PySide6/PyVista remain strictly confined to
``src/emfieldbench/ui/`` (headless-core rule).
"""
from __future__ import annotations

import contextlib
import copy
import ctypes
import datetime
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from ..io.project import (
    PROJECT_EXTENSION,
    load_project,
    new_default_project,
    save_project,
)
from ..io.wires_table import (
    apply_imported_wires,
    export_wires_table,
    format_tsv_selection,
    import_wires_table,
    parse_tsv_clipboard,
)
from ..model.document import SCHEMA_ID, AntennaDocument
from ..model.parametric import parametric_controls_state, retessellate_parametric
from ..settings import (
    BEST_DEFAULT_BACKEND,
    EXPERIMENTAL_BACKENDS,
    VALID_BACKENDS,
    AppSettings,
    effective_default_backend,
    is_experimental_backend,
    load_settings,
    save_settings,
    visible_backend_groups,
)
from .i18n import CATALOG
from .pattern_view import PatternPlot
from .theme import (
    SODIUM_LAYER_COLORS,
    THEME_ORDER,
    build_menu_qss,
    build_qss,
    resolve_palette,
)
from .workers import ComputeWorker

BACKENDS = VALID_BACKENDS


def _fmt_c(z: complex) -> str:
    return f"{z.real:+.4f}{z.imag:+.4f}j"


_WINDOWS_GWL_STYLE = -16
_WINDOWS_WS_BORDER = 0x00800000


def _ensure_windows_fullscreen_border(widget) -> bool:
    """Keep Qt popups usable over a full-screen OpenGL window on Windows.

    Windows DWM does not composite other top-level windows correctly over a
    full-screen OpenGL window.  A one-pixel native border is Qt's documented
    workaround; without it, combo popups can appear without receiving clicks.
    """
    if sys.platform != "win32":
        return False
    try:
        handle = widget.windowHandle()
        if handle is None:
            return False
        hwnd = int(handle.winId())
        if not hwnd:
            return False
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        get_style = user32.GetWindowLongPtrW
        set_style = user32.SetWindowLongPtrW
        get_style.argtypes = [ctypes.c_void_p, ctypes.c_int]
        get_style.restype = ctypes.c_ssize_t
        set_style.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_ssize_t,
        ]
        set_style.restype = ctypes.c_ssize_t
        style = int(get_style(hwnd, _WINDOWS_GWL_STYLE))
        if style & _WINDOWS_WS_BORDER:
            return True
        set_style(hwnd, _WINDOWS_GWL_STYLE, style | _WINDOWS_WS_BORDER)
        return True
    except Exception:  # noqa: BLE001 — native handles may vanish mid-transition
        # This is an optional platform workaround; never break window handling.
        return False


def _fmt_calc_duration(seconds: float, *, live: bool = False) -> str:
    """Format elapsed calculation duration concisely for the status banner."""
    if not math.isfinite(seconds):
        return "0.0 s"
    secs = max(0.0, float(seconds))
    if live:
        if secs < 60.0:
            return f"{secs:.1f} s"
        mins, rem = divmod(int(secs), 60)
        return f"{mins}m {rem:02d}s"
    if secs < 0.0005:
        return "<1 ms"
    if secs < 1.0:
        return f"{secs * 1000.0:.0f} ms"
    if secs < 10.0:
        return f"{secs:.2f} s"
    if secs < 60.0:
        return f"{secs:.1f} s"
    mins, rem = divmod(secs, 60.0)
    return f"{int(mins)}m {rem:04.1f}s"


def default_documents_dir() -> Path:
    """Return the user's Documents folder (e.g. ``~/Documents``), falling back
    to ``~`` — matching FilterBench's project workspace convention."""
    from PySide6.QtCore import QStandardPaths

    loc = QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.DocumentsLocation
    )
    if loc:
        p = Path(loc)
        if p.exists() and p.is_dir():
            return p
    fallback = Path.home() / "Documents"
    if fallback.exists() and fallback.is_dir():
        return fallback
    return Path.home()


def _make_workbench_class():
    """Build the Workbench QMainWindow class (imports PySide6 here)."""
    from PySide6.QtCore import (
        QEvent,
        QItemSelectionModel,
        QLocale,
        QSize,
        Qt,
        QTimer,
    )
    from PySide6.QtGui import QAction, QKeySequence, QShortcut
    from PySide6.QtWidgets import (
        QAbstractItemDelegate,
        QAbstractItemView,
        QApplication,
        QCheckBox,
        QComboBox,
        QDialog,
        QDoubleSpinBox,
        QFileDialog,
        QFormLayout,
        QFrame,
        QGridLayout,
        QGroupBox,
        QHBoxLayout,
        QHeaderView,
        QLabel,
        QLineEdit,
        QMainWindow,
        QMenu,
        QMessageBox,
        QPlainTextEdit,
        QProgressBar,
        QPushButton,
        QScrollArea,
        QSizePolicy,
        QSlider,
        QSpinBox,
        QSplitter,
        QStackedWidget,
        QTableWidget,
        QTableWidgetItem,
        QTabWidget,
        QVBoxLayout,
        QWidget,
    )

    from .branding import create_app_icon
    from .context_help import (
        HELP,
        HELP_DOCS_TAB,
        HELP_RU,
        HELP_TITLES,
        HELP_TITLES_RU,
        QUICK_TOPICS,
        TIPS_HTML_EN,
        TIPS_HTML_RU,
    )
    from .controls import (
        PRESET_ROLE_GROUP_COUNT,
        PRESET_ROLE_GROUP_NAME,
        PRESET_ROLE_IS_GROUP,
        PRESET_ROLE_IS_ITEM,
        PRESET_ROLE_IS_USER,
        PRESET_ROLE_LABEL,
        BackendComboBox,
        CleanComboBox,
        HairlineSplitter,
        PresetComboBox,
        ToastNotification,
        autosize_table_columns,
        disable_wheel_scroll,
        install_global_popup_polish,
        make_cmap_swatch_icon,
        make_docs_icon,
        make_gear_icon,
        make_sidebar_icon,
        make_undo_icon,
        polish_data_table,
        polish_menu_popup,
        set_global_menu_qss,
        sync_app_theme_palette,
    )
    from .smith_view import SmithPlot, smith_gamma, smith_z_from_gamma
    from .sweep_plot import SweepPlotCanvas
    from .viewport_qt import CMAP_GROUPS, SIGNED_CMAP_GROUPS

    class _DetachedChartWindow(QWidget):
        """Independent top-level Results window for multi-monitor workflows.
        Closing it smoothly re-docks Results back into WorkbenchWindow."""

        def __init__(self, owner) -> None:
            super().__init__(None, Qt.WindowType.Window)
            self._owner = owner
            self.setObjectName("DetachedChartWindow")
            self.lay = QVBoxLayout(self)
            self.lay.setContentsMargins(6, 6, 6, 6)
            self.lay.setSpacing(0)
            sc_fs = QShortcut(QKeySequence("F11"), self)
            sc_fs.activated.connect(self._owner.toggle_chart_fullscreen)
            self._sc_esc = QShortcut(QKeySequence("Escape"), self)
            self._sc_esc.setEnabled(False)
            self._sc_esc.activated.connect(
                lambda: self._owner.set_chart_fullscreen(False))
            sc_solve = QShortcut(QKeySequence("Ctrl+Return"), self)
            sc_solve.activated.connect(
                lambda: self._owner.analyze_all(preserve_view=True))

        def event(self, event) -> bool:  # noqa: N802
            if event.type() == QEvent.Type.WinIdChange:
                _ensure_windows_fullscreen_border(self)
            return super().event(event)

        def closeEvent(self, event) -> None:  # noqa: N802
            if not self._owner._closing and self._owner._chart_detached:
                self._owner.set_chart_detached(False)
                event.ignore()
                return
            super().closeEvent(event)

        def changeEvent(self, event) -> None:  # noqa: N802
            super().changeEvent(event)
            if (
                event.type() == QEvent.Type.WindowStateChange
                and not self._owner._in_fs_transition
                and self._owner._chart_detached
                and self._owner._chart_fullscreen
                and QApplication.platformName() != "offscreen"
                and self.isVisible()
                and not self.isFullScreen()
            ):
                self._owner._on_external_fullscreen_exit()

    class _AutoHeightCard(QFrame):
        """InfoCard wrapper whose fixed height tracks wrapped QLabel text."""

        def __init__(self, label: QLabel, parent: QWidget | None = None) -> None:
            super().__init__(parent)
            self._label = label
            self.setObjectName("InfoCard")
            sp = QSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
            )
            sp.setHeightForWidth(True)
            self.setSizePolicy(sp)
            lay = QVBoxLayout(self)
            lay.setContentsMargins(10, 7, 10, 7)
            lay.setSpacing(0)
            lay.addWidget(label)

        def hasHeightForWidth(self) -> bool:  # noqa: N802
            return True

        def _measure_label_height(self, width: int) -> tuple[int, int]:
            lay = self.layout()
            m = lay.contentsMargins()
            fw = max(self.frameWidth() * 2, 2)
            inner_w = max(80, width - m.left() - m.right() - fw)
            lh_q = (
                self._label.heightForWidth(inner_w)
                if self._label.minimumHeight() == 0
                else 0
            )
            br = self._label.fontMetrics().boundingRect(
                0,
                0,
                inner_w,
                10000,
                int(
                    Qt.TextFlag.TextWordWrap
                    | Qt.AlignmentFlag.AlignLeft
                    | Qt.AlignmentFlag.AlignTop
                ),
                self._label.text(),
            )
            lh = max(lh_q, br.height(), self._label.fontMetrics().height())
            total_h = lh + m.top() + m.bottom() + fw + 2
            return lh, total_h

        def heightForWidth(self, width: int) -> int:  # noqa: N802
            return self._measure_label_height(width)[1]

        def sync_height(self) -> None:
            w = self.width() if self.width() > 80 else 480
            if self._label.minimumHeight() != 0:
                self._label.setMinimumHeight(0)
            lh, h = self._measure_label_height(w)
            self._label.setMinimumHeight(lh)
            if self.minimumHeight() != h or self.maximumHeight() != h:
                self.setFixedHeight(h)
            lay = self.layout()
            if lay is not None:
                lay.invalidate()
                lay.activate()
            self.updateGeometry()

        def showEvent(self, ev) -> None:  # noqa: N802
            super().showEvent(ev)
            self.sync_height()

        def sizeHint(self) -> QSize:  # noqa: N802
            w = self.width() if self.width() > 80 else 480
            return QSize(w, self.heightForWidth(w))

        def minimumSizeHint(self) -> QSize:  # noqa: N802
            w = self.width() if self.width() > 80 else 320
            return QSize(120, self.heightForWidth(w))

        def resizeEvent(self, ev) -> None:  # noqa: N802
            super().resizeEvent(ev)
            self.sync_height()

    class WorkbenchWindow(QMainWindow):
        def __init__(
            self,
            project_path: str | None = None,
            lang: str = "en",
            *,
            theme: str | None = None,
            settings: AppSettings | None = None,
            persist_settings: bool = False,
            auto_compute: bool = False,
        ) -> None:
            super().__init__()
            assert lang in CATALOG
            self._persist_settings = bool(persist_settings)
            self._auto_compute = bool(auto_compute)
            self._settings: AppSettings = (
                settings.normalized() if settings is not None
                else AppSettings(
                    language=lang,
                    theme=theme or "dark",
                    default_backend=(
                        "galerkin_pws" if persist_settings else "auto"
                    ),
                    auto_compute_on_preset=bool(auto_compute),
                )
            )
            if theme is not None:
                self._settings.theme = theme
            self._settings.language = lang
            if settings is not None or persist_settings:
                from ..core.parallel import set_cpu_threads
                from ..settings import set_max_surface_rwg_edges
                from ..solver.nec2c import configure_tool_paths

                set_cpu_threads(self._settings.cpu_threads)
                set_max_surface_rwg_edges(self._settings.max_surface_rwg_edges)
                configure_tool_paths(
                    nec2c_path=self._settings.nec2c_path,
                    brew_path=self._settings.brew_path,
                    git_path=self._settings.git_path,
                )
            self._pal: dict[str, Any] = self._resolve_active_palette()
            self.lang = lang
            self._retranslators: list = []

            # Window title keeps the required EMFieldBench + workbench tokens
            self.setWindowTitle(f"EMFieldBench {__version__} — workbench")
            self.setWindowIcon(create_app_icon())

            self.doc: AntennaDocument | None = None
            self._last_sweep = None
            self._last_solve_payload: dict[str, Any] | None = None
            self._last_2d_raw: dict[str, Any] | None = None
            self._last_3d_raw: tuple | None = None
            self._pol_mode: str = "total"
            self._last_3d_scenes: dict[str, Any] = {}
            self._last_3d_key: tuple | None = None
            self._last_3d_currents_key: tuple | None = None
            self._pinned_experimental_backend: str | None = None
            self._preferred_3d_step_deg: float = 5.0
            self._rendered_3d_step_deg: float | None = None
            self._progress_pct: int = 0
            self._progress_stage: str = ""
            self._pending_analyze_kw: dict[str, Any] | None = None
            self._pending_waterfall_req: dict[str, Any] | None = None
            self._waterfall_running: bool = False
            self.project_path: str | None = None
            self._project_name: str = "Untitled Project"
            self._project_dirty: bool = False
            self._prompt_on_close: bool = bool(persist_settings)
            self._in_init: bool = True
            self._worker: ComputeWorker | None = None
            self._banner_state = "ready"
            self._banner_error_detail = ""
            self._populating_tables = False
            self._last_applied_preset_key: str | None = None
            self._preset_sig_cache: dict[
                str, tuple[bool, str, str, float, str]
            ] = {}
            self._preset_hash_index: dict[str, str] | None = None
            self._alt_unit: str = "m"
            self._refreshing_ground_bar: bool = False
            self._resetting_transform: bool = False
            self._ground_bar_snapshot: tuple[str, str, str, str, str] | None = None
            self._log_entries: int = 0
            self._history_tab_idx: int = -1
            self._log_tab_idx: int = -1
            self._chart_detached: bool = False
            self._chart_fullscreen: bool = False
            self._chart_window: _DetachedChartWindow | None = None
            self._chart_win_geom = None
            self._pre_detach_layout: str = "side_by_side"
            self._pre_fs_state: dict[str, Any] | None = None
            self._in_fs_transition: bool = False
            self._closing: bool = False
            self._stop_btn_delay_ms: int = 15_000
            self._stop_requested: bool = False
            self._stop_btn_timer = QTimer(self)
            self._stop_btn_timer.setSingleShot(True)
            self._stop_btn_timer.timeout.connect(self._on_long_calc_timeout)
            self._calc_t0: float | None = None
            self._last_calc_elapsed_s: float | None = None
            self._calc_elapsed_timer = QTimer(self)
            self._calc_elapsed_timer.setInterval(250)
            self._calc_elapsed_timer.timeout.connect(self._on_calc_elapsed_tick)
            self._wire_click_edit_delay_ms: int = 240
            self._pending_wire_edit_cell: tuple[int, int] | None = None
            self._wire_click_edit_timer = QTimer(self)
            self._wire_click_edit_timer.setSingleShot(True)
            self._wire_click_edit_timer.timeout.connect(
                self._begin_pending_wire_cell_edit)
            self._committing_wire_table = False
            self._wire_inline_close_hint = None
            self._committing_elements_tables = False
            self._elements_inline_close_table = None
            self._elements_inline_close_hint = None
            self._el_click_edit_delay_ms = 240
            self._pending_el_edit: tuple[QTableWidget, int, int] | None = None
            self._el_click_edit_timer = QTimer(self)
            self._el_click_edit_timer.setSingleShot(True)
            self._el_click_edit_timer.timeout.connect(
                self._begin_pending_el_cell_edit)

            # M9d edit history: full validated document snapshots
            self._undo_stack: list[dict] = []
            self._redo_stack: list[dict] = []
            self._history_limit = 50

            self._settings_dlg = None
            self._docs_dlg = None
            self._smith_dlg = None
            self._limits_dlg = None
            self._pinned_rev_id: str | None = None
            self._compare_overlay_cache: dict[str, dict[str, Any]] = {}
            self._last_limit_report = None
            self._last_validity_audit = None
            self._last_convergence_report = None
            self._last_s_params = None
            self._last_mimo = None
            self._last_s_sweep: list = []
            # AFB-04 Dynamic Parameter Scrub runtime cache (in-memory only)
            self._scrub_cache = None
            self._scrub_params: tuple | None = None
            self._scrub_last_valid_idx: int | None = None
            self._scrub_locus_gammas: list = []
            self._v3d_anim_timer = QTimer(self)
            self._v3d_anim_timer.setInterval(33)
            self._v3d_anim_timer.timeout.connect(self._on_v3d_anim_tick)
            self._v3d_anim_phase_deg: float = 0.0
            self._autosave_timer = QTimer(self)
            self._autosave_timer.setSingleShot(True)
            self._autosave_timer.setInterval(1500)
            self._autosave_timer.timeout.connect(self._run_auto_save)
            self._saved_once: bool = False
            self._help_widgets: dict[QWidget, str] = {}
            self._context_topic: str = "geometry"
            self._quick_topic_btns: list[tuple[QPushButton, str, str, str]] = []
            self._last_wire_backend: str | None = None
            self._surface_param_spins: dict[str, QDoubleSpinBox] = {}
            self._surface_param_combos: dict[
                str, tuple[CleanComboBox, list[tuple[str, int]]]
            ] = {}
            self._surface_param_labels: dict[str, QLabel] = {}
            self._surface_tpl_active: str = ""
            self._populating_surface_panel: bool = False

            self._build_menus()
            self._build_shell()
            self._build_geometry_tab()
            self._build_elements_tab()
            self._build_ground_tab()
            self._build_solve_tab()
            self._build_presets_tab()
            self._build_history_tab()
            self._build_logs_tab()
            self._build_pattern_tab()
            self._build_view3d_tab()
            self._build_smith_tab()
            self._build_sweep_chart_tab()
            self._build_multiport_tab()

            self._toast = ToastNotification(self, palette=self._pal)
            self._install_shortcuts()
            self.apply_theme(self._settings.theme, persist=False)
            self.set_layout_mode(self._settings.default_layout, persist=False)
            self.set_transcript_visible(
                self._settings.show_transcript, persist=False)
            self._wire_context_help_hooks()
            self.set_side_panels(
                self._settings.left_panel_mode,
                self._settings.right_panel_mode,
                persist=False,
            )
            self.set_left_sidebar_visible(
                self._settings.show_left_sidebar, persist=False)
            self.set_context_help_visible(
                self._settings.show_context_help, persist=False)
            self.show_context_help("geometry")
            self._sync_backend_default()
            self._update_undo_redo_ui()
            self._sync_doc_capability_states()
            self._update_status()
            self._sync_banner()
            self._sync_activity_pill()
            disable_wheel_scroll(self)
            install_global_popup_polish()

            self.resize(1420, 880)
            if project_path:
                self.open_project(project_path)
            self._in_init = False
            self._update_window_title()

        # -- i18n (M9c): chrome strings, live switch; log stays English --
        def T(self, key: str) -> str:
            return CATALOG[self.lang][key]

        def _reg(self, fn) -> None:
            """Register a retranslate callback and apply it immediately."""
            self._retranslators.append(fn)
            fn()

        def set_lang(self, code: str) -> None:
            if code not in CATALOG or code == self.lang:
                return
            self.lang = code
            self._settings.language = code
            for fn in self._retranslators:
                fn()
            if hasattr(self, "sweep_plot"):
                self.sweep_plot.set_lang(code)
            if hasattr(self, "tdr_plot"):
                self.tdr_plot.set_lang(code)
            if hasattr(self, "waterfall_view"):
                self.waterfall_view.set_lang(code)
            if hasattr(self, "vna_bar"):
                self.vna_bar.set_lang(code)
                self._refresh_vna_delta()
                self._refresh_trace_math()
            if hasattr(self, "sweep_legend_strip"):
                self.sweep_legend_strip.retranslate_ui(code)
            if hasattr(self, "pattern_legend_strip"):
                self.pattern_legend_strip.retranslate_ui(code)
            if hasattr(self, "load_cards_strip"):
                self.load_cards_strip.retranslate_ui(code)
            if hasattr(self, "param_scrub_bar"):
                self.param_scrub_bar.set_lang(code)
            if hasattr(self, "smith_plot"):
                self._refresh_embedded_smith()
            if hasattr(self, "v3d_hud_lbl"):
                self._refresh_v3d_hud()
            if hasattr(self, "geom_summary_lbl"):
                self._refresh_geom_summary()
            if hasattr(self, "gnd_kind_combo"):
                self._refresh_ground_bar()
            if hasattr(self, "pattern_plot") and self._last_2d_raw is not None:
                self._render_2d_pattern_from_cache()
            if hasattr(self, "top_preset_combo"):
                self._refresh_presets(keep=self._last_applied_preset_key)
            if hasattr(self, "lbl_log_count"):
                self._update_log_count()
            if hasattr(self, "circuit_widget"):
                self.circuit_widget.set_language(code)
                self._refresh_elements_tables()
            if hasattr(self, "history_tab"):
                self.history_tab.set_language(code)
            if hasattr(self, "limit_pill_lbl"):
                self._refresh_limits_ui()
            if hasattr(self, "trust_pill_lbl"):
                self._refresh_trust_ui()
            if hasattr(self, "feedline_bar"):
                self.feedline_bar.retranslate_ui(code)
            self._sync_plane_chips()
            if hasattr(self, "multiport_tab"):
                self.multiport_tab.retranslate_ui(code)
                self._refresh_multiport_tab()
            if hasattr(self, "v3d_scalar_combo"):
                self._retranslate_v3d_cur_controls()
            if hasattr(self, "copilot_panel"):
                self.copilot_panel.set_lang(code)
                self._sync_copilot_context()
            if self._settings_dlg is not None:
                self._settings_dlg.retranslate_ui(code)
            if self._docs_dlg is not None:
                self._docs_dlg.retranslate_ui(code)
            if getattr(self, "_compare_dlg", None) is not None:
                self._compare_dlg.retranslate_ui(code)
            if hasattr(self, "eff_lbl") and self._last_2d_raw is not None:
                self._refresh_efficiency_label(self._last_2d_raw["ds"])
            self._sync_doc_capability_states()
            self._update_window_title()
            self._update_status()
            self._sync_banner()
            self._sync_activity_pill()
            self._save_settings_if_enabled()
            # Action log stays English for CLI parity
            self.log(f"language -> {code} "
                     "(action log stays English: CLI parity)")

        # -- Theme & Workspace Preferences ------------------------------
        def _resolve_active_palette(
            self, name: str | None = None
        ) -> dict[str, Any]:
            s = self._settings
            return resolve_palette(
                name or s.theme,
                color_scheme=getattr(s, "color_scheme", "default"),
                accent_color=getattr(s, "accent_color", ""),
                text_color=getattr(s, "text_color", ""),
                muted_text_color=getattr(s, "muted_text_color", ""),
            )

        def apply_theme(self, name: str, *, persist: bool = True) -> None:
            pal = self._resolve_active_palette(name)
            self._pal = pal
            self._settings.theme = pal["name"]
            sync_app_theme_palette(pal)
            qss = build_qss(pal)
            self.setStyleSheet(qss)
            is_dark = bool(pal.get("is_dark", True))
            inst = bool(pal.get("instrument_mode", False))
            set_global_menu_qss(
                build_menu_qss(pal),
                fg=str(pal["text"]),
                sel_fg=str(pal.get("accent_fg", "#FFFFFF")),
                dis_fg="#6E450D" if inst else ("#6B7080" if is_dark else "#9EA4B0"),
            )
            if hasattr(self, "_theme_actions"):
                for k, act in self._theme_actions.items():
                    act.setChecked(k == pal["name"])
            self._refresh_header_icons()
            if hasattr(self, "pattern_plot"):
                self.pattern_plot.set_palette(pal)
            if hasattr(self, "smith_plot"):
                self.smith_plot.set_palette(pal)
            if hasattr(self, "sweep_plot"):
                self.sweep_plot.set_palette(pal)
            if hasattr(self, "tdr_plot"):
                self.tdr_plot.set_palette(pal)
            if hasattr(self, "waterfall_view"):
                self.waterfall_view.set_palette(pal)
            if hasattr(self, "vna_bar"):
                self.vna_bar.set_palette(pal)
            if hasattr(self, "sweep_legend_strip"):
                self.sweep_legend_strip.apply_palette(pal)
            if hasattr(self, "pattern_legend_strip"):
                self.pattern_legend_strip.apply_palette(pal)
            if hasattr(self, "load_cards_strip"):
                self.load_cards_strip.apply_palette(pal)
            if hasattr(self, "param_scrub_bar"):
                self.param_scrub_bar.set_palette(pal)
            if getattr(self, "viewport", None) is not None:
                self.viewport.set_palette(pal)
            if hasattr(self, "circuit_widget"):
                self.circuit_widget.set_palette(pal)
            if hasattr(self, "history_tab"):
                self.history_tab.set_palette(pal)
            if hasattr(self, "limit_pill_lbl"):
                self._refresh_limits_ui()
            if hasattr(self, "trust_pill_lbl"):
                self._refresh_trust_ui()
            if hasattr(self, "feedline_bar"):
                self.feedline_bar.apply_palette(pal)
            if hasattr(self, "multiport_tab"):
                self.multiport_tab.apply_palette(pal)
            if hasattr(self, "_el_sections"):
                for _k in list(self._el_sections):
                    self._refresh_el_section_title(_k)
            if hasattr(self, "_toast"):
                self._toast.set_palette(pal)
            if hasattr(self, "top_preset_combo"):
                self.top_preset_combo.set_palette(pal)
                self._refresh_presets(keep=self._last_applied_preset_key)
            if hasattr(self, "copilot_panel"):
                self.copilot_panel.set_palette(pal)
            if hasattr(self, "main_splitter") and hasattr(
                self.main_splitter, "set_palette"
            ):
                self.main_splitter.set_palette(pal)
            if hasattr(self, "panes") and hasattr(self.panes, "set_palette"):
                self.panes.set_palette(pal)
            if hasattr(self, "backend_combo"):
                self.backend_combo.set_palette(pal)
            opt = getattr(self, "_opt_dlg", None)
            if opt is not None and hasattr(opt, "backend_combo"):
                opt.backend_combo.set_palette(pal)
            if hasattr(self, "v3d_cmap_combo"):
                cur_seq = getattr(self, "_v3d_seq_cmap", "inferno")
                cur_ph = getattr(self, "_v3d_phase_cmap", "bwr")
                if inst:
                    if cur_seq != "sodium_amber":
                        self._v3d_prev_seq_cmap = cur_seq
                    if cur_ph != "sodium_bipolar":
                        self._v3d_prev_phase_cmap = cur_ph
                    self._v3d_seq_cmap = "sodium_amber"
                    self._v3d_phase_cmap = "sodium_bipolar"
                else:
                    if cur_seq == "sodium_amber":
                        self._v3d_seq_cmap = getattr(self, "_v3d_prev_seq_cmap", "inferno")
                    if cur_ph == "sodium_bipolar":
                        self._v3d_phase_cmap = getattr(self, "_v3d_prev_phase_cmap", "bwr")
                self._populate_v3d_cmap_combo()
                self._sync_3d_display_options()
            if hasattr(self, "_v3d_surf_layer_checks"):
                self._refresh_v3d_surf_layer_labels()
            if self._smith_dlg is not None:
                sp = self._smith_dlg.findChild(SmithPlot)
                if sp is not None:
                    sp.set_palette(pal)
                self._smith_dlg.setStyleSheet(qss)
            if self._settings_dlg is not None:
                self._settings_dlg.apply_palette(pal)
            if self._docs_dlg is not None:
                self._docs_dlg.apply_palette(pal)
            if getattr(self, "_build_dlg", None) is not None:
                self._build_dlg.apply_palette(pal)
            if getattr(self, "_compare_dlg", None) is not None:
                self._compare_dlg.apply_palette(pal)
            for attr in ("_hf_dlg", "_match_dlg", "_lad_dlg", "_pad_dlg",
                         "_opt_dlg"):
                sub = getattr(self, attr, None)
                if sub is not None:
                    sub.setStyleSheet(qss)
            if self._chart_window is not None:
                self._chart_window.setStyleSheet(qss)
            if persist:
                self._save_settings_if_enabled()

        def set_theme(self, name: str) -> None:
            self.apply_theme(name, persist=True)

        def _refresh_header_icons(self) -> None:
            ic_col = self._pal["text"]
            if hasattr(self, "hdr_undo_btn"):
                self.hdr_undo_btn.setIcon(make_undo_icon(ic_col, 15))
                self.hdr_redo_btn.setIcon(
                    make_undo_icon(ic_col, 15, redo=True))
                self.hdr_docs_btn.setIcon(make_docs_icon(ic_col, 15))
                if hasattr(self, "hdr_left_sidebar_btn"):
                    l_col = (
                        self._pal.get("accent_fg", "#FFFFFF")
                        if self.hdr_left_sidebar_btn.isChecked()
                        else ic_col
                    )
                    self.hdr_left_sidebar_btn.setIcon(
                        make_sidebar_icon("left", l_col, 16)
                    )
                if hasattr(self, "hdr_help_btn"):
                    h_col = (
                        self._pal.get("accent_fg", "#FFFFFF")
                        if self.hdr_help_btn.isChecked()
                        else ic_col
                    )
                    self.hdr_help_btn.setIcon(
                        make_sidebar_icon("right", h_col, 16)
                    )
                self.hdr_settings_btn.setIcon(make_gear_icon(ic_col, 15))

        def set_layout_mode(self, mode: str, *, persist: bool = True) -> None:
            valid = ("side_by_side", "stacked", "model", "chart")
            norm = mode if mode in valid else "side_by_side"
            if self._chart_fullscreen and not self._chart_detached:
                self.set_chart_fullscreen(False, restore_layout=False)
            if self._chart_detached and norm != "model":
                self.set_chart_detached(False, restore_layout=False)
            self._settings.default_layout = norm
            if self._chart_detached:
                self.pane_left.setVisible(True)
            elif norm == "side_by_side":
                self.pane_left.setVisible(True)
                self.pane_right.setVisible(True)
                self.panes.setOrientation(Qt.Orientation.Horizontal)
                self.panes.setSizes([620, 540])
            elif norm == "stacked":
                self.pane_left.setVisible(True)
                self.pane_right.setVisible(True)
                self.panes.setOrientation(Qt.Orientation.Vertical)
                self.panes.setSizes([420, 420])
            elif norm == "model":
                self.pane_left.setVisible(True)
                self.pane_right.setVisible(False)
            else:  # chart
                self.pane_left.setVisible(False)
                self.pane_right.setVisible(True)
            self.btn_split.setChecked(norm == "side_by_side")
            self.btn_stack.setChecked(norm == "stacked")
            self.btn_model.setChecked(norm == "model")
            self.btn_chart.setChecked(norm == "chart")
            if hasattr(self, "_act_lay_split"):
                self._act_lay_split.setChecked(norm == "side_by_side")
                self._act_lay_stack.setChecked(norm == "stacked")
                self._act_lay_model.setChecked(norm == "model")
                self._act_lay_chart.setChecked(norm == "chart")
            if persist:
                self._save_settings_if_enabled()

        def _kick_viewport_render(self) -> None:
            vp = getattr(self, "viewport", None)
            if vp is not None and vp.gl_ok and vp._plotter is not None:
                with contextlib.suppress(Exception):
                    vp._plotter.render()

        def _sync_chart_window_ui(self) -> None:
            if hasattr(self, "chart_detach_btn"):
                self.chart_detach_btn.blockSignals(True)
                self.chart_detach_btn.setChecked(self._chart_detached)
                self.chart_detach_btn.setText(
                    self.T("btn_chart_dock" if self._chart_detached
                           else "btn_chart_detach"))
                self.chart_detach_btn.setToolTip(
                    self.T("btn_chart_dock_tip" if self._chart_detached
                           else "btn_chart_detach_tip"))
                self.chart_detach_btn.blockSignals(False)
            if hasattr(self, "chart_fullscreen_btn"):
                self.chart_fullscreen_btn.blockSignals(True)
                self.chart_fullscreen_btn.setChecked(self._chart_fullscreen)
                self.chart_fullscreen_btn.setText(
                    self.T("btn_chart_exit_fullscreen" if self._chart_fullscreen
                           else "btn_chart_fullscreen"))
                self.chart_fullscreen_btn.setToolTip(
                    self.T("btn_chart_exit_fullscreen_tip"
                           if self._chart_fullscreen
                           else "btn_chart_fullscreen_tip"))
                self.chart_fullscreen_btn.blockSignals(False)
            if hasattr(self, "_act_chart_detach"):
                self._act_chart_detach.blockSignals(True)
                self._act_chart_detach.setChecked(self._chart_detached)
                self._act_chart_detach.blockSignals(False)
            if hasattr(self, "_act_chart_fullscreen"):
                self._act_chart_fullscreen.blockSignals(True)
                self._act_chart_fullscreen.setChecked(self._chart_fullscreen)
                self._act_chart_fullscreen.blockSignals(False)
            if self._chart_window is not None:
                self._chart_window.setWindowTitle(self.T("chart_win_title"))
                self._chart_window._sc_esc.setEnabled(
                    bool(self._chart_detached and self._chart_fullscreen))
            if hasattr(self, "_sc_esc_main"):
                self._sc_esc_main.setEnabled(
                    bool(not self._chart_detached and self._chart_fullscreen))

        def toggle_chart_detached(self) -> None:
            self.set_chart_detached(not self._chart_detached)

        def set_chart_detached(
            self, detached: bool, *, restore_layout: bool = True
        ) -> None:
            """Detach the Results pane into an independent second-monitor
            window or re-dock it back into the main splitter."""
            detached = bool(detached)
            if detached == self._chart_detached:
                if detached and self._chart_window is not None:
                    self._chart_window.raise_()
                    self._chart_window.activateWindow()
                return

            if detached:
                was_fs = bool(self._chart_fullscreen)
                if was_fs:
                    self.set_chart_fullscreen(False, restore_layout=False)
                cur_lay = self._settings.default_layout
                self._pre_detach_layout = (
                    "side_by_side" if cur_lay == "chart" else cur_lay
                )
                if self._chart_window is None:
                    cw = _DetachedChartWindow(self)
                    cw.setStyleSheet(build_qss(self._pal))
                    cw.setWindowTitle(self.T("chart_win_title"))
                    self._chart_window = cw
                else:
                    self._chart_window.setStyleSheet(build_qss(self._pal))
                cw = self._chart_window
                cw.lay.setContentsMargins(6, 6, 6, 6)
                cw.lay.addWidget(self.pane_right)
                self.pane_right.setVisible(True)
                self.pane_left.setVisible(True)
                self._chart_detached = True
                if self._chart_win_geom is not None:
                    cw.setGeometry(self._chart_win_geom)
                else:
                    screens = QApplication.screens()
                    cur_scr = self.screen()
                    other = next(
                        (s for s in screens if s is not cur_scr), None)
                    if other is not None:
                        ag = other.availableGeometry()
                        w = max(860, int(ag.width() * 0.85))
                        h = max(640, int(ag.height() * 0.85))
                        cw.setGeometry(
                            ag.x() + (ag.width() - w) // 2,
                            ag.y() + (ag.height() - h) // 2,
                            w, h,
                        )
                    else:
                        cw.resize(960, 720)
                        cw.move(self.x() + 60, self.y() + 40)
                cw.show()
                cw.raise_()
                cw.activateWindow()
                self._sync_chart_window_ui()
                if was_fs:
                    self.set_chart_fullscreen(True)
                QTimer.singleShot(0, self._kick_viewport_render)
                self.log("chart: detached into separate window")
            else:
                if self._chart_fullscreen:
                    self.set_chart_fullscreen(False, restore_layout=False)
                cw = self._chart_window
                if cw is not None and not cw.isFullScreen() and not cw.isMinimized():
                    self._chart_win_geom = cw.geometry()
                self._chart_detached = False
                self.panes.addWidget(self.pane_right)
                self.pane_right.setVisible(True)
                if cw is not None:
                    cw.hide()
                if restore_layout:
                    self.set_layout_mode(
                        self._pre_detach_layout, persist=False)
                self._sync_chart_window_ui()
                QTimer.singleShot(0, self._kick_viewport_render)
                self.log("chart: docked back into main window")

        def toggle_chart_fullscreen(self) -> None:
            self.set_chart_fullscreen(not self._chart_fullscreen)

        def set_chart_fullscreen(
            self, enabled: bool, *, restore_layout: bool = True
        ) -> None:
            """Toggle max-viewport full-screen mode for Results (either on the
            detached second-monitor chart window or on the main window)."""
            enabled = bool(enabled)
            if enabled == self._chart_fullscreen:
                return
            self._in_fs_transition = True
            try:
                if self._chart_detached and self._chart_window is not None:
                    cw = self._chart_window
                    if enabled:
                        if not cw.isFullScreen() and not cw.isMinimized():
                            self._chart_win_geom = cw.geometry()
                        cw.lay.setContentsMargins(0, 0, 0, 0)
                        self._chart_fullscreen = True
                        cw.showFullScreen()
                        _ensure_windows_fullscreen_border(cw)
                        cw.raise_()
                        cw.activateWindow()
                    else:
                        self._chart_fullscreen = False
                        cw.lay.setContentsMargins(6, 6, 6, 6)
                        cw.showNormal()
                        if self._chart_win_geom is not None:
                            cw.setGeometry(self._chart_win_geom)
                else:
                    if enabled:
                        self._pre_fs_state = {
                            "layout": self._settings.default_layout,
                            "was_maximized": bool(self.isMaximized()),
                            "was_fullscreen": bool(self.isFullScreen()),
                            "geometry": self.geometry(),
                            "help_visible": bool(
                                hasattr(self, "pane_help")
                                and self.pane_help.isVisible()
                            ),
                            "left_sidebar_visible": bool(
                                hasattr(self, "pane_left_sidebar")
                                and self.pane_left_sidebar.isVisible()
                            ),
                        }
                        self._chart_fullscreen = True
                        if not self.menuBar().isNativeMenuBar():
                            self.menuBar().setVisible(False)
                        self.statusBar().setVisible(False)
                        self.hdr_bar.setVisible(False)
                        self.pending_banner.setVisible(False)
                        self._body_lay.setContentsMargins(0, 0, 0, 0)
                        self.pane_left.setVisible(False)
                        self.pane_right.setVisible(True)
                        if hasattr(self, "pane_left_sidebar"):
                            self.pane_left_sidebar.setVisible(False)
                        if hasattr(self, "pane_help"):
                            self.pane_help.setVisible(False)
                        self.showFullScreen()
                        _ensure_windows_fullscreen_border(self)
                    else:
                        st = self._pre_fs_state or {}
                        self._pre_fs_state = None
                        self._chart_fullscreen = False
                        if not self.menuBar().isNativeMenuBar():
                            self.menuBar().setVisible(True)
                        self.statusBar().setVisible(True)
                        self.hdr_bar.setVisible(True)
                        self._body_lay.setContentsMargins(0, 0, 0, 0)
                        if not st.get("was_fullscreen", False):
                            if st.get("was_maximized", False):
                                self.showMaximized()
                            else:
                                self.showNormal()
                                if st.get("geometry") is not None:
                                    self.setGeometry(st["geometry"])
                        if restore_layout:
                            self.set_layout_mode(
                                st.get("layout", self._settings.default_layout),
                                persist=False,
                            )
                        if hasattr(self, "pane_left_sidebar") and "left_sidebar_visible" in st:
                            self.set_left_sidebar_visible(
                                bool(st["left_sidebar_visible"]), persist=False
                            )
                        if hasattr(self, "pane_help") and "help_visible" in st:
                            self.set_context_help_visible(
                                bool(st["help_visible"]), persist=False
                            )
                        self._sync_banner()
                self._sync_chart_window_ui()
                QTimer.singleShot(0, self._kick_viewport_render)
            finally:
                self._in_fs_transition = False

        def _on_external_fullscreen_exit(self) -> None:
            """Synchronize chrome and controls if the user leaves OS-native
            full screen via the window manager (e.g. macOS green button)."""
            if not self._chart_fullscreen:
                return
            self.set_chart_fullscreen(False, restore_layout=True)

        def event(self, event) -> bool:  # noqa: N802
            if event.type() == QEvent.Type.WinIdChange:
                _ensure_windows_fullscreen_border(self)
            return super().event(event)

        def changeEvent(self, event) -> None:  # noqa: N802
            super().changeEvent(event)
            if (
                event.type() == QEvent.Type.WindowStateChange
                and not self._in_fs_transition
                and not self._chart_detached
                and self._chart_fullscreen
                and QApplication.platformName() != "offscreen"
                and self.isVisible()
                and not self.isFullScreen()
            ):
                self._on_external_fullscreen_exit()

        def set_transcript_visible(self, visible: bool, *,
                                   persist: bool = True) -> None:
            self._settings.show_transcript = bool(visible)
            if self._log_tab_idx >= 0:
                self.tabs.setTabVisible(self._log_tab_idx, bool(visible))
            if hasattr(self, "_act_transcript"):
                self._act_transcript.setChecked(bool(visible))
            if persist:
                self._save_settings_if_enabled()

        def _effective_pinned_backend(self) -> str | None:
            if self._settings.show_experimental_solvers:
                return None
            from ..solver.gpu_dense import is_cuda_available

            cuda_ok = bool(is_cuda_available())
            if (
                self._pinned_experimental_backend
                and is_experimental_backend(
                    self._pinned_experimental_backend, cuda_available=cuda_ok
                )
            ):
                return self._pinned_experimental_backend
            db = self._settings.default_backend
            if (
                db in VALID_BACKENDS
                and db not in EXPERIMENTAL_BACKENDS
                and is_experimental_backend(db, cuda_available=cuda_ok)
                and not (db == "gpu_dense" and not cuda_ok)
            ):
                return db
            return None

        def _sync_backend_default(self) -> None:
            from ..solver.gpu_dense import is_cuda_available
            from ..solver.gpu_metal import is_metal_available

            if self._is_surface_doc():
                self._sync_backend_for_doc()
                return
            if not self._persist_settings and self._settings.default_backend == "auto":
                target = "auto"
            else:
                target = effective_default_backend(
                    self._settings,
                    cuda_available=bool(is_cuda_available()),
                    metal_available=bool(is_metal_available()),
                )
            if not self.backend_combo.is_backend_enabled(target):
                for fb in (BEST_DEFAULT_BACKEND, "auto"):
                    if self.backend_combo.is_backend_enabled(fb):
                        target = fb
                        break
            prev_wire = self._last_wire_backend
            self._last_wire_backend = None
            if prev_wire and self.backend_combo.is_backend_enabled(prev_wire):
                target = prev_wire
            self.backend_combo.blockSignals(True)
            self.backend_combo.set_backend(target)
            self.backend_combo.blockSignals(False)

        def _save_settings_if_enabled(self) -> None:
            if self._persist_settings:
                with contextlib.suppress(OSError):
                    save_settings(self._settings)

        def _apply_settings_object(self, s: AppSettings) -> None:
            from ..core.parallel import set_cpu_threads
            from ..settings import set_max_surface_rwg_edges
            from ..solver.nec2c import configure_tool_paths

            s = s.normalized()
            set_cpu_threads(s.cpu_threads)
            set_max_surface_rwg_edges(s.max_surface_rwg_edges)
            if (
                not s.show_experimental_solvers
                and s.default_backend in EXPERIMENTAL_BACKENDS
            ):
                s.default_backend = BEST_DEFAULT_BACKEND
            old_lang = self.lang
            old_default = self._settings.default_backend
            cur_active = (
                self.backend_combo.current_backend()
                if hasattr(self, "backend_combo")
                else ""
            )
            self._settings = s
            if s.show_experimental_solvers:
                self._pinned_experimental_backend = None
            configure_tool_paths(
                nec2c_path=s.nec2c_path,
                brew_path=s.brew_path,
                git_path=s.git_path,
            )
            if s.language != old_lang:
                self.set_lang(s.language)
            target_pal = self._resolve_active_palette(s.theme)
            if target_pal != self._pal:
                self.apply_theme(s.theme, persist=False)
            self.set_layout_mode(s.default_layout, persist=False)
            self.set_side_panels(
                s.left_panel_mode, s.right_panel_mode, persist=False
            )
            self.set_left_sidebar_visible(s.show_left_sidebar, persist=False)
            self.set_context_help_visible(s.show_context_help, persist=False)
            self.set_transcript_visible(s.show_transcript, persist=False)
            if hasattr(self, "copilot_panel"):
                eff_ws = s.ai_workspace_dir or (
                    ""
                    if self._persist_settings
                    else str(self._copilot_scratch_dir / "projects")
                )
                self.copilot_panel.set_workspace_dir(eff_ws)
                self.copilot_panel.set_permissions(s.ai_permissions)
                self.copilot_panel.apply_config(
                    s.ai_opencode_config,
                    active_model=s.ai_active_model,
                    max_steps=s.ai_max_steps,
                    reasoning_effort=s.ai_reasoning_effort,
                )
            self._auto_compute = bool(s.auto_compute_on_preset)
            if not s.auto_save_project:
                self._cancel_auto_save()
            elif self._project_dirty and self.project_path:
                self._schedule_auto_save()
            if s.default_backend != old_default:
                self._rebuild_backend_combos()
                self._sync_backend_default()
            else:
                pref = cur_active or s.default_backend or BEST_DEFAULT_BACKEND
                if (
                    not s.show_experimental_solvers
                    and pref in EXPERIMENTAL_BACKENDS
                ):
                    pref = BEST_DEFAULT_BACKEND
                self._rebuild_backend_combos(preferred=pref)
                if self._is_surface_doc():
                    self._sync_backend_for_doc()
            if getattr(self, "_compare_dlg", None) is not None:
                self._compare_dlg.sync_experimental_flag()
            self._save_settings_if_enabled()

        def _present_dialog(self, dlg) -> None:
            """Show, un-minimize, raise, and activate any modeless dialog so
            macOS never traps an already-visible dialog behind the main window."""
            if dlg is None:
                return
            if dlg.isMinimized():
                dlg.showNormal()
            else:
                dlg.show()
            dlg.raise_()
            dlg.activateWindow()

        def open_settings(self):
            from .settings_dialog import SettingsDialog

            if self._settings_dlg is None:
                dlg = SettingsDialog(
                    self._settings, palette=self._pal,
                    parent=self, lang=self.lang)
                dlg.settings_changed.connect(self._apply_settings_object)
                dlg.engines_changed.connect(self._refresh_backend_availability)
                self._settings_dlg = dlg
            else:
                self._settings_dlg.apply_palette(self._pal)
                self._settings_dlg.load_from_settings(self._settings)
                self._settings_dlg.refresh_engine_status()
            return self._settings_dlg

        def maybe_prompt_cuda_setup(self, *, force: bool = False):
            """Check on Windows/Linux startup whether an NVIDIA GPU is present
            without an operational CUDA runtime, and offer guided installation."""
            from ..solver.gpu_dense import cuda_setup_diagnosis
            from .cuda_setup_dialog import CudaSetupDialog

            if not force and self._settings.suppress_cuda_prompt:
                return None
            diag = cuda_setup_diagnosis()
            if not force and not diag.get("should_prompt_startup"):
                return None
            dlg = CudaSetupDialog(
                diag,
                palette=self._pal,
                lang=self.lang,
                parent=self,
                show_dont_ask=not force,
            )
            dlg.exec()
            if not force and dlg.dont_show_again:
                self._settings.suppress_cuda_prompt = True
                self._save_settings_if_enabled()
            return dlg

        def open_docs(self):
            from .docs_dialog import DocsDialog

            if self._docs_dlg is None:
                dlg = DocsDialog(palette=self._pal, parent=self,
                                 lang=self.lang)
                dlg.preset_requested.connect(
                    lambda k: self._load_preset_by_key(k, confirm_unsaved=True)
                )
                self._docs_dlg = dlg
            else:
                self._docs_dlg.apply_palette(self._pal)
                self._docs_dlg.retranslate_ui(self.lang)
            return self._docs_dlg

        def _show_about(self) -> None:
            QMessageBox.about(
                self,
                self.T("about_title"),
                self.T("about_body").format(ver=__version__),
            )

        # -- Menus & Unified Header Shell -------------------------------
        def _build_menus(self) -> None:
            self._menu_actions: dict[str, QAction] = {}
            mb = self.menuBar()
            m_file = mb.addMenu("")
            self._reg(lambda: m_file.setTitle(self.T("menu_file")))
            for key, fn, sc in (
                ("m_new", self.new_project, "Ctrl+N"),
                ("m_open", self._dialog_open, "Ctrl+O"),
                ("m_import_maa", self._dialog_open_maa, None),
                ("m_import_wires", self.import_wires_table_dialog, None),
                ("m_import_cad_mesh", self.import_cad_mesh_dialog, None),
                ("m_save", self._action_save, "Ctrl+S"),
                ("m_save_as", self._dialog_save_as, "Ctrl+Shift+S"),
                ("m_save_preset", self._on_preset_save, None),
            ):
                act = m_file.addAction("")
                self._reg(lambda k=key, a=act: a.setText(self.T(k)))
                if sc:
                    act.setShortcut(sc)
                act.triggered.connect(lambda _=False, f=fn: f())
                self._menu_actions[key] = act
            m_file.addSeparator()
            m_exp = m_file.addMenu("")
            self._reg(lambda: m_exp.setTitle(self.T("m_export")))
            for key, fn in (
                ("m_export_pdf", self._dialog_export_pdf),
                ("m_export_s1p", self._dialog_export_s1p),
                ("m_export_currents", self._dialog_export_currents),
                ("m_export_farfield", self._dialog_export_farfield),
                ("m_export_sweep", self._dialog_export_sweep),
                ("m_export_maa", self._dialog_export_maa),
                ("m_export_wires", self.export_wires_table_dialog),
            ):
                act = m_exp.addAction("")
                self._reg(lambda k=key, a=act: a.setText(self.T(k)))
                act.triggered.connect(lambda _=False, f=fn: f())
                self._menu_actions[key] = act

            m_edit = mb.addMenu("")
            self._reg(lambda: m_edit.setTitle(self.T("menu_edit")))
            for key, fn, sc in (
                ("m_undo", self.undo, "Ctrl+Z"),
                ("m_redo", self.redo, "Ctrl+Shift+Z"),
            ):
                act = m_edit.addAction("")
                self._reg(lambda k=key, a=act: a.setText(self.T(k)))
                act.setShortcut(sc)
                act.triggered.connect(lambda _=False, f=fn: f())
                self._menu_actions[key] = act

            m_view = mb.addMenu("")
            self._reg(lambda: m_view.setTitle(self.T("menu_view")))
            self._act_lay_split = QAction("", self, checkable=True)
            self._reg(lambda: self._act_lay_split.setText(
                self.T("m_lay_split")))
            self._act_lay_split.triggered.connect(
                lambda _=False: self.set_layout_mode("side_by_side"))
            m_view.addAction(self._act_lay_split)

            self._act_lay_stack = QAction("", self, checkable=True)
            self._reg(lambda: self._act_lay_stack.setText(
                self.T("m_lay_stack")))
            self._act_lay_stack.triggered.connect(
                lambda _=False: self.set_layout_mode("stacked"))
            m_view.addAction(self._act_lay_stack)

            self._act_lay_model = QAction("", self, checkable=True)
            self._reg(lambda: self._act_lay_model.setText(
                self.T("m_lay_model")))
            self._act_lay_model.triggered.connect(
                lambda _=False: self.set_layout_mode("model"))
            m_view.addAction(self._act_lay_model)

            self._act_lay_chart = QAction("", self, checkable=True)
            self._reg(lambda: self._act_lay_chart.setText(
                self.T("m_lay_chart")))
            self._act_lay_chart.triggered.connect(
                lambda _=False: self.set_layout_mode("chart"))
            m_view.addAction(self._act_lay_chart)

            m_view.addSeparator()
            self._act_chart_detach = QAction("", self, checkable=True)
            self._reg(lambda: self._act_chart_detach.setText(
                self.T("m_chart_detach")))
            self._act_chart_detach.setShortcut("Ctrl+Shift+D")
            self._act_chart_detach.triggered.connect(
                lambda checked=False: self.set_chart_detached(checked))
            m_view.addAction(self._act_chart_detach)

            self._act_chart_fullscreen = QAction("", self, checkable=True)
            self._reg(lambda: self._act_chart_fullscreen.setText(
                self.T("m_chart_fullscreen")))
            self._act_chart_fullscreen.setShortcut("F11")
            self._act_chart_fullscreen.triggered.connect(
                lambda checked=False: self.set_chart_fullscreen(checked))
            m_view.addAction(self._act_chart_fullscreen)

            m_view.addSeparator()
            m_theme = m_view.addMenu("")
            self._reg(lambda: m_theme.setTitle(self.T("m_theme")))
            self._theme_actions: dict[str, QAction] = {}
            for tkey in THEME_ORDER:
                a = QAction("", self, checkable=True)
                ckey = f"m_theme_{tkey}"
                self._reg(lambda k=ckey, act=a: act.setText(self.T(k)))
                a.triggered.connect(
                    lambda _=False, tk=tkey: self.apply_theme(tk))
                m_theme.addAction(a)
                self._theme_actions[tkey] = a

            m_view.addSeparator()
            self._act_transcript = QAction("", self, checkable=True)
            self._reg(lambda: self._act_transcript.setText(
                self.T("m_toggle_transcript")))
            self._act_transcript.triggered.connect(
                lambda checked=True: self.set_transcript_visible(checked))
            m_view.addAction(self._act_transcript)

            self._act_context_help = QAction("", self, checkable=True)
            self._reg(lambda: self._act_context_help.setText(
                self.T("m_view_context_help")))
            self._act_context_help.triggered.connect(
                lambda checked=True: self.set_context_help_visible(checked))
            m_view.addAction(self._act_context_help)

            m_tools = mb.addMenu("")
            self._reg(lambda: m_tools.setTitle(self.T("menu_tools")))
            for key, slot in (
                ("m_hf", lambda: self._present_dialog(self.open_hf_tools())),
                ("m_build", lambda: self._present_dialog(self.open_build_dialog())),
                ("m_match", lambda: self._present_dialog(self.open_match_dialog())),
                ("m_ladder", lambda: self._present_dialog(self.open_ladder_dialog())),
                ("m_pad", lambda: self._present_dialog(self.open_pad_dialog())),
                ("m_optimizer", lambda: self._present_dialog(self.open_optimizer())),
                ("m_param_scrub", self.open_param_scrub_ui),
                ("m_tolerance", self.open_tolerance_dialog),
                ("m_vna_import", self.import_vna_s1p_dialog),
                ("m_alignment", self.open_alignment_dialog),
                ("m_limits", self.open_limits_dialog),
                ("m_compare", lambda: self._present_dialog(self.open_compare_dialog())),
                (
                    "m_verify_mesh",
                    lambda: self._present_dialog(self.open_verify_mesh_dialog()),
                ),
            ):
                act = m_tools.addAction("")
                self._reg(lambda k=key, a=act: a.setText(self.T(k)))
                act.triggered.connect(lambda _=False, f=slot: f())
                self._menu_actions[key] = act

            m_settings = mb.addMenu("")
            self._reg(lambda: m_settings.setTitle(self.T("menu_settings")))
            act_pref = m_settings.addAction("")
            # Keep Preferences… inside the Settings menu on macOS (prevent
            # Qt's English TextHeuristicRole from moving it to the App menu).
            act_pref.setMenuRole(QAction.MenuRole.NoRole)
            self._reg(lambda: act_pref.setText(self.T("m_open_settings")))
            act_pref.setShortcut("Ctrl+,")
            act_pref.triggered.connect(
                lambda _=False: self._present_dialog(self.open_settings()))
            self._act_open_settings = act_pref
            m_lang = m_settings.addMenu("")
            self._reg(lambda: m_lang.setTitle(self.T("m_language")))
            for code in ("en", "ru"):
                a = m_lang.addAction("English" if code == "en" else "Русский")
                a.triggered.connect(lambda _=False, c=code: self.set_lang(c))

            m_help = mb.addMenu("")
            self._reg(lambda: m_help.setTitle(self.T("menu_help")))
            act_docs = m_help.addAction("")
            self._reg(lambda: act_docs.setText(self.T("m_docs")))
            act_docs.setShortcut("F1")
            act_docs.triggered.connect(
                lambda _=False: self._present_dialog(self.open_docs()))
            act_about = m_help.addAction("")
            act_about.setMenuRole(QAction.MenuRole.NoRole)
            self._reg(lambda: act_about.setText(self.T("m_about")))
            act_about.triggered.connect(lambda _=False: self._show_about())
            self._act_about = act_about

        def _build_shell(self) -> None:
            root = QWidget(self)
            rlay = QVBoxLayout(root)
            rlay.setContentsMargins(0, 0, 0, 0)
            rlay.setSpacing(0)

            # ---- Frosted Unified HeaderBar ----
            hdr = QFrame(root)
            self.hdr_bar = hdr
            hdr.setObjectName("HeaderBar")
            hdr.setFixedHeight(48)
            hlay = QHBoxLayout(hdr)
            hlay.setContentsMargins(12, 6, 12, 6)
            hlay.setSpacing(8)

            brand = QLabel("EMFieldBench", hdr)
            brand.setObjectName("BrandTitle")
            hlay.addWidget(brand)

            hlay.addSpacing(4)

            self.hdr_solve_btn = self._btn(
                "hdr_solve", lambda _=False: self.analyze_all(preserve_view=True))
            self.hdr_solve_btn.setObjectName("RunButton")
            self.hdr_solve_btn.setFixedHeight(30)
            hlay.addWidget(self.hdr_solve_btn)

            self.hdr_new_btn = self._btn("hdr_new", self.new_project)
            self.hdr_new_btn.setObjectName("ToolButton")
            self.hdr_open_btn = self._btn("hdr_open", self._dialog_open)
            self.hdr_open_btn.setObjectName("ToolButton")
            self.hdr_save_btn = self._btn("hdr_save", self._action_save)
            self.hdr_save_btn.setObjectName("ToolButton")
            for b in (self.hdr_new_btn, self.hdr_open_btn, self.hdr_save_btn):
                b.setFixedHeight(28)
                hlay.addWidget(b)

            self.hdr_undo_btn = QPushButton("", hdr)
            self.hdr_undo_btn.setObjectName("ToolButton")
            self.hdr_undo_btn.setFixedSize(30, 28)
            self.hdr_undo_btn.setIconSize(QSize(15, 15))
            self.hdr_undo_btn.clicked.connect(self.undo)
            self._reg(lambda: self.hdr_undo_btn.setToolTip(
                self.T("btn_undo")))
            hlay.addWidget(self.hdr_undo_btn)

            self.hdr_redo_btn = QPushButton("", hdr)
            self.hdr_redo_btn.setObjectName("ToolButton")
            self.hdr_redo_btn.setFixedSize(30, 28)
            self.hdr_redo_btn.setIconSize(QSize(15, 15))
            self.hdr_redo_btn.clicked.connect(self.redo)
            self._reg(lambda: self.hdr_redo_btn.setToolTip(
                self.T("btn_redo")))
            hlay.addWidget(self.hdr_redo_btn)

            # FilterBench-style top preset selector + Add (+) / Remove (−)
            hlay.addSpacing(2)
            self.top_preset_combo = PresetComboBox(hdr, palette=self._pal)
            self.top_preset_combo.setObjectName("PresetCombo")
            self.top_preset_combo.setFixedHeight(28)
            self.top_preset_combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            self.top_preset_combo.setMinimumContentsLength(8)
            self.top_preset_combo.setMinimumWidth(130)
            # Expand to fit long preset names on wide screens while shrinking cleanly on laptops.
            self.top_preset_combo.setMaximumWidth(540)
            self.top_preset_combo.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
            )
            self.top_preset_combo.activated.connect(
                self._on_top_preset_activated)
            self.top_preset_combo.currentIndexChanged.connect(
                self._on_preset_pick)
            self.top_preset_combo.set_on_collapsed_changed(
                self._on_preset_groups_changed)
            self.top_preset_combo.set_collapsed_groups(
                self._settings.collapsed_preset_groups, notify=False)
            self._reg(lambda: self.top_preset_combo.setToolTip(
                self.T("hdr_preset_tip")))
            hlay.addWidget(self.top_preset_combo, 40)
            # Single preset selector (aliased for compatibility)
            self.preset_combo = self.top_preset_combo

            self.hdr_preset_save_btn = QPushButton("+", hdr)
            self.hdr_preset_save_btn.setObjectName("PresetActionButton")
            self.hdr_preset_save_btn.setFixedSize(28, 28)
            self.hdr_preset_save_btn.clicked.connect(self._on_preset_save)
            self._reg(lambda: self.hdr_preset_save_btn.setToolTip(
                self.T("hdr_preset_save_tip")))
            hlay.addWidget(self.hdr_preset_save_btn)

            self.hdr_preset_del_btn = QPushButton("−", hdr)
            self.hdr_preset_del_btn.setObjectName("PresetActionButton")
            self.hdr_preset_del_btn.setFixedSize(28, 28)
            self.hdr_preset_del_btn.setEnabled(False)
            self.hdr_preset_del_btn.clicked.connect(
                self._on_preset_delete_clicked)
            self._reg(self._update_preset_actions)
            hlay.addWidget(self.hdr_preset_del_btn)

            hlay.addStretch(1)

            # Center ActivityPill (shrinkable minimumSizeHint prevents long status text
            # from expanding HeaderBar past 1280px in EN/RU).
            class _ElideActivityLabel(QLabel):
                def minimumSizeHint(self):  # noqa: N802
                    sh = super().minimumSizeHint()
                    return QSize(min(sh.width(), 72), sh.height())

                def paintEvent(self, event):  # noqa: N802
                    from PySide6.QtGui import QPainter

                    txt = self.text()
                    fm = self.fontMetrics()
                    if not txt or fm.horizontalAdvance(txt) <= self.width():
                        super().paintEvent(event)
                        return
                    p = QPainter(self)
                    p.setPen(self.palette().color(self.foregroundRole()))
                    p.setFont(self.font())
                    el = fm.elidedText(
                        txt, Qt.TextElideMode.ElideRight, max(0, self.width())
                    )
                    p.drawText(
                        self.rect(),
                        int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                        el,
                    )
                    p.end()

            self.activity_pill = QFrame(hdr)
            self.activity_pill.setObjectName("ActivityPill")
            self.activity_pill.setFixedHeight(30)
            self.activity_pill.setSizePolicy(
                QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed
            )
            play = QHBoxLayout(self.activity_pill)
            play.setContentsMargins(10, 0, 10, 0)
            self.activity_lbl = _ElideActivityLabel("", self.activity_pill)
            self.activity_lbl.setObjectName("ActivityText")
            self.activity_lbl.setSizePolicy(
                QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred
            )
            play.addWidget(self.activity_lbl)
            hlay.addWidget(self.activity_pill, 10)

            hlay.addStretch(1)

            # Split / Stack / Model / Chart Segmented Control
            seg = QFrame(hdr)
            seg.setObjectName("SegTrack")
            seg.setFixedHeight(30)
            slay = QHBoxLayout(seg)
            slay.setContentsMargins(3, 3, 3, 3)
            slay.setSpacing(2)
            self.btn_split = self._btn(
                "hdr_split", lambda: self.set_layout_mode("side_by_side"))
            self.btn_split.setObjectName("SegButton")
            self.btn_split.setCheckable(True)
            self.btn_stack = self._btn(
                "hdr_stack", lambda: self.set_layout_mode("stacked"))
            self.btn_stack.setObjectName("SegButton")
            self.btn_stack.setCheckable(True)
            self.btn_model = self._btn(
                "hdr_model", lambda: self.set_layout_mode("model"))
            self.btn_model.setObjectName("SegButton")
            self.btn_model.setCheckable(True)
            self.btn_chart = self._btn(
                "hdr_chart", lambda: self.set_layout_mode("chart"))
            self.btn_chart.setObjectName("SegButton")
            self.btn_chart.setCheckable(True)
            for sb in (self.btn_split, self.btn_stack,
                       self.btn_model, self.btn_chart):
                slay.addWidget(sb)
            hlay.addWidget(seg)

            self.hdr_docs_btn = self._btn(
                "hdr_docs", lambda: self._present_dialog(self.open_docs()))
            self.hdr_docs_btn.setObjectName("ToolButton")
            self.hdr_docs_btn.setFixedHeight(28)
            self.hdr_docs_btn.setIconSize(QSize(14, 14))
            hlay.addWidget(self.hdr_docs_btn)

            self.hdr_left_sidebar_btn = QPushButton("", hdr)
            self.hdr_left_sidebar_btn.setObjectName("ToolButton")
            self.hdr_left_sidebar_btn.setCheckable(True)
            self.hdr_left_sidebar_btn.setChecked(
                bool(self._settings.show_left_sidebar)
            )
            self.hdr_left_sidebar_btn.setFixedSize(30, 28)
            self.hdr_left_sidebar_btn.setIconSize(QSize(16, 16))
            self.hdr_left_sidebar_btn.toggled.connect(
                lambda checked: self.set_left_sidebar_visible(
                    checked, persist=True
                )
            )
            self._reg(lambda: self.hdr_left_sidebar_btn.setToolTip(
                self.T("hdr_left_sidebar_tip")))
            hlay.addWidget(self.hdr_left_sidebar_btn)

            self.hdr_help_btn = QPushButton("", hdr)
            self.hdr_help_btn.setObjectName("ToolButton")
            self.hdr_help_btn.setCheckable(True)
            self.hdr_help_btn.setChecked(bool(self._settings.show_context_help))
            self.hdr_help_btn.setFixedSize(30, 28)
            self.hdr_help_btn.setIconSize(QSize(16, 16))
            self.hdr_help_btn.toggled.connect(
                lambda checked: self.set_context_help_visible(
                    checked, persist=True
                )
            )
            self._reg(lambda: self.hdr_help_btn.setToolTip(
                self.T("hdr_context_help_tip")))
            hlay.addWidget(self.hdr_help_btn)

            self.hdr_settings_btn = QPushButton("", hdr)
            self.hdr_settings_btn.setObjectName("ToolButton")
            self.hdr_settings_btn.setFixedSize(30, 28)
            self.hdr_settings_btn.setIconSize(QSize(15, 15))
            self.hdr_settings_btn.clicked.connect(
                lambda _=False: self._present_dialog(self.open_settings()))
            self._reg(lambda: self.hdr_settings_btn.setToolTip(
                self.T("hdr_settings")))
            hlay.addWidget(self.hdr_settings_btn)

            rlay.addWidget(hdr)

            # ---- Always-Visible Live State Banner Strip ----
            self.pending_banner = QFrame(root)
            self.pending_banner.setObjectName("PendingBanner")
            self.pending_banner.setFixedHeight(30)
            blay = QHBoxLayout(self.pending_banner)
            blay.setContentsMargins(12, 0, 12, 0)
            blay.setSpacing(8)
            self.pending_lbl = QLabel("", self.pending_banner)
            self.pending_lbl.setObjectName("PendingLabel")
            blay.addWidget(self.pending_lbl, 1)
            self.banner_progress = QProgressBar(self.pending_banner)
            self.banner_progress.setObjectName("BannerProgress")
            self.banner_progress.setRange(0, 100)
            self.banner_progress.setValue(0)
            self.banner_progress.setTextVisible(False)
            self.banner_progress.setFixedSize(136, 8)
            self.banner_progress.setVisible(False)
            blay.addWidget(self.banner_progress)
            self.banner_meta_lbl = QLabel("", self.pending_banner)
            self.banner_meta_lbl.setObjectName("BannerMeta")
            blay.addWidget(self.banner_meta_lbl)
            self.limit_pill_lbl = QLabel("", self.pending_banner)
            self.limit_pill_lbl.setObjectName("LimitPill")
            self.limit_pill_lbl.setVisible(False)
            blay.addWidget(self.limit_pill_lbl)
            self.trust_pill_lbl = QPushButton("", self.pending_banner)
            self.trust_pill_lbl.setObjectName("TrustPill")
            self.trust_pill_lbl.setCursor(Qt.CursorShape.PointingHandCursor)
            self.trust_pill_lbl.setFixedHeight(20)
            self.trust_pill_lbl.setVisible(False)
            self.trust_pill_lbl.clicked.connect(
                lambda _=False: self._present_dialog(
                    self.open_verify_mesh_dialog(initial_tab=1)
                )
            )
            blay.addWidget(self.trust_pill_lbl)
            self.banner_stop_btn = QPushButton("", self.pending_banner)
            self.banner_stop_btn.setObjectName("BannerStopButton")
            self.banner_stop_btn.setFixedHeight(20)
            self.banner_stop_btn.clicked.connect(
                lambda _=False: self.stop_calculation())
            self._reg(self._sync_stop_button_ui)
            self.banner_stop_btn.setVisible(False)
            blay.addWidget(self.banner_stop_btn)
            rlay.addWidget(self.pending_banner)

            # ---- Left/right workspace panes + Right Context Help sidebar ----
            body = QWidget(root)
            body_lay = QVBoxLayout(body)
            self._body_lay = body_lay
            body_lay.setContentsMargins(0, 0, 0, 0)
            body_lay.setSpacing(0)

            self.tabs = QTabWidget()
            self.tabs.setSizePolicy(
                QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding
            )
            self.tabs_out = QTabWidget()
            self.tabs_out.setSizePolicy(
                QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding
            )
            self.tabs_out.currentChanged.connect(self._on_result_tab_changed)

            self.plane_status_chip = QPushButton("")
            self.plane_status_chip.setObjectName("PaneActionButton")
            self.plane_status_chip.setFixedHeight(22)
            self.plane_status_chip.setVisible(False)
            self.plane_status_chip.clicked.connect(self._focus_solve_feedline)

            self.results_export_btn = QPushButton("")
            self.results_export_btn.setObjectName("PaneMenuButton")
            self.results_export_btn.setFixedHeight(22)
            self.results_export_menu = polish_menu_popup(
                QMenu(self.results_export_btn)
            )
            self.results_export_btn.setMenu(self.results_export_menu)
            self.results_export_btn.setVisible(False)
            self.results_export_btn.setEnabled(False)
            # Legacy aliases kept for Waterfall tests & helpers
            self.wf_export_btn = self.results_export_btn
            self.wf_export_menu = self.results_export_menu
            self.wf_export_csv_act = None
            self.wf_export_png_act = None

            self.chart_detach_btn = QPushButton("")
            self.chart_detach_btn.setObjectName("PaneActionButton")
            self.chart_detach_btn.setFixedHeight(22)
            self.chart_detach_btn.setCheckable(True)
            self.chart_detach_btn.clicked.connect(
                lambda _=False: self.toggle_chart_detached())
            self.chart_fullscreen_btn = QPushButton("")
            self.chart_fullscreen_btn.setObjectName("PaneActionButton")
            self.chart_fullscreen_btn.setFixedHeight(22)
            self.chart_fullscreen_btn.setCheckable(True)
            self.chart_fullscreen_btn.clicked.connect(
                lambda _=False: self.toggle_chart_fullscreen())
            self._reg(self._sync_chart_window_ui)
            self._reg(self._retranslate_results_export_menu)

            self.pane_left = self._pane("panel_left", self.tabs)
            self.pane_left.setMinimumWidth(360)
            self.pane_right = self._pane(
                "panel_right",
                self.tabs_out,
                extra_header=[
                    self.plane_status_chip,
                    self.results_export_btn,
                    self.chart_detach_btn,
                    self.chart_fullscreen_btn,
                ],
            )
            self.pane_right.setMinimumWidth(360)
            self.panes = HairlineSplitter(
                Qt.Orientation.Horizontal, palette=self._pal, handle_width=6
            )
            # Let the workspace splitter shrink cleanly when both sidebars are
            # open (or in Stacked mode) instead of expanding the window off-screen.
            self.panes.setSizePolicy(
                QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored
            )
            self.panes.setMinimumWidth(420)
            self.panes.addWidget(self.pane_left)
            self.panes.addWidget(self.pane_right)
            self.panes.setSizes([580, 520])

            # ---- Dual Sidebars: Left & Right hosts for Context Help / AI Copilot ----
            self._sidebar_park = QWidget(body)
            self._sidebar_park.hide()

            # Left Sidebar Pane (SidebarPane keeps WorkPane count == 3 for tests)
            self.pane_left_sidebar = QFrame(body)
            self.pane_left_sidebar.setObjectName("SidebarPane")
            self.pane_left_sidebar.setMinimumWidth(224)
            self.pane_left_sidebar.setMaximumWidth(560)
            lp_lay = QVBoxLayout(self.pane_left_sidebar)
            lp_lay.setContentsMargins(12, 10, 12, 10)
            lp_lay.setSpacing(6)

            lp_head = QHBoxLayout()
            lp_head.setSpacing(6)
            self.lbl_left_sidebar_title = QLabel("", self.pane_left_sidebar)
            self.lbl_left_sidebar_title.setObjectName("PaneCaption")
            self.lbl_left_sidebar_title.setWordWrap(True)
            lp_head.addWidget(self.lbl_left_sidebar_title, 1)
            self.btn_left_sidebar_hide = QPushButton("×", self.pane_left_sidebar)
            self.btn_left_sidebar_hide.setObjectName("ToolButton")
            self.btn_left_sidebar_hide.setFixedSize(24, 24)
            self.btn_left_sidebar_hide.setStyleSheet(
                "QPushButton#ToolButton { padding: 0px; font-size: 13px; }"
            )
            self._reg(lambda: self.btn_left_sidebar_hide.setToolTip(
                self.T("left_btn_hide_tip")))
            self.btn_left_sidebar_hide.clicked.connect(
                lambda _c=False: self.set_left_sidebar_visible(False)
            )
            lp_head.addWidget(self.btn_left_sidebar_hide)
            lp_lay.addLayout(lp_head)

            self._left_sidebar_slot = QVBoxLayout()
            self._left_sidebar_slot.setContentsMargins(0, 0, 0, 0)
            self._left_sidebar_slot.setSpacing(0)
            lp_lay.addLayout(self._left_sidebar_slot, 1)

            # Right Sidebar Pane (keeps attribute name & WorkPane for compatibility)
            self.pane_help = QFrame(body)
            self.pane_help.setObjectName("WorkPane")
            self.pane_help.setProperty("sidebar", True)
            self.pane_help.setMinimumWidth(224)
            self.pane_help.setMaximumWidth(560)
            hp_lay = QVBoxLayout(self.pane_help)
            hp_lay.setContentsMargins(12, 10, 12, 10)
            hp_lay.setSpacing(6)

            hp_head = QHBoxLayout()
            hp_head.setSpacing(6)
            self.lbl_right_sidebar_title = QLabel("", self.pane_help)
            self.lbl_right_sidebar_title.setObjectName("PaneCaption")
            self.lbl_right_sidebar_title.setWordWrap(True)
            hp_head.addWidget(self.lbl_right_sidebar_title, 1)
            self.btn_help_hide = QPushButton("×", self.pane_help)
            self.btn_help_hide.setObjectName("ToolButton")
            self.btn_help_hide.setFixedSize(24, 24)
            self.btn_help_hide.setStyleSheet(
                "QPushButton#ToolButton { padding: 0px; font-size: 13px; }"
            )
            self._reg(lambda: self.btn_help_hide.setToolTip(
                self.T("ctx_btn_hide_tip")))
            self.btn_help_hide.clicked.connect(
                lambda _c=False: self.set_context_help_visible(False)
            )
            hp_head.addWidget(self.btn_help_hide)
            hp_lay.addLayout(hp_head)

            self._right_sidebar_slot = QVBoxLayout()
            self._right_sidebar_slot.setContentsMargins(0, 0, 0, 0)
            self._right_sidebar_slot.setSpacing(0)
            hp_lay.addLayout(self._right_sidebar_slot, 1)

            # Single-instance Context Help content widget (movable Left <-> Right)
            self._ctx_title_fallback = QLabel("", self._sidebar_park)
            self._help_page = QWidget(self._sidebar_park)
            self._help_page.setObjectName("SidebarInner")
            help_page = self._help_page
            help_page_lay = QVBoxLayout(help_page)
            help_page_lay.setContentsMargins(0, 2, 0, 0)
            help_page_lay.setSpacing(8)

            ctx_scroll = QScrollArea(help_page)
            ctx_scroll.setWidgetResizable(True)
            ctx_scroll.setFrameShape(QFrame.Shape.NoFrame)
            ctx_scroll.setStyleSheet(
                "QScrollArea { background: transparent; border: none; }"
            )
            ctx_scroll.viewport().setStyleSheet("background: transparent;")
            self.lbl_context_help = QLabel("", ctx_scroll)
            self.lbl_context_help.setStyleSheet("background: transparent;")
            self.lbl_context_help.setWordWrap(True)
            self.lbl_context_help.setTextFormat(Qt.TextFormat.RichText)
            self.lbl_context_help.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            self.lbl_context_help.setAlignment(
                Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft
            )
            ctx_scroll.setWidget(self.lbl_context_help)
            help_page_lay.addWidget(ctx_scroll, 1)

            self.btn_ctx_docs = self._btn(
                "ctx_btn_open_docs", self._open_context_in_docs
            )
            self.btn_ctx_docs.setObjectName("ToolButton")
            self.btn_ctx_docs.setFixedHeight(26)
            help_page_lay.addWidget(self.btn_ctx_docs)

            self.ctx_topics_box = QGroupBox("", help_page)
            self._reg(lambda: self.ctx_topics_box.setTitle(
                self.T("ctx_quick_topics")))
            tgrid = QGridLayout(self.ctx_topics_box)
            tgrid.setContentsMargins(2, 6, 2, 4)
            tgrid.setSpacing(5)
            for idx, (tkey, en_lbl, ru_lbl) in enumerate(QUICK_TOPICS):
                tb = QPushButton(en_lbl.replace("&", "&&"), self.ctx_topics_box)
                tb.setObjectName("ToolButton")
                tb.setFixedHeight(28)
                tb.setStyleSheet(
                    "QPushButton#ToolButton {"
                    " padding: 3px 6px; font-size: 11.5px; }"
                )
                tb.clicked.connect(
                    lambda _c=False, k=tkey: self.show_context_help(k)
                )
                tgrid.addWidget(tb, idx // 2, idx % 2)
                self._quick_topic_btns.append((tb, tkey, en_lbl, ru_lbl))
            help_page_lay.addWidget(self.ctx_topics_box)

            tip_box = QFrame(help_page)
            tip_box.setObjectName("HelpTipBox")
            tip_lay = QVBoxLayout(tip_box)
            tip_lay.setContentsMargins(0, 8, 0, 2)
            self.lbl_help_tip = QLabel("", tip_box)
            self.lbl_help_tip.setObjectName("MutedLabel")
            self.lbl_help_tip.setWordWrap(True)
            self.lbl_help_tip.setTextFormat(Qt.TextFormat.RichText)
            tip_lay.addWidget(self.lbl_help_tip)
            help_page_lay.addWidget(tip_box)

            # Single-instance AI Copilot content widget (movable Left <-> Right)
            import tempfile

            from ..ai.config import ThreadStore
            from .copilot_panel import CopilotPanelWidget

            self._copilot_scratch_dir = Path(
                tempfile.mkdtemp(prefix="emfb_copilot_")
            )
            thread_store = (
                ThreadStore()
                if self._persist_settings
                else ThreadStore(self._copilot_scratch_dir / "threads")
            )
            eff_ws_dir = self._settings.ai_workspace_dir or (
                ""
                if self._persist_settings
                else str(self._copilot_scratch_dir / "projects")
            )
            self.copilot_panel = CopilotPanelWidget(
                self._sidebar_park,
                palette=self._pal,
                lang=self.lang,
                thread_store=thread_store,
                opencode_json=self._settings.ai_opencode_config,
                active_model=self._settings.ai_active_model,
                reasoning_effort=self._settings.ai_reasoning_effort,
                max_steps=self._settings.ai_max_steps,
                workspace_dir=eff_ws_dir,
                permissions=self._settings.ai_permissions,
                project_provider=self._copilot_project_provider,
            )
            self.copilot_panel.document_mutated.connect(
                self._on_copilot_document_mutated
            )
            self.copilot_panel.turn_completed.connect(
                self._on_copilot_turn_completed
            )
            self.copilot_panel.open_settings_requested.connect(
                self._open_ai_settings
            )
            self.copilot_panel.active_model_changed.connect(
                self._on_copilot_model_changed
            )
            self.copilot_panel.effort_changed.connect(
                self._on_copilot_effort_changed
            )
            self.copilot_panel.workspace_dir_changed.connect(
                self._on_copilot_workspace_dir_changed
            )
            self.copilot_panel.permissions_changed.connect(
                self._on_copilot_permissions_changed
            )
            self._retranslators.append(self._refresh_sidebar_titles)

            from .param_scrub_bar import ParamScrubBarWidget

            self.param_scrub_bar = ParamScrubBarWidget(
                body, lang=self.lang, pal=self._pal
            )
            self.param_scrub_bar.setVisible(False)
            self.param_scrub_bar.precompute_requested.connect(
                self.run_param_scrub_ui
            )
            self.param_scrub_bar.cancel_requested.connect(
                self.cancel_param_scrub_ui
            )
            self.param_scrub_bar.frame_selected.connect(
                self._on_scrub_frame_selected
            )
            self.param_scrub_bar.apply_requested.connect(
                self.apply_param_scrub_frame_ui
            )
            self.param_scrub_bar.close_requested.connect(
                self.close_param_scrub_ui
            )
            body_lay.addWidget(self.param_scrub_bar, 0)

            self._sidebar_widths: dict[tuple[str, str], int] = {}
            self.main_splitter = HairlineSplitter(
                Qt.Orientation.Horizontal, palette=self._pal, handle_width=6
            )
            self.main_splitter.setSizePolicy(
                QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored
            )
            self.main_splitter.addWidget(self.pane_left_sidebar)
            self.main_splitter.addWidget(self.panes)
            self.main_splitter.addWidget(self.pane_help)
            self.main_splitter.setStretchFactor(0, 0)
            self.main_splitter.setStretchFactor(1, 1)
            self.main_splitter.setStretchFactor(2, 0)
            self.main_splitter.setSizes([248, 860, 380])
            self.main_splitter.splitterMoved.connect(
                self._on_main_splitter_moved
            )
            body_lay.addWidget(self.main_splitter, 1)
            self._retranslators.append(self._retranslate_context_help)
            self._retranslate_context_help()
            rlay.addWidget(body, 1)
            self.setCentralWidget(root)

        def _install_shortcuts(self) -> None:
            sc_solve = QShortcut(QKeySequence("Ctrl+Return"), self)
            sc_solve.activated.connect(
                lambda: self.analyze_all(preserve_view=True))
            sc_fs = QShortcut(QKeySequence("F11"), self)
            sc_fs.activated.connect(self.toggle_chart_fullscreen)
            sc_ctx = QShortcut(QKeySequence("Shift+F1"), self)
            sc_ctx.activated.connect(self.toggle_context_help)
            sc_hist = QShortcut(QKeySequence("Ctrl+Shift+H"), self)
            sc_hist.activated.connect(self.focus_history_tab)
            self._sc_esc_main = QShortcut(QKeySequence("Escape"), self)
            self._sc_esc_main.setEnabled(False)
            self._sc_esc_main.activated.connect(
                lambda: self.set_chart_fullscreen(False))

        def _current_project_label(self) -> str:
            return (
                Path(self.project_path).name
                if self.project_path
                else (
                    self.T("proj_untitled")
                    if self._project_name == "Untitled Project"
                    else self._project_name
                )
            )

        def _ask_save_before_close(self):
            """FilterBench-style Save / Discard / Cancel prompt on close."""
            proj_label = self._current_project_label()
            box = QMessageBox(self)
            box.setWindowTitle(self.T("close_unsaved_title"))
            box.setIcon(QMessageBox.Icon.Question)
            box.setText(
                self.T("close_unsaved_text").format(name=proj_label)
            )
            box.setInformativeText(self.T("close_unsaved_info"))
            box.setStandardButtons(
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel
            )
            box.setDefaultButton(QMessageBox.StandardButton.Save)
            return QMessageBox.StandardButton(box.exec())

        def _ask_save_before_preset(self, preset_title: str):
            """Save / New Branch / Discard / Cancel prompt before loading a preset."""
            proj_label = self._current_project_label()
            box = QMessageBox(self)
            box.setWindowTitle(self.T("preset_unsaved_title"))
            box.setIcon(QMessageBox.Icon.Question)
            box.setText(
                self.T("preset_unsaved_text").format(
                    name=proj_label, preset=preset_title
                )
            )
            box.setInformativeText(self.T("preset_unsaved_info"))
            btn_branch = box.addButton(
                self.T("preset_btn_new_branch"),
                QMessageBox.ButtonRole.ActionRole,
            )
            box.setStandardButtons(
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel
            )
            box.setDefaultButton(QMessageBox.StandardButton.Save)
            rc = box.exec()
            if box.clickedButton() is btn_branch:
                return "new_branch"
            return QMessageBox.StandardButton(rc)

        def _confirm_overwrite_for_preset(self, preset_title: str) -> str | bool:
            """Prompt before loading a new preset over unsaved changes.

            Returns True to replace project, ``"new_branch"`` to apply the preset
            on a new branch inside the current project, or False to cancel.
            """
            if not (
                self._project_dirty
                and self._prompt_on_close
                and self.doc is not None
            ):
                return True
            choice = self._ask_save_before_preset(preset_title)
            if choice == "new_branch":
                return "new_branch"
            if choice == QMessageBox.StandardButton.Save:
                return bool(self._action_save())
            return choice == QMessageBox.StandardButton.Discard

        def closeEvent(self, event) -> None:  # noqa: N802
            if (
                self._project_dirty
                and self.project_path
                and self._settings.auto_save_project
                and (self._prompt_on_close or self._saved_once)
                and self.doc is not None
            ):
                self._run_auto_save()
            if (
                self._project_dirty
                and self._prompt_on_close
                and self.doc is not None
            ):
                choice = self._ask_save_before_close()
                if choice == QMessageBox.StandardButton.Save:
                    if not self._action_save():
                        event.ignore()
                        return
                elif choice == QMessageBox.StandardButton.Cancel:
                    event.ignore()
                    return
            self._closing = True
            self._cancel_auto_save()
            self._pending_analyze_kw = None
            self._stop_btn_timer.stop()
            self._calc_elapsed_timer.stop()
            if self._chart_window is not None:
                self._chart_window.close()
            if self._worker is not None and self._worker.isRunning():
                self._worker.request_cancel()
                self._worker.wait(5000)
            super().closeEvent(event)

        def resizeEvent(self, event) -> None:  # noqa: N802
            super().resizeEvent(event)
            if hasattr(self, "_toast") and self._toast.isVisible():
                self._toast.reposition()

        def _copy_log(self) -> None:
            cb = QApplication.clipboard()
            if cb is not None:
                cb.setText(self.log_view.toPlainText())
                self._toast.show_message(self.T("toast_copied"), kind="info")

        def _copy_cli_command(self) -> None:
            cb = QApplication.clipboard()
            if cb is not None and hasattr(self, "cli_cmd_edit"):
                cb.setText(self.cli_cmd_edit.text())
                self._toast.show_message(
                    self.T("toast_copied_cli"), kind="info")

        def _save_log_file(self) -> None:
            path, _ = QFileDialog.getSaveFileName(
                self, self.T("log_save_title"),
                self._default_export_path("emfieldbench", ".log", for_export=True),
                "Text Logs (*.txt *.log);;All files (*)",
            )
            if not path:
                return
            try:
                Path(path).write_text(
                    self.log_view.toPlainText(), encoding="utf-8")
                self._remember_dir(path)
                self._toast.show_message(self.T("toast_saved_log"))
            except OSError as exc:
                self.log(f"error: save log: {exc}")

        def _clear_log(self) -> None:
            self.log_view.clear()
            self._log_entries = 0
            self._update_log_count()

        def _update_log_count(self) -> None:
            if hasattr(self, "lbl_log_count"):
                self.lbl_log_count.setText(
                    self.T("log_entries").format(n=self._log_entries))

        def _build_logs_tab(self) -> None:
            """FilterBench-style Logs tab inside Model & Solve: equivalent CLI
            bar + Copy CLI, live entry counter, Copy Log, Save Log…, Clear, and
            CLI-parity monospace console."""
            box = QWidget()
            box.setObjectName("TabPage")
            lay = QVBoxLayout(box)
            lay.setContentsMargins(8, 8, 8, 8)
            lay.setSpacing(6)

            cli_row = QHBoxLayout()
            cli_row.setSpacing(6)
            lbl_cli = self._lbl("log_cli_lbl")
            lbl_cli.setObjectName("MutedLabel")
            cli_row.addWidget(lbl_cli)

            self.cli_cmd_edit = QLineEdit(box)
            self.cli_cmd_edit.setObjectName("CliBar")
            self.cli_cmd_edit.setReadOnly(True)
            self._reg(lambda: self.cli_cmd_edit.setPlaceholderText(
                self.T("log_cli_placeholder")))
            cli_row.addWidget(self.cli_cmd_edit, 1)

            self.btn_copy_cli = self._btn(
                "log_btn_copy_cli", self._copy_cli_command)
            self.btn_copy_cli.setObjectName("ToolButton")
            self.btn_copy_cli.setFixedHeight(26)
            cli_row.addWidget(self.btn_copy_cli)
            lay.addLayout(cli_row)

            bar = QHBoxLayout()
            bar.setSpacing(6)
            self.lbl_log_count = QLabel("", box)
            self.lbl_log_count.setObjectName("MutedLabel")
            bar.addWidget(self.lbl_log_count)
            bar.addStretch(1)

            self.btn_copy_log = self._btn("log_btn_copy", self._copy_log)
            self.btn_copy_log.setObjectName("ToolButton")
            self.btn_save_log = self._btn("log_btn_save", self._save_log_file)
            self.btn_save_log.setObjectName("ToolButton")
            self.btn_clear_log = self._btn("log_btn_clear", self._clear_log)
            self.btn_clear_log.setObjectName("ToolButton")
            for b in (self.btn_copy_log, self.btn_save_log,
                      self.btn_clear_log):
                b.setFixedHeight(26)
                bar.addWidget(b)
            lay.addLayout(bar)

            self.log_view = QPlainTextEdit(box)
            self.log_view.setObjectName("LogConsole")
            self.log_view.setReadOnly(True)
            self.log_view.setLineWrapMode(QPlainTextEdit.WidgetWidth)
            lay.addWidget(self.log_view, 1)

            self._log_tab_idx = self.tabs.count()
            self._add_tab(box, "tab_log")
            self._update_log_count()

        def _mark_pending(self) -> None:
            if self.doc is None or self._populating_tables:
                return
            if self._banner_state != "solving":
                self._banner_error_detail = ""
                self._set_banner("pending")

        def _set_progress_ui(self, active: bool, pct: int = 0,
                             stage: str = "") -> None:
            self._progress_pct = max(0, min(100, int(pct)))
            self._progress_stage = stage
            for bar_attr in ("banner_progress", "v3d_progress_bar"):
                bar = getattr(self, bar_attr, None)
                if bar is not None:
                    bar.setVisible(active)
                    if active:
                        bar.setValue(self._progress_pct)
                    else:
                        bar.setValue(0)
            wf_view = getattr(self, "waterfall_view", None)
            wf_bar = getattr(wf_view, "progress_bar", None)
            if wf_bar is not None:
                wf_bar.setVisible(active)
                wf_bar.setValue(self._progress_pct if active else 0)

        def _sync_stop_button_ui(self) -> None:
            if not hasattr(self, "banner_stop_btn"):
                return
            self.banner_stop_btn.setText(
                self.T("btn_stopping_calc" if self._stop_requested
                       else "btn_stop_calc"))
            self.banner_stop_btn.setToolTip(self.T("btn_stop_calc_tip"))
            self.banner_stop_btn.setEnabled(not self._stop_requested)

        def _hide_stop_button(self) -> None:
            self._stop_btn_timer.stop()
            self._stop_requested = False
            if hasattr(self, "banner_stop_btn"):
                self.banner_stop_btn.setVisible(False)
                self._sync_stop_button_ui()

        def _on_long_calc_timeout(self) -> None:
            if (self._worker is not None and self._worker.isRunning()
                    and hasattr(self, "banner_stop_btn")):
                self._sync_stop_button_ui()
                self.banner_stop_btn.setVisible(True)

        def stop_calculation(self) -> bool:
            """Cooperatively cancel the currently running background solver."""
            w = self._worker
            if w is None or not w.isRunning():
                self._hide_stop_button()
                return False
            self._stop_requested = True
            self._pending_analyze_kw = None
            self._pending_waterfall_req = None
            w.request_cancel()
            self._sync_stop_button_ui()
            if hasattr(self, "pending_lbl"):
                self._update_solving_banner_label()
            return True

        def _update_solving_banner_label(self) -> None:
            if not hasattr(self, "pending_lbl"):
                return
            live_tag = ""
            if self._calc_t0 is not None:
                live_tag = (
                    f" · {_fmt_calc_duration(time.perf_counter() - self._calc_t0, live=True)}"
                )
            if self._stop_requested:
                self.pending_lbl.setText(f"{self.T('banner_stopping')}{live_tag}")
            elif self._progress_pct > 0:
                msg = self._progress_stage or self.T("banner_solving")
                self.pending_lbl.setText(f"{msg}  {self._progress_pct}%{live_tag}")
            else:
                self.pending_lbl.setText(f"{self.T('banner_solving')}{live_tag}")

        def _on_calc_elapsed_tick(self) -> None:
            if self._banner_state != "solving" or self._calc_t0 is None:
                self._calc_elapsed_timer.stop()
                return
            self._update_solving_banner_label()

        def _on_worker_progress(self, pct: int, stage: str) -> None:
            if self._banner_state != "solving" or self._stop_requested:
                return
            self._set_progress_ui(True, pct, stage)
            self._update_solving_banner_label()

        def _set_banner(self, state: str, detail: str = "") -> None:
            self._banner_state = state
            if state == "error":
                if detail:
                    self._banner_error_detail = detail
            else:
                self._banner_error_detail = ""
            if state == "solving":
                if self._calc_t0 is None:
                    self._calc_t0 = time.perf_counter()
                self._last_calc_elapsed_s = None
                self._calc_elapsed_timer.start()
                self._set_progress_ui(True, 0, self.T("banner_solving"))
            else:
                self._calc_elapsed_timer.stop()
                if state in ("synced", "synced_all", "stopped", "error"):
                    if self._calc_t0 is not None:
                        self._last_calc_elapsed_s = max(
                            0.0, time.perf_counter() - self._calc_t0
                        )
                        self._calc_t0 = None
                elif state in ("pending", "ready"):
                    self._calc_t0 = None
                    self._last_calc_elapsed_s = None
                self._set_progress_ui(False, 0, "")
                self._hide_stop_button()
            self._sync_banner()
            if state == "solving":
                self.pending_banner.repaint()

        def _sync_banner(self) -> None:
            state = self._banner_state
            self.pending_banner.setVisible(
                not (self._chart_fullscreen and not self._chart_detached)
            )
            key_map = {
                "ready": "banner_ready",
                "synced": "banner_synced",
                "synced_all": "banner_synced_all",
                "pending": "banner_pending",
                "solving": "banner_solving",
                "stopped": "banner_stopped",
                "error": "banner_error",
            }
            base_msg = self.T(key_map.get(state, "banner_ready"))
            dur_tag = (
                f" · {_fmt_calc_duration(self._last_calc_elapsed_s)}"
                if (
                    self._last_calc_elapsed_s is not None
                    and state in ("synced", "synced_all", "stopped", "error")
                )
                else ""
            )
            if state == "error" and self._banner_error_detail:
                short = self._banner_error_detail.strip().splitlines()[0]
                if len(short) > 84:
                    short = short[:81] + "…"
                self.pending_lbl.setText(f"{base_msg}{dur_tag} ({short})")
            elif state == "solving":
                self._update_solving_banner_label()
            else:
                self.pending_lbl.setText(f"{base_msg}{dur_tag}")
            if hasattr(self, "banner_meta_lbl"):
                if self.doc is None:
                    self.banner_meta_lbl.setText("")
                else:
                    f_mhz = self._active_freq_hz() / 1e6
                    step = (
                        self._rendered_3d_step_deg
                        if self._rendered_3d_step_deg is not None
                        else self._current_3d_step_deg()
                    )
                    if self._is_surface_doc():
                        sc_m = (
                            self._last_3d_scenes.get("wires")
                            or self._last_3d_scenes.get("currents")
                        )
                        n_tri = (
                            int(sc_m.get("n_triangles", 0))
                            if isinstance(sc_m, dict)
                            else 0
                        )
                        elem_tag = f"{n_tri} Δ" if n_tri > 0 else "3D RWG"
                    else:
                        n_w = sum(len(a.wires) for a in self.doc.antennas)
                        elem_tag = f"{n_w} W"
                    self.banner_meta_lbl.setText(
                        f"{f_mhz:g} MHz · {elem_tag} · 3D {step:g}°")
            is_pend = ("true" if state in ("pending", "stopped") else "false")
            st_prop = (
                "error" if state == "error"
                else ("solving" if state == "solving" else "normal")
            )
            for w in (self.pending_banner, self.pending_lbl,
                      self.activity_pill):
                w.setProperty("pending", is_pend)
                w.setProperty("state", st_prop)
                w.style().unpolish(w)
                w.style().polish(w)

        def _sync_activity_pill(self) -> None:
            if self.doc is None:
                self.activity_lbl.setText(self.T("pill_empty"))
                return
            n_w = sum(len(a.wires) for a in self.doc.antennas)
            f_mhz = self._active_freq_hz() / 1e6
            if self._last_solve_payload is not None:
                z = self._last_solve_payload["zin"]
                swr = self._last_solve_payload["swr"]
                self.activity_lbl.setText(
                    f"{f_mhz:g} MHz · Zin {z.real:.1f}"
                    f"{z.imag:+.1f}j Ω · SWR {swr:.2f}")
            else:
                raw_name = (
                    Path(self.project_path).name
                    if self.project_path
                    else (
                        f"{self.T('proj_untitled')}*"
                        if self._project_dirty
                        else (
                            self._project_name
                            or self.doc.meta.name
                            or self.T("proj_unsaved")
                        )
                    )
                )
                if raw_name.startswith("builder-surface-"):
                    raw_name = raw_name.removeprefix("builder-surface-").replace("_", " ")
                geom_tag = "3D RWG" if self._is_surface_doc() else f"{n_w} W"
                self.activity_lbl.setText(
                    f"{raw_name} · {f_mhz:g} MHz · {geom_tag} · "
                    f"{self.doc.ground.mode}")

        def _update_undo_redo_ui(self) -> None:
            can_u = bool(self._undo_stack)
            can_r = bool(self._redo_stack)
            if hasattr(self, "hdr_undo_btn"):
                self.hdr_undo_btn.setEnabled(can_u)
                self.hdr_redo_btn.setEnabled(can_r)
            actions = getattr(self, "_menu_actions", None)
            if actions:
                if "m_undo" in actions:
                    actions["m_undo"].setEnabled(can_u)
                if "m_redo" in actions:
                    actions["m_redo"].setEnabled(can_r)

        # -- Pane & Widget Helpers --------------------------------------
        def _pane(self, key: str, inner, extra_header: list | None = None):
            f = QFrame()
            f.setObjectName("WorkPane")
            lay = QVBoxLayout(f)
            lay.setContentsMargins(12, 8, 12, 10)
            lay.setSpacing(4)
            hrow = QHBoxLayout()
            hrow.setContentsMargins(2, 0, 2, 0)
            cap = QLabel("")
            cap.setObjectName("PaneCaption")
            self._reg(lambda c=cap, k=key: c.setText(self.T(k)))
            hrow.addWidget(cap)
            hrow.addStretch(1)
            if extra_header:
                for w in extra_header:
                    hrow.addWidget(w)
            lay.addLayout(hrow)
            lay.addWidget(inner, 1)
            return f

        def _add_tab(self, widget, key: str, out: bool = False) -> None:
            tabs = self.tabs_out if out else self.tabs
            i = tabs.addTab(widget, "")
            if not hasattr(self, "_tab_indices"):
                self._tab_indices: dict[str, tuple[Any, int]] = {}
            self._tab_indices[key] = (tabs, i)
            self._reg(lambda i=i, k=key, t=tabs: t.setTabText(i, self.T(k)))

        def _table_headers(self, table, keys: list[str]) -> None:
            def _apply_hdrs(t=table, ks=keys) -> None:
                t.setHorizontalHeaderLabels([self.T(k) for k in ks])
                autosize_table_columns(t)

            self._reg(_apply_hdrs)

        def _lbl(self, key: str) -> QLabel:
            w = QLabel("")
            self._reg(lambda w=w, k=key: w.setText(self.T(k)))
            return w

        def _btn(self, key: str, slot) -> QPushButton:
            b = QPushButton("")
            b.clicked.connect(slot)
            self._reg(lambda b=b, k=key: b.setText(self.T(k)))
            return b

        # -- Left Tabs: Geometry, Elements, Solve/Sweep, Presets --------
        def _build_geometry_tab(self) -> None:
            self.wire_table = QTableWidget(0, 11)
            polish_data_table(self.wire_table, row_height=26, alternating=True)
            self._table_headers(self.wire_table, [
                "hdr_id", "hdr_x1", "hdr_y1", "hdr_z1", "hdr_x2",
                "hdr_y2", "hdr_z2", "hdr_r", "hdr_seg",
                "hdr_len_m", "hdr_diam_mm"])
            w_hdr = self.wire_table.horizontalHeader()
            w_hdr.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
            w_hdr.setStretchLastSection(True)
            w_hdr.setMinimumSectionSize(38)
            for ci, cw in enumerate((42, 68, 68, 58, 68, 68, 58, 68, 48, 68, 68)):
                self.wire_table.setColumnWidth(ci, cw)
            self.wire_table.setSelectionMode(
                QAbstractItemView.SelectionMode.ExtendedSelection)
            self.wire_table.setSelectionBehavior(
                QAbstractItemView.SelectionBehavior.SelectItems)
            self.wire_table.horizontalHeader().setSectionsClickable(True)
            self.wire_table.verticalHeader().setSectionsClickable(True)
            self.wire_table.setContextMenuPolicy(
                Qt.ContextMenuPolicy.CustomContextMenu)
            self.wire_table.customContextMenuRequested.connect(
                self._show_wire_table_context_menu)
            self.wire_table.itemSelectionChanged.connect(
                self._update_wire_selection_bar)
            self.wire_table.installEventFilter(self)
            # Single-click enters inline cell edit (after double-click window);
            # double-click opens the modal Editor WITHOUT turning on inline edit.
            self.wire_table.setEditTriggers(
                QAbstractItemView.EditTrigger.EditKeyPressed
                | QAbstractItemView.EditTrigger.AnyKeyPressed
            )
            self.wire_table.cellClicked.connect(self._on_wire_cell_clicked)
            self.wire_table.cellDoubleClicked.connect(
                self._on_wire_cell_double_clicked)
            self.wire_table.currentCellChanged.connect(
                self._on_wire_table_row_changed)
            self.wire_table.itemChanged.connect(
                lambda _it: self._mark_pending())
            self.wire_table.itemDelegate().closeEditor.connect(
                self._on_wire_inline_editor_closed)
            self._id_flags = Qt.ItemIsEnabled | Qt.ItemIsSelectable

            # Real-world physical summary bar (auto-expands for wrapped summaries)
            self.geom_summary_lbl = QLabel("")
            self.geom_summary_lbl.setObjectName("HudValue")
            self.geom_summary_lbl.setWordWrap(True)
            self.geom_summary_lbl.setAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            )
            self.geom_summary_lbl.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
            )
            self._geom_sum_card = _AutoHeightCard(self.geom_summary_lbl)

            # Uniform single-height action row directly above the wire/surface editor
            # [Editor] [+] [−]  ...  [Wire/Conductor material]
            brow = QHBoxLayout()
            brow.setSpacing(6)
            edit_btn = self._btn("btn_edit_wire", self.edit_selected_wire)
            edit_btn.setObjectName("ToolButton")
            edit_btn.setFixedHeight(28)
            self._geom_edit_btn = edit_btn
            add_el_btn = QPushButton("+")
            add_el_btn.setObjectName("PresetActionButton")
            add_el_btn.setFixedSize(30, 28)
            add_el_btn.clicked.connect(lambda _=False: self.open_add_element())
            self._reg(lambda b=add_el_btn: b.setToolTip(
                self.T("btn_add_element")))
            self._geom_add_btn = add_el_btn
            del_btn = QPushButton("−")
            del_btn.setObjectName("PresetActionButton")
            del_btn.setFixedSize(30, 28)
            del_btn.clicked.connect(
                lambda _=False: self.delete_selected_wire(auto_solve=False))
            self._reg(lambda b=del_btn: b.setToolTip(self.T("btn_del_wire")))
            self._geom_del_btn = del_btn
            self.surface_defaults_btn = self._btn(
                "s3d_btn_defaults",
                lambda _=False: self.reset_surface_defaults(auto_solve=False),
            )
            self.surface_defaults_btn.setObjectName("ToolButton")
            self.surface_defaults_btn.setFixedHeight(28)
            self.surface_defaults_btn.setVisible(False)
            brow.addWidget(edit_btn)
            brow.addWidget(add_el_btn)
            brow.addWidget(del_btn)
            brow.addWidget(self.surface_defaults_btn)
            brow.addStretch(1)
            self.wire_mat_lbl = QLabel("")
            self._reg(lambda: (
                self.wire_mat_lbl.setText(
                    self.T(
                        "lbl_conductor_mat"
                        if self._is_surface_doc()
                        else "lbl_wire_mat"
                    )
                ),
                self.wire_mat_lbl.setToolTip(self.T("lbl_wire_mat_tip")),
            ))
            self.wire_mat_combo = CleanComboBox()
            self.wire_mat_combo.setObjectName("CompactCombo")
            self.wire_mat_combo.setMinimumWidth(148)
            self.wire_mat_combo.setMaximumWidth(210)
            self.wire_mat_combo.view().setMinimumWidth(220)
            self._reg_wire_mat_items()
            self._reg(lambda: self.wire_mat_combo.setToolTip(
                self.T("lbl_wire_mat_tip")))
            self.wire_mat_combo.activated.connect(self._on_wire_mat_selected)
            brow.addWidget(self.wire_mat_lbl)
            brow.addWidget(self.wire_mat_combo)

            # Inline 3D Solid Surface Parameters panel (page 1 of geom_body_stack)
            self.surface_panel = QWidget()
            self.surface_panel.setObjectName("TabPage")
            splay = QVBoxLayout(self.surface_panel)
            splay.setContentsMargins(0, 2, 0, 0)
            splay.setSpacing(6)

            self._reg_surface_param_retranslator()

            self.surface_note_lbl = self._lbl("s3d_note_surface")
            self.surface_note_lbl.setObjectName("MutedLabel")
            self.surface_note_lbl.setWordWrap(True)
            splay.addWidget(self.surface_note_lbl)

            self.aesa_bar = QFrame()
            self.aesa_bar.setObjectName("InfoCard")
            ab_lay = QHBoxLayout(self.aesa_bar)
            ab_lay.setContentsMargins(10, 6, 10, 6)
            ab_lay.setSpacing(8)
            self.aesa_footprint_lbl = QLabel("")
            self.aesa_footprint_lbl.setObjectName("MutedLabel")
            self.aesa_footprint_lbl.setWordWrap(True)
            ab_lay.addWidget(self.aesa_footprint_lbl, 1)
            self.btn_aesa_multiport = self._btn(
                "s3d_aesa_multiport_btn", self.export_aesa_to_multiport
            )
            self.btn_aesa_multiport.setObjectName("ToolButton")
            self.btn_aesa_multiport.setFixedHeight(26)
            ab_lay.addWidget(self.btn_aesa_multiport, 0)
            self.aesa_bar.setVisible(False)
            splay.addWidget(self.aesa_bar)

            # AFB-15 Dielectric / Planar Substrate Material selector bar
            self.substrate_bar = QFrame()
            self.substrate_bar.setObjectName("InfoCard")
            sub_outer = QVBoxLayout(self.substrate_bar)
            sub_outer.setContentsMargins(10, 6, 10, 6)
            sub_outer.setSpacing(6)

            # Row 0: Multi-layer stackup layer selector pills + per-layer h + Add/Remove
            self._sub_active_layer_idx: int = 0
            self.sub_stack_row = QWidget()
            self._sub_stack_lay = QHBoxLayout(self.sub_stack_row)
            self._sub_stack_lay.setContentsMargins(0, 0, 0, 0)
            self._sub_stack_lay.setSpacing(4)
            self.sub_stack_lbl = self._lbl("s3d_sub_layers")
            self.sub_stack_lbl.setObjectName("Subtle")
            self.sub_stack_lbl.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred
            )
            self._sub_layer_pills_box = QWidget()
            self._sub_layer_pills_lay = QHBoxLayout(self._sub_layer_pills_box)
            self._sub_layer_pills_lay.setContentsMargins(0, 0, 0, 0)
            self._sub_layer_pills_lay.setSpacing(4)
            self._sub_layer_pills: list[QPushButton] = []
            self.sub_layer_h_lbl = self._lbl("s3d_sub_layer_h")
            self.sub_layer_h_lbl.setObjectName("Subtle")
            self.sub_layer_h_lbl.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred
            )
            self.sub_layer_h_spin = QDoubleSpinBox()
            self.sub_layer_h_spin.setRange(0.05, 500.0)
            self.sub_layer_h_spin.setDecimals(3)
            self.sub_layer_h_spin.setSingleStep(0.1)
            self.sub_layer_h_spin.setFixedWidth(74)
            disable_wheel_scroll(self.sub_layer_h_spin)
            self.sub_layer_h_spin.editingFinished.connect(
                self._on_substrate_layer_h_committed
            )
            self.btn_sub_add_layer = QPushButton(self.T("s3d_sub_add_layer"))
            self.btn_sub_add_layer.setObjectName("SegBtn")
            self.btn_sub_add_layer.setFixedHeight(24)
            self.btn_sub_add_layer.setStyleSheet("padding: 0px 7px;")
            self.btn_sub_add_layer.clicked.connect(self._on_substrate_add_layer)
            self.btn_sub_del_layer = QPushButton(self.T("s3d_sub_del_layer"))
            self.btn_sub_del_layer.setObjectName("SegBtn")
            self.btn_sub_del_layer.setFixedSize(26, 24)
            self.btn_sub_del_layer.setStyleSheet("padding: 0px;")
            self.btn_sub_del_layer.clicked.connect(self._on_substrate_del_layer)
            self._sub_stack_lay.addWidget(self.sub_stack_lbl)
            self._sub_stack_lay.addWidget(self._sub_layer_pills_box)
            self._sub_stack_lay.addStretch(1)
            self._sub_stack_lay.addWidget(self.sub_layer_h_lbl)
            self._sub_stack_lay.addWidget(self.sub_layer_h_spin)
            self._sub_stack_lay.addWidget(self.btn_sub_add_layer)
            self._sub_stack_lay.addWidget(self.btn_sub_del_layer)
            self.sub_stack_row.setVisible(False)
            sub_outer.addWidget(self.sub_stack_row)

            sub_lay = QHBoxLayout()
            sub_lay.setContentsMargins(0, 0, 0, 0)
            sub_lay.setSpacing(6)
            self.sub_mat_lbl = self._lbl("s3d_sub_lbl")
            self.sub_mat_lbl.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred
            )
            self.sub_mat_combo = CleanComboBox()
            self.sub_mat_combo.setObjectName("CompactCombo")
            self.sub_mat_combo.setMinimumWidth(160)
            self.sub_mat_combo.currentIndexChanged.connect(
                self._on_substrate_material_changed
            )
            self.sub_eps_lbl = self._lbl("s3d_sub_eps")
            self.sub_eps_lbl.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred
            )
            self.sub_eps_spin = QDoubleSpinBox()
            self.sub_eps_spin.setRange(1.0, 100.0)
            self.sub_eps_spin.setDecimals(2)
            self.sub_eps_spin.setSingleStep(0.1)
            self.sub_eps_spin.setFixedWidth(68)
            disable_wheel_scroll(self.sub_eps_spin)
            self.sub_eps_spin.editingFinished.connect(
                self._on_substrate_values_committed
            )
            self.sub_tand_lbl = self._lbl("s3d_sub_tand")
            self.sub_tand_lbl.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred
            )
            self.sub_tand_spin = QDoubleSpinBox()
            self.sub_tand_spin.setRange(0.0, 0.5)
            self.sub_tand_spin.setDecimals(4)
            self.sub_tand_spin.setSingleStep(0.0005)
            self.sub_tand_spin.setFixedWidth(78)
            disable_wheel_scroll(self.sub_tand_spin)
            self.sub_tand_spin.editingFinished.connect(
                self._on_substrate_values_committed
            )
            sub_lay.addWidget(self.sub_mat_lbl)
            sub_lay.addWidget(self.sub_mat_combo, 1)
            sub_lay.addWidget(self.sub_eps_lbl)
            sub_lay.addWidget(self.sub_eps_spin)
            sub_lay.addWidget(self.sub_tand_lbl)
            sub_lay.addWidget(self.sub_tand_spin)
            sub_outer.addLayout(sub_lay)

            # Row 2: commercial standard thickness quick-pick chips + max-freq badge
            self.sub_thick_row = QWidget()
            self._sub_thick_lay = QHBoxLayout(self.sub_thick_row)
            self._sub_thick_lay.setContentsMargins(0, 0, 0, 0)
            self._sub_thick_lay.setSpacing(4)
            self.sub_thick_lbl = self._lbl("s3d_sub_std_h")
            self.sub_thick_lbl.setObjectName("Subtle")
            self.sub_thick_lbl.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred
            )
            self._sub_thick_chips_box = QWidget()
            self._sub_thick_chips_lay = QHBoxLayout(self._sub_thick_chips_box)
            self._sub_thick_chips_lay.setContentsMargins(0, 0, 0, 0)
            self._sub_thick_chips_lay.setSpacing(4)
            self._sub_thick_chips: list[QPushButton] = []
            self.sub_maxf_lbl = QLabel("")
            self.sub_maxf_lbl.setObjectName("Subtle")
            self.sub_maxf_lbl.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred
            )
            self._sub_thick_lay.addWidget(self.sub_thick_lbl)
            self._sub_thick_lay.addWidget(self._sub_thick_chips_box)
            self._sub_thick_lay.addStretch(1)
            self._sub_thick_lay.addWidget(self.sub_maxf_lbl)
            self.sub_thick_row.setVisible(False)
            sub_outer.addWidget(self.sub_thick_row)

            self._reg(lambda: (
                self.substrate_bar.setToolTip(self.T("s3d_sub_tip")),
                self.btn_sub_add_layer.setText(self.T("s3d_sub_add_layer")),
                self.btn_sub_add_layer.setToolTip(self.T("s3d_sub_add_tip")),
                self.btn_sub_del_layer.setText(self.T("s3d_sub_del_layer")),
                self.btn_sub_del_layer.setToolTip(self.T("s3d_sub_del_tip")),
                self._refill_substrate_combo(),
                self._populate_substrate_bar(),
            ))
            splay.addWidget(self.substrate_bar)

            self._surface_params_card = QFrame()
            self._surface_params_card.setObjectName("InfoCard")
            self.surface_param_form = QFormLayout(self._surface_params_card)
            self.surface_param_form.setContentsMargins(12, 10, 12, 10)
            self.surface_param_form.setSpacing(8)
            self.surface_param_form.setFormAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
            )
            self.surface_param_form.setLabelAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            )
            surf_scroll = QScrollArea()
            surf_scroll.setWidgetResizable(True)
            surf_scroll.setFrameShape(QFrame.Shape.NoFrame)
            surf_scroll.setWidget(self._surface_params_card)
            splay.addWidget(surf_scroll, 1)

            self.geom_body_stack = QStackedWidget()
            self.geom_body_stack.addWidget(self.wire_table)
            self.geom_body_stack.addWidget(self.surface_panel)

            self._populating_curve_bar = False
            self.geom_curve_bar = QWidget()
            couter = QVBoxLayout(self.geom_curve_bar)
            couter.setContentsMargins(0, 0, 0, 0)
            couter.setSpacing(4)
            cbar = QHBoxLayout()
            cbar.setContentsMargins(0, 0, 0, 0)
            cbar.setSpacing(6)
            self.curve_lbl = QLabel("")
            self.curve_lbl.setObjectName("MutedText")
            self.curve_lbl.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            self.curve_chords_lbl = QLabel("")
            self.curve_chords_lbl.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            self.curve_chords_spin = QSpinBox()
            self.curve_chords_spin.setFixedWidth(56)
            disable_wheel_scroll(self.curve_chords_spin)
            self.curve_chords_spin.valueChanged.connect(
                self._on_curve_resolution_changed)
            self.curve_rings_lbl = QLabel("")
            self.curve_rings_lbl.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            self.curve_rings_spin = QSpinBox()
            self.curve_rings_spin.setFixedWidth(54)
            disable_wheel_scroll(self.curve_rings_spin)
            self.curve_rings_spin.valueChanged.connect(
                self._on_curve_resolution_changed)
            self.curve_seg_lbl = QLabel("")
            self.curve_seg_lbl.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            self.curve_seg_spin = QSpinBox()
            self.curve_seg_spin.setFixedWidth(54)
            disable_wheel_scroll(self.curve_seg_spin)
            self.curve_seg_spin.valueChanged.connect(
                self._on_curve_resolution_changed)
            self.curve_total_lbl = QLabel("")
            self.curve_total_lbl.setObjectName("MutedText")
            cbar.addWidget(self.curve_lbl)
            cbar.addWidget(self.curve_chords_lbl)
            cbar.addWidget(self.curve_chords_spin)
            cbar.addWidget(self.curve_rings_lbl)
            cbar.addWidget(self.curve_rings_spin)
            cbar.addWidget(self.curve_seg_lbl)
            cbar.addWidget(self.curve_seg_spin)
            cbar.addStretch(1)
            cbar.addWidget(self.curve_total_lbl)
            couter.addLayout(cbar)

            # Row 2 (shown only for composite antennas with a reflector net,
            # e.g. Axial Helix spider-web ground screen)
            self.curve_net_row = QWidget()
            cnbar = QHBoxLayout(self.curve_net_row)
            cnbar.setContentsMargins(0, 0, 0, 0)
            cnbar.setSpacing(6)
            self.curve_net_lbl = QLabel("")
            self.curve_net_lbl.setObjectName("MutedText")
            self.curve_net_lbl.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            self.curve_net_ribs_lbl = QLabel("")
            self.curve_net_ribs_lbl.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            self.curve_net_ribs_spin = QSpinBox()
            self.curve_net_ribs_spin.setFixedWidth(56)
            disable_wheel_scroll(self.curve_net_ribs_spin)
            self.curve_net_ribs_spin.valueChanged.connect(
                self._on_curve_resolution_changed)
            self.curve_net_rings_lbl = QLabel("")
            self.curve_net_rings_lbl.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            self.curve_net_rings_spin = QSpinBox()
            self.curve_net_rings_spin.setFixedWidth(54)
            disable_wheel_scroll(self.curve_net_rings_spin)
            self.curve_net_rings_spin.valueChanged.connect(
                self._on_curve_resolution_changed)
            cnbar.addWidget(self.curve_net_lbl)
            cnbar.addWidget(self.curve_net_ribs_lbl)
            cnbar.addWidget(self.curve_net_ribs_spin)
            cnbar.addWidget(self.curve_net_rings_lbl)
            cnbar.addWidget(self.curve_net_rings_spin)
            cnbar.addStretch(1)
            self.curve_net_row.setVisible(False)
            couter.addWidget(self.curve_net_row)

            self._reg(lambda: (
                self.curve_seg_lbl.setText(self.T("lbl_curve_seg")),
                self.geom_curve_bar.setToolTip(self.T("tip_curve_res")),
                self._refresh_curve_bar(),
            ))
            self.geom_curve_bar.setVisible(False)

            self.geom_table_bar = QWidget()
            tbar = QHBoxLayout(self.geom_table_bar)
            tbar.setContentsMargins(0, 0, 0, 0)
            tbar.setSpacing(5)
            self.tbl_sel_lbl = QLabel("")
            self.tbl_sel_lbl.setObjectName("MutedText")
            self.tbl_sel_lbl.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            self.tbl_op_combo = CleanComboBox()
            self.tbl_op_combo.setObjectName("CompactCombo")
            self.tbl_op_combo.setFixedWidth(52)
            for lbl, code in (("%", "pct"), ("×", "mul"), ("+", "add"),
                              ("=", "set")):
                self.tbl_op_combo.addItem(lbl, code)
            self.tbl_op_combo.currentIndexChanged.connect(
                self._on_tbl_op_changed)
            self.tbl_val_edit = QLineEdit("100")
            self.tbl_val_edit.setFixedWidth(56)
            self.tbl_val_edit.returnPressed.connect(
                self._apply_wire_table_batch)
            self.tbl_prop_chk = QCheckBox("")
            self.tbl_prop_chk.setChecked(False)
            self.tbl_prop_chk.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            self.tbl_apply_btn = QPushButton("")
            self.tbl_apply_btn.setObjectName("ToolButton")
            self.tbl_apply_btn.setFixedHeight(26)
            self.tbl_apply_btn.setMinimumWidth(62)
            self.tbl_apply_btn.setSizePolicy(
                QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
            self.tbl_apply_btn.setEnabled(False)
            self.tbl_apply_btn.clicked.connect(self._apply_wire_table_batch)
            self.tbl_import_btn = QPushButton("")
            self.tbl_import_btn.setObjectName("ToolButton")
            self.tbl_import_btn.setFixedHeight(26)
            self.tbl_import_btn.setSizePolicy(
                QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
            self.tbl_import_btn.clicked.connect(
                lambda _=False: self.import_wires_table_dialog())
            self.tbl_export_btn = QPushButton("")
            self.tbl_export_btn.setObjectName("ToolButton")
            self.tbl_export_btn.setFixedHeight(26)
            self.tbl_export_btn.setSizePolicy(
                QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
            self.tbl_export_btn.clicked.connect(
                lambda _=False: self.export_wires_table_dialog())
            self._reg(lambda: (
                self.tbl_sel_lbl.setToolTip(self.T("tip_tbl_sel")),
                self.tbl_op_combo.setToolTip(self.T("tip_tbl_op")),
                self._sync_tbl_op_hints(),
                self.tbl_prop_chk.setText(self.T("chk_tbl_prop")),
                self.tbl_prop_chk.setToolTip(self.T("tip_tbl_prop")),
                self.tbl_apply_btn.setText(self.T("btn_tbl_apply")),
                self.tbl_apply_btn.setToolTip(self.T("tip_tbl_apply")),
                self.tbl_import_btn.setText(self.T("btn_tbl_import")),
                self.tbl_import_btn.setToolTip(self.T("tip_tbl_import")),
                self.tbl_export_btn.setText(self.T("btn_tbl_export")),
                self.tbl_export_btn.setToolTip(self.T("tip_tbl_export")),
                self._update_wire_selection_bar(),
            ))
            tbar.addWidget(self.tbl_sel_lbl)
            tbar.addWidget(self.tbl_op_combo)
            tbar.addWidget(self.tbl_val_edit)
            tbar.addWidget(self.tbl_prop_chk)
            tbar.addWidget(self.tbl_apply_btn)
            tbar.addStretch(1)
            tbar.addWidget(self.tbl_import_btn)
            tbar.addWidget(self.tbl_export_btn)

            box = QWidget()
            box.setObjectName("TabPage")
            lay = QVBoxLayout(box)
            lay.setContentsMargins(8, 8, 8, 8)
            lay.setSpacing(6)
            lay.addWidget(self._geom_sum_card)
            lay.addLayout(brow)
            lay.addWidget(self.geom_curve_bar)
            lay.addWidget(self.geom_table_bar)
            lay.addWidget(self.geom_body_stack, 1)
            self._add_tab(box, "tab_geometry")
            self._refresh_geom_summary()

        def _build_ground_tab(self) -> None:
            box = QWidget()
            box.setObjectName("TabPage")
            lay = QVBoxLayout(box)
            # Live Ground & Position summary card
            lay.setContentsMargins(5, 8, 5, 8)
            lay.setSpacing(8)
            self.gnd_summary_lbl = QLabel("")
            self.gnd_summary_lbl.setObjectName("HudValue")
            self.gnd_summary_lbl.setWordWrap(True)
            self.gnd_summary_lbl.setTextInteractionFlags(
                Qt.TextSelectableByMouse)
            self.gnd_summary_lbl.setAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            )
            self.gnd_summary_lbl.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
            )
            self._gnd_sum_card = _AutoHeightCard(self.gnd_summary_lbl)
            lay.addWidget(self._gnd_sum_card)

            # Card 1: Ground & Terrain (ITU-R P.527)
            env_card = QFrame()
            env_card.setObjectName("SettingsCard")
            elay = QVBoxLayout(env_card)
            elay.setContentsMargins(6, 10, 6, 10)
            elay.setSpacing(8)
            env_title = self._lbl("gnd_sec_env")
            env_title.setObjectName("HudValue")
            elay.addWidget(env_title)

            # Row 1: Ground mode, Height h (widened so 0.2502 fits), Orient.
            # Compact spacing keeps the Russian labels separated at the minimum layout width.
            grow = QHBoxLayout()
            grow.setSpacing(2)
            self.gnd_lbl = self._lbl("lbl_ground")
            self.gnd_lbl.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            grow.addWidget(self.gnd_lbl)
            self.gnd_kind_combo = CleanComboBox()
            self.gnd_kind_combo.setObjectName("CompactCombo")
            self.gnd_kind_combo.setMinimumWidth(104)
            self.gnd_kind_combo.setMaximumWidth(175)
            self.gnd_kind_combo.setSizePolicy(
                QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            self.gnd_kind_combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            self.gnd_kind_combo.setMinimumContentsLength(8)
            self.gnd_kind_combo.view().setMinimumWidth(215)
            self._reg_ground_items()
            self.gnd_kind_combo.currentIndexChanged.connect(
                self._sync_ground_field_states)
            self.gnd_kind_combo.activated.connect(
                self._on_geom_ground_mode_changed)
            grow.addWidget(self.gnd_kind_combo)
            self.gnd_z_lbl = self._lbl("lbl_gnd_z")
            self.gnd_z_lbl.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            self.gnd_z_edit = QLineEdit("0")
            self.gnd_z_edit.setFixedWidth(60)
            self.gnd_z_edit.returnPressed.connect(
                self._on_geom_ground_fields_committed)
            self.gnd_z_edit.editingFinished.connect(
                self._on_geom_ground_fields_committed)
            self.gnd_alt_unit_combo = CleanComboBox()
            self.gnd_alt_unit_combo.setObjectName("CompactCombo")
            self.gnd_alt_unit_combo.setFixedWidth(42)
            self._reg_alt_unit_items(self.gnd_alt_unit_combo)
            self.gnd_alt_unit_combo.currentIndexChanged.connect(
                lambda _i: self.set_altitude_unit(
                    str(self.gnd_alt_unit_combo.currentData() or "m")))
            grow.addWidget(self.gnd_z_lbl)
            grow.addWidget(self.gnd_z_edit)
            grow.addWidget(self.gnd_alt_unit_combo)
            self.geom_orient_lbl = self._lbl("v3d_lbl_orient")
            self.geom_orient_lbl.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            grow.addWidget(self.geom_orient_lbl)
            self.geom_orient_combo = CleanComboBox()
            self.geom_orient_combo.setObjectName("CompactCombo")
            self.geom_orient_combo.setMinimumWidth(112)
            self.geom_orient_combo.setMaximumWidth(210)
            self.geom_orient_combo.setSizePolicy(
                QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            self.geom_orient_combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToContents)
            self.geom_orient_combo.view().setMinimumWidth(205)
            self._reg_orient_items(self.geom_orient_combo)
            self.geom_orient_combo.activated.connect(
                lambda _i: self._on_orient_selected(
                    self.geom_orient_combo, auto_solve=False))
            grow.addWidget(self.geom_orient_combo)
            grow.addStretch(1)
            elay.addLayout(grow)

            # Row 2: Terrain preset + εr + σ [mS/m] (left-aligned under Ground)
            gnd_soil_row = QHBoxLayout()
            gnd_soil_row.setSpacing(5)
            self.gnd_soil_lbl = self._lbl("lbl_gnd_soil")
            self.gnd_soil_lbl.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            self.gnd_soil_combo = CleanComboBox()
            self.gnd_soil_combo.setObjectName("CompactCombo")
            self.gnd_soil_combo.setMinimumWidth(165)
            self.gnd_soil_combo.setMaximumWidth(250)
            self.gnd_soil_combo.setSizePolicy(
                QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            self.gnd_soil_combo.view().setMinimumWidth(280)
            self._reg_ground_soil_items()
            self.gnd_soil_combo.activated.connect(
                self._on_geom_ground_soil_selected)
            gnd_soil_row.addWidget(self.gnd_soil_lbl)
            gnd_soil_row.addWidget(self.gnd_soil_combo)

            self.gnd_eps_lbl = self._lbl("lbl_gnd_eps")
            self.gnd_eps_lbl.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            self.gnd_eps_edit = QLineEdit("13")
            self.gnd_eps_edit.setFixedWidth(48)
            self._reg(lambda: self.gnd_eps_lbl.setToolTip(
                self.T("lbl_gnd_eps_tip")))
            self._reg(lambda: self.gnd_eps_edit.setToolTip(
                self.T("lbl_gnd_eps_tip")))
            self.gnd_eps_edit.returnPressed.connect(
                self._on_geom_ground_fields_committed)
            self.gnd_eps_edit.editingFinished.connect(
                self._on_geom_ground_fields_committed)
            gnd_soil_row.addWidget(self.gnd_eps_lbl)
            gnd_soil_row.addWidget(self.gnd_eps_edit)
            self.gnd_sigma_lbl = self._lbl("lbl_gnd_sigma")
            self.gnd_sigma_lbl.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            self.gnd_sigma_edit = QLineEdit("5")
            self.gnd_sigma_edit.setFixedWidth(56)
            self._reg(lambda: self.gnd_sigma_lbl.setToolTip(
                self.T("lbl_gnd_sigma_tip")))
            self._reg(lambda: self.gnd_sigma_edit.setToolTip(
                self.T("lbl_gnd_sigma_tip")))
            self.gnd_sigma_edit.returnPressed.connect(
                self._on_geom_ground_fields_committed)
            self.gnd_sigma_edit.editingFinished.connect(
                self._on_geom_ground_fields_committed)
            self.gnd_sigma_unit_lbl = self._lbl("lbl_gnd_sigma_unit")
            self.gnd_sigma_unit_lbl.setObjectName("MutedLabel")
            self.gnd_sigma_unit_lbl.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            gnd_soil_row.addWidget(self.gnd_sigma_lbl)
            gnd_soil_row.addWidget(self.gnd_sigma_edit)
            gnd_soil_row.addWidget(self.gnd_sigma_unit_lbl)
            gnd_soil_row.addStretch(1)
            elay.addLayout(gnd_soil_row)

            self.gnd_hint_lbl = QLabel("")
            self.gnd_hint_lbl.setObjectName("MutedLabel")
            self.gnd_hint_lbl.setWordWrap(True)
            elay.addWidget(self.gnd_hint_lbl)
            lay.addWidget(env_card)

            # Card 2: 3D Position & Rotation (Wire Transform)
            self.geom_transform_card = QFrame()
            self.geom_transform_card.setObjectName("SettingsCard")
            tclay = QVBoxLayout(self.geom_transform_card)
            tclay.setContentsMargins(12, 10, 12, 10)
            tclay.setSpacing(8)

            tr_hdr = QHBoxLayout()
            tr_hdr.setSpacing(8)
            tr_title = self._lbl("gnd_sec_transform")
            tr_title.setObjectName("HudValue")
            tr_hdr.addWidget(tr_title)
            tr_hdr.addStretch(1)
            self.tr_center_lbl = QLabel("")
            self.tr_center_lbl.setObjectName("MutedLabel")
            tr_hdr.addWidget(self.tr_center_lbl)
            tclay.addLayout(tr_hdr)

            self.geom_transform_row = QWidget()
            self.geom_transform_row.setObjectName("RowWrap")
            tvlay = QVBoxLayout(self.geom_transform_row)
            tvlay.setContentsMargins(0, 0, 0, 0)
            tvlay.setSpacing(8)

            def _make_tr_btn(
                text: str,
                slot,
                *,
                fixed_w: int | None = None,
                height: int = 26,
                compact_glyph: bool = False,
                tip_key: str | None = None,
                text_key: str | None = None,
            ) -> QPushButton:
                btn = QPushButton(text)
                btn.setObjectName("ToolButton")
                btn.setAutoDefault(False)
                btn.setFixedHeight(height)
                if fixed_w is not None:
                    btn.setFixedWidth(fixed_w)
                if compact_glyph:
                    btn.setStyleSheet(
                        "QPushButton#ToolButton {"
                        " padding: 0px; font-size: 14px; font-weight: 700; }"
                    )
                if text_key:
                    self._reg(lambda b=btn, k=text_key: b.setText(self.T(k)))
                if tip_key:
                    self._reg(lambda b=btn, k=tip_key: b.setToolTip(self.T(k)))
                btn.clicked.connect(slot)
                return btn

            def _make_axis_cell(
                axis_key: str,
                edit: QLineEdit,
                minus_slot,
                plus_slot,
                *,
                tip_key: str | None = None,
            ) -> tuple[QLabel, QWidget, QPushButton, QPushButton]:
                cap = self._lbl(axis_key)
                cap.setObjectName("MutedLabel")
                if tip_key:
                    self._reg(lambda c=cap, k=tip_key: c.setToolTip(self.T(k)))
                    self._reg(lambda e=edit, k=tip_key: e.setToolTip(self.T(k)))
                wrap = QWidget()
                wrap.setObjectName("RowWrap")
                hl = QHBoxLayout(wrap)
                hl.setContentsMargins(0, 0, 0, 0)
                hl.setSpacing(3)
                bm = _make_tr_btn(
                    "−", minus_slot, fixed_w=28, height=28, compact_glyph=True
                )
                bp = _make_tr_btn(
                    "+", plus_slot, fixed_w=28, height=28, compact_glyph=True
                )
                edit.setAlignment(Qt.AlignmentFlag.AlignCenter)
                edit.setMinimumWidth(48)
                edit.setFixedHeight(28)
                edit.setStyleSheet("padding: 1px 6px; min-height: 24px;")
                edit.returnPressed.connect(self._on_transform_committed)
                edit.editingFinished.connect(self._on_transform_committed)
                hl.addWidget(bm)
                hl.addWidget(edit, 1)
                hl.addWidget(bp)
                return cap, wrap, bm, bp

            # Move sub-section
            move_hdr = QHBoxLayout()
            move_hdr.setSpacing(6)
            move_lbl = self._lbl("tr_sec_move")
            move_lbl.setObjectName("SettingsTitle")
            move_hdr.addWidget(move_lbl)
            move_step_lbl = self._lbl("tr_lbl_step")
            move_step_lbl.setObjectName("MutedLabel")
            move_hdr.addWidget(move_step_lbl)
            self.tr_move_step_combo = CleanComboBox()
            self.tr_move_step_combo.setObjectName("CompactCombo")
            self.tr_move_step_combo.setFixedWidth(70)
            for val in (0.1, 0.25, 0.5, 1.0, 5.0):
                self.tr_move_step_combo.addItem(f"{val:g}", float(val))
            idx_ms = self.tr_move_step_combo.findData(0.5)
            if idx_ms >= 0:
                self.tr_move_step_combo.setCurrentIndex(idx_ms)
            move_hdr.addWidget(self.tr_move_step_combo)

            self.tr_move_unit_combo = CleanComboBox()
            self.tr_move_unit_combo.setObjectName("CompactCombo")
            self.tr_move_unit_combo.setFixedWidth(52)

            def _fill_tr_move_units() -> None:
                cb = self.tr_move_unit_combo
                cur = str(cb.currentData() or "m")
                cb.blockSignals(True)
                cb.clear()
                cb.addItem("м" if self.lang == "ru" else "m", "m")
                cb.addItem("λ", "lambda")
                pos = cb.findData(cur)
                cb.setCurrentIndex(pos if pos >= 0 else 0)
                cb.blockSignals(False)

            self._retranslators.append(_fill_tr_move_units)
            _fill_tr_move_units()
            move_hdr.addWidget(self.tr_move_unit_combo)
            move_hdr.addStretch(1)
            self.tr_center_xy_btn = _make_tr_btn(
                "",
                lambda _c=False: self.center_antenna_xy(),
                text_key="tr_btn_center_xy",
                tip_key="tr_btn_center_xy_tip",
            )
            self.tr_center_z_btn = _make_tr_btn(
                "",
                lambda _c=False: self.center_antenna_z(),
                text_key="tr_btn_center_z",
                tip_key="tr_btn_center_z_tip",
            )
            move_hdr.addWidget(self.tr_center_xy_btn)
            move_hdr.addWidget(self.tr_center_z_btn)
            tvlay.addLayout(move_hdr)

            self.tr_dx = QLineEdit("0")
            self.tr_dy = QLineEdit("0")
            self.tr_dz = QLineEdit("0")
            move_grid = QGridLayout()
            move_grid.setContentsMargins(0, 0, 0, 0)
            move_grid.setHorizontalSpacing(8)
            move_grid.setVerticalSpacing(2)
            for col, (ax, key, edit) in enumerate((
                ("x", "tr_axis_x", self.tr_dx),
                ("y", "tr_axis_y", self.tr_dy),
                ("z", "tr_axis_z", self.tr_dz),
            )):
                cap, wrap, bm, bp = _make_axis_cell(
                    key,
                    edit,
                    lambda _c=False, a=ax: self._nudge_translate(a, -1.0),
                    lambda _c=False, a=ax: self._nudge_translate(a, 1.0),
                )
                setattr(self, f"tr_d{ax}_minus", bm)
                setattr(self, f"tr_d{ax}_plus", bp)
                move_grid.addWidget(cap, 0, col)
                move_grid.addWidget(wrap, 1, col)
                move_grid.setColumnStretch(col, 1)
            tvlay.addLayout(move_grid)

            tr_div = QFrame()
            tr_div.setObjectName("SettingsDivider")
            tvlay.addWidget(tr_div)

            # Rotate sub-section
            rot_hdr = QHBoxLayout()
            rot_hdr.setSpacing(6)
            rot_lbl = self._lbl("tr_sec_rotate")
            rot_lbl.setObjectName("SettingsTitle")
            rot_hdr.addWidget(rot_lbl)
            rot_step_lbl = self._lbl("tr_lbl_step")
            rot_step_lbl.setObjectName("MutedLabel")
            rot_hdr.addWidget(rot_step_lbl)
            self.tr_rot_step_combo = CleanComboBox()
            self.tr_rot_step_combo.setObjectName("CompactCombo")
            self.tr_rot_step_combo.setFixedWidth(68)
            for deg in (5.0, 15.0, 30.0, 45.0, 90.0):
                self.tr_rot_step_combo.addItem(f"{deg:g}°", float(deg))
            idx_rs = self.tr_rot_step_combo.findData(45.0)
            if idx_rs >= 0:
                self.tr_rot_step_combo.setCurrentIndex(idx_rs)
            rot_hdr.addWidget(self.tr_rot_step_combo)
            rot_hdr.addStretch(1)
            self.tr_yaw_m90_btn = _make_tr_btn(
                "",
                lambda _c=False: self._nudge_rotate("z", -90.0),
                text_key="tr_btn_yaw_m90",
                tip_key="tr_btn_yaw_m90_tip",
            )
            self.tr_yaw_p90_btn = _make_tr_btn(
                "",
                lambda _c=False: self._nudge_rotate("z", 90.0),
                text_key="tr_btn_yaw_p90",
                tip_key="tr_btn_yaw_p90_tip",
            )
            self.tr_flip_180_btn = _make_tr_btn(
                "",
                lambda _c=False: self._nudge_rotate("z", 180.0),
                text_key="tr_btn_flip_180",
                tip_key="tr_btn_flip_180_tip",
            )
            rot_hdr.addWidget(self.tr_yaw_m90_btn)
            rot_hdr.addWidget(self.tr_yaw_p90_btn)
            rot_hdr.addWidget(self.tr_flip_180_btn)
            tvlay.addLayout(rot_hdr)

            self.tr_rx = QLineEdit("0")
            self.tr_ry = QLineEdit("0")
            self.tr_rz = QLineEdit("0")
            rot_grid = QGridLayout()
            rot_grid.setContentsMargins(0, 0, 0, 0)
            rot_grid.setHorizontalSpacing(8)
            rot_grid.setVerticalSpacing(2)
            for col, (ax, key, tip_k, edit) in enumerate((
                ("x", "tr_axis_rx", "tr_axis_rx_tip", self.tr_rx),
                ("y", "tr_axis_ry", "tr_axis_ry_tip", self.tr_ry),
                ("z", "tr_axis_rz", "tr_axis_rz_tip", self.tr_rz),
            )):
                cap, wrap, bm, bp = _make_axis_cell(
                    key,
                    edit,
                    lambda _c=False, a=ax: self._nudge_rotate(
                        a, -self._rot_step_deg()
                    ),
                    lambda _c=False, a=ax: self._nudge_rotate(
                        a, self._rot_step_deg()
                    ),
                    tip_key=tip_k,
                )
                setattr(self, f"tr_r{ax}_minus", bm)
                setattr(self, f"tr_r{ax}_plus", bp)
                rot_grid.addWidget(cap, 0, col)
                rot_grid.addWidget(wrap, 1, col)
                rot_grid.setColumnStretch(col, 1)
            tvlay.addLayout(rot_grid)

            tclay.addWidget(self.geom_transform_row)

            self.gnd_transform_note_lbl = QLabel("")
            self.gnd_transform_note_lbl.setObjectName("MutedLabel")
            self.gnd_transform_note_lbl.setWordWrap(True)
            tclay.addWidget(self.gnd_transform_note_lbl)
            lay.addWidget(self.geom_transform_card)

            lay.addStretch(1)
            self._retranslators.append(self._refresh_ground_summary)
            self._add_tab(box, "tab_ground")
            self._sync_ground_field_states()
            self._refresh_ground_summary()

        def _refresh_ground_summary(self) -> None:
            if not hasattr(self, "gnd_summary_lbl"):
                return
            is_surf = self._is_surface_doc()
            if hasattr(self, "gnd_transform_note_lbl"):
                self.gnd_transform_note_lbl.setText(
                    self.T(
                        "gnd_transform_surface_note"
                        if is_surf
                        else "gnd_transform_note"
                    )
                )
            mode = (
                str(self.gnd_kind_combo.currentData() or "free")
                if hasattr(self, "gnd_kind_combo")
                else "free"
            )
            mode_txt = (
                self.gnd_kind_combo.currentText()
                if hasattr(self, "gnd_kind_combo")
                else self.T(f"gnd_{mode}")
            )
            ori_txt = (
                self.geom_orient_combo.currentText()
                if hasattr(self, "geom_orient_combo")
                else ""
            )
            ori_lbl = self.T("v3d_lbl_orient")
            parts = [mode_txt]
            if mode == "real" and hasattr(self, "gnd_soil_combo"):
                parts.append(self.gnd_soil_combo.currentText())
            if mode != "free" and self.doc is not None:
                from ..constants import C0
                from ..model.elements import antenna_altitude_m

                z_min_m, _z_max_m = antenna_altitude_m(self.doc)
                lam = C0 / max(self._active_freq_hz(), 1.0)
                parts.append(
                    f"h = {z_min_m:.2f} {'м' if self.lang == 'ru' else 'm'} "
                    f"({z_min_m / lam:.2f} λ)"
                )
            elif mode == "free":
                parts.append(
                    "Без отражений от земли"
                    if self.lang == "ru"
                    else "No ground reflections"
                )
            if ori_txt:
                parts.append(f"{ori_lbl}: {ori_txt}")
            if hasattr(self, "tr_center_lbl"):
                if self.doc is None:
                    self.tr_center_lbl.setText("")
                elif is_surf:
                    surf = self.doc.primary_surface
                    off = (
                        list(surf.offset_m)
                        if (surf is not None and surf.offset_m)
                        else [0.0, 0.0, 0.0]
                    )
                    self.tr_center_lbl.setText(
                        self.T("tr_center_readout").format(
                            x=float(off[0]), y=float(off[1]), z=float(off[2])
                        )
                    )
                else:
                    pts = [
                        (float(w.p1.x), float(w.p1.y), float(w.p1.z))
                        for a in self.doc.antennas
                        for w in a.wires
                    ] + [
                        (float(w.p2.x), float(w.p2.y), float(w.p2.z))
                        for a in self.doc.antennas
                        for w in a.wires
                    ]
                    if pts:
                        xs = [p[0] for p in pts]
                        ys = [p[1] for p in pts]
                        zs = [p[2] for p in pts]
                        cx = 0.5 * (min(xs) + max(xs))
                        cy = 0.5 * (min(ys) + max(ys))
                        cz = 0.5 * (min(zs) + max(zs))
                        self.tr_center_lbl.setText(
                            self.T("tr_center_readout").format(
                                x=cx, y=cy, z=cz
                            )
                        )
                    else:
                        self.tr_center_lbl.setText("")
            self.gnd_summary_lbl.setText(" · ".join(parts))
            if hasattr(self, "_gnd_sum_card"):
                self._gnd_sum_card.sync_height()

        def _is_surface_doc(self, doc: AntennaDocument | None = None) -> bool:
            d = self.doc if doc is None else doc
            return bool(
                d is not None
                and d.has_surface
                and not any(a.wires for a in d.antennas)
            )

        def _cached_surface_ports(self) -> list[Any]:
            """Return integral 3D RWG feed ports for the active surface document
            (geometry cached by model hash; live Zin/SWR overlaid when solved)."""
            if self.doc is None or not self._is_surface_doc():
                return []
            spec = self.doc.primary_surface
            if spec is None:
                return []
            from ..formulation.rwg import extract_surface_ports
            from ..formulation.rwg_meshes import build_surface_mesh_from_spec
            from ..model.hashing import document_model_hash

            doc_hash = document_model_hash(self.doc)
            cache_key = (doc_hash, float(self.doc.meta.freq_hz))
            cache = getattr(self, "_surf_ports_cache", None)
            if cache is None or cache[0] != cache_key:
                try:
                    verts, tris, edges, feeds, meta = build_surface_mesh_from_spec(
                        spec, float(self.doc.meta.freq_hz)
                    )
                    base_ports = (verts, tris, edges, feeds, meta)
                except Exception:
                    return []
                self._surf_ports_cache = (cache_key, base_ports)
            verts, tris, edges, feeds, meta = self._surf_ports_cache[1]

            zin_list: list[complex] | None = None
            sp = getattr(self, "_last_solve_payload", None)
            if isinstance(sp, dict):
                sp_hash = str(sp.get("model_hash", ""))
                if sp_hash in (doc_hash, f"sha256:{doc_hash}"):
                    raw_zs = sp.get("zin_per_source")
                    if isinstance(raw_zs, list) and raw_zs:
                        zin_list = [complex(z) for z in raw_zs]
            zref = float(self.doc.setup.zref_ohm) if self.doc is not None else 50.0
            return extract_surface_ports(
                verts,
                tris,
                edges,
                feeds,
                meta=meta,
                zin_per_source=zin_list,
                zref_ohm=zref,
            )

        def _sync_doc_capability_states(self) -> None:
            """Disable and grey out tabs, menus, and controls that do not apply
            to the active geometry / preset type (3D surface vs wire, single-
            source vs multi-port, free-space vs ground, pre-sweep vs swept)."""
            has_doc = self.doc is not None
            is_surf = self._is_surface_doc()
            n_src = (
                sum(len(a.sources) for a in self.doc.antennas)
                if (has_doc and not is_surf)
                else 0
            )
            n_surf_ports = len(self._cached_surface_ports()) if (has_doc and is_surf) else 0
            n_ports = n_surf_ports if is_surf else n_src
            can_elements = has_doc
            can_multiport = has_doc and n_ports >= 2
            has_sweep = has_doc and self._last_sweep is not None

            # 1. Document & Results tabs (greyed out when inapplicable)
            tab_map = getattr(self, "_tab_indices", {})
            if "tab_elements" in tab_map:
                tabs_w, idx_el = tab_map["tab_elements"]
                tabs_w.setTabEnabled(idx_el, can_elements)
                tabs_w.setTabToolTip(idx_el, "")
            if "tab_multiport" in tab_map:
                tabs_w, idx_mp = tab_map["tab_multiport"]
                tabs_w.setTabEnabled(idx_mp, can_multiport)
                mp_tip = (
                    ""
                    if can_multiport
                    else self.T(
                        "mp_refusal_surface"
                        if is_surf
                        else "mp_refusal_default"
                    )
                )
                tabs_w.setTabToolTip(idx_mp, mp_tip)
                if not can_multiport and tabs_w.currentIndex() == idx_mp:
                    tabs_w.setCurrentIndex(0)

            # 2. File / Export / Tools menu actions
            actions = getattr(self, "_menu_actions", None)
            if actions:
                wire_only_tip = self.T("cap_wire_only_tip")
                sweep_req_tip = self.T("cap_sweep_required_tip")
                for key in (
                    "m_match",
                    "m_ladder",
                    "m_pad",
                    "m_optimizer",
                    "m_param_scrub",
                    "m_tolerance",
                    "m_import_wires",
                    "m_export_maa",
                    "m_export_wires",
                    "m_export_currents",
                ):
                    act = actions.get(key)
                    if act is not None:
                        ok = has_doc and not is_surf
                        act.setEnabled(ok)
                        act.setToolTip("" if ok else wire_only_tip)
                        act.setStatusTip("" if ok else wire_only_tip)
                for key in ("m_export_s1p", "m_export_sweep"):
                    act = actions.get(key)
                    if act is not None:
                        act.setEnabled(has_sweep)
                        act.setToolTip("" if has_sweep else sweep_req_tip)
                        act.setStatusTip("" if has_sweep else sweep_req_tip)
                for key in (
                    "m_save",
                    "m_save_as",
                    "m_save_preset",
                    "m_export_pdf",
                    "m_export_farfield",
                    "m_limits",
                    "m_compare",
                    "m_vna_import",
                ):
                    act = actions.get(key)
                    if act is not None:
                        act.setEnabled(has_doc)
                act_align = actions.get("m_alignment")
                if act_align is not None:
                    can_align = bool(has_doc and (not is_surf) and n_src >= 2)
                    act_align.setEnabled(can_align)
                    align_tip = (
                        "" if can_align else self.T("cap_alignment_wire_multi_tip")
                    )
                    act_align.setToolTip(align_tip)
                    act_align.setStatusTip(align_tip)
            self._sync_results_export_btn()

        def _reg_surface_param_retranslator(self) -> None:
            def fill() -> None:
                from ..formulation.rwg_meshes import SURFACE_PARAM_SPECS

                if self._surface_tpl_active in SURFACE_PARAM_SPECS:
                    for key, lbl_key, *_rest in SURFACE_PARAM_SPECS[
                        self._surface_tpl_active
                    ]:
                        lbl_w = self._surface_param_labels.get(key)
                        if lbl_w is not None:
                            lbl_w.setText(self.T(lbl_key))
                for key, (cb, opt_keys) in self._surface_param_combos.items():
                    lbl_w = self._surface_param_labels.get(key)
                    if lbl_w is not None:
                        lbl_w.setText(self.T(f"s3d_p_{key}"))
                    cb.blockSignals(True)
                    try:
                        for idx, (tk, _val) in enumerate(opt_keys):
                            if idx < cb.count():
                                cb.setItemText(idx, self.T(tk))
                    finally:
                        cb.blockSignals(False)
                if self._surface_tpl_active == "imported_mesh":
                    for k, tk in (
                        ("_imp_fmt", "s3d_imp_format"),
                        ("_imp_unit", "s3d_imp_unit"),
                        ("_imp_mesh", "s3d_imp_mesh"),
                        ("_imp_feeds", "s3d_imp_feeds"),
                    ):
                        lbl_w = self._surface_param_labels.get(k)
                        if lbl_w is not None:
                            lbl_w.setText(self.T(tk))
                    btn_r = getattr(self, "_imp_reimport_btn", None)
                    if btn_r is not None:
                        btn_r.setText(self.T("s3d_imp_reimport"))
                if self._surface_tpl_active == "hex_patch_aesa":
                    self._update_aesa_footprint_banner()

            self._retranslators.append(fill)
            fill()

        def _rebuild_surface_param_rows(self, template: str) -> None:
            from ..formulation.rwg_meshes import SURFACE_PARAM_SPECS

            while self.surface_param_form.rowCount() > 0:
                self.surface_param_form.removeRow(0)
            self._surface_param_spins.clear()
            self._surface_param_combos.clear()
            self._surface_param_labels.clear()
            self._imp_value_labels: dict[str, QLabel] = {}
            self._imp_reimport_btn = None
            self._surface_tpl_active = template

            if template == "imported_mesh":
                for key, tk in (
                    ("_imp_fmt", "s3d_imp_format"),
                    ("_imp_unit", "s3d_imp_unit"),
                    ("_imp_mesh", "s3d_imp_mesh"),
                    ("_imp_feeds", "s3d_imp_feeds"),
                ):
                    lbl = QLabel(self.T(tk))
                    val = QLabel("—")
                    val.setObjectName("MutedLabel")
                    val.setWordWrap(True)
                    self.surface_param_form.addRow(lbl, val)
                    self._surface_param_labels[key] = lbl
                    self._imp_value_labels[key] = val
                btn_re = QPushButton(self.T("s3d_imp_reimport"))
                btn_re.setObjectName("ToolButton")
                btn_re.setFixedHeight(28)
                btn_re.clicked.connect(lambda _=False: self.import_cad_mesh_dialog())
                self._imp_reimport_btn = btn_re
                self.surface_param_form.addRow("", btn_re)
                return

            if template == "hex_patch_aesa":
                aesa_combos: list[tuple[str, str, list[tuple[str, int]]]] = [
                    (
                        "lattice_mode",
                        "s3d_p_lattice_mode",
                        [("s3d_lat_hex", 0), ("s3d_lat_rect", 1), ("s3d_lat_circ", 2)],
                    ),
                    (
                        "element_mode",
                        "s3d_p_element_mode",
                        [("s3d_el_dual", 0), ("s3d_el_trunc", 1), ("s3d_el_stacked", 2)],
                    ),
                    (
                        "taper_mode",
                        "s3d_p_taper_mode",
                        [
                            ("s3d_tap_uniform", 0),
                            ("s3d_tap_taylor", 1),
                            ("s3d_tap_cheb", 2),
                            ("s3d_tap_cosine", 3),
                        ],
                    ),
                    (
                        "port_mode",
                        "s3d_p_port_mode",
                        [("s3d_pm_single", 0), ("s3d_pm_multi", 1)],
                    ),
                ]
                for key, lbl_key, opts in aesa_combos:
                    lbl = QLabel(self.T(lbl_key))
                    cb = CleanComboBox()
                    cb.setObjectName("CompactCombo")
                    cb.setMinimumWidth(160)
                    cb.setMaximumWidth(230)
                    for tk, val in opts:
                        cb.addItem(self.T(tk), int(val))
                    cb.currentIndexChanged.connect(
                        lambda _i: self._on_surface_param_committed()
                    )
                    disable_wheel_scroll(cb)
                    self.surface_param_form.addRow(lbl, cb)
                    self._surface_param_combos[key] = (cb, opts)
                    self._surface_param_labels[key] = lbl

            specs = SURFACE_PARAM_SPECS.get(template, [])
            for key, lbl_key, uk, lo_d, hi_d, dec, step_d, _fn in specs:
                lbl = QLabel(self.T(lbl_key))
                sp = QDoubleSpinBox()
                sp.setLocale(QLocale.c())
                sp.setRange(float(lo_d), float(hi_d))
                sp.setDecimals(0 if uk == "int" else int(dec))
                sp.setSingleStep(float(step_d))
                sp.setMinimumWidth(120)
                sp.setMaximumWidth(180)
                if uk == "int":
                    sp.valueChanged.connect(
                        lambda _v: self._on_surface_param_committed()
                    )
                else:
                    sp.editingFinished.connect(self._on_surface_param_committed)
                disable_wheel_scroll(sp)
                self.surface_param_form.addRow(lbl, sp)
                self._surface_param_spins[key] = sp
                self._surface_param_labels[key] = lbl

        def _update_aesa_footprint_banner(self) -> None:
            if not hasattr(self, "aesa_bar"):
                return
            if (
                not self._is_surface_doc()
                or self.doc is None
                or self.doc.primary_surface is None
                or self.doc.primary_surface.template != "hex_patch_aesa"
            ):
                self.aesa_bar.setVisible(False)
                return
            from ..analysis.array_taper import (
                AESA_ELEMENT_TYPES,
                AESA_LATTICES,
                estimate_aesa_footprint,
            )
            from ..formulation.rwg_meshes import default_surface_params

            spec = self.doc.primary_surface
            freq_hz = self._active_freq_hz()
            merged = {**default_surface_params(spec.template, freq_hz), **spec.params}
            lat_idx = max(0, min(len(AESA_LATTICES) - 1, int(round(merged.get("lattice_mode", 0)))))
            el_idx = max(
                0,
                min(len(AESA_ELEMENT_TYPES) - 1, int(round(merged.get("element_mode", 0)))),
            )
            pitch_m = float(merged.get("pitch_m", 0.012))
            scan_th = float(merged.get("steer_theta_deg", 0.0))
            fp = estimate_aesa_footprint(
                lattice=AESA_LATTICES[lat_idx],
                rings=max(1, min(12, int(round(merged.get("n_rings", 2))))),
                pitch_m=pitch_m,
                freq_hz=freq_hz,
                scan_theta_deg=scan_th,
                mesh_subdiv=max(1, min(4, int(round(merged.get("mesh_subdiv", 2))))),
                element_type=AESA_ELEMENT_TYPES[el_idx],
            )
            txt = self.T("s3d_aesa_footprint").format(
                n_el=int(fp["n_elements"]),
                edges=int(fp["est_rwg_edges"]),
                ram=float(fp["est_ram_mb"]),
            )
            if fp["grating_lobe_warning"]:
                warn = self.T("s3d_aesa_grating_warn").format(
                    pitch=pitch_m * 1e3,
                    limit=float(fp["grating_lobe_limit_m"]) * 1e3,
                    scan=scan_th,
                )
                txt = f"{txt}\n{warn}"
                self.aesa_footprint_lbl.setStyleSheet(
                    f"color: {self._pal.get('warn_fg', '#FFD60A')};"
                )
            else:
                self.aesa_footprint_lbl.setStyleSheet("")
            self.aesa_footprint_lbl.setText(txt)
            self.aesa_bar.setVisible(True)

        def export_aesa_to_multiport(self) -> bool:
            """Switch active Custom AESA to per-element multi-port mode and open Multi-Port tab."""
            if (
                not self._is_surface_doc()
                or self.doc is None
                or self.doc.primary_surface is None
                or self.doc.primary_surface.template != "hex_patch_aesa"
            ):
                return False
            spec = self.doc.primary_surface
            if int(round(float(spec.params.get("port_mode", 0.0)))) != 1:
                ok = self.set_surface_param("port_mode", 1.0, auto_solve=False)
                if not ok:
                    return False
            if hasattr(self, "tabs_out") and hasattr(self, "multiport_tab"):
                self.tabs_out.setCurrentWidget(self.multiport_tab)
            self._refresh_multiport_tab()
            return True

        def _populate_surface_panel(self) -> None:
            from ..formulation.rwg_meshes import (
                SURFACE_PARAM_SPECS,
                build_surface_mesh_from_spec,
                default_surface_params,
            )

            if not self._is_surface_doc() or self.doc is None:
                return
            spec = self.doc.primary_surface
            if spec is None:
                return
            self._populating_surface_panel = True
            try:
                if self._surface_tpl_active != spec.template:
                    self._rebuild_surface_param_rows(spec.template)
                if hasattr(self, "surface_defaults_btn"):
                    self.surface_defaults_btn.setVisible(
                        spec.template != "imported_mesh"
                    )
                if spec.template == "imported_mesh":
                    vals = getattr(self, "_imp_value_labels", {})
                    if "_imp_fmt" in vals:
                        vals["_imp_fmt"].setText(
                            str(spec.source_format or "stl").upper()
                        )
                    if "_imp_unit" in vals:
                        scale = float(spec.unit_scale_m or 1.0)
                        u_lbl = {
                            1e-3: "mm (1e-3 m)",
                            1e-2: "cm (1e-2 m)",
                            1.0: "m (1.0 m)",
                            0.0254: "in (0.0254 m)",
                        }.get(scale, f"{scale:g} m")
                        vals["_imp_unit"].setText(u_lbl)
                    if "_imp_mesh" in vals:
                        try:
                            v_arr, t_arr, e_list, _f, meta = (
                                build_surface_mesh_from_spec(
                                    spec, self.doc.meta.freq_hz
                                )
                            )
                            vals["_imp_mesh"].setText(
                                f"{len(t_arr):,} tris · {len(v_arr):,} verts · "
                                f"{len(e_list):,} RWG edges (~{meta.get('matrix_mb', 0.0):.2f} MB)"
                            )
                        except Exception as exc:  # noqa: BLE001
                            vals["_imp_mesh"].setText(str(exc))
                    if "_imp_feeds" in vals:
                        f_list = list(spec.feeds or [])
                        f_desc = ", ".join(
                            f"#{int(f['edge_idx'])} ({float(f.get('voltage_v', 1.0)):g}V∠"
                            f"{float(f.get('phase_deg', 0.0)):g}°)"
                            for f in f_list[:6]
                        )
                        if len(f_list) > 6:
                            f_desc += f" (+{len(f_list) - 6})"
                        vals["_imp_feeds"].setText(f_desc or "—")
                    self._update_aesa_footprint_banner()
                    return
                defaults = default_surface_params(
                    spec.template, self.doc.meta.freq_hz
                )
                merged = {**defaults, **spec.params}
                for key, (cb, _opts) in self._surface_param_combos.items():
                    cur_v = int(round(float(merged.get(key, 0.0))))
                    if (
                        key == "taper_mode"
                        and "taper_mode" not in spec.params
                        and cur_v == 0
                        and float(merged.get("taylor_sll_db", 0.0)) > 0.0
                    ):
                        cur_v = 1
                    idx = cb.findData(cur_v)
                    cb.blockSignals(True)
                    cb.setCurrentIndex(idx if idx >= 0 else 0)
                    cb.blockSignals(False)
                for key, _lk, unit_kind, _lo, _hi, _dec, _st, _fn in (
                    SURFACE_PARAM_SPECS.get(spec.template, [])
                ):
                    sp = self._surface_param_spins.get(key)
                    if sp is None:
                        continue
                    si_val = float(merged[key])
                    if unit_kind == "mm":
                        disp_val = si_val * 1e3
                    elif unit_kind == "int":
                        disp_val = float(int(round(si_val)))
                    else:
                        disp_val = si_val
                    sp.blockSignals(True)
                    sp.setValue(disp_val)
                    sp.blockSignals(False)
                self._populate_substrate_bar()
                self._update_aesa_footprint_banner()
            finally:
                self._populating_surface_panel = False

        def _refill_substrate_combo(self) -> None:
            from ..formulation.materials import list_materials

            if not hasattr(self, "sub_mat_combo"):
                return
            cur = str(self.sub_mat_combo.currentData() or "air")
            self.sub_mat_combo.blockSignals(True)
            self.sub_mat_combo.clear()
            for mat in list_materials():
                self.sub_mat_combo.addItem(mat.label(self.lang), mat.key)
            self.sub_mat_combo.addItem(self.T("s3d_sub_custom"), "custom")
            idx = self.sub_mat_combo.findData(cur)
            self.sub_mat_combo.setCurrentIndex(idx if idx >= 0 else 0)
            self.sub_mat_combo.blockSignals(False)

        def _layer_material_key(
            self,
            sub: Any,
            layer_idx: int,
        ) -> tuple[str, Any]:
            from ..formulation.materials import find_material

            if sub is None or not sub.layers:
                return "air", None
            idx = max(0, min(int(layer_idx), len(sub.layers) - 1))
            layer = sub.layers[idx]
            lname = str(layer.get("name", "") or "").strip()
            eps_l = float(layer.get("eps_r", 1.0))
            td_l = float(layer.get("tan_delta", 0.0))
            if lname:
                m_l = find_material(lname)
                if (
                    m_l is not None
                    and abs(eps_l - m_l.eps_r) <= 1e-4
                    and abs(td_l - m_l.tan_delta) <= 1e-5
                ):
                    return m_l.key, m_l
            if idx == 0 and sub.material:
                m0 = find_material(sub.material)
                if (
                    m0 is not None
                    and abs(eps_l - m0.eps_r) <= 1e-4
                    and abs(td_l - m0.tan_delta) <= 1e-5
                ):
                    return m0.key, m0
            if abs(eps_l - 1.0) <= 1e-6 and abs(td_l) <= 1e-6:
                m_air = find_material("air")
                return "air", m_air
            return "custom", None

        def _populate_substrate_bar(self) -> None:
            if not hasattr(self, "substrate_bar") or self.doc is None:
                return
            spec = self.doc.primary_surface
            if spec is None:
                self.substrate_bar.setVisible(False)
                return
            from ..analysis.trust import _PLANAR_PATCH_TEMPLATES

            show_sub = (
                spec.substrate is not None
                or spec.template in _PLANAR_PATCH_TEMPLATES
                or spec.template == "dielectric_dra"
            )
            self.substrate_bar.setVisible(show_sub)
            if not show_sub:
                return
            sub = spec.substrate
            is_air = sub is None
            n_layers = len(sub.layers) if (sub is not None and sub.layers) else 0
            if n_layers == 0:
                self._sub_active_layer_idx = 0
            else:
                self._sub_active_layer_idx = max(
                    0, min(int(getattr(self, "_sub_active_layer_idx", 0)), n_layers - 1)
                )
            li = self._sub_active_layer_idx

            # Row 0: Multi-layer stackup pills (shown for all active 2.5D substrates)
            if hasattr(self, "sub_stack_row"):
                for btn in self._sub_layer_pills:
                    btn.setParent(None)
                    btn.deleteLater()
                self._sub_layer_pills.clear()
                show_stack = (not is_air) and spec.template != "dielectric_dra"
                self.sub_stack_row.setVisible(show_stack)
                if show_stack and sub is not None:
                    for idx_l, ld in enumerate(sub.layers):
                        mk_l, m_obj = self._layer_material_key(sub, idx_l)
                        h_mm_l = float(ld.get("thickness_m", 0.0)) * 1000.0
                        eps_l = float(ld.get("eps_r", 1.0))
                        td_l = float(ld.get("tan_delta", 0.0))
                        full_name = (
                            m_obj.label(self.lang)
                            if m_obj is not None
                            else f"Custom (εr={eps_l:g})"
                        )
                        pill = QPushButton(f"L{idx_l + 1} · {h_mm_l:g}")
                        pill.setObjectName("SegBtn")
                        pill.setCheckable(True)
                        pill.setChecked(idx_l == li)
                        pill.setFixedHeight(24)
                        pill.setStyleSheet("padding: 0px 6px;")
                        pill.setToolTip(
                            f"L{idx_l + 1}: {full_name} · "
                            f"εr={eps_l:g}, tan δ={td_l:g}, h={h_mm_l:g} mm"
                        )
                        pill.clicked.connect(
                            lambda _chk=False, k_i=idx_l: self._on_substrate_select_layer(k_i)
                        )
                        self._sub_layer_pills_lay.addWidget(pill)
                        self._sub_layer_pills.append(pill)
                    multi = n_layers >= 2
                    self.sub_layer_h_lbl.setVisible(multi)
                    self.sub_layer_h_spin.setVisible(multi)
                    self.btn_sub_del_layer.setVisible(multi)
                    if multi:
                        cur_lh = float(sub.layers[li].get("thickness_m", 0.001)) * 1000.0
                        self.sub_layer_h_spin.blockSignals(True)
                        self.sub_layer_h_spin.setValue(cur_lh)
                        self.sub_layer_h_spin.blockSignals(False)

            if is_air or sub is None:
                mat_key, mat_resolved = "air", None
                eps_v, td_v = 1.0, 0.0
            else:
                mat_key, mat_resolved = self._layer_material_key(sub, li)
                eps_v = float(sub.layers[li]["eps_r"])
                td_v = float(sub.layers[li].get("tan_delta", 0.0))

            self.sub_mat_combo.blockSignals(True)
            idx = self.sub_mat_combo.findData(mat_key)
            if idx < 0:
                idx = self.sub_mat_combo.findData("custom")
            self.sub_mat_combo.setCurrentIndex(idx if idx >= 0 else 0)
            self.sub_mat_combo.blockSignals(False)

            self.sub_eps_spin.blockSignals(True)
            self.sub_eps_spin.setValue(eps_v)
            self.sub_eps_spin.setEnabled(not is_air)
            self.sub_eps_spin.blockSignals(False)
            self.sub_tand_spin.blockSignals(True)
            self.sub_tand_spin.setValue(td_v)
            self.sub_tand_spin.setEnabled(not is_air)
            self.sub_tand_spin.blockSignals(False)

            # Populate commercial standard thickness quick-pick chips + max-freq badge
            if hasattr(self, "sub_thick_row"):
                for btn in self._sub_thick_chips:
                    btn.setParent(None)
                    btn.deleteLater()
                self._sub_thick_chips.clear()
                std_hs = (
                    tuple(mat_resolved.standard_thicknesses_mm)
                    if (
                        mat_resolved is not None
                        and not is_air
                        and spec.template != "dielectric_dra"
                    )
                    else ()
                )
                if std_hs:
                    cur_h_mm = (
                        float(sub.layers[li].get("thickness_m", 0.0)) * 1000.0
                        if (sub is not None and sub.layers)
                        else float(spec.params.get("height_m", 0.0)) * 1000.0
                    )
                    for th_mm in std_hs:
                        btn = QPushButton(f"{th_mm:g}")
                        btn.setObjectName("SegBtn")
                        btn.setCheckable(True)
                        btn.setChecked(abs(cur_h_mm - float(th_mm)) <= 0.015)
                        btn.setFixedHeight(22)
                        btn.setProperty("thickness_mm", float(th_mm))
                        btn.clicked.connect(
                            lambda _chk=False, v=float(th_mm): (
                                self._on_substrate_thickness_chip(v)
                            )
                        )
                        self._sub_thick_chips_lay.addWidget(btn)
                        self._sub_thick_chips.append(btn)
                    self.sub_maxf_lbl.setText(
                        self.T("s3d_sub_max_f").format(f=mat_resolved.max_freq_ghz)
                    )
                    self.sub_thick_row.setVisible(True)
                else:
                    self.sub_maxf_lbl.setText("")
                    self.sub_thick_row.setVisible(False)

        def _on_substrate_select_layer(self, layer_idx: int) -> None:
            self._sub_active_layer_idx = max(0, int(layer_idx))
            self._populate_substrate_bar()

        def _on_substrate_add_layer(self) -> None:
            if self._populating_surface_panel or not self._is_surface_doc():
                return
            assert self.doc is not None
            spec = self.doc.primary_surface
            if spec is None or spec.substrate is None or spec.template == "dielectric_dra":
                return
            dd = self.doc.to_dict()
            for ant in dd["antennas"]:
                if ant.get("surface") is not None and isinstance(
                    ant["surface"].get("substrate"), dict
                ):
                    sub_d = ant["surface"]["substrate"]
                    layers_l = list(sub_d.get("layers") or [])
                    if len(layers_l) == 1:
                        # Default 2nd layer: ABS radome superstrate (1.5 mm)
                        layers_l.append(
                            {
                                "name": "abs_radome",
                                "thickness_m": 0.0015,
                                "eps_r": 2.75,
                                "tan_delta": 0.008,
                                "mu_r": 1.0,
                            }
                        )
                    elif len(layers_l) == 2 and float(layers_l[-1].get("eps_r", 1.0)) <= 1.2:
                        # Spacer -> add upper Rogers RT/duroid 5880 PCB layer
                        layers_l.append(
                            {
                                "name": "rogers_rt5880",
                                "thickness_m": 0.000508,
                                "eps_r": 2.2,
                                "tan_delta": 0.0009,
                                "mu_r": 1.0,
                            }
                        )
                    else:
                        layers_l.append(
                            {
                                "name": "air",
                                "thickness_m": 0.0016,
                                "eps_r": 1.0,
                                "tan_delta": 0.0,
                                "mu_r": 1.0,
                            }
                        )
                    sub_d["layers"] = layers_l
                    self._sub_active_layer_idx = len(layers_l) - 1
                    break
            self.apply_candidate(dd, "substrate add dielectric layer")

        def _on_substrate_del_layer(self) -> None:
            if self._populating_surface_panel or not self._is_surface_doc():
                return
            assert self.doc is not None
            spec = self.doc.primary_surface
            if spec is None or spec.substrate is None or len(spec.substrate.layers) <= 1:
                return
            dd = self.doc.to_dict()
            li = max(0, min(self._sub_active_layer_idx, len(spec.substrate.layers) - 1))
            for ant in dd["antennas"]:
                if ant.get("surface") is not None and isinstance(
                    ant["surface"].get("substrate"), dict
                ):
                    sub_d = ant["surface"]["substrate"]
                    layers_l = list(sub_d.get("layers") or [])
                    if len(layers_l) > 1:
                        layers_l.pop(li)
                        sub_d["layers"] = layers_l
                        self._sub_active_layer_idx = max(0, min(li, len(layers_l) - 1))
                    break
            self.apply_candidate(dd, f"substrate remove layer L{li + 1}")

        def _on_substrate_layer_h_committed(self) -> None:
            if self._populating_surface_panel or not self._is_surface_doc():
                return
            assert self.doc is not None
            spec = self.doc.primary_surface
            if spec is None or spec.substrate is None or not spec.substrate.layers:
                return
            li = max(0, min(self._sub_active_layer_idx, len(spec.substrate.layers) - 1))
            new_h_mm = float(self.sub_layer_h_spin.value())
            cur_h_mm = float(spec.substrate.layers[li].get("thickness_m", 0.0)) * 1000.0
            if abs(new_h_mm - cur_h_mm) <= 1e-6:
                return
            mk, _ = self._layer_material_key(spec.substrate, li)
            eps_v = float(spec.substrate.layers[li]["eps_r"])
            td_v = float(spec.substrate.layers[li].get("tan_delta", 0.0))
            self._apply_surface_substrate(
                mk, eps_v, td_v, thickness_mm=new_h_mm, layer_idx=li
            )

        def _apply_surface_substrate(
            self,
            mat_key: str,
            eps_r: float,
            tan_delta: float,
            *,
            thickness_mm: float | None = None,
            layer_idx: int | None = None,
        ) -> None:
            if self.doc is None or not self._is_surface_doc():
                return
            spec = self.doc.primary_surface
            if spec is None:
                return
            dd = self.doc.to_dict()
            for ant in dd["antennas"]:
                if ant.get("surface") is not None:
                    cur_sub = ant["surface"].get("substrate")
                    cur_layers = (
                        list(cur_sub.get("layers") or [])
                        if isinstance(cur_sub, dict)
                        else []
                    )
                    li = (
                        0
                        if not cur_layers
                        else max(
                            0,
                            min(
                                int(
                                    self._sub_active_layer_idx
                                    if layer_idx is None
                                    else layer_idx
                                ),
                                len(cur_layers) - 1,
                            ),
                        )
                    )
                    if (
                        mat_key == "air"
                        and spec.template != "dielectric_dra"
                        and len(cur_layers) <= 1
                    ):
                        ant["surface"].pop("substrate", None)
                        self._sub_active_layer_idx = 0
                    else:
                        sub_model = (
                            "pmchwt_3d"
                            if spec.template == "dielectric_dra"
                            else "multilayer_25d"
                        )
                        if (
                            thickness_mm is not None
                            and spec.template != "dielectric_dra"
                        ):
                            h_m = round(max(float(thickness_mm), 0.05) * 1.0e-3, 9)
                        elif cur_layers:
                            h_m = float(cur_layers[li].get("thickness_m", 0.001575))
                        else:
                            h_m = float(
                                spec.params.get(
                                    "dra_height_m",
                                    spec.params.get("height_m", 0.001575),
                                )
                            )

                        # Sync mesh height params when editing L1 or L2 spacer
                        if thickness_mm is not None and spec.template != "dielectric_dra":
                            p_s = dict(ant["surface"].get("params") or {})
                            if li == 0 and (
                                "height_m" in p_s
                                or spec.template
                                in (
                                    "patch_inset_substrate",
                                    "patch_stacked_substrate",
                                    "patch_ground",
                                    "patch_eshaped",
                                    "patch_truncated_cp",
                                    "patch_seq_rot_array",
                                    "sotm_phased_array",
                                    "hex_patch_aesa",
                                )
                            ):
                                p_s["height_m"] = h_m
                                ant["surface"]["params"] = p_s
                            elif li == 0 and spec.template == "stacked_patch_array":
                                old_h1 = float(p_s.get("h_lower_m", h_m))
                                old_h2 = float(p_s.get("h_upper_m", old_h1 + 0.0016))
                                dh_cur = max(1e-4, old_h2 - old_h1)
                                p_s["h_lower_m"] = h_m
                                p_s["h_upper_m"] = round(h_m + dh_cur, 9)
                                ant["surface"]["params"] = p_s
                            elif (
                                li == 1
                                and spec.template == "patch_stacked_substrate"
                                and "spacer_h_m" in p_s
                            ):
                                p_s["spacer_h_m"] = h_m
                                ant["surface"]["params"] = p_s
                            elif li == 1 and spec.template == "stacked_patch_array":
                                h1_cur = float(
                                    p_s.get(
                                        "h_lower_m",
                                        cur_layers[0].get("thickness_m", 0.000508),
                                    )
                                )
                                p_s["h_upper_m"] = round(h1_cur + h_m, 9)
                                ant["surface"]["params"] = p_s

                        new_layer: dict[str, Any] = {
                            "thickness_m": max(h_m, 5e-5),
                            "eps_r": max(1.0, float(eps_r)),
                            "tan_delta": max(0.0, float(tan_delta)),
                            "mu_r": 1.0,
                        }
                        if len(cur_layers) > 1 or li > 0:
                            if mat_key != "custom":
                                new_layer["name"] = str(mat_key)
                            cur_layers[li] = new_layer
                            top_mat = (
                                str(mat_key)
                                if li == 0
                                else str(cur_sub.get("material", "custom"))
                            )
                            ant["surface"]["substrate"] = {
                                "model": sub_model,
                                "material": top_mat,
                                "layers": cur_layers,
                            }
                        else:
                            ant["surface"]["substrate"] = {
                                "model": sub_model,
                                "material": str(mat_key),
                                "layers": [new_layer],
                            }
                        if sub_model == "multilayer_25d":
                            dd.setdefault("ground", {})["mode"] = "perfect"
                    break
            self.apply_candidate(
                dd,
                f"substrate {mat_key} (εr={eps_r:g}, tanδ={tan_delta:g})",
            )

        def _on_substrate_thickness_chip(self, th_mm: float) -> None:
            if self._populating_surface_panel or not self._is_surface_doc():
                return
            assert self.doc is not None
            spec = self.doc.primary_surface
            if spec is None or spec.substrate is None:
                return
            sub = spec.substrate
            li = max(0, min(self._sub_active_layer_idx, len(sub.layers) - 1))
            mat_key, _ = self._layer_material_key(sub, li)
            eps_v = float(sub.layers[li]["eps_r"])
            td_v = float(sub.layers[li].get("tan_delta", 0.0))
            self._apply_surface_substrate(
                mat_key, eps_v, td_v, thickness_mm=float(th_mm), layer_idx=li
            )

        def _on_substrate_material_changed(self, _idx: int = 0) -> None:
            if self._populating_surface_panel or not self._is_surface_doc():
                return
            from ..formulation.materials import find_material

            key = str(self.sub_mat_combo.currentData() or "air")
            li = int(getattr(self, "_sub_active_layer_idx", 0))
            if key == "air":
                self._apply_surface_substrate("air", 1.0, 0.0, layer_idx=li)
                return
            mat = find_material(key)
            if mat is not None:
                self._apply_surface_substrate(
                    mat.key,
                    mat.eps_r,
                    mat.tan_delta,
                    thickness_mm=float(mat.default_thickness_mm),
                    layer_idx=li,
                )
            else:
                eps_cur = max(1.0, float(self.sub_eps_spin.value()))
                if eps_cur <= 1.0:
                    eps_cur = 2.2
                td_cur = max(0.0, float(self.sub_tand_spin.value()))
                self._apply_surface_substrate("custom", eps_cur, td_cur, layer_idx=li)

        def _on_substrate_values_committed(self) -> None:
            if self._populating_surface_panel or not self._is_surface_doc():
                return
            assert self.doc is not None
            spec = self.doc.primary_surface
            if spec is None or spec.substrate is None:
                return
            li = max(0, min(self._sub_active_layer_idx, len(spec.substrate.layers) - 1))
            eps_v = float(self.sub_eps_spin.value())
            td_v = float(self.sub_tand_spin.value())
            cur_eps = float(spec.substrate.layers[li]["eps_r"])
            cur_td = float(spec.substrate.layers[li].get("tan_delta", 0.0))
            if abs(eps_v - cur_eps) <= 1e-6 and abs(td_v - cur_td) <= 1e-7:
                return
            self._apply_surface_substrate("custom", eps_v, td_v, layer_idx=li)

        def _read_surface_panel_params(self) -> dict[str, float]:
            from ..formulation.rwg_meshes import SURFACE_PARAM_SPECS

            out: dict[str, float] = {}
            existing = (
                dict(self.doc.primary_surface.params)
                if (self.doc is not None and self.doc.primary_surface is not None)
                else {}
            )
            for key, (cb, _opts) in self._surface_param_combos.items():
                v = float(int(cb.currentData() or 0))
                if v != 0.0 or key in existing:
                    out[key] = v
            for key, _lk, unit_kind, _lo, _hi, dec, _st, _fn in (
                SURFACE_PARAM_SPECS.get(self._surface_tpl_active, [])
            ):
                sp = self._surface_param_spins.get(key)
                if sp is None:
                    continue
                v = float(sp.value())
                if unit_kind == "mm":
                    out[key] = round(v * 1e-3, dec + 3)
                elif unit_kind == "int":
                    out[key] = float(int(round(v)))
                else:
                    out[key] = round(v, dec)
            return out

        def _on_surface_param_committed(self) -> None:
            if self._populating_surface_panel or not self._is_surface_doc():
                return
            assert self.doc is not None
            spec = self.doc.primary_surface
            if spec is None:
                return
            new_params = self._read_surface_panel_params()
            if all(
                abs(new_params.get(k, 0.0) - float(spec.params.get(k, 0.0)))
                <= 1e-11
                for k in new_params
            ):
                return
            dd = self.doc.to_dict()
            for ant in dd["antennas"]:
                if ant.get("surface") is not None:
                    ant["surface"]["params"] = new_params
                    sub_d = ant["surface"].get("substrate")
                    if (
                        isinstance(sub_d, dict)
                        and isinstance(sub_d.get("layers"), list)
                        and len(sub_d["layers"]) >= 1
                    ):
                        h_new = new_params.get(
                            "dra_height_m",
                            new_params.get("h_lower_m", new_params.get("height_m")),
                        )
                        if h_new is not None and float(h_new) > 0.0:
                            sub_d["layers"][0]["thickness_m"] = float(h_new)
                        if (
                            spec.template == "patch_stacked_substrate"
                            and len(sub_d["layers"]) >= 2
                        ):
                            dh_new = new_params.get("spacer_h_m")
                            if dh_new is not None and float(dh_new) > 0.0:
                                sub_d["layers"][1]["thickness_m"] = float(dh_new)
                        elif (
                            spec.template == "stacked_patch_array"
                            and len(sub_d["layers"]) >= 2
                        ):
                            h1_v = new_params.get("h_lower_m")
                            h2_v = new_params.get("h_upper_m")
                            if (
                                h1_v is not None
                                and h2_v is not None
                                and float(h2_v) > float(h1_v) + 1e-5
                            ):
                                sub_d["layers"][1]["thickness_m"] = round(
                                    float(h2_v) - float(h1_v), 9
                                )
                    break
            self.apply_candidate(
                dd, f"3d surface parameters ({spec.template})"
            )

        def set_surface_param(
            self, key: str, si_value: float, *, auto_solve: bool = False
        ) -> bool:
            """Programmatic helper to update one SI parameter on an active 3D surface."""
            if not self._is_surface_doc() or self.doc is None:
                self.log("error: active model is not a solid 3D surface")
                return False
            spec = self.doc.primary_surface
            assert spec is not None
            dd = self.doc.to_dict()
            for ant in dd["antennas"]:
                if ant.get("surface") is not None:
                    ant["surface"].setdefault("params", {})[str(key)] = float(
                        si_value
                    )
                    sub_d = ant["surface"].get("substrate")
                    if (
                        isinstance(sub_d, dict)
                        and isinstance(sub_d.get("layers"), list)
                        and len(sub_d["layers"]) >= 1
                    ):
                        if str(key) in ("height_m", "dra_height_m") and float(si_value) > 0.0:
                            sub_d["layers"][0]["thickness_m"] = float(si_value)
                        elif (
                            str(key) == "spacer_h_m"
                            and spec.template == "patch_stacked_substrate"
                            and len(sub_d["layers"]) >= 2
                            and float(si_value) > 0.0
                        ):
                            sub_d["layers"][1]["thickness_m"] = float(si_value)
                    break
            ok = self.apply_candidate(
                dd, f"3d surface {key}={si_value:g} ({spec.template})"
            )
            if ok and auto_solve:
                self.analyze_all(preserve_view=True)
            return ok

        def reset_surface_defaults(self, *, auto_solve: bool = False) -> bool:
            """Reset active 3D surface dimensions to resonant λ defaults."""
            from ..formulation.rwg_meshes import default_surface_params

            if not self._is_surface_doc() or self.doc is None:
                return False
            spec = self.doc.primary_surface
            assert spec is not None
            if spec.template == "imported_mesh":
                return False
            freq_hz = self._active_freq_hz()
            dd = self.doc.to_dict()
            dd["meta"]["freq_hz"] = float(freq_hz)
            for ant in dd["antennas"]:
                if ant.get("surface") is not None:
                    new_p = default_surface_params(spec.template, freq_hz)
                    old_sub = ant["surface"].get("substrate")
                    new_surf: dict[str, Any] = {
                        "template": spec.template,
                        "params": new_p,
                    }
                    if isinstance(old_sub, dict):
                        sub_copy = copy.deepcopy(old_sub)
                        if (
                            isinstance(sub_copy.get("layers"), list)
                            and len(sub_copy["layers"]) == 1
                        ):
                            h_def = new_p.get(
                                "dra_height_m", new_p.get("height_m")
                            )
                            if h_def is not None and float(h_def) > 0.0:
                                sub_copy["layers"][0]["thickness_m"] = float(
                                    h_def
                                )
                        new_surf["substrate"] = sub_copy
                    ant["surface"] = new_surf
                    break
            ok = self.apply_candidate(
                dd, f"3d surface λ defaults ({spec.template})"
            )
            if ok and auto_solve:
                self.analyze_all(preserve_view=True)
            return ok

        def open_add_element(
            self,
            *,
            initial_kind: str | None = None,
            initial_action: str | None = None,
        ):
            """Open the unified Add / Build Antenna Element wizard."""
            from .element_dialog import AddElementDialog

            kind = (
                initial_kind
                if initial_kind is not None
                else (getattr(self, "_last_element_kind", None) or "simple")
            )
            dlg = AddElementDialog(
                self,
                lang=self.lang,
                palette=self._pal,
                initial_kind=kind,
                initial_action=initial_action,
            )
            dlg.show()
            self._add_el_dlg = dlg
            return dlg

        def _wire_id_for_row(self, row: int) -> int | None:
            if row < 0 or row >= self.wire_table.rowCount():
                return None
            it = self.wire_table.item(row, 0)
            if it is None:
                return None
            try:
                return int(it.text())
            except ValueError:
                return None

        def _on_wire_cell_clicked(self, row: int, col: int) -> None:
            mods = QApplication.keyboardModifiers()
            multi_mod = (
                Qt.KeyboardModifier.ShiftModifier
                | Qt.KeyboardModifier.ControlModifier
                | Qt.KeyboardModifier.MetaModifier
            )
            if bool(mods & multi_mod) or len(
                    self.wire_table.selectedIndexes()) > 1:
                self._wire_click_edit_timer.stop()
                self._pending_wire_edit_cell = None
                return
            it = self.wire_table.item(row, col)
            if it is not None and bool(it.flags() & Qt.ItemFlag.ItemIsEditable):
                self._pending_wire_edit_cell = (row, col)
                self._wire_click_edit_timer.start(
                    int(self._wire_click_edit_delay_ms))
            else:
                self._wire_click_edit_timer.stop()
                self._pending_wire_edit_cell = None

        def _begin_pending_wire_cell_edit(self) -> None:
            cell = self._pending_wire_edit_cell
            self._pending_wire_edit_cell = None
            if cell is None:
                return
            if len(self.wire_table.selectedIndexes()) > 1:
                return
            if self.wire_table.state() == QAbstractItemView.State.EditingState:
                return
            dlg = getattr(self, "_wire_editor_dlg", None)
            if dlg is not None and dlg.isVisible():
                return
            row, col = cell
            if (self.wire_table.currentRow() != row
                    or self.wire_table.currentColumn() != col):
                return
            it = self.wire_table.item(row, col)
            if it is not None and bool(it.flags() & Qt.ItemFlag.ItemIsEditable):
                self.wire_table.editItem(it)

        def _close_inline_editor(self, table: QTableWidget) -> None:
            if table.state() != QAbstractItemView.State.EditingState:
                return
            fw = QApplication.focusWidget()
            if fw is not None and table.isAncestorOf(fw):
                table.commitData(fw)
                table.closeEditor(
                    fw, QAbstractItemDelegate.EndEditHint.NoHint)
                return
            for child in table.viewport().findChildren(QLineEdit):
                if child.isVisible():
                    table.commitData(child)
                    table.closeEditor(
                        child, QAbstractItemDelegate.EndEditHint.NoHint)
                    return

        def _close_wire_inline_editor(self) -> None:
            self._close_inline_editor(self.wire_table)

        def _restore_synced_banner_if_unchanged(self) -> None:
            if self.doc is None or self._banner_state != "pending":
                return
            payload = getattr(self, "_last_solve_payload", None)
            if not payload:
                return
            from ..model.hashing import document_model_hash

            cur_h = document_model_hash(self.doc)
            sol_h = str(payload.get("model_hash", "")).removeprefix("sha256:")
            if sol_h == cur_h:
                self._set_banner(
                    "synced_all" if self._last_3d_raw is not None else "synced"
                )

        def _wire_table_differs_from_doc(self) -> bool:
            if self.doc is None:
                return False
            wires = [w for a in self.doc.antennas for w in a.wires]
            if self.wire_table.rowCount() != len(wires):
                return True
            for i, w in enumerate(wires):
                expected_f = (
                    w.p1.x, w.p1.y, w.p1.z,
                    w.p2.x, w.p2.y, w.p2.z,
                    w.radius_mm,
                )
                for col, orig in enumerate(expected_f, start=1):
                    item = self.wire_table.item(i, col)
                    txt = item.text().strip() if item is not None else ""
                    if not txt:
                        continue
                    disp = f"{orig:g}"
                    if txt == disp:
                        continue
                    try:
                        val = float(txt)
                    except ValueError:
                        return True
                    if not np.isfinite(val):
                        return True
                    if (abs(val - orig) > 1e-12
                            and abs(val - float(disp)) > 1e-12):
                        return True
                s_item = self.wire_table.item(i, 8)
                s_txt = s_item.text().strip() if s_item is not None else ""
                if s_txt and s_txt != str(int(w.seg)):
                    try:
                        if int(s_txt) != int(w.seg):
                            return True
                    except ValueError:
                        return True
            return False

        def _wire_table_has_blank_editable_cell(self) -> bool:
            for r in range(self.wire_table.rowCount()):
                for c in range(1, 9):
                    it = self.wire_table.item(r, c)
                    if it is None or not it.text().strip():
                        return True
            return False

        def _on_wire_inline_editor_closed(self, _editor, hint) -> None:
            if self._populating_tables or self._committing_wire_table:
                return
            if hint == QAbstractItemDelegate.EndEditHint.RevertModelCache:
                return
            self._wire_inline_close_hint = hint
            QTimer.singleShot(0, self._commit_wire_table_if_changed)

        def _commit_wire_table_if_changed(
            self, *, auto_solve: bool = False
        ) -> bool:
            if self._populating_tables or self._committing_wire_table:
                return False
            if self.doc is None:
                return False
            hint = self._wire_inline_close_hint
            self._wire_inline_close_hint = None
            cur_row = self.wire_table.currentRow()
            cur_col = self.wire_table.currentColumn()
            was_editing_next = (
                hint in (
                    QAbstractItemDelegate.EndEditHint.EditNextItem,
                    QAbstractItemDelegate.EndEditHint.EditPreviousItem,
                )
                and self.wire_table.state()
                == QAbstractItemView.State.EditingState
            )
            pending_cell = (
                self._pending_wire_edit_cell
                if self._wire_click_edit_timer.isActive()
                else None
            )
            if not self._wire_table_differs_from_doc():
                if self._wire_table_has_blank_editable_cell():
                    self._refresh_geometry_table()
                self._restore_synced_banner_if_unchanged()
                return False
            self._committing_wire_table = True
            try:
                if was_editing_next:
                    self._close_wire_inline_editor()
                ok = self._apply_geometry(auto_solve=auto_solve)
            finally:
                self._committing_wire_table = False
            if not ok:
                self._restore_synced_banner_if_unchanged()
                return False
            if (0 <= cur_row < self.wire_table.rowCount()
                    and 0 <= cur_col < self.wire_table.columnCount()):
                self.wire_table.blockSignals(True)
                self.wire_table.setCurrentCell(cur_row, cur_col)
                self.wire_table.blockSignals(False)
                if was_editing_next:
                    it = self.wire_table.item(cur_row, cur_col)
                    if it is not None and bool(
                            it.flags() & Qt.ItemFlag.ItemIsEditable):
                        self.wire_table.editItem(it)
            if pending_cell is not None:
                pr, pc = pending_cell
                if (0 <= pr < self.wire_table.rowCount()
                        and 0 <= pc < self.wire_table.columnCount()):
                    it = self.wire_table.item(pr, pc)
                    if it is not None and bool(
                            it.flags() & Qt.ItemFlag.ItemIsEditable):
                        self._pending_wire_edit_cell = (pr, pc)
                        self._wire_click_edit_timer.start(
                            int(self._wire_click_edit_delay_ms))
            return True

        def _on_wire_cell_double_clicked(self, row: int, _col: int) -> None:
            self._wire_click_edit_timer.stop()
            self._pending_wire_edit_cell = None
            self._close_wire_inline_editor()
            self._commit_wire_table_if_changed(auto_solve=False)
            self.wire_table.setCurrentCell(row, 0)
            self.edit_selected_wire()

        def _on_wire_table_row_changed(
            self, row: int, _col: int, _prev_row: int, _prev_col: int
        ) -> None:
            if self._populating_tables:
                return
            wid = self._wire_id_for_row(row)
            if getattr(self, "viewport", None) is not None:
                self.viewport.set_selected_wire(wid)

        def select_wire_by_id(self, wire_id: int) -> int:
            """Auto-select the Geometry table row matching ``wire_id`` and
            highlight that wire on the 3D chart. Returns row index or -1."""
            for r in range(self.wire_table.rowCount()):
                if self._wire_id_for_row(r) == int(wire_id):
                    self.wire_table.blockSignals(True)
                    self.wire_table.setCurrentCell(r, 0)
                    self.wire_table.selectRow(r)
                    self.wire_table.blockSignals(False)
                    it = self.wire_table.item(r, 0)
                    if it is not None:
                        self.wire_table.scrollToItem(it)
                    if getattr(self, "viewport", None) is not None:
                        self.viewport.set_selected_wire(int(wire_id))
                    return r
            return -1

        def edit_wire_by_id(self, wire_id: int):
            """Select ``wire_id`` in the Geometry table and open the Hybrid
            2D/3D wire editor for it."""
            row = self.select_wire_by_id(wire_id)
            if row < 0:
                self.log(f"error: wire #{wire_id} not found")
                return None
            return self.edit_selected_wire()

        def auto_connect_wires(self, tolerance_m: float = 0.05) -> int:
            """Snap disconnected wire endpoints within tolerance to exact-XYZ
            junctions through the guarded undoable commit path."""
            from ..model.elements import auto_connect_endpoints

            if self.doc is None:
                self.log("error: no project loaded")
                return 0
            new_dd, n_snap = auto_connect_endpoints(
                self.doc.to_dict(), tolerance_m=tolerance_m)
            if n_snap == 0:
                self.log(f"auto-connect: no disconnected endpoints within "
                         f"{tolerance_m * 100:g} cm")
                return 0
            if self.apply_candidate(
                    new_dd,
                    f"auto-connected {n_snap} endpoint(s) (exact-XYZ)"):
                return n_snap
            return 0

        def _refresh_geom_summary(self) -> None:
            if not hasattr(self, "geom_summary_lbl"):
                return
            if self.doc is None:
                self.geom_summary_lbl.setText(self.T("geom_summary_empty"))
                if hasattr(self, "_geom_sum_card"):
                    self._geom_sum_card.sync_height()
                return
            if self._is_surface_doc():
                from ..formulation.rwg_meshes import build_surface_mesh_from_spec

                spec = self.doc.primary_surface
                assert spec is not None
                try:
                    verts, tris, edges, _feeds, _meta = (
                        build_surface_mesh_from_spec(spec, self.doc.meta.freq_hz)
                    )
                    span = verts.max(axis=0) - verts.min(axis=0)
                    nt, ne = len(tris), len(edges)
                except ValueError:
                    span = np.zeros(3)
                    nt = ne = 0
                if float(np.max(span)) < 0.5:
                    sz_s = (
                        f"{span[0] * 1e3:.1f}×{span[1] * 1e3:.1f}×"
                        f"{span[2] * 1e3:.1f} {'мм' if self.lang == 'ru' else 'mm'}"
                    )
                else:
                    sz_s = (
                        f"{span[0]:.2f}×{span[1]:.2f}×{span[2]:.2f} "
                        f"{'м' if self.lang == 'ru' else 'm'}"
                    )
                tpl_name = self.T(f"s3d_tpl_{spec.template}")
                if self.lang == "ru":
                    self.geom_summary_lbl.setText(
                        f"3D-поверхность: {tpl_name} · Треуг.: {nt} · "
                        f"Рёбер RWG: {ne} · Габариты: {sz_s}"
                    )
                else:
                    self.geom_summary_lbl.setText(
                        f"3D Surface: {tpl_name} · Triangles: {nt} · "
                        f"RWG edges: {ne} · Size: {sz_s}"
                    )
                if hasattr(self, "_geom_sum_card"):
                    self._geom_sum_card.sync_height()
                return
            from ..model.elements import antenna_physical_summary

            s = antenna_physical_summary(self.doc)
            bx, by, bz = s["bbox_m"]
            diam_s = (f"Ø {s['min_diam_mm']:g} mm"
                      if abs(s["max_diam_mm"] - s["min_diam_mm"]) < 1e-6
                      else f"Ø {s['min_diam_mm']:g}–{s['max_diam_mm']:g} mm")
            if self.lang == "ru":
                self.geom_summary_lbl.setText(
                    f"Проводов: {s['n_wires']} · Длина: {s['total_length_m']:.2f} м "
                    f"({s['total_length_lambda']:.2f} λ) · "
                    f"Габариты: {bx:.2f}×{by:.2f}×{bz:.2f} м · "
                    f"{diam_s.replace('mm', 'мм')} · Узлов: {s['n_junctions']}"
                )
            else:
                self.geom_summary_lbl.setText(
                    f"Wires: {s['n_wires']} · Total: {s['total_length_m']:.2f} m "
                    f"({s['total_length_lambda']:.2f} λ) · "
                    f"Size: {bx:.2f}×{by:.2f}×{bz:.2f} m · "
                    f"{diam_s} · Junctions: {s['n_junctions']}"
                )
            if hasattr(self, "_geom_sum_card"):
                self._geom_sum_card.sync_height()

        def _reg_ground_items(self) -> None:
            def fill() -> None:
                cur = str(self.gnd_kind_combo.currentData() or "free")
                self.gnd_kind_combo.blockSignals(True)
                self.gnd_kind_combo.clear()
                model = self.gnd_kind_combo.model()
                for row_idx, (code, key) in enumerate((
                    ("free", "gnd_free"),
                    ("perfect", "gnd_perfect"),
                    ("real", "gnd_real"),
                )):
                    self.gnd_kind_combo.addItem(self.T(key), code)
                    tip = self.T(f"gnd_tip_{code}")
                    if hasattr(model, "item"):
                        it = model.item(row_idx)
                        if it is not None:
                            it.setToolTip(tip)
                idx = self.gnd_kind_combo.findData(cur)
                self.gnd_kind_combo.setCurrentIndex(idx if idx >= 0 else 0)
                self.gnd_kind_combo.blockSignals(False)
                self._sync_ground_field_states()

            self._retranslators.append(fill)
            fill()

        def _reg_ground_soil_items(self) -> None:
            from ..model.ground_presets import GROUND_PRESETS

            def fill() -> None:
                cur = str(self.gnd_soil_combo.currentData() or "average")
                self.gnd_soil_combo.blockSignals(True)
                self.gnd_soil_combo.clear()
                model = self.gnd_soil_combo.model()
                for row_idx, preset in enumerate(GROUND_PRESETS):
                    self.gnd_soil_combo.addItem(
                        self.T(f"gnd_soil_{preset.key}"), preset.key
                    )
                    if hasattr(model, "item"):
                        it = model.item(row_idx)
                        if it is not None:
                            it.setToolTip(self.T(f"gnd_soil_hint_{preset.key}"))
                cust_idx = self.gnd_soil_combo.count()
                self.gnd_soil_combo.addItem(
                    self.T("gnd_soil_custom"), "custom"
                )
                if hasattr(model, "item"):
                    it = model.item(cust_idx)
                    if it is not None:
                        it.setToolTip(self.T("gnd_soil_hint_custom"))
                idx = self.gnd_soil_combo.findData(cur)
                self.gnd_soil_combo.setCurrentIndex(idx if idx >= 0 else 0)
                self.gnd_soil_combo.blockSignals(False)
                self._sync_ground_field_states()

            self._retranslators.append(fill)
            fill()

        def _on_geom_ground_soil_selected(self, _idx: int = 0) -> None:
            from ..model.ground_presets import get_ground_preset

            if self._refreshing_ground_bar or self.doc is None:
                return
            code = str(self.gnd_soil_combo.currentData() or "custom")
            preset = get_ground_preset(code)
            if preset is None:
                self._sync_ground_field_states()
                return
            self.gnd_eps_edit.blockSignals(True)
            self.gnd_eps_edit.setText(f"{preset.eps_r:g}")
            self.gnd_eps_edit.setCursorPosition(0)
            self.gnd_eps_edit.blockSignals(False)
            self.gnd_sigma_edit.blockSignals(True)
            self.gnd_sigma_edit.setText(f"{preset.sigma_ms_per_m:g}")
            self.gnd_sigma_edit.setCursorPosition(0)
            self.gnd_sigma_edit.blockSignals(False)
            self._sync_ground_field_states()
            ok = self.set_ground_and_altitude(
                "real",
                eps=preset.eps_r,
                sigma_ms_per_m=preset.sigma_ms_per_m,
                auto_lift=True,
                auto_solve=False,
            )
            if not ok:
                self._refresh_ground_bar()

        def set_ground_preset(
            self, key: str, *, auto_solve: bool = False
        ) -> bool:
            """Switch ground to ``'real'`` using a named ITU-R P.527 preset."""
            from ..model.ground_presets import get_ground_preset

            preset = get_ground_preset(key)
            if preset is None or self.doc is None:
                return False
            idx_r = self.gnd_kind_combo.findData("real")
            if idx_r >= 0:
                self.gnd_kind_combo.blockSignals(True)
                self.gnd_kind_combo.setCurrentIndex(idx_r)
                self.gnd_kind_combo.blockSignals(False)
            idx_s = self.gnd_soil_combo.findData(preset.key)
            if idx_s >= 0:
                self.gnd_soil_combo.blockSignals(True)
                self.gnd_soil_combo.setCurrentIndex(idx_s)
                self.gnd_soil_combo.blockSignals(False)
            return self.set_ground_and_altitude(
                "real",
                eps=preset.eps_r,
                sigma_ms_per_m=preset.sigma_ms_per_m,
                auto_lift=True,
                auto_solve=auto_solve,
            )

        def _reg_wire_mat_items(self) -> None:
            from ..formulation.conductor import WIRE_MATERIAL_ORDER

            def fill() -> None:
                cur = self.wire_mat_combo.currentData()
                if cur is None:
                    cur = "pec"
                self.wire_mat_combo.blockSignals(True)
                self.wire_mat_combo.clear()
                for key in WIRE_MATERIAL_ORDER:
                    self.wire_mat_combo.addItem(self.T(f"mat_{key}"), key)
                idx = self.wire_mat_combo.findData(cur)
                if idx >= 0:
                    self.wire_mat_combo.setCurrentIndex(idx)
                elif isinstance(cur, float):
                    self.wire_mat_combo.addItem(
                        self.T("mat_custom").format(sigma=cur), cur
                    )
                    self.wire_mat_combo.setCurrentIndex(
                        self.wire_mat_combo.count() - 1
                    )
                else:
                    self.wire_mat_combo.setCurrentIndex(0)
                self.wire_mat_combo.blockSignals(False)

            self._retranslators.append(fill)
            fill()

        def _refresh_wire_material(self) -> None:
            from ..formulation.conductor import (
                WIRE_MATERIAL_ORDER,
                material_key_for_conductivity,
            )

            cb = getattr(self, "wire_mat_combo", None)
            if cb is None:
                return
            if self.doc is None:
                cb.setEnabled(False)
                return
            cb.setEnabled(True)
            sigma = self.doc.setup.wire_conductivity_s_per_m
            key = material_key_for_conductivity(sigma)
            cb.blockSignals(True)
            try:
                # Trim any previously appended custom entry
                while cb.count() > len(WIRE_MATERIAL_ORDER):
                    cb.removeItem(cb.count() - 1)
                if key == "custom" and sigma is not None:
                    cb.addItem(
                        self.T("mat_custom").format(sigma=float(sigma)),
                        float(sigma),
                    )
                    cb.setCurrentIndex(cb.count() - 1)
                else:
                    idx = cb.findData(key)
                    cb.setCurrentIndex(idx if idx >= 0 else 0)
            finally:
                cb.blockSignals(False)

        def set_wire_material(
            self, material: str | float | None, *, auto_solve: bool = False
        ) -> bool:
            """Set conductor material (``'pec'|'copper'|'aluminum'|'brass'|'steel'``
            or conductivity in S/m) through the guarded undoable commit path."""
            from ..formulation.conductor import WIRE_MATERIALS

            if self.doc is None:
                self.log("error: no project loaded")
                return False
            if material is None or material == "pec":
                sigma: float | None = None
                label = "wire material -> PEC (lossless)"
            elif isinstance(material, str):
                if material not in WIRE_MATERIALS:
                    self.log(f"error: unknown wire material {material!r}")
                    return False
                sigma = WIRE_MATERIALS[material]
                label = (
                    f"wire material -> {material} ({sigma:.2e} S/m)"
                    if sigma is not None
                    else "wire material -> PEC (lossless)"
                )
            else:
                sigma = float(material)
                label = f"wire conductivity -> {sigma:.3g} S/m"
            cur = self.doc.setup.wire_conductivity_s_per_m
            if (cur is None and sigma is None) or (
                cur is not None
                and sigma is not None
                and abs(float(cur) - float(sigma)) <= 1e-6 * max(1.0, abs(sigma))
            ):
                return False
            dd = self.doc.to_dict()
            setup_d = dict(dd.get("setup", {}))
            if sigma is None:
                setup_d.pop("wire_conductivity_s_per_m", None)
            else:
                setup_d["wire_conductivity_s_per_m"] = float(sigma)
            dd["setup"] = setup_d
            ok = self.apply_candidate(dd, label)
            if ok and auto_solve:
                self.analyze_all(preserve_view=True)
            elif not ok:
                self._refresh_wire_material()
            return ok

        def _on_wire_mat_selected(self, _idx: int = 0) -> None:
            if self._refreshing_ground_bar or self.doc is None:
                return
            data = self.wire_mat_combo.currentData()
            self.set_wire_material(data, auto_solve=False)

        def _reg_orient_items(self, combo: CleanComboBox) -> None:
            def fill() -> None:
                cur = str(combo.currentData() or "parallel")
                combo.blockSignals(True)
                combo.clear()
                for code, key in (
                    ("parallel", "orient_parallel"),
                    ("perpendicular", "orient_perpendicular"),
                    ("slant_45", "orient_slant45"),
                    ("tilt_90", "orient_tilt90"),
                    ("roll_90", "orient_roll90"),
                    ("turn_90", "orient_turn90"),
                ):
                    combo.addItem(self.T(key), code)
                idx = combo.findData(cur)
                combo.setCurrentIndex(idx if idx >= 0 else 0)
                combo.blockSignals(False)

            self._retranslators.append(fill)
            fill()

        def _refresh_orient_controls(self) -> None:
            from ..model.elements import antenna_ground_orientation

            cb = getattr(self, "geom_orient_combo", None)
            if cb is None:
                return
            if self.doc is None:
                cb.setEnabled(False)
                cb.setToolTip("")
                return
            info = antenna_ground_orientation(self.doc)
            st = info["state"]
            ang = float(info["angle_deg"])
            pick = st if st in ("parallel", "perpendicular", "slant_45") else "slant_45"
            if self.lang == "ru":
                st_lbl = (
                    "параллельно" if st == "parallel"
                    else ("перпендикулярно" if st == "perpendicular" else "наклон")
                )
                tip = f"Ориентация относительно земли: {ang:.0f}° ({st_lbl})"
            else:
                st_lbl = (
                    "parallel" if st == "parallel"
                    else ("perpendicular" if st == "perpendicular" else "tilted")
                )
                tip = f"Orientation relative to ground: {ang:.0f}° ({st_lbl})"
            cb.setEnabled(True)
            idx = cb.findData(pick)
            cb.blockSignals(True)
            if idx >= 0:
                cb.setCurrentIndex(idx)
            cb.blockSignals(False)
            cb.setToolTip(tip)

        def set_antenna_orientation_action(
            self,
            orientation: str,
            *,
            auto_solve: bool = False,
        ) -> bool:
            """One-action orientation / rotation relative to z = 0 ground
            through the shared guard + undo chain."""
            from ..model.elements import (
                antenna_ground_orientation,
                set_antenna_orientation,
            )

            if self.doc is None:
                self.log("error: no project loaded")
                return False
            try:
                dd = set_antenna_orientation(
                    self.doc.to_dict(), orientation, preserve_altitude=True
                )
            except (ValueError, TypeError) as exc:
                self.log(f"error: orient: {exc}")
                return False
            info = antenna_ground_orientation(dd)
            label = (
                f"orient {orientation} -> {info['state']} "
                f"({info['angle_deg']:.0f}° to ground)"
            )
            ok = self.apply_candidate(dd, label)
            if ok and auto_solve:
                self.analyze_all(preserve_view=True)
            elif not ok:
                self._refresh_orient_controls()
            return ok

        def _on_orient_selected(
            self, combo: CleanComboBox, *, auto_solve: bool
        ) -> None:
            from ..model.elements import antenna_ground_orientation

            if self.doc is None:
                return
            code = str(combo.currentData() or "parallel")
            # Skip redundant commit/solve if already at the selected absolute
            # orientation (relative +90° steps always apply)
            if code in ("parallel", "perpendicular", "slant_45"):
                cur = antenna_ground_orientation(self.doc)
                if code == cur["state"] and (
                    code != "slant_45" or abs(float(cur["angle_deg"]) - 45.0) <= 1.0
                ):
                    return
            self.set_antenna_orientation_action(code, auto_solve=auto_solve)

        def _reg_alt_unit_items(self, combo: CleanComboBox) -> None:
            def fill() -> None:
                cur = str(combo.currentData() or self._alt_unit or "m")
                combo.blockSignals(True)
                combo.clear()
                for code, key in (("m", "unit_m"), ("lambda", "unit_lambda")):
                    combo.addItem(self.T(key), code)
                idx = combo.findData(cur)
                combo.setCurrentIndex(idx if idx >= 0 else 0)
                combo.blockSignals(False)

            self._retranslators.append(fill)
            fill()

        def _active_wavelength_m(self) -> float:
            from ..model.builders import C_M_PER_S
            from ..model.elements import wavelength_m

            if self.doc is None:
                return C_M_PER_S / 14.05e6
            return wavelength_m(self.doc, freq_hz=self._active_freq_hz())

        def _fmt_alt_display(
            self, z_min_m: float, unit: str | None = None
        ) -> str:
            from ..model.elements import altitude_from_m

            u = unit or self._alt_unit
            if self.doc is None:
                val = 0.0
            else:
                val = altitude_from_m(
                    z_min_m, u, self.doc, freq_hz=self._active_freq_hz())
            if abs(val) < 1e-9:
                val = 0.0
            return f"{val:.6g}"

        def _alt_tooltip(self, z_min_m: float) -> str:
            lam = self._active_wavelength_m()
            z_lam = (z_min_m / lam) if lam > 0.0 else 0.0
            if abs(z_min_m) < 1e-9:
                z_min_m = 0.0
                z_lam = 0.0
            if self.lang == "ru":
                return (
                    f"Высота антенны над z = 0: {z_min_m:.4g} м "
                    f"({z_lam:.4g} λ). Можно выбрать м/λ или ввести 0.5λ."
                )
            return (
                f"Antenna height above z = 0: {z_min_m:.4g} m "
                f"({z_lam:.4g} λ). Switch m/λ or type e.g. 0.5λ."
            )

        def set_altitude_unit(self, unit: str) -> None:
            """Switch displayed altitude unit between metres (``"m"``) and
            wavelengths (``"lambda"``), converting altitude display live."""
            norm = "lambda" if str(unit).strip().lower() in (
                "lambda", "λ", "lam", "wl", "l"
            ) else "m"
            self._alt_unit = norm
            cb = getattr(self, "gnd_alt_unit_combo", None)
            if cb is not None:
                idx = cb.findData(norm)
                if idx >= 0 and cb.currentIndex() != idx:
                    cb.blockSignals(True)
                    cb.setCurrentIndex(idx)
                    cb.blockSignals(False)
            self._refresh_ground_bar()

        def _sync_ground_field_states(self) -> None:
            kind = str(self.gnd_kind_combo.currentData() or "free")
            if kind not in ("free", "perfect", "real"):
                kind = "free"
            has_gnd = kind != "free"
            is_real = kind == "real"
            self.gnd_kind_combo.setToolTip(self.T(f"gnd_tip_{kind}"))
            if hasattr(self, "gnd_hint_lbl"):
                if is_real and hasattr(self, "gnd_soil_combo"):
                    skey = str(self.gnd_soil_combo.currentData() or "average")
                    hint_key = f"gnd_soil_hint_{skey}"
                    hint_txt = (
                        self.T(hint_key)
                        if hint_key in CATALOG[self.lang]
                        else self.T("gnd_hint_real")
                    )
                    self.gnd_hint_lbl.setText(hint_txt)
                else:
                    self.gnd_hint_lbl.setText(self.T(f"gnd_hint_{kind}"))
            if hasattr(self, "gnd_z_lbl"):
                self.gnd_z_lbl.setEnabled(has_gnd)
            if hasattr(self, "gnd_z_edit"):
                self.gnd_z_edit.setEnabled(has_gnd)
            if hasattr(self, "gnd_alt_unit_combo"):
                self.gnd_alt_unit_combo.setEnabled(has_gnd)
            for w_name in (
                "gnd_soil_lbl",
                "gnd_soil_combo",
                "gnd_eps_lbl",
                "gnd_eps_edit",
                "gnd_sigma_lbl",
                "gnd_sigma_edit",
                "gnd_sigma_unit_lbl",
            ):
                w_obj = getattr(self, w_name, None)
                if w_obj is not None:
                    w_obj.setEnabled(is_real)
            if hasattr(self, "gnd_soil_combo"):
                skey = str(self.gnd_soil_combo.currentData() or "custom")
                tip_key = f"gnd_soil_hint_{skey}"
                self.gnd_soil_combo.setToolTip(
                    self.T(tip_key)
                    if tip_key in CATALOG[self.lang]
                    else self.T("gnd_soil_hint_custom")
                )
            is_surf = self._is_surface_doc()
            if hasattr(self, "tr_center_xy_btn"):
                can_cxy = not is_surf
                self.tr_center_xy_btn.setEnabled(can_cxy)
                self.tr_center_xy_btn.setToolTip(
                    self.T(
                        "tr_btn_center_xy_surface_tip"
                        if is_surf
                        else "tr_btn_center_xy_tip"
                    )
                )
            if hasattr(self, "tr_center_z_btn"):
                can_cz = not has_gnd and not is_surf
                self.tr_center_z_btn.setEnabled(can_cz)
                if is_surf:
                    cz_tip_k = "tr_btn_center_z_surface_tip"
                elif has_gnd:
                    cz_tip_k = "tr_btn_center_z_ground_tip"
                else:
                    cz_tip_k = "tr_btn_center_z_tip"
                self.tr_center_z_btn.setToolTip(self.T(cz_tip_k))
            self._refresh_ground_summary()

        def _refresh_ground_bar(self) -> None:
            from ..model.elements import antenna_altitude_m

            if self.doc is None:
                self._ground_bar_snapshot = None
                self._refresh_v3d_ground_controls()
                self._refresh_orient_controls()
                return
            self._refreshing_ground_bar = True
            try:
                g = self.doc.ground
                idx = self.gnd_kind_combo.findData(g.mode)
                self.gnd_kind_combo.blockSignals(True)
                if idx >= 0:
                    self.gnd_kind_combo.setCurrentIndex(idx)
                self.gnd_kind_combo.blockSignals(False)
                z_min_m, _z_max_m = antenna_altitude_m(self.doc)
                z_txt = self._fmt_alt_display(z_min_m)
                self.gnd_z_edit.blockSignals(True)
                self.gnd_z_edit.setText(z_txt)
                self.gnd_z_edit.setCursorPosition(0)
                self.gnd_z_edit.blockSignals(False)
                self.gnd_z_edit.setToolTip(self._alt_tooltip(z_min_m))
                if g.layers:
                    from ..model.ground_presets import match_ground_preset

                    eps_v = float(g.layers[0]["eps"])
                    sig_v = float(g.layers[0]["sigma_ms_per_m"])
                    eps_txt = f"{eps_v:g}"
                    sig_txt = f"{sig_v:g}"
                    self.gnd_eps_edit.blockSignals(True)
                    self.gnd_eps_edit.setText(eps_txt)
                    self.gnd_eps_edit.setCursorPosition(0)
                    self.gnd_eps_edit.blockSignals(False)
                    self.gnd_sigma_edit.blockSignals(True)
                    self.gnd_sigma_edit.setText(sig_txt)
                    self.gnd_sigma_edit.setCursorPosition(0)
                    self.gnd_sigma_edit.blockSignals(False)
                    if hasattr(self, "gnd_soil_combo"):
                        soil_key = match_ground_preset(eps_v, sig_v)
                        sidx = self.gnd_soil_combo.findData(soil_key)
                        self.gnd_soil_combo.blockSignals(True)
                        if sidx >= 0:
                            self.gnd_soil_combo.setCurrentIndex(sidx)
                        self.gnd_soil_combo.blockSignals(False)
                self._ground_bar_snapshot = (
                    str(g.mode),
                    self.gnd_z_edit.text(),
                    self._alt_unit,
                    self.gnd_eps_edit.text(),
                    self.gnd_sigma_edit.text(),
                )
                self._sync_ground_field_states()
                self._refresh_v3d_ground_controls()
                self._refresh_orient_controls()
                self._refresh_wire_material()
                self._refresh_ground_summary()
            finally:
                self._refreshing_ground_bar = False

        def _refresh_v3d_ground_controls(self) -> None:
            if not hasattr(self, "v3d_chk_ground"):
                return
            has_gnd = self.doc is not None and str(self.doc.ground.mode) != "free"
            self.v3d_chk_ground.setEnabled(has_gnd)

        def _on_geom_ground_mode_changed(self, _idx: int = 0) -> None:
            if self._refreshing_ground_bar or self.doc is None:
                return
            mode = str(self.gnd_kind_combo.currentData() or "free")
            if mode == str(self.doc.ground.mode):
                return
            self._sync_ground_field_states()
            eps: float | None = None
            sig: float | None = None
            if mode == "real":
                try:
                    ev = float(self.gnd_eps_edit.text())
                    sv = float(self.gnd_sigma_edit.text())
                    if np.isfinite(ev) and np.isfinite(sv) and ev >= 1.0 and sv >= 0.0:
                        eps, sig = ev, sv
                except ValueError:
                    pass
            ok = self.set_ground_and_altitude(
                mode, eps=eps, sigma_ms_per_m=sig,
                auto_lift=True, auto_solve=False,
            )
            if not ok:
                self._refresh_ground_bar()

        def _on_geom_ground_fields_committed(self) -> None:
            """Auto-apply ground height / εr / σ edits only when the parsed
            value actually changed relative to the current document."""
            from ..model.elements import antenna_altitude_m, parse_altitude_to_m

            if self._refreshing_ground_bar or self.doc is None:
                return
            mode = str(self.gnd_kind_combo.currentData() or "free")
            cur_tuple = (
                mode,
                self.gnd_z_edit.text(),
                self._alt_unit,
                self.gnd_eps_edit.text(),
                self.gnd_sigma_edit.text(),
            )
            if cur_tuple == self._ground_bar_snapshot:
                return
            z_cur, _ = antenna_altitude_m(self.doc)
            mode_changed = mode != str(self.doc.ground.mode)
            alt_changed = False
            soil_changed = False
            if mode != "free":
                try:
                    h_m = parse_altitude_to_m(
                        self.gnd_z_edit.text(),
                        self._alt_unit,
                        self.doc,
                        freq_hz=self._active_freq_hz(),
                    )
                except ValueError:
                    unit_lbl = "λ" if self._alt_unit == "lambda" else "m"
                    self.log(
                        f"error: h [{unit_lbl}] must be a finite number, "
                        f"got {self.gnd_z_edit.text()!r}"
                    )
                    self._refresh_ground_bar()
                    return
                tol_h = max(1e-6, 1e-5 * max(abs(h_m), abs(z_cur)))
                alt_changed = abs(h_m - z_cur) > tol_h
            if mode == "real":
                eps = self._read_float(self.gnd_eps_edit, "eps_r")
                sig = self._read_float(self.gnd_sigma_edit, "sigma [mS/m]")
                if eps is None or sig is None:
                    self._refresh_ground_bar()
                    return
                layers = self.doc.ground.layers
                cur_eps = float(layers[0]["eps"]) if layers else 13.0
                cur_sig = float(layers[0]["sigma_ms_per_m"]) if layers else 5.0
                soil_changed = (
                    abs(eps - cur_eps) > 1e-6 or abs(sig - cur_sig) > 1e-6
                )
            if not (mode_changed or alt_changed or soil_changed):
                self._refresh_ground_bar()
                return
            ok = self.apply_ground(auto_solve=False)
            if not ok:
                self._refresh_ground_bar()

        def set_ground_and_altitude(
            self,
            mode: str,
            *,
            altitude_m: float | None = None,
            altitude_lambda: float | None = None,
            eps: float | None = None,
            sigma_ms_per_m: float | None = None,
            auto_lift: bool = True,
            auto_solve: bool = False,
        ) -> bool:
            """One-action ground mode + physical altitude update through the
            shared guard chain (sets wire z directly, keeps add_height_m=0)."""
            from ..model.elements import altitude_to_m, apply_ground_and_altitude

            if self.doc is None:
                self.log("error: no project loaded")
                return False
            g_cur = self.doc.ground
            def_eps = (float(g_cur.layers[0]["eps"])
                       if g_cur.layers else 13.0)
            def_sig = (float(g_cur.layers[0]["sigma_ms_per_m"])
                       if g_cur.layers else 5.0)
            use_eps = def_eps if eps is None else float(eps)
            use_sig = def_sig if sigma_ms_per_m is None else float(sigma_ms_per_m)
            eff_alt_m = altitude_m
            if altitude_lambda is not None:
                try:
                    eff_alt_m = altitude_to_m(
                        altitude_lambda, "lambda", self.doc,
                        freq_hz=self._active_freq_hz(),
                    )
                except (ValueError, TypeError) as exc:
                    self.log(f"error: ground/altitude: {exc}")
                    return False
            try:
                dd, new_h = apply_ground_and_altitude(
                    self.doc.to_dict(),
                    mode,
                    altitude_m=eff_alt_m,
                    eps=use_eps,
                    sigma_ms_per_m=use_sig,
                    auto_lift=auto_lift,
                )
            except (ValueError, TypeError) as exc:
                self.log(f"error: ground/altitude: {exc}")
                return False
            lam = self._active_wavelength_m()
            h_lam = (new_h / lam) if lam > 0.0 else 0.0
            label = f"ground {mode}, h={new_h:g} m ({h_lam:.4g} λ)"
            ok = self.apply_candidate(dd, label)
            if ok and auto_solve:
                self.analyze_all(preserve_view=True)
            return ok

        def apply_ground(self, *, auto_solve: bool = False) -> bool:
            """Apply ground mode/parameters & altitude through the shared guard chain."""
            from ..model.elements import antenna_altitude_m, parse_altitude_to_m

            if self.doc is None:
                self.log("error: no project loaded")
                return False
            mode = self.gnd_kind_combo.currentData() or "free"
            try:
                h_m = parse_altitude_to_m(
                    self.gnd_z_edit.text(),
                    self._alt_unit,
                    self.doc,
                    freq_hz=self._active_freq_hz(),
                )
            except ValueError:
                unit_lbl = "λ" if self._alt_unit == "lambda" else "m"
                self.log(
                    f"error: h [{unit_lbl}] must be a finite number, "
                    f"got {self.gnd_z_edit.text()!r}"
                )
                return False
            z_cur, _ = antenna_altitude_m(self.doc)
            # If user switched to real/perfect ground without raising a z<=0
            # antenna yet, auto-lift to a clean default clearance automatically
            auto_lift = (
                mode != "free"
                and abs(h_m - z_cur) <= 1e-6
                and z_cur <= 1e-6
            )
            alt_arg = None if auto_lift else h_m
            if mode == "real":
                eps = self._read_float(self.gnd_eps_edit, "eps_r")
                sig = self._read_float(self.gnd_sigma_edit, "sigma [mS/m]")
                if eps is None or sig is None:
                    return False
                return self.set_ground_and_altitude(
                    mode, altitude_m=alt_arg, eps=eps, sigma_ms_per_m=sig,
                    auto_lift=auto_lift, auto_solve=auto_solve,
                )
            return self.set_ground_and_altitude(
                mode, altitude_m=alt_arg, auto_lift=auto_lift,
                auto_solve=auto_solve,
            )

        def _backend_availability(self) -> dict[str, bool]:
            from ..solver.gpu_dense import is_cuda_available
            from ..solver.gpu_metal import is_metal_available
            from ..solver.nec2c import is_engine_installed

            metal_ok = bool(is_metal_available())
            cuda_ok = bool(is_cuda_available())
            if self._is_surface_doc():
                return {
                    code: (
                        code in ("rwg_surface", "hmat", "auto")
                        or (code == "gpu_metal" and metal_ok)
                        or (code == "gpu_dense" and cuda_ok)
                    )
                    for code in VALID_BACKENDS
                }
            nec_ok = bool(is_engine_installed())
            return {
                code: (
                    nec_ok
                    if code == "nec2c"
                    else (
                        cuda_ok
                        if code == "gpu_dense"
                        else (metal_ok if code == "gpu_metal" else True)
                    )
                )
                for code in VALID_BACKENDS
            }

        def _backend_unavailable_meta(
            self,
        ) -> tuple[dict[str, str], dict[str, str]]:
            from ..solver.gpu_dense import is_cuda_available
            from ..solver.gpu_metal import is_metal_available
            from ..solver.nec2c import is_engine_installed

            suffixes: dict[str, str] = {
                "nec2c": self.T("backend_not_installed"),
                "gpu_dense": self.T("backend_cuda_unavailable"),
                "gpu_metal": self.T("backend_metal_unavailable"),
            }
            tips: dict[str, str] = {
                "nec2c": self.T("backend_not_installed_tip"),
                "gpu_dense": self.T("backend_cuda_unavailable_tip"),
                "gpu_metal": self.T("backend_metal_unavailable_tip"),
            }
            if self._is_surface_doc():
                wo_suf = self.T("backend_wire_only")
                wo_tip = self.T("backend_wire_only_tip")
                for code in VALID_BACKENDS:
                    if code in ("rwg_surface", "hmat", "auto"):
                        continue
                    if code == "gpu_metal" and is_metal_available():
                        continue
                    if code == "gpu_dense" and is_cuda_available():
                        continue
                    if code == "nec2c" and not is_engine_installed():
                        continue
                    if code == "gpu_dense" and not is_cuda_available():
                        continue
                    if code == "gpu_metal" and not is_metal_available():
                        continue
                    suffixes[code] = wo_suf
                    tips[code] = wo_tip
            return suffixes, tips

        def _sync_backend_for_doc(self) -> None:
            """Auto-select ``rwg_surface`` and disable wire-only methods for
            solid 3D surface documents (keeping ``gpu_metal`` / ``gpu_dense``
            enabled when supported); restore the prior wire solver when returning."""
            if not hasattr(self, "backend_combo"):
                return
            if self._is_surface_doc():
                cur = self.backend_combo.current_backend()
                if cur and cur not in (
                    "rwg_surface",
                    "gpu_metal",
                    "gpu_dense",
                    "hmat",
                ):
                    self._last_wire_backend = cur
                self._refresh_backend_availability()
                if (
                    cur not in ("gpu_metal", "gpu_dense", "hmat")
                    or not self.backend_combo.is_backend_enabled(cur)
                ):
                    self.backend_combo.blockSignals(True)
                    self.backend_combo.set_backend("rwg_surface")
                    self.backend_combo.blockSignals(False)
            else:
                self._refresh_backend_availability()
                if self._last_wire_backend:
                    restore = self._last_wire_backend
                    self._last_wire_backend = None
                    if self.backend_combo.is_backend_enabled(restore):
                        self.backend_combo.blockSignals(True)
                        self.backend_combo.set_backend(restore)
                        self.backend_combo.blockSignals(False)

        def _populate_backend_combo(
            self, combo: BackendComboBox, *, preferred: str | None = None
        ) -> None:
            from ..solver.gpu_dense import is_cuda_available
            from ..solver.gpu_metal import is_metal_available

            cur = (
                preferred
                or combo.current_backend()
                or self._settings.default_backend
                or "galerkin_pws"
            )
            pinned = self._effective_pinned_backend()
            groups = visible_backend_groups(
                show_experimental=bool(
                    self._settings.show_experimental_solvers
                ),
                cuda_available=bool(is_cuda_available()),
                metal_available=bool(is_metal_available()),
                pinned_backend=pinned,
            )
            per_suf, per_tip = self._backend_unavailable_meta()
            combo.blockSignals(True)
            combo.clear()
            for grp_key, codes in groups:
                combo.add_group_header(self.T(grp_key), self._pal)
                for code in codes:
                    combo.addItem(self.T(f"backend_{code}"), code)
            combo.reset_base_labels()
            combo.set_backend_availability(
                self._backend_availability(),
                unavailable_suffix=self.T("backend_not_installed"),
                unavailable_tooltip=self.T("backend_not_installed_tip"),
                per_backend_suffix=per_suf,
                per_backend_tooltip=per_tip,
            )
            if combo.findData(cur) >= 0 and combo.is_backend_enabled(cur):
                combo.set_backend(cur)
            else:
                for fb in ("galerkin_pws", "auto"):
                    if combo.findData(fb) >= 0 and combo.is_backend_enabled(fb):
                        combo.set_backend(fb)
                        break
            combo.blockSignals(False)

        def _rebuild_backend_combos(
            self, *, preferred: str | None = None
        ) -> None:
            if hasattr(self, "backend_combo"):
                self._populate_backend_combo(
                    self.backend_combo, preferred=preferred
                )
            opt = getattr(self, "_opt_dlg", None)
            if opt is not None and hasattr(opt, "backend_combo"):
                self._populate_backend_combo(
                    opt.backend_combo, preferred=preferred
                )

        def _refresh_backend_availability(self) -> None:
            avail = self._backend_availability()
            suffix = self.T("backend_not_installed")
            tip = self.T("backend_not_installed_tip")
            per_suf, per_tip = self._backend_unavailable_meta()
            if hasattr(self, "backend_combo"):
                self.backend_combo.set_backend_availability(
                    avail,
                    unavailable_suffix=suffix,
                    unavailable_tooltip=tip,
                    per_backend_suffix=per_suf,
                    per_backend_tooltip=per_tip,
                )
            opt = getattr(self, "_opt_dlg", None)
            if opt is not None and hasattr(opt, "backend_combo"):
                opt.backend_combo.set_backend_availability(
                    avail,
                    unavailable_suffix=suffix,
                    unavailable_tooltip=tip,
                    per_backend_suffix=per_suf,
                    per_backend_tooltip=per_tip,
                )

        def _on_backend_activated(self, _idx: int = 0) -> None:
            cur = self.backend_combo.current_backend()
            if (
                self._pinned_experimental_backend
                and cur != self._pinned_experimental_backend
            ):
                self._pinned_experimental_backend = None
                self._rebuild_backend_combos(preferred=cur)
            self._mark_pending()

        def _reg_backend_items(self, combo: BackendComboBox) -> None:
            def fill() -> None:
                self._populate_backend_combo(combo)

            self._retranslators.append(fill)
            fill()

        def _build_solve_tab(self) -> None:
            box = QWidget()
            box.setObjectName("TabPage")
            lay = QVBoxLayout(box)
            lay.setContentsMargins(8, 8, 8, 8)
            lay.setSpacing(8)

            row = QHBoxLayout()
            row.setSpacing(6)
            self.freq_edit = QLineEdit()
            self.freq_edit.setMinimumWidth(58)
            self.freq_edit.setMaximumWidth(84)
            self.freq_edit.textEdited.connect(
                lambda _t: (self._mark_pending(), self._mark_project_dirty()))
            self.freq_edit.editingFinished.connect(
                lambda: self._refresh_ground_bar()
                if self._alt_unit == "lambda" and self.doc is not None else None
            )
            self.zref_edit = QLineEdit()
            self.zref_edit.setMinimumWidth(46)
            self.zref_edit.setMaximumWidth(64)
            self.zref_edit.textEdited.connect(
                lambda _t: (self._mark_pending(), self._mark_project_dirty()))
            self.backend_combo = BackendComboBox(min_popup_width=360)
            self.backend_combo.setMinimumWidth(130)
            self._reg_backend_items(self.backend_combo)
            self.backend_combo.activated.connect(self._on_backend_activated)
            self.btn_compare_solvers = self._btn(
                "btn_compare",
                lambda: self._present_dialog(self.open_compare_dialog()),
            )
            self.btn_compare_solvers.setObjectName("ToolButton")
            self.btn_compare_solvers.setFixedHeight(26)
            self._reg(lambda: self.btn_compare_solvers.setToolTip(
                self.T("btn_compare_tip")))
            row.addWidget(self._lbl("lbl_freq"))
            row.addWidget(self.freq_edit)
            row.addWidget(self._lbl("lbl_zref"))
            row.addWidget(self.zref_edit)
            row.addWidget(self._lbl("lbl_backend"))
            row.addWidget(self.backend_combo, 1)
            row.addWidget(self.btn_compare_solvers)
            lay.addLayout(row)

            form = QFormLayout()
            form.setSpacing(6)
            form.setLabelAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            form.setFormAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            form.setFieldGrowthPolicy(
                QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
            self.zin_lbl = QLabel("—")
            self.zin_lbl.setObjectName("KpiValue")
            self.swr_lbl = QLabel("—")
            self.swr_lbl.setObjectName("KpiValue")
            self.gain_lbl = QLabel("—")
            self.gain_lbl.setObjectName("KpiValue")
            self.eff_lbl = QLabel("—")
            self.eff_lbl.setObjectName("KpiValue")
            self.auto_lbl = QLabel("")
            self.auto_lbl.setWordWrap(True)
            self.auto_lbl.setObjectName("MutedLabel")
            self.auto_lbl.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            self.trust_lbl = QLabel("—")
            self.trust_lbl.setWordWrap(True)
            self.trust_lbl.setObjectName("MutedLabel")
            self.trust_lbl.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            self.btn_verify_mesh = self._btn(
                "btn_verify_mesh",
                lambda: self._present_dialog(
                    self.open_verify_mesh_dialog(initial_tab=0, auto_run=True)
                ),
            )
            self.btn_verify_mesh.setObjectName("ToolButton")
            self.btn_verify_mesh.setFixedHeight(24)
            self._reg(lambda: self.btn_verify_mesh.setToolTip(
                self.T("btn_verify_mesh_tip")))
            trust_row = QWidget()
            trust_lay = QHBoxLayout(trust_row)
            trust_lay.setContentsMargins(0, 0, 0, 0)
            trust_lay.setSpacing(6)
            trust_lay.addWidget(self.trust_lbl, 1)
            trust_lay.addWidget(self.btn_verify_mesh, 0, Qt.AlignmentFlag.AlignTop)
            form.addRow(self._lbl("lbl_zin"), self.zin_lbl)
            form.addRow(self._lbl("lbl_swr"), self.swr_lbl)
            form.addRow(self._lbl("lbl_gain_fb"), self.gain_lbl)
            form.addRow(self._lbl("lbl_eff"), self.eff_lbl)
            form.addRow(self._lbl("lbl_auto"), self.auto_lbl)
            form.addRow(self._lbl("lbl_trust_mesh"), trust_row)
            group = QGroupBox()
            self._reg(lambda g=group: g.setTitle(self.T("grp_results")))
            group.setLayout(form)
            lay.addWidget(group)

            from .feedline_bar import FeedlineBarWidget

            self.feedline_bar = FeedlineBarWidget(
                lang=self.lang, pal=self._pal, parent=box
            )
            self.feedline_bar.state_changed.connect(
                lambda: self._on_feedline_bar_changed(self.feedline_bar)
            )
            self.smith_feedline_bar = self.feedline_bar
            self.sweep_feedline_bar = self.feedline_bar
            lay.addWidget(self.feedline_bar)

            srow = QHBoxLayout()
            srow.setSpacing(6)
            self.sw_start = QLineEdit()
            self.sw_start.setMaximumWidth(78)
            self.sw_start.textEdited.connect(lambda _t: self._mark_pending())
            self.sw_start.returnPressed.connect(self._on_sweep)
            self.sw_stop = QLineEdit()
            self.sw_stop.setMaximumWidth(78)
            self.sw_stop.textEdited.connect(lambda _t: self._mark_pending())
            self.sw_stop.returnPressed.connect(self._on_sweep)
            self.sw_points = QLineEdit("11")
            self.sw_points.setMaximumWidth(54)
            self.sw_points.textEdited.connect(lambda _t: self._mark_pending())
            self.sw_points.returnPressed.connect(self._on_sweep)
            self.sweep_btn = self._btn("btn_sweep", self._on_sweep)
            self.sweep_btn.setObjectName("ToolButton")
            self.sweep_btn.setFixedHeight(28)
            self.btn_solve_limits = self._btn(
                "btn_limits", self.open_limits_dialog)
            self.btn_solve_limits.setObjectName("ToolButton")
            self.btn_solve_limits.setFixedHeight(28)
            self._reg(lambda: self.btn_solve_limits.setToolTip(
                self.T("btn_limits_tip")))
            for k, w in (("lbl_sw_start", self.sw_start),
                         ("lbl_sw_stop", self.sw_stop),
                         ("lbl_sw_points", self.sw_points)):
                srow.addWidget(self._lbl(k))
                srow.addWidget(w)
            srow.addWidget(self.sweep_btn)
            srow.addWidget(self.btn_solve_limits)
            srow.addStretch(1)
            lay.addLayout(srow)

            self.sweep_table = QTableWidget(0, 5)
            polish_data_table(self.sweep_table, row_height=26, alternating=True)
            self._table_headers(self.sweep_table, [
                "hdr_f", "hdr_r_ohm", "hdr_jx", "hdr_absz", "hdr_swr"])
            sw_hdr = self.sweep_table.horizontalHeader()
            sw_hdr.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
            sw_hdr.setStretchLastSection(True)
            sw_hdr.setMinimumSectionSize(52)
            for ci, cw in enumerate((124, 108, 108, 108, 86)):
                self.sweep_table.setColumnWidth(ci, cw)
            self.sweep_table.setEditTriggers(
                QAbstractItemView.EditTrigger.NoEditTriggers)
            self.sweep_table.setSelectionBehavior(
                QAbstractItemView.SelectionBehavior.SelectRows)
            lay.addWidget(self.sweep_table, 1)

            self._add_tab(box, "tab_solve")

        # -- Right Tabs: Pattern, 3D View, Smith, Sweep Chart -----------
        def _on_result_tab_changed(self, idx: int) -> None:
            """Edits stay pending until the user explicitly presses Solve."""
            topics = ("pattern_2d", "view_3d", "smith", "sweep", "multiport")
            if 0 <= idx < len(topics):
                self.show_context_help(topics[idx])
            self._sync_plane_chips()
            self._sync_waterfall_export_btn()
            if idx == 3 and self._is_waterfall_visible():
                self._ensure_waterfall_computed()

        # -- Right Context Help Sidebar (FilterBench pattern) -----------
        def _register_help(self, widget: QWidget | None, topic: str) -> None:
            if widget is None or topic not in HELP:
                return
            self._help_widgets[widget] = topic
            widget.installEventFilter(self)

        def _clear_solve_tab_field_focus(self) -> None:
            fw = QApplication.focusWidget()
            if fw in (
                getattr(self, "freq_edit", None),
                getattr(self, "zref_edit", None),
                getattr(self, "sw_start", None),
                getattr(self, "sw_stop", None),
                getattr(self, "sw_points", None),
            ):
                fw.clearFocus()

        def _on_left_tab_changed(self, idx: int) -> None:
            left_topics = (
                "geometry",
                "elements",
                "ground",
                "solvers",
                "presets",
                "history",
                "logs",
            )
            if 0 <= idx < len(left_topics):
                self.show_context_help(left_topics[idx])
            if idx == 3:
                self._clear_solve_tab_field_focus()
                QTimer.singleShot(0, self._clear_solve_tab_field_focus)

        def _wire_context_help_hooks(self) -> None:
            self.tabs.currentChanged.connect(self._on_left_tab_changed)
            for attr, topic in (
                ("wire_table", "geometry"),
                ("_geom_edit_btn", "wire_editor"),
                ("wire_mat_combo", "materials"),
                ("surface_panel", "surfaces_3d"),
                ("_surface_params_card", "surfaces_3d"),
                ("substrate_bar", "substrate"),
                ("sub_mat_combo", "substrate"),
                ("aesa_bar", "arrays"),
                ("circuit_widget", "elements"),
                ("src_table", "elements"),
                ("ld_table", "elements"),
                ("gnd_kind_combo", "ground"),
                ("gnd_soil_combo", "ground"),
                ("geom_orient_combo", "transform"),
                ("geom_transform_card", "transform"),
                ("backend_combo", "solvers"),
                ("btn_compare_solvers", "compare"),
                ("sweep_btn", "sweep"),
                ("feedline_bar", "sweep"),
                ("btn_solve_limits", "sweep"),
                ("trust_pill_lbl", "trust"),
                ("btn_verify_mesh", "trust"),
                ("copilot_panel", "ai_copilot"),
                ("top_preset_combo", "presets"),
                ("btn_split", "layout"),
                ("btn_stack", "layout"),
                ("btn_model", "layout"),
                ("btn_chart", "layout"),
                ("chart_detach_btn", "layout"),
                ("chart_fullscreen_btn", "layout"),
            ):
                self._register_help(getattr(self, attr, None), topic)

        @property
        def lbl_ctx_title(self) -> QLabel:
            if self._settings.left_panel_mode == "help" and hasattr(
                self, "lbl_left_sidebar_title"
            ):
                return self.lbl_left_sidebar_title
            if self._settings.right_panel_mode == "help" and hasattr(
                self, "lbl_right_sidebar_title"
            ):
                return self.lbl_right_sidebar_title
            return self._ctx_title_fallback

        def _context_help_heading(self) -> str:
            key = getattr(self, "_context_topic", "geometry")
            if self.lang == "ru":
                title = HELP_TITLES_RU.get(key, HELP_TITLES.get(key, key))
            else:
                title = HELP_TITLES.get(key, key)
            prefix = self.T("panel_help")
            return f"{prefix} · {title}" if title else prefix

        def show_context_help(self, key: str) -> None:
            if key not in HELP or not hasattr(self, "lbl_context_help"):
                return
            self._context_topic = key
            body = (
                HELP_RU.get(key, HELP[key]) if self.lang == "ru" else HELP[key]
            )
            self.lbl_context_help.setText(body)
            self._refresh_sidebar_titles()

        def _retranslate_context_help(self) -> None:
            for btn, _k, en_lbl, ru_lbl in self._quick_topic_btns:
                label = ru_lbl if self.lang == "ru" else en_lbl
                btn.setText(label.replace("&", "&&"))
            if hasattr(self, "lbl_help_tip"):
                self.lbl_help_tip.setText(
                    TIPS_HTML_RU if self.lang == "ru" else TIPS_HTML_EN
                )
            self.show_context_help(self._context_topic)

        def _refresh_sidebar_titles(self) -> None:
            lmode = self._settings.left_panel_mode
            rmode = self._settings.right_panel_mode
            help_heading = self._context_help_heading()
            if hasattr(self, "_ctx_title_fallback"):
                self._ctx_title_fallback.setText(help_heading)
            if hasattr(self, "lbl_left_sidebar_title"):
                self.lbl_left_sidebar_title.setText(
                    self.T("panel_copilot")
                    if lmode == "copilot"
                    else help_heading
                )
            if hasattr(self, "lbl_right_sidebar_title"):
                self.lbl_right_sidebar_title.setText(
                    self.T("panel_copilot")
                    if rmode == "copilot"
                    else help_heading
                )

        def _on_main_splitter_moved(self, _pos: int, _index: int) -> None:
            if not hasattr(self, "main_splitter"):
                return
            sizes = self.main_splitter.sizes()
            if len(sizes) != 3:
                return
            lm = self._settings.left_panel_mode
            rm = self._settings.right_panel_mode
            if lm != "none" and not self.pane_left_sidebar.isHidden() and sizes[0] >= 180:
                self._sidebar_widths[("left", lm)] = int(sizes[0])
            if rm != "none" and not self.pane_help.isHidden() and sizes[2] >= 180:
                self._sidebar_widths[("right", rm)] = int(sizes[2])

        def _rebalance_main_splitter(self) -> None:
            if not hasattr(self, "main_splitter"):
                return
            total = max(self.main_splitter.width(), self.width() - 16, 1120)
            lm = self._settings.left_panel_mode
            rm = self._settings.right_panel_mode
            left_on = bool(
                hasattr(self, "pane_left_sidebar")
                and not self.pane_left_sidebar.isHidden()
                and lm != "none"
            )
            right_on = bool(
                hasattr(self, "pane_help")
                and not self.pane_help.isHidden()
                and rm != "none"
            )
            def_lw = (
                min(348, max(280, int(total * 0.25))) if lm == "copilot" else 248
            )
            def_rw = (
                min(348, max(280, int(total * 0.25))) if rm == "copilot" else 248
            )
            lw = (
                self._sidebar_widths.get(("left", lm), def_lw)
                if left_on
                else 0
            )
            rw = (
                self._sidebar_widths.get(("right", rm), def_rw)
                if right_on
                else 0
            )
            mid = max(total - lw - rw, 480)
            self.main_splitter.setSizes([lw, mid, rw])

        def _attach_sidebar_widget(self, slot: QVBoxLayout, mode: str) -> None:
            while slot.count():
                item = slot.takeAt(0)
                w = item.widget()
                if w is not None:
                    w.setParent(self._sidebar_park)
                    w.hide()
            target = (
                self.copilot_panel
                if mode == "copilot"
                else (self._help_page if mode == "help" else None)
            )
            if target is not None:
                target.setParent(slot.parentWidget())
                slot.addWidget(target, 1)
                target.show()

        def set_side_panels(
            self,
            left_mode: str,
            right_mode: str,
            *,
            persist: bool = True,
        ) -> None:
            valid = ("none", "help", "copilot")
            lm = str(left_mode or "none").strip().lower()
            lm = lm if lm in valid else "none"
            rm = str(right_mode or "copilot").strip().lower()
            rm = rm if rm in valid else "none"
            if lm != "none" and lm == rm:
                lm = "none"
            self._settings.left_panel_mode = lm
            self._settings.right_panel_mode = rm

            # Park both widgets cleanly first so neither gets double-parented
            for slot in (self._left_sidebar_slot, self._right_sidebar_slot):
                while slot.count():
                    item = slot.takeAt(0)
                    w = item.widget()
                    if w is not None:
                        w.setParent(self._sidebar_park)
                        w.hide()
            self._attach_sidebar_widget(self._left_sidebar_slot, lm)
            self._attach_sidebar_widget(self._right_sidebar_slot, rm)

            self.pane_left_sidebar.setMinimumWidth(
                260 if lm == "copilot" else 220
            )
            self.pane_left_sidebar.setMaximumWidth(
                760 if lm == "copilot" else 520
            )
            self.pane_help.setMinimumWidth(260 if rm == "copilot" else 220)
            self.pane_help.setMaximumWidth(760 if rm == "copilot" else 520)

            has_left = lm != "none"
            has_right = rm != "none"
            if hasattr(self, "hdr_left_sidebar_btn"):
                self.hdr_left_sidebar_btn.setVisible(has_left)
                self.hdr_left_sidebar_btn.blockSignals(True)
                self.hdr_left_sidebar_btn.setChecked(
                    has_left and bool(self._settings.show_left_sidebar)
                )
                self.hdr_left_sidebar_btn.blockSignals(False)
            if hasattr(self, "hdr_help_btn"):
                self.hdr_help_btn.setVisible(has_right)
                self.hdr_help_btn.blockSignals(True)
                self.hdr_help_btn.setChecked(
                    has_right and bool(self._settings.show_context_help)
                )
                self.hdr_help_btn.blockSignals(False)

            self.pane_left_sidebar.setVisible(
                has_left and bool(self._settings.show_left_sidebar)
            )
            self.pane_help.setVisible(
                has_right and bool(self._settings.show_context_help)
            )
            self._refresh_sidebar_titles()
            self._rebalance_main_splitter()
            self._refresh_header_icons()
            if "copilot" in (lm, rm):
                self._sync_copilot_context()
            if persist:
                self._save_settings_if_enabled()

        def set_left_panel_mode(
            self, mode: str, *, persist: bool = True
        ) -> None:
            valid = ("none", "help", "copilot")
            lm = str(mode or "none").strip().lower()
            lm = lm if lm in valid else "none"
            prev_l = self._settings.left_panel_mode
            rm = self._settings.right_panel_mode
            if lm != "none" and lm == rm:
                rm = prev_l if prev_l != lm else "none"
            if lm != "none":
                self._settings.show_left_sidebar = True
            self.set_side_panels(lm, rm, persist=persist)

        def set_right_panel_mode(
            self, mode: str, *, persist: bool = True
        ) -> None:
            valid = ("none", "help", "copilot")
            rm = str(mode or "copilot").strip().lower()
            rm = rm if rm in valid else "copilot"
            prev_r = self._settings.right_panel_mode
            lm = self._settings.left_panel_mode
            if rm != "none" and rm == lm:
                lm = prev_r if prev_r != rm else "none"
            if rm != "none":
                self._settings.show_context_help = True
            self.set_side_panels(lm, rm, persist=persist)

        def set_left_sidebar_visible(
            self, visible: bool, *, persist: bool = True
        ) -> None:
            vis = bool(visible)
            self._settings.show_left_sidebar = vis
            eff = vis and self._settings.left_panel_mode != "none"
            if hasattr(self, "pane_left_sidebar"):
                self.pane_left_sidebar.setVisible(eff)
            if hasattr(self, "hdr_left_sidebar_btn"):
                self.hdr_left_sidebar_btn.blockSignals(True)
                self.hdr_left_sidebar_btn.setChecked(eff)
                self.hdr_left_sidebar_btn.blockSignals(False)
            self._rebalance_main_splitter()
            self._refresh_header_icons()
            if persist:
                self._save_settings_if_enabled()

        def _build_copilot_context_summary(self) -> str:
            if self.doc is None:
                return ""
            name = self.doc.meta.name or "Untitled"
            freq_mhz = self.doc.meta.freq_hz / 1e6
            if self.doc.has_surface and self.doc.primary_surface is not None:
                spec = self.doc.primary_surface
                if spec.template == "imported_mesh":
                    fmt = str(spec.source_format or "CAD").upper()
                    n_tri = 0
                    if spec.triangles is not None:
                        n_tri = len(spec.triangles)
                    elif spec.vertices_b64 and spec.triangles_b64:
                        with contextlib.suppress(Exception):
                            from ..io.cad_mesh import decode_mesh_arrays_b64

                            _v, _t = decode_mesh_arrays_b64(
                                spec.vertices_b64, spec.triangles_b64
                            )
                            n_tri = int(len(_t))
                    n_f = len(spec.feeds or ())
                    geom = f"3D CAD {fmt} ({n_tri} tri, {n_f} feed)"
                else:
                    geom = f"3D {spec.template}"
            else:
                nw = sum(len(a.wires) for a in self.doc.antennas)
                geom = f"{nw} wires"
            return f"{name} · {freq_mhz:g} MHz · {geom}"

        def _sync_copilot_context(self) -> None:
            if hasattr(self, "copilot_panel"):
                self.copilot_panel.set_active_context(
                    self._build_copilot_context_summary()
                )

        def _copilot_project_provider(self) -> tuple[str | None, str]:
            summary = self._build_copilot_context_summary()
            if (
                self.doc is not None
                and self.project_path
                and not self._project_dirty
                and Path(self.project_path).exists()
            ):
                return str(self.project_path), summary
            if hasattr(self, "copilot_panel"):
                target_dir = self.copilot_panel.current_thread_artifacts_dir(
                    create=True
                )
            else:
                target_dir = self._copilot_scratch_dir
            active_file = target_dir / "active_project.emfb.json"
            if self.doc is None:
                return str(active_file), summary
            save_project(self.doc, active_file)
            return str(active_file), summary

        def _copilot_saved_project_path(self, path: str) -> Path | None:
            """Return ``Path(path)`` if Copilot saved a real persistent project file."""
            if not path:
                return None
            p = Path(path).expanduser()
            if not p.is_file():
                return None
            if p.name == "active_project.emfb.json":
                return None
            scratch = getattr(self, "_copilot_scratch_dir", None)
            if scratch is not None:
                with contextlib.suppress(OSError, ValueError):
                    if p.resolve().is_relative_to(Path(scratch).resolve()):
                        return None
            return p

        def _on_copilot_document_mutated(self, path: str, desc: str) -> None:
            try:
                new_doc = load_project(path)
            except Exception as exc:  # noqa: BLE001
                self.log(f"copilot sync error: {exc}")
                return
            saved_p = self._copilot_saved_project_path(path)
            same_as_open = False
            if self.project_path and path:
                with contextlib.suppress(OSError, ValueError):
                    same_as_open = (
                        Path(path).expanduser().resolve()
                        == Path(self.project_path).expanduser().resolve()
                    )
            if self.doc is None:
                self._adopt(
                    new_doc,
                    str(saved_p) if saved_p is not None else self.project_path,
                    None,
                    will_auto_solve=False,
                    reset_backend=True,
                )
                self._copilot_reset_view_on_solve = True
            else:
                if not self.apply_candidate(new_doc.to_dict(), desc):
                    return
                if (
                    saved_p is not None
                    and not same_as_open
                ) or any(
                    tok in str(desc or "")
                    for tok in (
                        "em_open_project",
                        "em_import_cad_mesh",
                        "em_load_preset",
                        "em_build_template",
                        "Opened ",
                    )
                ):
                    self._copilot_reset_view_on_solve = True
            if saved_p is not None:
                self.project_path = str(saved_p)
                self._project_name = saved_p.name
                self._project_dirty = False
                self._saved_once = True
                self._cancel_auto_save()
                self._update_window_title()
                self._update_status()
                self._sync_activity_pill()
            elif same_as_open:
                self._project_dirty = False
                self._saved_once = True
                self._cancel_auto_save()
                self._update_window_title()
                self._update_status()
                self._sync_activity_pill()
            self.freq_edit.setText(f"{new_doc.meta.freq_hz / 1e6:g}")
            self.zref_edit.setText(f"{new_doc.setup.zref_ohm:g}")
            self._apply_default_sweep_fields(new_doc)
            self._sync_preset_selection_for_doc(
                new_doc, from_external_load=True
            )
            self._reset_wire_table_selection_and_batch()
            self._sync_copilot_context()

        def _on_copilot_turn_completed(self, had_mutations: bool) -> None:
            reset_view = bool(getattr(self, "_copilot_reset_view_on_solve", False))
            self._copilot_reset_view_on_solve = False
            self._sync_copilot_context()
            if had_mutations and self._auto_compute and self.doc is not None:
                self.analyze_all(preserve_view=not reset_view)

        def _open_ai_settings(self) -> None:
            dlg = self.open_settings()
            self._present_dialog(dlg)
            if hasattr(dlg, "scroll_to_ai_section"):
                dlg.scroll_to_ai_section()

        def _on_copilot_model_changed(self, model_key: str) -> None:
            self._settings.ai_active_model = str(model_key or "").strip()
            self._save_settings_if_enabled()

        def _on_copilot_effort_changed(self, effort: str) -> None:
            self._settings.ai_reasoning_effort = str(effort or "auto").strip().lower() or "auto"
            self._save_settings_if_enabled()

        def _on_copilot_workspace_dir_changed(self, path: str) -> None:
            cleaned = str(path or "").strip()
            if cleaned == self._settings.ai_workspace_dir:
                return
            self._settings.ai_workspace_dir = cleaned
            self._save_settings_if_enabled()
            if self._settings_dlg is not None:
                self._settings_dlg.load_from_settings(self._settings)

        def _on_copilot_permissions_changed(self, perms: dict) -> None:
            from ..ai.permissions import normalize_ai_permissions

            norm = normalize_ai_permissions(perms)
            if norm == self._settings.ai_permissions:
                return
            self._settings.ai_permissions = norm
            self._save_settings_if_enabled()
            if self._settings_dlg is not None:
                self._settings_dlg.load_from_settings(self._settings)

        def set_context_help_visible(
            self, visible: bool, *, persist: bool = True
        ) -> None:
            vis = bool(visible)
            self._settings.show_context_help = vis
            eff = vis and self._settings.right_panel_mode != "none"
            if hasattr(self, "pane_help"):
                self.pane_help.setVisible(eff)
            if hasattr(self, "hdr_help_btn"):
                self.hdr_help_btn.blockSignals(True)
                self.hdr_help_btn.setChecked(eff)
                self.hdr_help_btn.blockSignals(False)
            if hasattr(self, "_act_context_help"):
                self._act_context_help.setChecked(eff)
            self._rebalance_main_splitter()
            self._refresh_header_icons()
            if persist:
                self._save_settings_if_enabled()

        def toggle_context_help(self) -> None:
            self.set_context_help_visible(not self._settings.show_context_help)

        def focus_history_tab(self) -> None:
            """Switch the Model & Solve tab bar to the History / Revisions tab."""
            if self._settings.default_layout == "chart":
                self.set_layout_mode("side_by_side", persist=False)
            if self._history_tab_idx >= 0:
                self.tabs.setCurrentIndex(self._history_tab_idx)

        def _open_context_in_docs(self) -> None:
            tab_key = HELP_DOCS_TAB.get(self._context_topic, "overview")
            dlg = self.open_docs()
            if hasattr(dlg, "select_tab"):
                dlg.select_tab(tab_key)
            self._present_dialog(dlg)

        def _build_pattern_tab(self) -> None:
            box = QWidget()
            box.setObjectName("TabPage")
            lay = QVBoxLayout(box)
            lay.setContentsMargins(8, 8, 8, 8)
            lay.setSpacing(6)
            row = QHBoxLayout()
            row.setSpacing(6)
            self.cut_combo = CleanComboBox()
            self.cut_combo.setObjectName("CompactCombo")
            self.cut_combo.setFixedHeight(26)
            self.cut_combo.setMinimumWidth(175)
            self.cut_combo.setMaximumWidth(220)
            self._reg_cut_items()
            self.cut_combo.activated.connect(self._on_cut_switched)
            row.addWidget(self.cut_combo)

            row.addWidget(self._lbl("lbl_pol"))
            self.pat_pol_combo = CleanComboBox()
            self.pat_pol_combo.setObjectName("CompactCombo")
            self.pat_pol_combo.setFixedHeight(26)
            self.pat_pol_combo.setMinimumWidth(92)
            self._reg_pol_items(self.pat_pol_combo)
            self.pat_pol_combo.currentIndexChanged.connect(
                lambda _i: self.set_polarization_mode(
                    str(self.pat_pol_combo.currentData() or "total")))
            row.addWidget(self.pat_pol_combo)

            self.pat_overlay_chk = QCheckBox("")
            self.pat_overlay_chk.setChecked(False)
            self._reg(lambda: self.pat_overlay_chk.setText(
                self.T("pat_chk_overlay")))
            self.pat_overlay_chk.toggled.connect(
                lambda _c=False: self._render_2d_pattern_from_cache())
            row.addWidget(self.pat_overlay_chk)

            row.addStretch(1)
            self.pat_clear_pins_btn = self._btn(
                "mp_btn_clear_pins", lambda: self.pattern_plot.clear_pins()
            )
            self.pat_clear_pins_btn.setObjectName("ToolButton")
            self.pat_clear_pins_btn.setFixedHeight(26)
            self.pat_clear_pins_btn.setEnabled(False)
            row.addWidget(self.pat_clear_pins_btn)
            lay.addLayout(row)
            self.pattern_plot = PatternPlot(palette=self._pal)
            self.pattern_plot.pins_changed.connect(
                lambda count: self.pat_clear_pins_btn.setEnabled(count > 0)
            )
            self._reg(lambda: self.pattern_plot.set_texts(
                self.T("pat_none"), self.T("pat_foot")))
            lay.addWidget(self.pattern_plot, 1)

            from .chart_legend_strip import ChartLegendStrip

            self.pattern_legend_strip = ChartLegendStrip(
                lang=self.lang,
                palette=self._pal,
                show_band_toggle=False,
                parent=box,
            )
            self.pattern_legend_strip.visibility_changed.connect(
                self.pattern_plot.set_trace_visibility
            )
            self.pattern_plot.hover_readout_changed.connect(
                self._on_pattern_hover_readout
            )
            lay.addWidget(self.pattern_legend_strip)
            self._add_tab(box, "tab_pattern", out=True)

        def _on_pattern_hover_readout(self, ro: dict | None) -> None:
            strip = getattr(self, "pattern_legend_strip", None)
            if strip is None:
                return
            if not ro:
                strip.set_crosshair_readout(None)
                return
            ang = float(ro["angle_deg"])
            val = float(ro["gain_dbi"])
            unit = str(ro.get("unit", "dBi"))
            lbl = "AR" if ro.get("ar_mode") else "Ga"
            strip.set_crosshair_readout(
                f"{ang:.1f}° | {lbl}: {val:+.2f} {unit}",
                pill_text=f"{ang:.0f}°",
            )

        def _reg_pol_items(self, combo: CleanComboBox) -> None:
            def fill() -> None:
                cur = str(combo.currentData() or self._pol_mode or "total")
                combo.blockSignals(True)
                combo.clear()
                for code, key in (
                    ("total", "pol_total"),
                    ("v", "pol_v"),
                    ("h", "pol_h"),
                    ("rhcp", "pol_rhcp"),
                    ("lhcp", "pol_lhcp"),
                    ("ar", "pol_ar"),
                ):
                    combo.addItem(self.T(key), code)
                idx = combo.findData(cur)
                combo.setCurrentIndex(idx if idx >= 0 else 0)
                combo.blockSignals(False)

            self._retranslators.append(fill)
            fill()

        def set_polarization_mode(self, pol: str) -> None:
            """Switch polarization display across both 2D Pattern and 3D Pattern
            instantly from cached FieldDatasets (zero re-solve)."""
            norm = str(pol or "total").strip().lower()
            if norm not in ("total", "v", "h", "rhcp", "lhcp", "ar"):
                norm = "total"
            self._pol_mode = norm
            for cb_name in ("pat_pol_combo", "v3d_pol_combo"):
                cb = getattr(self, cb_name, None)
                if cb is not None:
                    idx = cb.findData(norm)
                    if idx >= 0 and cb.currentIndex() != idx:
                        cb.blockSignals(True)
                        cb.setCurrentIndex(idx)
                        cb.blockSignals(False)
            if hasattr(self, "pat_overlay_chk"):
                self.pat_overlay_chk.setEnabled(norm != "ar")
            self._render_2d_pattern_from_cache()
            if (getattr(self, "viewport", None) is not None
                    and self._last_3d_raw is not None):
                sc = self._pattern_scene_from_raw(self._last_3d_raw)
                self._last_3d_scenes["pattern"] = sc
                if self._v3d_mode == "pattern":
                    self.viewport.show_scene(sc, reset_camera=False)
                    self._refresh_v3d_hud()
                if hasattr(self, "gain_lbl"):
                    mg3 = sc.get("gmax_dbi")
                    fb3 = sc.get("fb_db")
                    if mg3 is not None and np.isfinite(mg3):
                        g_u = (
                            "dBic"
                            if self._pol_mode in ("rhcp", "lhcp")
                            else "dBi"
                        )
                        fb_txt = (
                            f"{float(fb3):.2f} dB"
                            if (fb3 is not None and np.isfinite(fb3))
                            else "n/a"
                        )
                        self.gain_lbl.setText(
                            f"{float(mg3):.3f} {g_u} · F/B {fb_txt}"
                        )

        def _render_2d_pattern_from_cache(self) -> None:
            """Re-plot the 2D polar cut in the active polarization mode & overlay
            instantly from ``self._last_2d_raw`` (no solver re-run)."""
            from ..analysis.derived import polarization_gain_db

            raw = self._last_2d_raw
            if raw is None or not hasattr(self, "pattern_plot"):
                return
            ds = raw["ds"]
            azimuth_cut = bool(raw["azimuth_cut"])
            freq_mhz = float(raw["freq_mhz"])
            cut_key = "cut_az" if azimuth_cut else "cut_el"
            angles = [float(a) for a in (
                ds.azimuth_deg if azimuth_cut else ds.zenith_deg)]
            valid = np.asarray(ds.valid, dtype=bool)
            p_acc = float(ds.extras["p_acc_w"])
            pol = self._pol_mode
            ar_mode = (pol == "ar")
            vals = polarization_gain_db(ds.e_theta, ds.e_phi, p_acc, pol=pol)
            vals_masked = np.where(valid, vals, np.nan)
            vals_list = [float(v) for v in vals_masked]

            unit = (
                "dB" if ar_mode
                else ("dBic" if pol in ("rhcp", "lhcp") else "dBi")
            )
            fin = vals_masked[np.isfinite(vals_masked)]
            if fin.size == 0:
                title = f"{self.T(cut_key)} @ {freq_mhz:g} MHz"
            elif pol == "total":
                mg = float(np.max(fin))
                title = self.T("pat_title").format(
                    cut=self.T(cut_key), freq=freq_mhz, gmax=mg)
            elif ar_mode:
                ar_min = float(np.min(fin))
                title = (
                    f"AR [dB] — {self.T(cut_key)} @ {freq_mhz:g} MHz · "
                    f"min {ar_min:.2f} dB"
                )
            else:
                mg = float(np.max(fin))
                plbl = self.T(f"pol_{pol}")
                title = (
                    f"{plbl} [{unit}] — {self.T(cut_key)} @ {freq_mhz:g} MHz · "
                    f"max {mg:+.2f} {unit}"
                )

            overlays: list[dict[str, Any]] = []
            show_ov = (
                hasattr(self, "pat_overlay_chk")
                and self.pat_overlay_chk.isChecked()
                and not ar_mode
            )
            if show_ov:
                pal = self._pal
                c_blue = pal.get("r_trace", "#5E9EFF")
                c_amber = pal.get("x_trace", "#FF9F0A")
                if pol in ("rhcp", "lhcp"):
                    other = "lhcp" if pol == "rhcp" else "rhcp"
                    ov_v = np.where(
                        valid,
                        polarization_gain_db(
                            ds.e_theta, ds.e_phi, p_acc, pol=other),
                        np.nan,
                    )
                    overlays.append({
                        "main_label": pol.upper(),
                        "label": other.upper(),
                        "values": [float(v) for v in ov_v],
                        "color": c_blue,
                        "style": "dash",
                    })
                else:
                    v_arr = np.where(
                        valid,
                        polarization_gain_db(
                            ds.e_theta, ds.e_phi, p_acc, pol="v"),
                        np.nan,
                    )
                    h_arr = np.where(
                        valid,
                        polarization_gain_db(
                            ds.e_theta, ds.e_phi, p_acc, pol="h"),
                        np.nan,
                    )
                    main_lbl = self.T(f"pol_{pol}")
                    if pol != "v":
                        overlays.append({
                            "main_label": main_lbl,
                            "label": "V (Eθ)",
                            "values": [float(v) for v in v_arr],
                            "color": c_blue,
                            "style": "dash",
                        })
                    if pol != "h":
                        overlays.append({
                            "main_label": main_lbl,
                            "label": "H (Eφ)",
                            "values": [float(v) for v in h_arr],
                            "color": c_amber,
                            "style": "dot" if pol == "total" else "dash",
                        })

            sense = ds.extras.get("peak_pol_sense")
            ar_pk = ds.extras.get("peak_ar_db")
            badge = ""
            if sense:
                badge = (
                    f"{sense} · AR {float(ar_pk):.1f} dB"
                    if (ar_pk is not None and np.isfinite(float(ar_pk)))
                    else str(sense)
                )
            self.pattern_plot.set_cut(
                angles, vals_list, title,
                unit=unit, overlays=overlays, ar_mode=ar_mode,
                pol_badge=badge,
            )
            if hasattr(self, "pattern_legend_strip"):
                self.pattern_legend_strip.set_design_readout(
                    self.pattern_plot.design_readout_text()
                )
                self.pattern_legend_strip.set_trace_available(
                    "matched", bool(overlays)
                )
                self.pattern_legend_strip.set_trace_available(
                    "reference",
                    getattr(self.pattern_plot, "_compare_overlay", None) is not None,
                )
                self.pattern_legend_strip.set_trace_available("mask", False)

        def _on_cut_switched(self, _idx: int) -> None:
            if self.doc is None:
                return
            if self._worker is not None and self._worker.isRunning():
                return
            self._on_pattern()

        def _reg_cut_items(self) -> None:
            def fill() -> None:
                idx = self.cut_combo.currentIndex()
                self.cut_combo.blockSignals(True)
                self.cut_combo.clear()
                self.cut_combo.addItems(
                    [self.T("cut_az"), self.T("cut_el")])
                self.cut_combo.setCurrentIndex(idx if idx >= 0 else 0)
                self.cut_combo.blockSignals(False)

            self._retranslators.append(fill)
            fill()

        def _build_view3d_tab(self) -> None:
            box = QWidget()
            box.setObjectName("TabPage")
            lay = QVBoxLayout(box)
            lay.setContentsMargins(8, 8, 8, 8)
            lay.setSpacing(6)

            # Row 1: Single Segmented Mode Switch (auto-computes on switch)
            # + single Refresh button + Camera presets
            row1 = QHBoxLayout()
            row1.setSpacing(6)
            mode_track = QFrame(box)
            mode_track.setObjectName("SegTrack")
            mode_track.setFixedHeight(28)
            mlay = QHBoxLayout(mode_track)
            mlay.setContentsMargins(3, 2, 3, 2)
            mlay.setSpacing(2)
            self._v3d_mode = "pattern"
            self.pat3d_btn = self._btn(
                "btn_pat3d", lambda: self._switch_3d_mode("pattern"))
            self.pat3d_btn.setObjectName("SegButton")
            self.pat3d_btn.setCheckable(True)
            self.pat3d_btn.setChecked(True)
            self.cur_btn = self._btn(
                "btn_currents", lambda: self._switch_3d_mode("currents"))
            self.cur_btn.setObjectName("SegButton")
            self.cur_btn.setCheckable(True)
            self.wires3d_btn = QPushButton("")
            self.wires3d_btn.clicked.connect(
                lambda _=False: self._switch_3d_mode("wires"))
            self._reg(lambda: self.wires3d_btn.setText(
                self.T("v3d_btn_mesh" if self._is_surface_doc() else "v3d_btn_wires")
            ))
            self.wires3d_btn.setObjectName("SegButton")
            self.wires3d_btn.setCheckable(True)
            for b in (self.pat3d_btn, self.cur_btn, self.wires3d_btn):
                mlay.addWidget(b)
            row1.addWidget(mode_track)
            row1.addStretch(1)

            nav_track = QFrame(box)
            nav_track.setObjectName("SegTrack")
            nav_track.setFixedHeight(28)
            nlay = QHBoxLayout(nav_track)
            nlay.setContentsMargins(3, 2, 3, 2)
            nlay.setSpacing(2)
            self.v3d_orbit_btn = self._btn(
                "v3d_nav_orbit", lambda: self._set_3d_nav_mode("orbit"))
            self.v3d_orbit_btn.setObjectName("SegButton")
            self.v3d_orbit_btn.setCheckable(True)
            self.v3d_orbit_btn.setChecked(True)
            self._reg(lambda: self.v3d_orbit_btn.setToolTip(
                self.T("v3d_nav_orbit_tip")))
            self.v3d_pan_btn = self._btn(
                "v3d_nav_pan", lambda: self._set_3d_nav_mode("pan"))
            self.v3d_pan_btn.setObjectName("SegButton")
            self.v3d_pan_btn.setCheckable(True)
            self._reg(lambda: self.v3d_pan_btn.setToolTip(
                self.T("v3d_nav_pan_tip")))
            nlay.addWidget(self.v3d_orbit_btn)
            nlay.addWidget(self.v3d_pan_btn)
            row1.addWidget(nav_track)

            for label, code in (("ISO", "iso"), ("XY", "xy"),
                                ("XZ", "xz"), ("YZ", "yz")):
                cb = QPushButton(label, box)
                cb.setObjectName("ToolButton")
                cb.setFixedHeight(28)
                cb.setMinimumWidth(34)
                cb.clicked.connect(
                    lambda _=False, v=code: self._set_3d_camera(v))
                row1.addWidget(cb)
            self.v3d_peak_btn = self._btn(
                "v3d_btn_peak", lambda: self._set_3d_camera("peak"))
            self.v3d_peak_btn.setObjectName("ToolButton")
            self.v3d_peak_btn.setFixedHeight(28)
            self._reg(lambda: self.v3d_peak_btn.setToolTip(
                self.T("v3d_btn_peak_tip")))
            row1.addWidget(self.v3d_peak_btn)
            lay.addLayout(row1)

            # Contextual Panel A (Row 2): Pattern controls OR Currents controls
            # swapped in place on the left + shared Palette selector on the right
            self._v3d_pat_opts_box = QWidget(box)
            self._v3d_pat_opts_box.setObjectName("RowWrap")
            polay = QVBoxLayout(self._v3d_pat_opts_box)
            polay.setContentsMargins(0, 0, 0, 0)
            polay.setSpacing(5)

            row2 = QHBoxLayout()
            row2.setSpacing(5)

            self._v3d_pat_left_box = QWidget(self._v3d_pat_opts_box)
            pat_left_lay = QHBoxLayout(self._v3d_pat_left_box)
            pat_left_lay.setContentsMargins(0, 0, 0, 0)
            pat_left_lay.setSpacing(5)

            self._v3d_style_lbl = self._lbl("v3d_lbl_style")
            pat_left_lay.addWidget(self._v3d_style_lbl)
            self.v3d_style_combo = CleanComboBox()
            self.v3d_style_combo.setObjectName("CompactCombo")
            self.v3d_style_combo.setFixedHeight(26)
            self._reg_v3d_style_items()
            self.v3d_style_combo.setCurrentIndex(1)  # default: Net (Grid)
            self.v3d_style_combo.currentIndexChanged.connect(
                self._sync_3d_display_options)
            pat_left_lay.addWidget(self.v3d_style_combo)

            self._v3d_floor_lbl = self._lbl("v3d_lbl_floor")
            pat_left_lay.addWidget(self._v3d_floor_lbl)
            self.v3d_floor_combo = CleanComboBox()
            self.v3d_floor_combo.setObjectName("CompactCombo")
            self.v3d_floor_combo.setFixedHeight(26)
            for fl in (10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0):
                self.v3d_floor_combo.addItem(f"{fl:.0f} dB", fl)
            self.v3d_floor_combo.setCurrentIndex(3)  # default: 30 dB
            self.v3d_floor_combo.currentIndexChanged.connect(
                self._on_v3d_floor_changed)
            pat_left_lay.addWidget(self.v3d_floor_combo)

            self._v3d_step_lbl = self._lbl("v3d_lbl_step")
            pat_left_lay.addWidget(self._v3d_step_lbl)
            self.v3d_step_combo = CleanComboBox()
            self.v3d_step_combo.setObjectName("CompactCombo")
            self.v3d_step_combo.setFixedHeight(26)
            for st in (1.0, 3.0, 5.0, 10.0):
                self.v3d_step_combo.addItem(f"{st:.0f}°", st)
            self.v3d_step_combo.setCurrentIndex(2)  # default: 5° (1° & 3° ready!)
            self.v3d_step_combo.activated.connect(
                lambda _i: self._on_v3d_step_changed())
            pat_left_lay.addWidget(self.v3d_step_combo)

            self._v3d_pol_lbl = self._lbl("lbl_pol")
            pat_left_lay.addWidget(self._v3d_pol_lbl)
            self.v3d_pol_combo = CleanComboBox()
            self.v3d_pol_combo.setObjectName("CompactCombo")
            self.v3d_pol_combo.setFixedHeight(26)
            self.v3d_pol_combo.setMinimumWidth(88)
            self._reg_pol_items(self.v3d_pol_combo)
            self.v3d_pol_combo.currentIndexChanged.connect(
                lambda _i: self.set_polarization_mode(
                    str(self.v3d_pol_combo.currentData() or "total")))
            pat_left_lay.addWidget(self.v3d_pol_combo)
            row2.addWidget(self._v3d_pat_left_box)

            # Currents-mode Scalar (|I|/|Q|) & Phase Animation (swaps in place)
            self._v3d_cur_opts_box = QWidget(self._v3d_pat_opts_box)
            cur_lay = QHBoxLayout(self._v3d_cur_opts_box)
            cur_lay.setContentsMargins(0, 0, 0, 0)
            cur_lay.setSpacing(5)
            self._v3d_scalar_lbl = self._lbl("v3d_scalar_lbl")
            cur_lay.addWidget(self._v3d_scalar_lbl)
            self.v3d_scalar_combo = CleanComboBox()
            self.v3d_scalar_combo.setObjectName("CompactCombo")
            self.v3d_scalar_combo.setFixedHeight(26)
            self.v3d_scalar_combo.addItem("", "current")
            self.v3d_scalar_combo.addItem("", "charge")
            self.v3d_scalar_combo.setMinimumWidth(96)
            self.v3d_scalar_combo.currentIndexChanged.connect(
                self._on_v3d_scalar_changed)
            cur_lay.addWidget(self.v3d_scalar_combo)

            self.v3d_anim_btn = QPushButton("")
            self.v3d_anim_btn.setObjectName("ToolButton")
            self.v3d_anim_btn.setFixedHeight(26)
            self.v3d_anim_btn.setCheckable(True)
            self.v3d_anim_btn.setMinimumWidth(84)
            self.v3d_anim_btn.toggled.connect(self._on_v3d_anim_toggled)
            cur_lay.addWidget(self.v3d_anim_btn)

            self.v3d_anim_speed_combo = CleanComboBox()
            self.v3d_anim_speed_combo.setObjectName("CompactCombo")
            self.v3d_anim_speed_combo.setFixedHeight(26)
            for lbl_s, spd in (("0.5×", 0.5), ("1×", 1.0), ("2×", 2.0)):
                self.v3d_anim_speed_combo.addItem(lbl_s, spd)
            self.v3d_anim_speed_combo.setCurrentIndex(1)
            self.v3d_anim_speed_combo.setMinimumWidth(56)
            cur_lay.addWidget(self.v3d_anim_speed_combo)

            self._v3d_phase_lbl = self._lbl("v3d_phase_lbl")
            cur_lay.addWidget(self._v3d_phase_lbl)
            self.v3d_phase_slider = QSlider(Qt.Orientation.Horizontal)
            self.v3d_phase_slider.setRange(0, 360)
            self.v3d_phase_slider.setValue(0)
            self.v3d_phase_slider.setMinimumWidth(72)
            self.v3d_phase_slider.setMaximumWidth(116)
            self.v3d_phase_slider.valueChanged.connect(
                self._on_v3d_phase_slider_changed)
            cur_lay.addWidget(self.v3d_phase_slider)
            self.v3d_phase_val_lbl = QLabel("0°")
            self.v3d_phase_val_lbl.setMinimumWidth(30)
            cur_lay.addWidget(self.v3d_phase_val_lbl)
            self._v3d_cur_opts_box.setVisible(False)
            row2.addWidget(self._v3d_cur_opts_box)

            row2.addStretch(1)
            row2.addWidget(self._lbl("v3d_lbl_cmap"))
            _init_inst = bool(self._pal.get("instrument_mode", False))
            self._v3d_seq_cmap: str = "sodium_amber" if _init_inst else "inferno"
            self._v3d_phase_cmap: str = "sodium_bipolar" if _init_inst else "bwr"
            self._v3d_prev_seq_cmap: str = "inferno"
            self._v3d_prev_phase_cmap: str = "bwr"
            self._v3d_cmap_mode: str = "seq"
            self.v3d_cmap_combo = CleanComboBox()
            self.v3d_cmap_combo.setObjectName("CompactCombo")
            self.v3d_cmap_combo.setFixedHeight(26)
            self.v3d_cmap_combo.setIconSize(QSize(28, 11))
            self.v3d_cmap_combo.setMinimumWidth(110)
            self.v3d_cmap_combo.view().setMinimumWidth(205)
            self._reg_v3d_cmap_items()
            self.v3d_cmap_combo.currentIndexChanged.connect(
                self._on_v3d_cmap_changed)
            row2.addWidget(self.v3d_cmap_combo)
            polay.addLayout(row2)
            lay.addWidget(self._v3d_pat_opts_box)

            self._v3d_surf_layer_checks: dict[str, QCheckBox] = {}
            self._v3d_surf_hidden_layers: set[str] = set()
            self._v3d_surf_layer_infos: list[dict[str, Any]] = []
            self._v3d_surf_opts_box = QWidget(box)
            self._v3d_surf_opts_box.setObjectName("RowWrap")
            surf_lay = QHBoxLayout(self._v3d_surf_opts_box)
            surf_lay.setContentsMargins(0, 0, 0, 0)
            surf_lay.setSpacing(8)
            self._v3d_surf_layers_wrap = QWidget(self._v3d_surf_opts_box)
            self._v3d_surf_layers_wrap.setObjectName("RowWrap")
            self._v3d_surf_layers_lay = QHBoxLayout(self._v3d_surf_layers_wrap)
            self._v3d_surf_layers_lay.setContentsMargins(0, 0, 0, 0)
            self._v3d_surf_layers_lay.setSpacing(8)
            surf_lay.addWidget(self._v3d_surf_layers_wrap)
            surf_lay.addStretch(1)
            self._v3d_explode_lbl = self._lbl("v3d_surf_explode")
            surf_lay.addWidget(self._v3d_explode_lbl)
            self.v3d_explode_slider = QSlider(Qt.Orientation.Horizontal)
            self.v3d_explode_slider.setRange(0, 100)
            self.v3d_explode_slider.setValue(0)
            self.v3d_explode_slider.setMinimumWidth(68)
            self.v3d_explode_slider.setMaximumWidth(104)
            self._reg(
                lambda: self.v3d_explode_slider.setToolTip(
                    self.T("v3d_surf_explode_tip")
                )
            )
            self.v3d_explode_slider.valueChanged.connect(
                self._on_v3d_explode_changed
            )
            surf_lay.addWidget(self.v3d_explode_slider)
            self.v3d_explode_val_lbl = QLabel("0%")
            self.v3d_explode_val_lbl.setMinimumWidth(30)
            surf_lay.addWidget(self.v3d_explode_val_lbl)
            self._v3d_surf_opts_box.setVisible(False)
            lay.addWidget(self._v3d_surf_opts_box)

            # Row 3: Shared 3D display toggles (Axes+Net and Ground stay
            # visible on Pattern 3D, Currents, AND Wires)
            row3 = QHBoxLayout()
            row3.setSpacing(10)
            self.v3d_chk_axes = QCheckBox("")
            self.v3d_chk_axes.setChecked(True)
            self._reg(lambda: self.v3d_chk_axes.setText(
                self.T("v3d_chk_axes")))
            self.v3d_chk_peaks = QCheckBox("")
            self.v3d_chk_peaks.setChecked(True)
            self._reg(lambda: self.v3d_chk_peaks.setText(
                self.T("v3d_chk_peaks")))
            self.v3d_chk_antenna = QCheckBox("")
            self.v3d_chk_antenna.setChecked(True)
            self._reg(lambda: self.v3d_chk_antenna.setText(
                self.T("v3d_chk_antenna")))
            self.v3d_chk_surf_color = QCheckBox("")
            self.v3d_chk_surf_color.setChecked(True)
            self._reg(lambda: self.v3d_chk_surf_color.setText(
                self.T("v3d_surf_by_layer")))
            self._reg(lambda: self.v3d_chk_surf_color.setToolTip(
                self.T("v3d_surf_by_layer_tip")))
            self.v3d_chk_surf_color.setVisible(False)
            self.v3d_chk_surf_edges = QCheckBox("")
            self.v3d_chk_surf_edges.setChecked(True)
            self._reg(lambda: self.v3d_chk_surf_edges.setText(
                self.T("v3d_surf_edges")))
            self.v3d_chk_surf_edges.setVisible(False)
            self.v3d_chk_surf_ports = QCheckBox("")
            self.v3d_chk_surf_ports.setChecked(True)
            self._reg(lambda: self.v3d_chk_surf_ports.setText(
                self.T("v3d_surf_ports")))
            self.v3d_chk_surf_ports.setVisible(False)
            self.v3d_chk_trans = QCheckBox("")
            self.v3d_chk_trans.setChecked(False)
            self._reg(lambda: self.v3d_chk_trans.setText(
                self.T("v3d_chk_trans")))
            self.v3d_chk_ground = QCheckBox("")
            self.v3d_chk_ground.setChecked(True)
            self._reg(lambda: self.v3d_chk_ground.setText(
                self.T("v3d_chk_ground")))
            self.v3d_chk_focus = QCheckBox("")
            self.v3d_chk_focus.setChecked(False)
            self._reg(lambda: self.v3d_chk_focus.setText(
                self.T("v3d_chk_focus")))
            self._reg(lambda: self.v3d_chk_focus.setToolTip(
                self.T("v3d_chk_focus_tip")))
            self.v3d_chk_focus.setVisible(False)
            self.v3d_chk_sources = QCheckBox("")
            self.v3d_chk_sources.setChecked(True)
            self._reg(lambda: self.v3d_chk_sources.setText(
                self.T("v3d_chk_sources").replace("&", "&&")))
            self._reg(lambda: self.v3d_chk_sources.setToolTip(
                self.T("v3d_chk_sources_tip")))
            self.v3d_chk_sources.setVisible(False)
            self.v3d_hotspots_chk = QCheckBox("")
            self.v3d_hotspots_chk.setChecked(False)
            self.v3d_hotspots_chk.setVisible(False)
            self.v3d_chk_ortho = QCheckBox("")
            self.v3d_chk_ortho.setChecked(False)
            self._reg(lambda: self.v3d_chk_ortho.setText(
                self.T("v3d_chk_ortho")))
            self._reg(lambda: self.v3d_chk_ortho.setToolTip(
                self.T("v3d_chk_ortho_tip")))
            for chk in (self.v3d_chk_axes, self.v3d_chk_peaks,
                        self.v3d_chk_antenna, self.v3d_chk_surf_color,
                        self.v3d_chk_surf_edges, self.v3d_chk_surf_ports,
                        self.v3d_chk_trans,
                        self.v3d_chk_ground, self.v3d_chk_focus,
                        self.v3d_chk_sources, self.v3d_hotspots_chk,
                        self.v3d_chk_ortho):
                chk.toggled.connect(self._sync_3d_display_options)
                row3.addWidget(chk)
            row3.addStretch(1)
            lay.addLayout(row3)
            self._reg(self._refresh_v3d_surf_layer_labels)
            self._refresh_v3d_ground_controls()
            self._retranslate_v3d_cur_controls()

            # Slim linear progress indicator above the 3D viewport (visible
            # only while 3D / heavy / 1° / 3° calculations are in flight)
            self.v3d_progress_bar = QProgressBar(box)
            self.v3d_progress_bar.setObjectName("ViewProgress")
            self.v3d_progress_bar.setRange(0, 100)
            self.v3d_progress_bar.setValue(0)
            self.v3d_progress_bar.setTextVisible(False)
            self.v3d_progress_bar.setFixedHeight(5)
            self.v3d_progress_bar.setVisible(False)
            lay.addWidget(self.v3d_progress_bar)

            try:
                from .viewport_qt import Viewport3D

                self.viewport = Viewport3D(palette=self._pal)
            except ImportError:
                self.viewport = None
                lay.addWidget(self._lbl("viewport_unavailable"))
            else:
                lay.addWidget(self.viewport, 1)
                self.viewport.set_edit_target(self)
                self.viewport._on_nav_mode_changed = self._sync_3d_nav_buttons
                self.viewport.installEventFilter(self)
                if getattr(self.viewport, "_interactor", None) is not None:
                    self.viewport._interactor.installEventFilter(self)

            # Quantitative 3D Metrics HUD bar (always visible — GL & offscreen)
            hud = QFrame(box)
            hud.setObjectName("InfoCard")
            hud_lay = QHBoxLayout(hud)
            hud_lay.setContentsMargins(10, 6, 10, 6)
            self.v3d_hud_lbl = QLabel("", hud)
            self.v3d_hud_lbl.setObjectName("HudValue")
            self.v3d_hud_lbl.setWordWrap(True)
            self.v3d_hud_lbl.setTextInteractionFlags(
                Qt.TextSelectableByMouse)
            hud_lay.addWidget(self.v3d_hud_lbl, 1)
            lay.addWidget(hud)
            self._refresh_v3d_hud()
            self._set_3d_mode_ui(self._v3d_mode)
            self._add_tab(box, "tab_view3d", out=True)

        def _set_3d_mode_ui(self, mode: str) -> None:
            self._v3d_mode = mode
            self.pat3d_btn.setChecked(mode == "pattern")
            self.cur_btn.setChecked(mode == "currents")
            self.wires3d_btn.setChecked(mode == "wires")
            is_wire = (mode == "wires")
            is_pat = (mode == "pattern")
            is_cur = (mode == "currents")
            is_surf = self._is_surface_doc()
            is_surf_mesh = bool(is_wire and is_surf)
            self._v3d_pat_opts_box.setVisible(not is_wire)
            if hasattr(self, "_v3d_surf_opts_box"):
                self._v3d_surf_opts_box.setVisible(is_surf_mesh)
            if hasattr(self, "_v3d_pat_left_box"):
                self._v3d_pat_left_box.setVisible(is_pat)
            for w in (
                getattr(self, "_v3d_style_lbl", None),
                getattr(self, "v3d_style_combo", None),
                getattr(self, "_v3d_floor_lbl", None),
                getattr(self, "v3d_floor_combo", None),
                getattr(self, "_v3d_step_lbl", None),
                getattr(self, "v3d_step_combo", None),
                getattr(self, "_v3d_pol_lbl", None),
                getattr(self, "v3d_pol_combo", None),
            ):
                if w is not None:
                    w.setEnabled(is_pat)
            for chk in (self.v3d_chk_peaks, self.v3d_chk_antenna):
                chk.setVisible(is_pat)
            self.v3d_chk_trans.setVisible(is_pat or is_cur or is_surf_mesh)
            for chk_attr in (
                "v3d_chk_surf_color",
                "v3d_chk_surf_edges",
                "v3d_chk_surf_ports",
            ):
                if hasattr(self, chk_attr):
                    getattr(self, chk_attr).setVisible(is_surf_mesh)
            if hasattr(self, "v3d_chk_focus"):
                self.v3d_chk_focus.setVisible(mode in ("currents", "wires"))
            if hasattr(self, "v3d_chk_sources"):
                self.v3d_chk_sources.setVisible(
                    mode in ("currents", "wires") and not is_surf_mesh
                )
            if hasattr(self, "v3d_hotspots_chk"):
                self.v3d_hotspots_chk.setVisible(is_cur)
            if hasattr(self, "_v3d_cur_opts_box"):
                if not is_cur:
                    self._stop_v3d_animation(reset_phase=True)
                self._v3d_cur_opts_box.setVisible(is_cur)
                self._sync_v3d_cur_surface_guard()
            self._sync_results_export_btn()

        def _retranslate_v3d_cur_controls(self) -> None:
            if not hasattr(self, "v3d_scalar_combo"):
                return
            self.v3d_scalar_combo.blockSignals(True)
            self.v3d_scalar_combo.setItemText(0, self.T("v3d_scalar_current"))
            self.v3d_scalar_combo.setItemText(1, self.T("v3d_scalar_charge"))
            self.v3d_scalar_combo.blockSignals(False)
            self.v3d_hotspots_chk.setText(self.T("v3d_hotspots"))
            playing = bool(self.v3d_anim_btn.isChecked())
            self.v3d_anim_btn.setText(
                self.T("v3d_anim_stop") if playing else self.T("v3d_anim_play")
            )
            self._sync_v3d_cur_surface_guard()

        def _sync_v3d_cur_surface_guard(self) -> None:
            if not hasattr(self, "v3d_anim_btn"):
                return
            is_surf = self._is_surface_doc()
            for w in (
                self.v3d_scalar_combo,
                self.v3d_hotspots_chk,
                self.v3d_anim_btn,
                self.v3d_anim_speed_combo,
                self.v3d_phase_slider,
            ):
                w.setEnabled(True)
            self.v3d_anim_btn.setToolTip(self.T("v3d_anim_tip"))
            self.v3d_phase_slider.setToolTip(self.T("v3d_anim_tip"))
            self.v3d_hotspots_chk.setToolTip(self.T("v3d_hotspots_tip"))
            if hasattr(self, "v3d_chk_sources"):
                self.v3d_chk_sources.setEnabled(not is_surf)
                self.v3d_chk_sources.setToolTip(
                    self.T(
                        "v3d_chk_sources_surface_tip"
                        if is_surf
                        else "v3d_chk_sources_tip"
                    )
                )

        def _stop_v3d_animation(self, *, reset_phase: bool = True) -> None:
            if hasattr(self, "_v3d_anim_timer") and self._v3d_anim_timer.isActive():
                self._v3d_anim_timer.stop()
            if hasattr(self, "v3d_anim_btn"):
                self.v3d_anim_btn.blockSignals(True)
                self.v3d_anim_btn.setChecked(False)
                self.v3d_anim_btn.setText(self.T("v3d_anim_play"))
                self.v3d_anim_btn.blockSignals(False)
            if reset_phase:
                self._v3d_anim_phase_deg = 0.0
                if hasattr(self, "v3d_phase_slider"):
                    self.v3d_phase_slider.blockSignals(True)
                    self.v3d_phase_slider.setValue(0)
                    self.v3d_phase_slider.blockSignals(False)
                if hasattr(self, "v3d_phase_val_lbl"):
                    self.v3d_phase_val_lbl.setText("0°")
                self._sync_3d_display_options()

        def _on_v3d_scalar_changed(self) -> None:
            self._sync_3d_display_options()

        def _on_v3d_anim_toggled(self, checked: bool) -> None:
            if checked:
                self.v3d_anim_btn.setText(self.T("v3d_anim_stop"))
                if not self._v3d_anim_timer.isActive():
                    self._v3d_anim_timer.start()
                self._sync_3d_display_options()
            else:
                self._stop_v3d_animation(reset_phase=True)

        def _on_v3d_anim_tick(self) -> None:
            """Advance instantaneous current/charge phase φ by 6° * speed — zero solver calls."""
            if self._v3d_mode != "currents":
                self._stop_v3d_animation(reset_phase=True)
                return
            spd = float(
                self.v3d_anim_speed_combo.currentData()
                if hasattr(self, "v3d_anim_speed_combo")
                else 1.0
            )
            self._v3d_anim_phase_deg = (self._v3d_anim_phase_deg + 6.0 * spd) % 360.0
            deg_i = int(round(self._v3d_anim_phase_deg)) % 360
            self.v3d_phase_slider.blockSignals(True)
            self.v3d_phase_slider.setValue(deg_i)
            self.v3d_phase_slider.blockSignals(False)
            self.v3d_phase_val_lbl.setText(f"{deg_i}°")
            self._sync_3d_display_options()

        def _make_layer_swatch_icon(self, hex_color: str) -> Any:
            from PySide6.QtCore import QRectF
            from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap

            dpr = 2.0
            pm = QPixmap(int(10 * dpr), int(10 * dpr))
            pm.setDevicePixelRatio(dpr)
            pm.fill(Qt.GlobalColor.transparent)
            p = QPainter(pm)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(hex_color))
            p.drawRoundedRect(QRectF(1.0, 1.0, 8.0, 8.0), 2.5, 2.5)
            p.end()
            return QIcon(pm)

        def _populate_v3d_surf_layers(
            self, layer_infos: list[dict[str, Any]] | None
        ) -> None:
            if not hasattr(self, "_v3d_surf_layers_lay"):
                return
            infos = list(layer_infos or ())
            new_keys = [str(x["key"]) for x in infos]
            old_keys = [str(x["key"]) for x in self._v3d_surf_layer_infos]
            self._v3d_surf_layer_infos = infos
            if new_keys != old_keys:
                self._v3d_surf_hidden_layers &= set(new_keys)
                while self._v3d_surf_layers_lay.count():
                    item = self._v3d_surf_layers_lay.takeAt(0)
                    w = item.widget() if item is not None else None
                    if w is not None:
                        w.deleteLater()
                self._v3d_surf_layer_checks.clear()
                for info in infos:
                    key = str(info["key"])
                    chk = QCheckBox(self._v3d_surf_layers_wrap)
                    chk.setChecked(key not in self._v3d_surf_hidden_layers)
                    chk.setIconSize(QSize(10, 10))
                    chk.toggled.connect(
                        lambda checked, k=key: self._on_v3d_surf_layer_toggled(
                            k, checked
                        )
                    )
                    self._v3d_surf_layer_checks[key] = chk
                    self._v3d_surf_layers_lay.addWidget(chk)
            multi = len(infos) > 1
            if hasattr(self, "v3d_explode_slider"):
                self.v3d_explode_slider.setEnabled(multi)
                if not multi and self.v3d_explode_slider.value() != 0:
                    self.v3d_explode_slider.blockSignals(True)
                    self.v3d_explode_slider.setValue(0)
                    self.v3d_explode_slider.blockSignals(False)
                    self.v3d_explode_val_lbl.setText("0%")
            self._refresh_v3d_surf_layer_labels()

        def _refresh_v3d_surf_layer_labels(self) -> None:
            is_dark = bool(self._pal.get("is_dark", True))
            inst = bool(self._pal.get("instrument_mode", False))
            ru = self.lang == "ru"
            for info in getattr(self, "_v3d_surf_layer_infos", ()):
                key = str(info["key"])
                chk = self._v3d_surf_layer_checks.get(key)
                if chk is None:
                    continue
                short_lbl = self.T(f"v3d_lyr_{key}")
                if short_lbl == f"v3d_lyr_{key}":
                    short_lbl = str(
                        info["label_ru"] if ru else info["label_en"]
                    )
                chk.setText(short_lbl)
                col_hex = str(
                    SODIUM_LAYER_COLORS.get(key, "#F5A623")
                    if inst
                    else (info["color_dark"] if is_dark else info["color_light"])
                )
                chk.setIcon(self._make_layer_swatch_icon(col_hex))
                full_lbl = str(info["label_ru"] if ru else info["label_en"])
                nt = int(info.get("tri_count", 0))
                zm = float(info.get("z_mean_m", 0.0)) * 1e3
                chk.setToolTip(
                    f"{full_lbl} · {nt} Δ · z = {zm:.1f} {'мм' if ru else 'mm'}"
                )

        def _on_v3d_surf_layer_toggled(self, key: str, checked: bool) -> None:
            if checked:
                self._v3d_surf_hidden_layers.discard(key)
            else:
                self._v3d_surf_hidden_layers.add(key)
            self._sync_3d_display_options()

        def _on_v3d_explode_changed(self, value: int) -> None:
            if hasattr(self, "v3d_explode_val_lbl"):
                self.v3d_explode_val_lbl.setText(f"{int(value)}%")
            self._sync_3d_display_options()

        def _on_v3d_phase_slider_changed(self, value: int) -> None:
            self._v3d_anim_phase_deg = float(value % 360)
            self.v3d_phase_val_lbl.setText(f"{int(value) % 360}°")
            self._sync_3d_display_options()

        def _set_3d_step_combo(self, step_deg: float) -> None:
            if not hasattr(self, "v3d_step_combo"):
                return
            idx = self.v3d_step_combo.findData(float(step_deg))
            if idx < 0:
                # Fallback to nearest option if custom float
                best_i, best_d = 0, float("inf")
                for i in range(self.v3d_step_combo.count()):
                    v = self.v3d_step_combo.itemData(i)
                    if v is not None and abs(float(v) - float(step_deg)) < best_d:
                        best_d = abs(float(v) - float(step_deg))
                        best_i = i
                idx = best_i
            self.v3d_step_combo.blockSignals(True)
            self.v3d_step_combo.setCurrentIndex(idx)
            self.v3d_step_combo.blockSignals(False)

        def _switch_3d_mode(self, mode: str) -> None:
            from ..model.hashing import document_model_hash

            self._set_3d_mode_ui(mode)
            if self.doc is None:
                return
            if mode == "wires":
                self.update_view_wires(force_mode=True, reset_camera=None)
                return
            doc_hash = document_model_hash(self.doc)
            freq_hz = self._active_freq_hz()
            if mode == "currents":
                if (self._last_3d_currents_key == (doc_hash, freq_hz)
                        and "currents" in self._last_3d_scenes
                        and self.viewport is not None):
                    self.viewport.show_scene(
                        self._last_3d_scenes["currents"], reset_camera=None)
                    self._refresh_v3d_hud()
                    return
                self._on_view_currents()
                return
            cache_key = (
                doc_hash,
                freq_hz,
                self._current_3d_step_deg(),
                self._current_3d_floor_db(),
            )
            if (self._last_3d_key == cache_key
                    and "pattern" in self._last_3d_scenes
                    and self.viewport is not None):
                self.viewport.show_scene(
                    self._last_3d_scenes["pattern"], reset_camera=None)
                self._refresh_v3d_hud()
                return
            self._on_view_pattern()

        def _on_v3d_step_changed(self) -> None:
            self._preferred_3d_step_deg = self._current_3d_step_deg()
            self._sync_banner()
            if self.doc is not None and self._v3d_mode == "pattern":
                self._on_view_pattern()

        def _reg_v3d_style_items(self) -> None:
            def fill() -> None:
                idx = self.v3d_style_combo.currentIndex()
                self.v3d_style_combo.blockSignals(True)
                self.v3d_style_combo.clear()
                for code, key in (
                    ("solid", "v3d_style_solid"),
                    ("net", "v3d_style_net"),
                    ("triangulated", "v3d_style_tri"),
                    ("wireframe", "v3d_style_wire"),
                ):
                    self.v3d_style_combo.addItem(self.T(key), code)
                self.v3d_style_combo.setCurrentIndex(idx if idx >= 0 else 1)
                self.v3d_style_combo.blockSignals(False)

            self._retranslators.append(fill)
            fill()

        def _is_v3d_signed_phase_active(self) -> bool:
            """True when 3D Currents displays a bipolar signed phase field
            (``Re(I·e^jφ)`` on wires or ``Re(ρs·e^jφ)`` on 3D surfaces)."""
            if getattr(self, "_v3d_mode", "") != "currents":
                return False
            phase_on = bool(
                hasattr(self, "v3d_anim_btn")
                and (
                    self.v3d_anim_btn.isChecked()
                    or (
                        hasattr(self, "v3d_phase_slider")
                        and self.v3d_phase_slider.value() != 0
                    )
                )
            )
            if not phase_on:
                return False
            if self._is_surface_doc():
                base = (
                    str(self.v3d_scalar_combo.currentData() or "current")
                    if hasattr(self, "v3d_scalar_combo")
                    else "current"
                )
                return base == "charge"
            return True

        def _populate_v3d_cmap_combo(self) -> None:
            from PySide6.QtGui import (
                QColor,
                QFont,
                QStandardItem,
                QStandardItemModel,
            )

            signed = self._is_v3d_signed_phase_active()
            self._v3d_cmap_mode = "signed" if signed else "seq"
            groups = SIGNED_CMAP_GROUPS if signed else CMAP_GROUPS
            cur_cm = self._v3d_phase_cmap if signed else self._v3d_seq_cmap
            self.v3d_cmap_combo.blockSignals(True)
            try:
                model = QStandardItemModel(self.v3d_cmap_combo)
                hdr_font = QFont()
                hdr_font.setBold(True)
                hdr_color = QColor(self._pal.get("accent", "#0A84FF"))
                for grp_key, cmaps in groups:
                    head = QStandardItem(f"── {self.T(grp_key)} ──")
                    head.setFlags(Qt.NoItemFlags)
                    head.setFont(hdr_font)
                    head.setForeground(hdr_color)
                    head.setData(None, Qt.ItemDataRole.UserRole)
                    model.appendRow(head)
                    for cm in cmaps:
                        row = QStandardItem(make_cmap_swatch_icon(cm), cm)
                        row.setData(cm, Qt.ItemDataRole.UserRole)
                        model.appendRow(row)
                self.v3d_cmap_combo.setModel(model)
                idx = self.v3d_cmap_combo.findData(cur_cm)
                self.v3d_cmap_combo.setCurrentIndex(idx if idx >= 0 else 1)
            finally:
                self.v3d_cmap_combo.blockSignals(False)

        def _on_v3d_cmap_changed(self) -> None:
            cm = self.v3d_cmap_combo.currentData()
            if cm:
                if self._v3d_cmap_mode == "signed":
                    self._v3d_phase_cmap = str(cm)
                else:
                    self._v3d_seq_cmap = str(cm)
            self._sync_3d_display_options()

        def _reg_v3d_cmap_items(self) -> None:
            self._retranslators.append(self._populate_v3d_cmap_combo)
            self._populate_v3d_cmap_combo()

        def _current_3d_floor_db(self) -> float:
            if hasattr(self, "v3d_floor_combo"):
                val = self.v3d_floor_combo.currentData()
                if val is not None:
                    return float(val)
            return 30.0

        def _current_3d_step_deg(self) -> float:
            if hasattr(self, "v3d_step_combo"):
                val = self.v3d_step_combo.currentData()
                if val is not None:
                    return float(val)
            return 5.0

        def _sync_3d_display_options(self) -> None:
            if getattr(self, "viewport", None) is None:
                return
            want_mode = "signed" if self._is_v3d_signed_phase_active() else "seq"
            if (
                hasattr(self, "v3d_cmap_combo")
                and want_mode != getattr(self, "_v3d_cmap_mode", "seq")
            ):
                self._populate_v3d_cmap_combo()
            self.viewport.set_display_options(
                mesh_style=(self.v3d_style_combo.currentData() or "net"),
                cmap=getattr(self, "_v3d_seq_cmap", "inferno"),
                phase_cmap=getattr(self, "_v3d_phase_cmap", "bwr"),
                show_axes_net=bool(self.v3d_chk_axes.isChecked()),
                show_peaks=bool(self.v3d_chk_peaks.isChecked()),
                show_antenna=bool(self.v3d_chk_antenna.isChecked()),
                show_ground=bool(self.v3d_chk_ground.isChecked()),
                show_sources=bool(
                    not hasattr(self, "v3d_chk_sources")
                    or self.v3d_chk_sources.isChecked()
                ),
                focus_antenna=bool(
                    hasattr(self, "v3d_chk_focus")
                    and self.v3d_chk_focus.isChecked()
                ),
                translucent=bool(self.v3d_chk_trans.isChecked()),
                parallel_projection=bool(
                    hasattr(self, "v3d_chk_ortho")
                    and self.v3d_chk_ortho.isChecked()
                ),
                scalar_mode=(
                    "phase"
                    if (
                        hasattr(self, "v3d_anim_btn")
                        and (
                            self.v3d_anim_btn.isChecked()
                            or (
                                hasattr(self, "v3d_phase_slider")
                                and self.v3d_phase_slider.value() != 0
                            )
                        )
                    )
                    else (
                        str(self.v3d_scalar_combo.currentData() or "current")
                        if hasattr(self, "v3d_scalar_combo")
                        else "current"
                    )
                ),
                phase_base=(
                    str(self.v3d_scalar_combo.currentData() or "current")
                    if hasattr(self, "v3d_scalar_combo")
                    else "current"
                ),
                phase_deg=float(getattr(self, "_v3d_anim_phase_deg", 0.0)),
                show_hotspots=bool(
                    hasattr(self, "v3d_hotspots_chk")
                    and self.v3d_hotspots_chk.isChecked()
                ),
                surface_color_by_layer=bool(
                    not hasattr(self, "v3d_chk_surf_color")
                    or self.v3d_chk_surf_color.isChecked()
                ),
                surface_hidden_layers=tuple(
                    sorted(getattr(self, "_v3d_surf_hidden_layers", ()))
                ),
                surface_show_edges=bool(
                    not hasattr(self, "v3d_chk_surf_edges")
                    or self.v3d_chk_surf_edges.isChecked()
                ),
                surface_show_ports=bool(
                    not hasattr(self, "v3d_chk_surf_ports")
                    or self.v3d_chk_surf_ports.isChecked()
                ),
                surface_explode=(
                    float(self.v3d_explode_slider.value()) / 100.0
                    if hasattr(self, "v3d_explode_slider")
                    else 0.0
                ),
            )

        def _pattern_scene_from_raw(self, raw: tuple) -> dict[str, Any]:
            from .view3d import pattern_scene

            if len(raw) >= 4:
                ds3d, gain3d, model, surf_mesh = raw[0], raw[1], raw[2], raw[3]
            else:
                ds3d, gain3d, model = raw[0], raw[1], raw[2]
                surf_mesh = None
            return pattern_scene(
                ds3d,
                gain3d,
                db_floor=self._current_3d_floor_db(),
                wires_model=model,
                surface_mesh=surf_mesh,
                pol=self._pol_mode,
            )

        def _on_v3d_floor_changed(self) -> None:
            if (getattr(self, "viewport", None) is None
                    or self._last_3d_raw is None):
                return
            sc = self._pattern_scene_from_raw(self._last_3d_raw)
            self._last_3d_scenes["pattern"] = sc
            if self._last_3d_key is not None and len(self._last_3d_key) >= 4:
                self._last_3d_key = (
                    self._last_3d_key[0],
                    self._last_3d_key[1],
                    self._last_3d_key[2],
                    self._current_3d_floor_db(),
                )
            if self._v3d_mode == "pattern":
                self.viewport.show_scene(sc, reset_camera=False)
                self._refresh_v3d_hud()

        def _sync_3d_nav_buttons(self, mode: str) -> None:
            is_pan = mode == "pan"
            if hasattr(self, "v3d_orbit_btn"):
                self.v3d_orbit_btn.setChecked(not is_pan)
            if hasattr(self, "v3d_pan_btn"):
                self.v3d_pan_btn.setChecked(is_pan)

        def _set_3d_nav_mode(self, mode: str) -> None:
            self._sync_3d_nav_buttons(mode)
            if getattr(self, "viewport", None) is not None:
                self.viewport.set_nav_mode(mode)

        def _set_3d_camera(self, view: str) -> None:
            if getattr(self, "viewport", None) is not None:
                self.viewport.set_camera_view(view)

        def _refresh_v3d_hud(self) -> None:
            if not hasattr(self, "v3d_hud_lbl"):
                return
            if getattr(self, "viewport", None) is None:
                self.v3d_hud_lbl.setText(self.T("viewport_unavailable"))
                return
            if self.doc is not None and self.viewport.scene is not None:
                from ..model.elements import antenna_ground_orientation

                ori = antenna_ground_orientation(self.doc)
                self.viewport.scene["orient_state"] = ori["state"]
                self.viewport.scene["orient_angle_deg"] = ori["angle_deg"]
            self.v3d_hud_lbl.setText(
                self.viewport.scene_summary_text(self.lang))
            self._sync_results_export_btn()

        def _build_smith_tab(self) -> None:
            """Interactive on-chart Smith workstation: click/drag target,
            Auto-Resonate (jX), Pad to Zref, Series Ladder, Apply Match,
            and smooth wheel zoom — all directly on the embedded chart."""
            box = QWidget()
            box.setObjectName("TabPage")
            lay = QVBoxLayout(box)
            lay.setContentsMargins(8, 8, 8, 8)
            lay.setSpacing(6)

            self._emb_smith_state: dict[str, Any] = {
                "dd": None, "h": None, "zbase": None, "action": "",
            }

            row = QHBoxLayout()
            row.setSpacing(5)
            self.smith_resonate_btn = self._btn(
                "smith_act_resonate", self._on_embedded_smith_resonate)
            self.smith_resonate_btn.setObjectName("ToolButton")
            self.smith_pad_btn = self._btn(
                "smith_act_pad", self._on_embedded_smith_pad)
            self.smith_pad_btn.setObjectName("ToolButton")
            self.smith_ladder_btn = self._btn(
                "smith_act_ladder",
                lambda: self._present_dialog(self.open_ladder_dialog()),
            )
            self.smith_ladder_btn.setObjectName("ToolButton")
            self.smith_apply_btn = self._btn(
                "smith_act_apply", self._on_embedded_smith_apply)
            self.smith_apply_btn.setObjectName("PrimaryButton")
            self.smith_apply_btn.setEnabled(False)
            self.smith_clear_btn = self._btn(
                "smith_act_clear", self._on_embedded_smith_clear)
            self.smith_clear_btn.setObjectName("ToolButton")
            for b in (self.smith_resonate_btn, self.smith_pad_btn,
                      self.smith_ladder_btn, self.smith_apply_btn,
                      self.smith_clear_btn):
                row.addWidget(b)
            row.addStretch(1)
            self.smith_clear_pins_btn = self._btn(
                "mp_btn_clear_pins", lambda: self.smith_plot.clear_pins()
            )
            self.smith_clear_pins_btn.setObjectName("ToolButton")
            self.smith_clear_pins_btn.setFixedHeight(26)
            self.smith_clear_pins_btn.setEnabled(False)
            row.addWidget(self.smith_clear_pins_btn)
            lay.addLayout(row)

            self.smith_plot = SmithPlot(palette=self._pal)
            self.smith_plot._on_alt_wheel = self._on_alt_wheel_scrub
            self.smith_plot.pins_changed.connect(
                lambda count: self.smith_clear_pins_btn.setEnabled(count > 0)
            )
            self.smith_plot.enable_scrub(
                self._emb_smith_press,
                self._emb_smith_propose,
                self._emb_smith_commit,
            )
            lay.addWidget(self.smith_plot, 1)

            hud = QFrame(box)
            hud.setObjectName("InfoCard")
            hlay = QHBoxLayout(hud)
            hlay.setContentsMargins(10, 6, 10, 6)
            self.smith_hud_lbl = QLabel("", hud)
            self.smith_hud_lbl.setObjectName("HudValue")
            self.smith_hud_lbl.setWordWrap(True)
            self.smith_hud_lbl.setTextInteractionFlags(
                Qt.TextSelectableByMouse)
            hlay.addWidget(self.smith_hud_lbl, 1)
            lay.addWidget(hud)

            self._add_tab(box, "tab_smith", out=True)
            self._refresh_embedded_smith()

        def _matching_backend(self, *, prefer_active: bool = False) -> str:
            if self._last_sweep is not None and getattr(
                self._last_sweep, "backend", None
            ):
                return str(self._last_sweep.backend)
            if self._last_solve_payload is not None and self._last_solve_payload.get(
                "backend"
            ):
                return str(self._last_solve_payload["backend"])
            if prefer_active and hasattr(self, "backend_combo"):
                cur = self.backend_combo.current_backend()
                return "galerkin_dense" if cur == "auto" else cur
            return "reference_dense"

        def _overlay_smith_match_trace(
            self, candidate_dd: dict | None
        ) -> None:
            from ..analysis.sweep import sweep_frequencies

            ds = self._last_sweep
            if ds is None or candidate_dd is None or self.doc is None:
                return
            zref = float(self.doc.setup.zref_ohm)
            try:
                mds = sweep_frequencies(
                    AntennaDocument.from_dict(candidate_dd),
                    ds.freqs_hz,
                    backend_name=ds.backend,
                )
                mg = [smith_gamma(p.zin_ohm, zref) for p in mds.points]
                fdes = self._active_freq_hz()
                idx = min(
                    range(len(ds.points)),
                    key=lambda i: abs(ds.points[i].freq_hz - fdes),
                )
                self.smith_plot.set_match_trace(mg, idx)
            except (ValueError, NotImplementedError):
                pass

        def _emb_smith_press(self, _gamma: complex) -> None:
            st = self._emb_smith_state
            st["zbase"] = None
            if self.doc is None:
                return
            if self._last_solve_payload is not None:
                st["zbase"] = complex(self._last_solve_payload["zin"])
                return
            from ..solver import get_backend
            from ..solver.protocol import SolveProblem, SolverOptions

            try:
                cur_b = self._matching_backend(prefer_active=True)
                sol = get_backend(cur_b).solve(
                    SolveProblem(document=self.doc,
                                 freq_hz=self._active_freq_hz()),
                    SolverOptions(backend=cur_b))
                st["zbase"] = complex(sol.zin)
            except (ValueError, NotImplementedError):
                st["zbase"] = None

        def _emb_smith_propose(self, gamma: complex) -> None:
            tr = CATALOG[self.lang]
            zb = self._emb_smith_state["zbase"]
            if zb is None or self.doc is None:
                return
            zref = float(self.doc.setup.zref_ohm)
            try:
                z_t = smith_z_from_gamma(gamma, zref)
            except ZeroDivisionError:
                return
            self.smith_hud_lbl.setText(
                f"{tr['smith_lbl_proposed']} "
                f"r={z_t.real - zb.real:.4g}, "
                f"x={z_t.imag - zb.imag:+.4g}  "
                f"{tr['smith_unverified']}")
            self.smith_apply_btn.setEnabled(False)

        def _clear_pending_smith_match(self) -> None:
            """Clear any uncommitted Smith match candidate, Apply button, and
            preview trace/target so a subsequent refusal never leaves stale UI."""
            st = self._emb_smith_state
            st["dd"] = None
            st["h"] = None
            st["action"] = ""
            if hasattr(self, "smith_apply_btn"):
                self.smith_apply_btn.setEnabled(False)
            if hasattr(self, "smith_plot"):
                self.smith_plot.set_target(None)
                self.smith_plot.set_match_trace([], -1)

        def _emb_smith_commit(self, gamma: complex) -> None:
            from ..analysis.matching import series_to_target
            from ..model.hashing import document_model_hash

            tr = CATALOG[self.lang]
            st = self._emb_smith_state
            if self.doc is None:
                self._clear_pending_smith_match()
                self.smith_hud_lbl.setText(
                    tr["we_err_refused"].format(reason="no project"))
                return
            zref = float(self.doc.setup.zref_ohm)
            try:
                z_t = smith_z_from_gamma(gamma, zref)
            except ZeroDivisionError:
                self._clear_pending_smith_match()
                self.smith_hud_lbl.setText(
                    tr["we_err_refused"].format(reason="G = 1 (open circuit)"))
                return
            try:
                new_doc, rep = series_to_target(
                    self.doc, self._active_freq_hz(), z_t,
                    backend=self._matching_backend(prefer_active=True),
                    multi_source="symmetric",
                    replace_source_loads=True)
            except ValueError as exc:
                self._clear_pending_smith_match()
                self.smith_hud_lbl.setText(
                    tr["we_err_refused"].format(reason=str(exc)))
                return
            el, t, v = rep["element"], rep["target"], rep["zin_verified"]
            st["dd"] = new_doc.to_dict()
            st["h"] = document_model_hash(self.doc)
            st["action"] = "target rjx element applied (Smith)"
            self._overlay_smith_match_trace(st["dd"])
            hud = (f"{tr['smith_lbl_target']} {t['r_ohm']:.4g}"
                   f"{t['x_ohm']:+.4g}j Ω  ·  "
                   f"{tr['match_lbl_element']} r={el['r_ohm']:.4g}, "
                   f"x={el['x_ohm']:+.4g} Ω  ·  "
                   f"{tr['smith_lbl_verified']} {v['r_ohm']:.4g}"
                   f"{v['x_ohm']:+.4g}j Ω")
            if rep.get("n_sources", 1) > 1:
                hud += f" (×{rep['n_sources']} ports)"
            self.smith_hud_lbl.setText(hud)
            self.smith_apply_btn.setEnabled(True)

        def _on_embedded_smith_resonate(self) -> None:
            """1-click series reactance resonance match directly on chart."""
            from ..model.hashing import document_model_hash

            tr = CATALOG[self.lang]
            if not self.match_advisor(
                freq_hz=self._active_freq_hz(),
                backend=self._matching_backend(prefer_active=True),
                multi_source="symmetric",
                replace_source_loads=True):
                self._clear_pending_smith_match()
                reason = getattr(self, "_last_match_error", "") or "see log"
                self.smith_hud_lbl.setText(
                    tr["we_err_refused"].format(reason=reason))
                return
            rep = self._match_report
            b, a, el = rep["zin_before"], rep["zin_after"], rep["element"]
            st = self._emb_smith_state
            is_noop = str(el.get("kind", "")).startswith("none")
            if is_noop:
                self._clear_pending_smith_match()
                self.smith_hud_lbl.setText(
                    f"{tr['match_noop']}  ·  "
                    f"{b['r_ohm']:.3g}{b['x_ohm']:+.3g}j Ω  ·  "
                    f"SWR {rep['swr_before']:.2f}")
                return
            if el["kind"] == "series L":
                el_s = f"L = {el['value_H'] * 1e6:.4g} µH ({el['ohms']:+.4g} Ω)"
            else:
                el_s = f"C = {el['value_F'] * 1e12:.4g} pF ({el['ohms']:+.4g} Ω)"
            st["dd"] = self._match_new_dd
            st["h"] = document_model_hash(self.doc)
            st["action"] = "matched rjx load applied (Smith)"
            ax_after = 0.0 if abs(a["x_ohm"]) < 1e-6 else a["x_ohm"]
            self.smith_plot.set_target(smith_gamma(
                complex(a["r_ohm"], a["x_ohm"]),
                float(self.doc.setup.zref_ohm)))
            self._overlay_smith_match_trace(self._match_new_dd)
            hud = (f"{el_s}  ·  {b['r_ohm']:.3g}{b['x_ohm']:+.3g}j → "
                   f"{a['r_ohm']:.3g}{ax_after:+.3g}j Ω  ·  "
                   f"SWR {rep['swr_before']:.2f} → {rep['swr_after']:.2f}")
            if rep.get("n_sources", 1) > 1:
                hud += f" (×{rep['n_sources']} ports)"
            self.smith_hud_lbl.setText(hud)
            self.smith_apply_btn.setEnabled(True)

        def _on_embedded_smith_pad(self) -> None:
            """1-click series r+jX pad match to Zref directly on chart."""
            from ..analysis.matching import pad_match
            from ..model.hashing import document_model_hash

            tr = CATALOG[self.lang]
            if self.doc is None:
                self._clear_pending_smith_match()
                self.smith_hud_lbl.setText(
                    tr["we_err_refused"].format(reason="no project"))
                return
            zref = float(self.doc.setup.zref_ohm)
            try:
                new_doc, rep = pad_match(
                    self.doc, self._active_freq_hz(), zref_ohm=zref,
                    backend=self._matching_backend(prefer_active=True),
                    multi_source="symmetric",
                    replace_source_loads=True)
            except ValueError as exc:
                self._clear_pending_smith_match()
                self.log(f"pad: refused — {exc}")
                self.smith_hud_lbl.setText(
                    tr["we_err_refused"].format(reason=str(exc)))
                return
            p, a = rep["pad"], rep["zin_after"]
            st = self._emb_smith_state
            st["dd"] = new_doc.to_dict()
            st["h"] = document_model_hash(self.doc)
            st["action"] = "pad rjx load applied (Smith)"
            self.smith_plot.set_target(smith_gamma(
                complex(a["r_ohm"], a["x_ohm"]), zref))
            self._overlay_smith_match_trace(st["dd"])
            hud = (f"{tr['pad_lbl_pad']} r={p['r_ohm']:.4g}, "
                   f"x={p['x_ohm']:+.4g} Ω  ·  "
                   f"{tr['pad_lbl_eff']} {rep['efficiency'] * 100:.3g}%  ·  "
                   f"{tr['smith_lbl_verified']} {a['r_ohm']:.3g}"
                   f"{a['x_ohm']:+.3g}j Ω")
            if rep.get("n_sources", 1) > 1:
                hud += f" (×{rep['n_sources']} ports)"
            self.smith_hud_lbl.setText(hud)
            self.smith_apply_btn.setEnabled(True)

        def _on_embedded_smith_apply(self) -> None:
            from ..model.hashing import document_model_hash

            tr = CATALOG[self.lang]
            st = self._emb_smith_state
            if (self.doc is None or st["dd"] is None
                    or st["h"] != document_model_hash(self.doc)):
                self.smith_hud_lbl.setText(
                    tr["we_err_refused"].format(reason="stale candidate"))
                self.smith_apply_btn.setEnabled(False)
                return
            saved_mg, saved_midx = self.smith_plot.match_data()
            saved_sweep = self._last_sweep
            saved_target = getattr(self.smith_plot, "_target", None)
            if self.apply_candidate(st["dd"], st["action"] or "match applied"):
                st["dd"] = st["h"] = None
                self.smith_apply_btn.setEnabled(False)
                if saved_sweep is not None and saved_mg:
                    # Restore the visual plot only (not _last_sweep) so the
                    # matched curve stays visible until Solve or Clear.
                    tr2 = CATALOG[self.lang]
                    zref = (float(self.doc.setup.zref_ohm)
                            if self.doc is not None else 50.0)
                    gammas = [smith_gamma(p.zin_ohm, zref)
                              for p in saved_sweep.points]
                    freqs_hz = [p.freq_hz for p in saved_sweep.points]
                    foot = tr2["smith_foot"].format(
                        n=len(gammas),
                        f0=saved_sweep.points[0].freq_hz / 1e6,
                        f1=saved_sweep.points[-1].freq_hz / 1e6)
                    self.smith_plot.set_points(
                        gammas, zref, tr2["smith_title"].format(zref=zref),
                        tr2["smith_none"], foot, freqs_hz=freqs_hz)
                    self.smith_plot.set_match_trace(saved_mg, saved_midx)
                    self.smith_plot.set_target(saved_target)
                self.smith_hud_lbl.setText(tr["smith_applied_target"])

        def _on_embedded_smith_clear(self) -> None:
            self._emb_smith_state["dd"] = None
            self._emb_smith_state["h"] = None
            self.smith_apply_btn.setEnabled(False)
            self.smith_plot.set_target(None)
            self.smith_plot.set_match_trace([], -1)
            self.smith_plot.clear_pins()
            self.smith_plot.reset_view()
            self.smith_hud_lbl.setText(self.T("smith_ready_hint"))

        def _build_sweep_chart_tab(self) -> None:
            from .chart_legend_strip import ChartLegendStrip
            from .tdr_view import TdrPlotWidget
            from .waterfall_view import PatternWaterfallWidget

            box = QWidget()
            box.setObjectName("TabPage")
            lay = QVBoxLayout(box)
            lay.setContentsMargins(8, 8, 8, 8)
            lay.setSpacing(6)
            bar = QHBoxLayout()
            bar.setSpacing(6)
            sw_track = QFrame(box)
            sw_track.setObjectName("SegTrack")
            sw_track.setFixedHeight(28)
            sw_tlay = QHBoxLayout(sw_track)
            sw_tlay.setContentsMargins(3, 2, 3, 2)
            sw_tlay.setSpacing(2)
            self.btn_sweep_mode_imp = self._btn(
                "sweep_mode_imp", lambda: self.set_sweep_subview("impedance")
            )
            self.btn_sweep_mode_imp.setObjectName("SegButton")
            self.btn_sweep_mode_imp.setCheckable(True)
            self.btn_sweep_mode_imp.setChecked(True)
            sw_tlay.addWidget(self.btn_sweep_mode_imp)

            self.btn_sweep_mode_tdr = self._btn(
                "sweep_mode_tdr", lambda: self.set_sweep_subview("tdr")
            )
            self.btn_sweep_mode_tdr.setObjectName("SegButton")
            self.btn_sweep_mode_tdr.setCheckable(True)
            self.btn_sweep_mode_tdr.setChecked(False)
            sw_tlay.addWidget(self.btn_sweep_mode_tdr)

            self.btn_sweep_mode_wf = self._btn(
                "sweep_mode_wf", lambda: self.set_sweep_subview("waterfall")
            )
            self.btn_sweep_mode_wf.setObjectName("SegButton")
            self.btn_sweep_mode_wf.setCheckable(True)
            self.btn_sweep_mode_wf.setChecked(False)
            sw_tlay.addWidget(self.btn_sweep_mode_wf)
            bar.addWidget(sw_track)
            bar.addStretch(1)

            self.btn_vna_math = self._btn(
                "btn_vna_math", self._toggle_vna_bar
            )
            self.btn_vna_math.setObjectName("ToolButton")
            self.btn_vna_math.setCheckable(True)
            self.btn_vna_math.setChecked(False)
            self.btn_vna_math.setFixedHeight(26)
            self._reg(
                lambda: self.btn_vna_math.setToolTip(self.T("btn_vna_math_tip"))
            )
            bar.addWidget(self.btn_vna_math)

            self.sweep_clear_pins_btn = self._btn(
                "mp_btn_clear_pins", lambda: self.sweep_plot.clear_pins()
            )
            self.sweep_clear_pins_btn.setObjectName("ToolButton")
            self.sweep_clear_pins_btn.setFixedHeight(26)
            self.sweep_clear_pins_btn.setEnabled(False)
            bar.addWidget(self.sweep_clear_pins_btn)
            lay.addLayout(bar)

            self.sweep_view_stack = QStackedWidget(box)

            imp_page = QWidget(box)
            imp_lay = QVBoxLayout(imp_page)
            imp_lay.setContentsMargins(0, 0, 0, 0)
            imp_lay.setSpacing(4)
            from .vna_overlay import VnaOverlayBarWidget

            self.vna_bar = VnaOverlayBarWidget(
                palette=self._pal, lang=self.lang, parent=imp_page
            )
            self.vna_bar.setVisible(False)
            self.vna_bar.vna_data_changed.connect(self._on_vna_data_changed)
            self.vna_bar.trace_math_changed.connect(
                lambda _st: self._refresh_trace_math()
            )
            self.vna_bar.error_occurred.connect(
                lambda msg: self.log(f"vna: error: {msg}")
            )
            imp_lay.addWidget(self.vna_bar)
            self.sweep_plot = SweepPlotCanvas(
                palette=self._pal, lang=self.lang)
            self.sweep_plot.pins_changed.connect(
                lambda count: self.sweep_clear_pins_btn.setEnabled(count > 0)
            )
            self.sweep_legend_strip = ChartLegendStrip(
                lang=self.lang,
                palette=self._pal,
                show_band_toggle=True,
                parent=imp_page,
            )
            self.sweep_legend_strip.visibility_changed.connect(
                self.sweep_plot.set_trace_visibility
            )
            self.sweep_legend_strip.band_strip_toggled.connect(
                self.sweep_plot.set_band_strip_visible
            )
            self.sweep_plot.hover_readout_changed.connect(
                self._on_sweep_hover_readout
            )
            imp_lay.addWidget(self.sweep_plot, 1)
            imp_lay.addWidget(self.sweep_legend_strip)

            self.tdr_plot = TdrPlotWidget(
                palette=self._pal, lang=self.lang)
            self.tdr_plot.view_mode_changed.connect(
                lambda _m: self._sync_results_export_btn()
            )
            self.tdr_hdr_bar = self.tdr_plot.take_header_controls()
            self.tdr_hdr_bar.setVisible(False)
            bar.addWidget(self.tdr_hdr_bar)
            self.waterfall_view = PatternWaterfallWidget(
                palette=self._pal, lang=self.lang)
            self.waterfall_view.set_external_runner(True)
            self.waterfall_view.compute_requested.connect(self._on_run_waterfall)
            self.waterfall_view.result_available_changed.connect(
                lambda _ok: self._sync_results_export_btn()
            )
            self.waterfall_view.cli_command_logged.connect(self.log)
            self.wf_cam_bar = self.waterfall_view.take_camera_bar()
            self.wf_cam_bar.setVisible(False)
            bar.addWidget(self.wf_cam_bar)

            self.sweep_view_stack.addWidget(imp_page)
            self.sweep_view_stack.addWidget(self.tdr_plot)
            self.sweep_view_stack.addWidget(self.waterfall_view)
            lay.addWidget(self.sweep_view_stack, 1)
            self._add_tab(box, "tab_sweep_chart", out=True)

        def _on_sweep_hover_readout(self, ro: dict | None) -> None:
            strip = getattr(self, "sweep_legend_strip", None)
            if strip is None:
                return
            if not ro:
                strip.set_crosshair_readout(None)
                return
            txt = (
                f"{ro['freq_mhz']:.3f} MHz | SWR: {ro['swr']:.2f} | "
                f"R: {ro['r_ohm']:.1f} Ω | X: {ro['x_ohm']:+.1f} Ω"
            )
            if "gain_dbi" in ro:
                txt += f" | Ga: {ro['gain_dbi']:.2f} dBi"
            strip.set_crosshair_readout(txt, pill_text=f"{ro['freq_mhz']:.3f} MHz")

        def _retranslate_results_export_menu(self) -> None:
            if hasattr(self, "results_export_btn"):
                self.results_export_btn.setText(self.T("res_btn_export"))
            self._sync_results_export_btn()

        def _retranslate_wf_export_menu(self) -> None:
            self._retranslate_results_export_menu()

        def _sync_results_export_btn(self) -> None:
            """Update the RESULTS header Export ▾ dropdown for the active chart.

            Shows only export formats genuinely applicable to the current chart
            tab, sub-mode, and geometry type; hides the button when a view has
            no applicable export (e.g. Multi-Port refusal on 1-port antennas).
            """
            btn = getattr(self, "results_export_btn", None)
            menu = getattr(self, "results_export_menu", None)
            if btn is None or menu is None:
                return
            btn.setText(self.T("res_btn_export"))
            tabs_out = getattr(self, "tabs_out", None)
            tab_idx = tabs_out.currentIndex() if tabs_out is not None else -1
            is_surf = self._is_surface_doc()
            has_doc = self.doc is not None

            # List of (i18n_key, callback, enabled, tag)
            items: list[tuple[str, Any, bool, str]] = []
            visible = True

            if tab_idx == 0:
                # 2D Radiation Pattern
                pat = getattr(self, "pattern_plot", None)
                has_pat = bool(pat is not None and pat.has_data())
                items = [
                    ("res_exp_png", self._dialog_export_pattern_png, has_pat, "png"),
                    (
                        "res_exp_pat_cut_csv",
                        self._dialog_export_pattern_cut_csv,
                        has_pat,
                        "cut_csv",
                    ),
                    (
                        "res_exp_farfield_csv",
                        self._dialog_export_farfield,
                        bool(has_doc and has_pat),
                        "ff_csv",
                    ),
                ]
            elif tab_idx == 1:
                # 3D View (Pattern 3D / Currents / Wires or Mesh)
                vp = getattr(self, "viewport", None)
                sc = vp.scene if vp is not None else None
                mode = getattr(self, "_v3d_mode", "pattern")
                if mode == "pattern":
                    has_sc = bool(sc is not None and sc.get("kind") == "pattern")
                    items = [
                        ("res_exp_png", self._dialog_export_3d_png, has_sc, "png"),
                        (
                            "res_exp_farfield_csv",
                            self._dialog_export_farfield,
                            bool(has_doc and has_sc),
                            "ff_csv",
                        ),
                    ]
                elif mode == "currents":
                    if is_surf:
                        has_sc = bool(
                            sc is not None
                            and sc.get("kind") == "surface"
                            and sc.get("j_mag") is not None
                        )
                        items = [
                            ("res_exp_png", self._dialog_export_3d_png, has_sc, "png"),
                            (
                                "res_exp_surf_currents_csv",
                                self._dialog_export_surface_currents_csv,
                                has_sc,
                                "surf_curr_csv",
                            ),
                        ]
                    else:
                        has_sc = bool(
                            sc is not None
                            and sc.get("kind") == "wires"
                            and sc.get("max_current_a") is not None
                        )
                        items = [
                            ("res_exp_png", self._dialog_export_3d_png, has_sc, "png"),
                            (
                                "res_exp_currents_csv",
                                self._dialog_export_currents,
                                bool(has_doc and has_sc),
                                "curr_csv",
                            ),
                        ]
                else:
                    # Geometry mode: Wires or 3D Surface Mesh
                    if is_surf:
                        has_sc = bool(sc is not None and sc.get("kind") == "surface")
                        items = [
                            ("res_exp_png", self._dialog_export_3d_png, has_sc, "png"),
                            (
                                "res_exp_mesh_stl",
                                self._dialog_export_surface_mesh_stl,
                                has_sc,
                                "mesh_stl",
                            ),
                        ]
                    else:
                        has_sc = bool(sc is not None and sc.get("kind") == "wires")
                        items = [
                            ("res_exp_png", self._dialog_export_3d_png, has_sc, "png"),
                            (
                                "res_exp_wires_table",
                                self.export_wires_table_dialog,
                                bool(has_doc and has_sc),
                                "wires_tbl",
                            ),
                        ]
            elif tab_idx == 2:
                # Smith Chart
                sm = getattr(self, "smith_plot", None)
                has_sm = bool(sm is not None and sm.has_data())
                has_sw = self._last_sweep is not None
                items = [
                    ("res_exp_png", self._dialog_export_smith_png, has_sm, "png"),
                ]
                if has_sw:
                    items.extend(
                        [
                            ("res_exp_s1p", self._dialog_export_s1p, True, "s1p"),
                            (
                                "res_exp_sweep_csv",
                                self._dialog_export_sweep,
                                True,
                                "sweep_csv",
                            ),
                        ]
                    )
            elif tab_idx == 3:
                # Sweep tab (0: Impedance/SWR, 1: TDR Profile / Wavelet, 2: Waterfall)
                stack = getattr(self, "sweep_view_stack", None)
                sub = stack.currentIndex() if stack is not None else 0
                if sub == 0:
                    has_sw = self._last_sweep is not None
                    items = [
                        ("res_exp_png", self._dialog_export_sweep_png, has_sw, "png"),
                        (
                            "res_exp_sweep_csv",
                            self._dialog_export_sweep,
                            has_sw,
                            "sweep_csv",
                        ),
                        ("res_exp_s1p", self._dialog_export_s1p, has_sw, "s1p"),
                    ]
                elif sub == 1:
                    tdr = getattr(self, "tdr_plot", None)
                    has_tdr = bool(tdr is not None and tdr.has_data())
                    is_spec = bool(
                        tdr is not None
                        and getattr(tdr, "_view_mode", "profile") == "spectrogram"
                    )
                    csv_key = (
                        "res_exp_wavelet_csv" if is_spec else "res_exp_tdr_csv"
                    )
                    items = [
                        ("res_exp_png", self._dialog_export_tdr_png, has_tdr, "png"),
                        (csv_key, self._dialog_export_tdr_csv, has_tdr, "tdr_csv"),
                    ]
                else:
                    wf = getattr(self, "waterfall_view", None)
                    has_wf = bool(wf is not None and wf.result is not None)
                    items = [
                        (
                            "wf_btn_export_csv",
                            wf.export_csv if wf is not None else (lambda: None),
                            has_wf,
                            "wf_csv",
                        ),
                        (
                            "wf_btn_export_png",
                            wf.export_png if wf is not None else (lambda: None),
                            has_wf,
                            "wf_png",
                        ),
                    ]
            elif tab_idx == 4:
                # Multi-Port / MIMO (only applicable when >= 2 ports)
                n_ports = (
                    len(self._cached_surface_ports())
                    if (has_doc and is_surf)
                    else (
                        sum(len(a.sources) for a in self.doc.antennas)
                        if has_doc
                        else 0
                    )
                )
                if not has_doc or n_ports < 2:
                    visible = False
                else:
                    has_mp = self._last_s_params is not None
                    mp_tab = getattr(self, "multiport_tab", None)
                    has_sp_chart = bool(
                        has_mp
                        and mp_tab is not None
                        and mp_tab.sweep_plot.has_data()
                    )
                    items = [
                        (
                            "res_exp_snp",
                            self.export_touchstone_snp_ui,
                            has_mp,
                            "snp",
                        ),
                        (
                            "res_exp_mimo_csv",
                            self._dialog_export_multiport_csv,
                            has_mp,
                            "mimo_csv",
                        ),
                    ]
                    if has_sp_chart:
                        items.append(
                            (
                                "res_exp_sparam_png",
                                self._dialog_export_multiport_sparam_png,
                                True,
                                "sparam_png",
                            )
                        )
            else:
                visible = False

            menu.clear()
            self.wf_export_csv_act = None
            self.wf_export_png_act = None
            any_enabled = False
            for key, cb, enabled, tag in items:
                act = menu.addAction(self.T(key))
                act.setEnabled(bool(enabled))
                act.triggered.connect(cb)
                if enabled:
                    any_enabled = True
                if tag == "wf_csv":
                    self.wf_export_csv_act = act
                elif tag == "wf_png":
                    self.wf_export_png_act = act

            show_btn = bool(visible and items)
            btn.setVisible(show_btn)
            btn.setEnabled(bool(show_btn and any_enabled))
            btn.setToolTip(
                self.T("res_exp_tip_ready" if any_enabled else "res_exp_tip_nodata")
            )

        def _sync_waterfall_export_btn(self) -> None:
            self._sync_results_export_btn()

        def _resolve_waterfall_context(
            self,
        ) -> tuple[float, float, int, str]:
            f0 = (
                self._active_freq_hz()
                if self.doc is not None
                else 14.15e6
            )
            f1 = f0 * 0.98
            f2 = f0 * 1.02
            if hasattr(self, "sw_start") and hasattr(self, "sw_stop"):
                try:
                    s1 = float(self.sw_start.text()) * 1e6
                    s2 = float(self.sw_stop.text()) * 1e6
                    if s1 > 0.0 and s2 > s1:
                        f1, f2 = s1, s2
                except ValueError:
                    pass
            n_pts = 11
            if hasattr(self, "sw_points"):
                try:
                    n_raw = int(float(self.sw_points.text()))
                    if n_raw >= 2:
                        n_pts = min(n_raw, 51)
                except ValueError:
                    pass
            raw_b = (
                self.backend_combo.current_backend()
                if hasattr(self, "backend_combo")
                else "galerkin_pws"
            )
            is_surf = bool(
                self.doc is not None
                and self.doc.has_surface
                and not any(a.wires for a in self.doc.antennas)
            )
            eff_b = (
                raw_b
                if (is_surf and raw_b in ("gpu_metal", "gpu_dense", "hmat", "auto"))
                else ("rwg_surface" if is_surf else raw_b)
            )
            return f1, f2, n_pts, eff_b

        def _sync_waterfall_context(self) -> None:
            wf = getattr(self, "waterfall_view", None)
            if wf is None:
                return
            f1, f2, n_pts, eff_b = self._resolve_waterfall_context()
            wf.set_context(
                self.doc,
                f_start_hz=f1,
                f_stop_hz=f2,
                n_pts=n_pts,
                backend_name=eff_b,
            )

        def _is_waterfall_visible(self) -> bool:
            return bool(
                hasattr(self, "tabs_out")
                and hasattr(self, "sweep_view_stack")
                and self.tabs_out.currentIndex() == 3
                and self.sweep_view_stack.currentIndex() == 2
            )

        def _ensure_waterfall_computed(self) -> None:
            wf = getattr(self, "waterfall_view", None)
            if wf is None or self.doc is None:
                return
            self._sync_waterfall_context()
            self._on_run_waterfall(wf.current_request())

        def _on_run_waterfall(self, req: dict[str, Any]) -> None:
            from ..model.hashing import document_model_hash

            wf = getattr(self, "waterfall_view", None)
            if wf is None or self.doc is None:
                return
            self._sync_waterfall_context()
            f1, f2, n_pts, eff_b = self._resolve_waterfall_context()
            cut = str(req.get("cut") or wf.cut_combo.currentData() or "az")
            step_deg = float(req.get("step_deg") or wf.step_combo.currentData() or 5.0)
            doc = self.doc
            expected_hash = document_model_hash(doc)
            key = wf.cache_key_for(
                doc,
                cut=cut,
                step_deg=step_deg,
                f_start_hz=f1,
                f_stop_hz=f2,
                n_pts=n_pts,
                backend_name=eff_b,
            )
            cached = wf.lookup_cache(key)
            if cached is not None:
                wf.set_result(cached)
                wf.result_ready.emit(cached)
                return
            if self._worker is not None:
                self._pending_waterfall_req = {
                    "cut": cut,
                    "step_deg": step_deg,
                    "n_pts": n_pts,
                }
                if self._waterfall_running:
                    self._worker.request_cancel()
                return
            lbl_wf = self.T("wf_running")
            b_flag = f" --backend {eff_b}" if eff_b else ""
            self._log_action(
                f"emfieldbench pattern-waterfall {self.project_path or '<project>'} "
                f"--range {f1:g} {f2:g} {n_pts} --cut {cut} --step {step_deg:g}{b_flag}"
            )

            def run(report_progress):
                from ..analysis.waterfall import compute_pattern_waterfall

                worker_ref = self._worker
                cancel_ev = (
                    worker_ref._cancel_event if worker_ref is not None else None
                )
                report_progress(2, lbl_wf)
                res = compute_pattern_waterfall(
                    doc,
                    np.linspace(f1, f2, n_pts),
                    cut=cut,
                    step_deg=step_deg,
                    backend_name=eff_b,
                    progress_cb=lambda frac: report_progress(
                        2 + int(96 * frac), lbl_wf
                    ),
                    cancel_event=cancel_ev,
                )
                report_progress(100, lbl_wf)
                return res

            def show(res) -> None:
                self._waterfall_running = False
                wf.set_busy(False)
                if self.doc is None or document_model_hash(self.doc) != expected_hash:
                    return
                wf.store_cache(key, res)
                wf.set_result(res)
                wf.result_ready.emit(res)
                gmax = (
                    float(np.nanmax(res.gain_dbi))
                    if res.gain_dbi.size
                    else float("nan")
                )
                nf, na = len(res.freqs_hz), len(res.angles_deg)
                self.log(
                    f"waterfall: {res.cut} {res.step_deg:g}° ({nf}×{na}) "
                    f"backend {res.backend}, Gmax {gmax:+.2f} dBi"
                )
                self._log_blank_line()
                self._set_banner("synced")

            def on_fail(msg: str) -> None:
                self._waterfall_running = False
                wf.set_busy(False)
                self._on_failed(msg)

            def on_cancel() -> None:
                self._waterfall_running = False
                wf.set_busy(False)
                if self._pending_waterfall_req is None:
                    self._on_cancelled()

            self._waterfall_running = True
            wf.set_busy(True)
            if not self._start(
                run,
                show,
                on_fail=on_fail,
                on_cancel=on_cancel,
                pass_progress=True,
            ):
                self._waterfall_running = False
                wf.set_busy(False)

        def set_sweep_subview(
            self, mode: str, *, auto_run: bool = True
        ) -> None:
            """Toggle Sweep output tab between Impedance/SWR, TDR, and Pattern Waterfall."""
            m = str(mode).lower()
            idx = 1 if m == "tdr" else (2 if m == "waterfall" else 0)
            if hasattr(self, "sweep_view_stack"):
                self.sweep_view_stack.setCurrentIndex(idx)
            if hasattr(self, "btn_sweep_mode_imp"):
                self.btn_sweep_mode_imp.setChecked(idx == 0)
            if hasattr(self, "btn_sweep_mode_tdr"):
                self.btn_sweep_mode_tdr.setChecked(idx == 1)
            if hasattr(self, "btn_sweep_mode_wf"):
                self.btn_sweep_mode_wf.setChecked(idx == 2)
            if hasattr(self, "sweep_clear_pins_btn"):
                self.sweep_clear_pins_btn.setVisible(idx == 0)
            if hasattr(self, "btn_vna_math"):
                self.btn_vna_math.setVisible(idx == 0)
            if hasattr(self, "tdr_hdr_bar"):
                self.tdr_hdr_bar.setVisible(idx == 1)
            if hasattr(self, "wf_cam_bar"):
                self.wf_cam_bar.setVisible(idx == 2)
            self._sync_plane_chips()
            self._sync_waterfall_export_btn()
            if idx == 2:
                self._sync_waterfall_context()
                if auto_run and self.doc is not None:
                    self._ensure_waterfall_computed()

        def _focus_solve_feedline(self) -> None:
            """Jump to Left Solve / Sweep panel to adjust the Reference Plane / Feedline."""
            if self._settings.default_layout == "chart":
                self.set_layout_mode("side_by_side", persist=False)
            if hasattr(self, "tabs") and self.tabs.count() > 3:
                self.tabs.setCurrentIndex(3)

        def _sync_plane_chips(self) -> None:
            chip = getattr(self, "plane_status_chip", None)
            if chip is None:
                return
            bar = getattr(self, "feedline_bar", None)
            txt = bar.short_chip_text() if bar is not None else ""
            if not txt:
                chip.setVisible(False)
                return
            tab_idx = self.tabs_out.currentIndex() if hasattr(self, "tabs_out") else -1
            on_smith = tab_idx == 2
            on_sweep_fl = (
                tab_idx == 3
                and hasattr(self, "sweep_view_stack")
                and self.sweep_view_stack.currentIndex() in (0, 1)
            )
            chip.setText(txt)
            chip.setVisible(bool(on_smith or on_sweep_fl))

        # -- AFB-03: Reference Plane bar sync (zero solver calls, never mutates Solution.zin)
        def _on_feedline_bar_changed(self, source_bar) -> None:
            from ..analysis.feedline import CABLE_PRESETS

            shack = source_bar.is_shack_plane()
            spec = source_bar.current_spec(
                zref_ohm=(
                    float(self.doc.setup.zref_ohm)
                    if self.doc is not None
                    else 50.0
                )
            )
            source_bar.apply_palette(self._pal)
            if shack and hasattr(self, "tdr_plot"):
                preset = CABLE_PRESETS.get(spec.cable)
                if preset is not None:
                    self.tdr_plot.set_vf_value(preset.vf)
            self._sync_plane_chips()
            self._refresh_feedline_views()

        def _refresh_feedline_views(self) -> None:
            """Redraw Smith + Sweep displayed traces for the active Reference Plane
            without ever mutating ``_last_sweep`` or ``Solution.zin``."""
            from dataclasses import replace

            from ..analysis.feedline import sweep_transform, transform

            bar = getattr(self, "smith_feedline_bar", None)
            shack = bool(bar is not None and bar.is_shack_plane())
            zref = (
                float(self.doc.setup.zref_ohm)
                if self.doc is not None
                else 50.0
            )
            ds = self._last_sweep
            badge_res = None
            disp_ds = ds
            if shack and bar is not None and self.doc is not None:
                spec = bar.current_spec(zref_ohm=zref)
                f_des = self._active_freq_hz()
                z_des = None
                if self._last_solve_payload is not None:
                    z_des = complex(self._last_solve_payload["zin"])
                elif ds is not None and ds.points:
                    pt0 = min(ds.points, key=lambda p: abs(p.freq_hz - f_des))
                    z_des = complex(pt0.zin_ohm)
                    f_des = float(pt0.freq_hz)
                if z_des is not None:
                    with contextlib.suppress(ValueError):
                        badge_res = transform(z_des, f_des, spec)
                if ds is not None and ds.points:
                    try:
                        fl_pts = sweep_transform(ds.points, spec)
                        new_points = tuple(
                            replace(
                                pt,
                                zin_ohm=r.z_shack,
                                swr=r.swr_shack,
                            )
                            for pt, r in zip(ds.points, fl_pts, strict=True)
                        )
                        disp_ds = replace(ds, points=new_points)
                    except ValueError:
                        disp_ds = ds

            bar = getattr(self, "feedline_bar", None)
            if bar is not None:
                bar.set_result_badge(badge_res)
            self._sync_plane_chips()

            self._refresh_embedded_smith(display_ds=disp_ds)
            if hasattr(self, "sweep_plot"):
                self.sweep_plot.set_baseline_sweep(ds if shack else None)
                if disp_ds is not None:
                    self.sweep_plot.set_sweep(disp_ds)
                else:
                    self.sweep_plot.clear()
            if hasattr(self, "sweep_legend_strip"):
                self.sweep_legend_strip.set_design_readout(
                    self.sweep_plot.design_readout_text()
                )
                self.sweep_legend_strip.set_trace_available("matched", shack)
                self.sweep_legend_strip.set_trace_available(
                    "mask", bool(getattr(self.sweep_plot, "_limit_rules", None))
                )
                self.sweep_legend_strip.set_trace_available(
                    "reference",
                    getattr(self.sweep_plot, "_compare_ds", None) is not None,
                )
            self._sync_waterfall_context()
            if hasattr(self, "tdr_plot"):
                if disp_ds is not None and len(disp_ds.points) >= 8:
                    from ..analysis.derived import reflection_coefficient

                    freqs_hz = [float(pt.freq_hz) for pt in disp_ds.points]
                    gammas = [
                        reflection_coefficient(pt.zin_ohm, zref)
                        for pt in disp_ds.points
                    ]
                    self.tdr_plot.set_sweep_data(freqs_hz, gammas, z0_ohm=zref)
                else:
                    self.tdr_plot.clear()
            self._refresh_vna_delta()
            self._refresh_trace_math()
            self._sync_results_export_btn()

        # -- AFB-09: NanoVNA .s1p Live Overlay, Trace Math & Alignment -----
        def _toggle_vna_bar(self) -> None:
            if not hasattr(self, "vna_bar"):
                return
            vis = (
                bool(self.btn_vna_math.isChecked())
                if hasattr(self, "btn_vna_math")
                else (not self.vna_bar.isVisible())
            )
            self.vna_bar.setVisible(vis)

        def import_vna_s1p(self, path: str) -> bool:
            if not hasattr(self, "vna_bar"):
                return False
            zref = (
                self._active_zref_ohm()
                if hasattr(self, "_active_zref_ohm")
                else 50.0
            )
            ok = self.vna_bar.load_file(path, zref_ohm=zref)
            if hasattr(self, "btn_vna_math"):
                self.btn_vna_math.setChecked(True)
            self.vna_bar.setVisible(True)
            if ok:
                self._log_action(
                    f"emfieldbench vna-import {path} --zref {zref:g}"
                )
            return ok

        def import_vna_s1p_dialog(self) -> bool:
            path, _ = QFileDialog.getOpenFileName(
                self,
                self.T("dlg_import_s1p"),
                str(self._start_dir() or "."),
                "Touchstone 1-port (*.s1p);;All files (*)",
            )
            if not path:
                return False
            self._remember_dir(path)
            if hasattr(self, "tabs_out") and self.tabs_out.count() > 3:
                self.tabs_out.setCurrentIndex(3)
                self.set_sweep_subview("impedance", auto_run=False)
            return self.import_vna_s1p(path)

        def _on_vna_data_changed(self, ts: Any) -> None:
            if hasattr(self, "sweep_plot"):
                self.sweep_plot.set_vna_overlay(ts)
            if hasattr(self, "smith_plot"):
                self.smith_plot.set_vna_trace(
                    ts.gamma if ts is not None else None
                )
            self._refresh_vna_delta()
            self._refresh_trace_math()

        def _refresh_vna_delta(self) -> None:
            bar = getattr(self, "vna_bar", None)
            if bar is None:
                return
            ts = bar.vna_data
            ds = self._last_sweep
            if ts is None or ds is None or len(ds.points) < 2:
                bar.set_delta_summary(None)
                return
            from ..analysis.trace_math import compute_vna_delta

            sim_f = np.array([float(p.freq_hz) for p in ds.points], dtype=float)
            sim_z = np.array([complex(p.zin_ohm) for p in ds.points], dtype=complex)
            try:
                delta = compute_vna_delta(
                    sim_f,
                    sim_z,
                    ts.freqs_hz,
                    ts.gamma,
                    zref_ohm=float(ds.zref_ohm),
                    design_freq_hz=self._active_freq_hz(),
                )
            except ValueError:
                bar.set_delta_summary(None)
                return
            bar.set_delta_summary(delta)

        def _trace_series_for_key(
            self, key: str
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
            """Return ``(freqs_hz, zin_ohm, swr)`` for Trace Math picker key."""
            if key == "sim":
                ds = self._last_sweep
                if ds is None or len(ds.points) < 2:
                    return None
                return (
                    np.array([float(p.freq_hz) for p in ds.points], dtype=float),
                    np.array([complex(p.zin_ohm) for p in ds.points], dtype=complex),
                    np.array([float(p.swr) for p in ds.points], dtype=float),
                )
            if key == "vna":
                ts = getattr(getattr(self, "vna_bar", None), "vna_data", None)
                if ts is None or len(ts.freqs_hz) < 2:
                    return None
                return (
                    np.asarray(ts.freqs_hz, dtype=float),
                    np.asarray(ts.z_ohm, dtype=complex),
                    np.asarray(ts.swr, dtype=float),
                )
            if key == "matched":
                ds = getattr(self.sweep_plot, "_ds", None)
                if ds is None or len(ds.points) < 2:
                    return None
                return (
                    np.array([float(p.freq_hz) for p in ds.points], dtype=float),
                    np.array([complex(p.zin_ohm) for p in ds.points], dtype=complex),
                    np.array([float(p.swr) for p in ds.points], dtype=float),
                )
            if key == "ref":
                cds = getattr(self.sweep_plot, "_compare_ds", None)
                if cds is None or len(cds.points) < 2:
                    return None
                return (
                    np.array([float(p.freq_hz) for p in cds.points], dtype=float),
                    np.array([complex(p.zin_ohm) for p in cds.points], dtype=complex),
                    np.array([float(p.swr) for p in cds.points], dtype=float),
                )
            return None

        def _refresh_trace_math(self) -> None:
            bar = getattr(self, "vna_bar", None)
            if bar is None or not hasattr(self, "sweep_plot"):
                return
            st = bar.trace_math_state()
            op = st.get("op", "off")
            if op == "off":
                self.sweep_plot.set_trace_math_curve(None, None)
                return
            from ..analysis.trace_math import (
                impedance_error,
                interpolate_trace,
                trace_diff,
                xpd,
            )

            if op == "xpd":
                self.sweep_plot.set_trace_math_curve(None, None)
                raw2d = getattr(self, "_last_2d_raw", None)
                if raw2d is not None and hasattr(self, "pattern_plot"):
                    from ..analysis.derived import component_gain_dbi

                    ds2 = raw2d["ds"]
                    p_ref = float(ds2.extras.get("p_acc_w", 0.0) or 0.0)
                    if p_ref > 0.0:
                        gv = component_gain_dbi(ds2.e_theta, p_ref)
                        gh = component_gain_dbi(ds2.e_phi, p_ref)
                        fin = np.isfinite(gv) & np.isfinite(gh)
                        if np.any(fin):
                            gv_c = np.where(fin, gv, -120.0)
                            gh_c = np.where(fin, gh, -120.0)
                            co = np.maximum(gv_c, gh_c)
                            cr = np.minimum(gv_c, gh_c)
                            xpd_arr = xpd(co, cr)
                            self.log(
                                f"trace math XPD: max={float(np.max(xpd_arr[fin])):.2f} dB, "
                                f"median={float(np.median(xpd_arr[fin])):.2f} dB"
                            )
                return

            sa = self._trace_series_for_key(st.get("a", "sim"))
            sb = self._trace_series_for_key(st.get("b", "vna"))
            if sa is None or sb is None:
                self.sweep_plot.set_trace_math_curve(None, None)
                return
            fa, za, swra = sa
            fb, zb, swrb = sb
            lo = max(float(fa[0]), float(fb[0]))
            hi = min(float(fa[-1]), float(fb[-1]))
            mask = (fa >= lo) & (fa <= hi)
            if int(np.sum(mask)) < 2:
                self.sweep_plot.set_trace_math_curve(None, None)
                return
            f_ov = fa[mask]
            if op == "z_err":
                zb_i = interpolate_trace(fb, zb, f_ov)
                fin = np.isfinite(za[mask].real) & np.isfinite(zb_i.real)
                if int(np.sum(fin)) < 2:
                    self.sweep_plot.set_trace_math_curve(None, None)
                    return
                vals = impedance_error(za[mask][fin], zb_i[fin])
                self.sweep_plot.set_trace_math_curve(
                    f_ov[fin] / 1e6, vals, label="|Z_A − Z_B|", unit="Ω"
                )
            elif op == "diff":
                swrb_i = interpolate_trace(fb, swrb, f_ov)
                fin = np.isfinite(swra[mask]) & np.isfinite(swrb_i)
                if int(np.sum(fin)) < 2:
                    self.sweep_plot.set_trace_math_curve(None, None)
                    return
                vals = trace_diff(swra[mask][fin], swrb_i[fin])
                self.sweep_plot.set_trace_math_curve(
                    f_ov[fin] / 1e6, vals, label="ΔSWR (A − B)", unit=""
                )

        def open_alignment_dialog(
            self, *, exec_dialog: bool = True, basis: Any = None
        ):
            """Open AFB-09 Vector Phasing / Beam Alignment dialog (wire multi-source)."""
            from ..model.errors import ModelGuardError
            from .alignment_dialog import AlignmentDialog

            if self.doc is None:
                self.log("error: align: no project loaded")
                return None
            if self._is_surface_doc():
                self.log(
                    "error: align: vector phasing applies to multi-source wire arrays only"
                )
                return None
            n_src = sum(len(a.sources) for a in self.doc.antennas)
            if n_src < 2:
                self.log(
                    "error: align: vector phasing requires at least two wire sources"
                )
                return None
            freq_hz = self._active_freq_hz()
            backend = self.backend_combo.current_backend()
            try:
                dlg = AlignmentDialog(
                    self.doc,
                    freq_hz,
                    basis=basis,
                    backend_name=backend,
                    palette=self._pal,
                    lang=self.lang,
                    parent=self,
                )
            except (ModelGuardError, ValueError) as exc:
                self.log(f"error: align: {exc}")
                return None

            def _on_apply(new_doc, summary: str) -> None:
                weights_txt = ",".join(
                    f"{src.voltage_v:g}@{src.phase_deg:g}deg"
                    for a in new_doc.antennas
                    for src in a.sources
                )
                cli_tgt = (
                    str(self.project_path) if self.project_path else "<project>"
                )
                self._log_action(
                    f'emfieldbench align {cli_tgt} --weights "{weights_txt}" '
                    f"--freq {freq_hz:g}"
                )
                self.apply_candidate(new_doc.to_dict(), summary)

            dlg.apply_requested.connect(_on_apply)
            if exec_dialog:
                self._present_dialog(dlg)
            return dlg

        # -- AFB-05: Multi-Port / MIMO output tab -------------------------
        def _build_multiport_tab(self) -> None:
            from .multiport_tab import MultiPortTabWidget

            self.multiport_tab = MultiPortTabWidget(
                lang=self.lang, pal=self._pal)
            self.multiport_tab.compute_requested.connect(
                self.compute_multiport_ui)
            self.multiport_tab.export_touchstone_requested.connect(
                self.export_touchstone_snp_ui)
            self._add_tab(self.multiport_tab, "tab_multiport", out=True)
            self._refresh_multiport_tab()

        def _refresh_multiport_tab(self) -> None:
            if not hasattr(self, "multiport_tab"):
                return
            if self.doc is None:
                self.multiport_tab.set_refusal(self.T("mp_refusal_default"))
                return
            is_surf = self._is_surface_doc()
            if is_surf:
                n_ports = len(self._cached_surface_ports())
                if n_ports < 2:
                    self.multiport_tab.set_refusal(self.T("mp_refusal_surface"))
                    return
            else:
                n_ports = sum(len(a.sources) for a in self.doc.antennas)
                if n_ports < 2:
                    self.multiport_tab.set_refusal(self.T("mp_refusal_default"))
                    return
            if self._last_s_params is not None:
                self.multiport_tab.set_results(
                    self._last_s_params,
                    mimo_report=self._last_mimo,
                    sweep_results=self._last_s_sweep,
                )
            else:
                tag = " (3D RWG)" if is_surf else ""
                self.multiport_tab.show_ready(
                    f"{n_ports}-port{tag} · {self._active_freq_hz() / 1e6:.2f} MHz"
                )
            self._sync_results_export_btn()

        def compute_multiport_ui(self, *, include_sweep: bool = False) -> bool:
            """Compute N-port S-parameters + MIMO ECC for the active project (AFB-05)."""
            from ..analysis.multiport import (
                compute_mimo_from_doc,
                sweep_s_params,
            )

            if self.doc is None:
                return False
            is_surf = self._is_surface_doc()
            if is_surf:
                ports = self._cached_surface_ports()
                n_src = len(ports)
                if n_src < 2:
                    self.multiport_tab.set_refusal(self.T("mp_refusal_surface"))
                    return False
                source_weights = [complex(p.nominal_weight) for p in ports]
            else:
                all_sources = [s for a in self.doc.antennas for s in a.sources]
                n_src = len(all_sources)
                if n_src < 2:
                    self.multiport_tab.set_refusal(self.T("mp_refusal_default"))
                    return False
                source_weights = [
                    complex(
                        float(s.voltage_v) * math.cos(math.radians(float(s.phase_deg))),
                        float(s.voltage_v) * math.sin(math.radians(float(s.phase_deg))),
                    )
                    for s in all_sources
                ]
            if not any(abs(w) > 0.0 for w in source_weights):
                source_weights = [1.0 + 0j] * n_src

            doc_snap = self.doc
            freq_hz = self._active_freq_hz()
            backend = (
                self.backend_combo.current_backend()
                if hasattr(self, "backend_combo")
                else "galerkin_pws"
            )
            if is_surf:
                if backend not in ("rwg_surface", "gpu_metal", "gpu_dense", "hmat"):
                    backend = "rwg_surface"
            elif not backend or backend == "auto":
                backend = "galerkin_pws"

            if (
                self._last_s_params is not None
                and self._last_s_params.n_ports == n_src
                and any(abs(w) > 0.0 for w in self.multiport_tab.current_weights())
            ):
                weights = self.multiport_tab.current_weights()
            else:
                weights = list(source_weights)

            sweep_wanted = bool(
                include_sweep
                or (
                    hasattr(self, "multiport_tab")
                    and self.multiport_tab.include_sweep_chk.isChecked()
                )
            )
            if sweep_wanted:
                if self._last_sweep is not None and len(self._last_sweep.freqs_hz) >= 2:
                    sweep_freqs = list(self._last_sweep.freqs_hz)
                else:
                    try:
                        f0 = float(self.f0_edit.text()) * 1e6
                        f1 = float(self.f1_edit.text()) * 1e6
                        n_pts = max(5, min(11, int(self.fpts_spin.value())))
                        if f0 > 0 and f1 > f0:
                            step = (f1 - f0) / (n_pts - 1)
                            sweep_freqs = [f0 + i * step for i in range(n_pts)]
                        else:
                            sweep_freqs = []
                    except (ValueError, AttributeError):
                        sweep_freqs = []
            else:
                sweep_freqs = []
            prev_banner = getattr(self, "_banner_state", "pending")
            cli_tgt = str(self.project_path) if self.project_path else "<project>"
            self._log_action(
                f"emfieldbench s-params {cli_tgt} "
                f"--freq {freq_hz:g} --backend {backend} --mimo"
            )

            def run():
                s_res, mimo = compute_mimo_from_doc(
                    doc_snap,
                    freq_hz,
                    backend_name=backend,
                    weights=weights,
                    zenith_step_deg=5.0,
                    azimuth_step_deg=5.0,
                )
                sw_res = (
                    sweep_s_params(
                        doc_snap,
                        sweep_freqs,
                        backend_name=backend,
                        weights=weights,
                    )
                    if len(sweep_freqs) >= 2
                    else []
                )
                return s_res, mimo, sw_res

            def show(res) -> None:
                s_res, mimo, sw_res = res
                self._last_s_params = s_res
                self._last_mimo = mimo
                self._last_s_sweep = sw_res
                self.multiport_tab.set_results(
                    s_res,
                    mimo_report=mimo,
                    sweep_results=sw_res,
                    source_weights=source_weights,
                )
                iso01 = s_res.isolation_db(0, 1)
                self.log(
                    f"s-params: {s_res.n_ports}×{s_res.n_ports}, "
                    f"S11={s_res.s_db()[0, 0]:.2f} dB, "
                    f"Iso(1,2)={iso01:.2f} dB, "
                    f"ECC(1,2)={mimo.ecc[0, 1]:.4f}, "
                    f"TARC={mimo.tarc:.4f}"
                )
                restored = (
                    prev_banner
                    if prev_banner not in ("computing", "error")
                    else ("synced_all" if self._last_solve_payload is not None else "pending")
                )
                self._set_banner(restored)
                self._sync_activity_pill()
                self._sync_results_export_btn()

            return bool(self._start(run, show))

        def export_touchstone_snp_ui(self) -> None:
            from ..analysis.multiport import write_touchstone_snp

            if self._last_s_params is None:
                return
            n = self._last_s_params.n_ports
            ext = f"s{n}p"
            path_str, _ = QFileDialog.getSaveFileName(
                self,
                self.T("mp_export_snp"),
                self._default_export_path("antenna", f".{ext}", for_export=True),
                f"Touchstone (*.{ext});;All files (*)",
            )
            if not path_str:
                return
            results = (
                self._last_s_sweep
                if len(self._last_s_sweep) >= 2
                else [self._last_s_params]
            )
            write_touchstone_snp(results, Path(path_str), force=True)
            cli_tgt = str(self.project_path) if self.project_path else "<project>"
            self._log_action(
                f"emfieldbench s-params {cli_tgt} --out {path_str}"
            )
            self.log(f"exported Touchstone .{ext} -> {path_str}")

        # -- AFB-01: History / Git Revisions Tab & Compare Overlay ---------
        def _build_history_tab(self) -> None:
            from .history_tab import HistoryTabWidget

            self.history_tab = HistoryTabWidget(
                palette=self._pal, lang=self.lang)
            self.history_tab.commit_requested.connect(self.commit_revision_ui)
            self.history_tab.branch_requested.connect(self.create_branch_ui)
            self.history_tab.preset_branch_requested.connect(
                self.open_preset_branch_dialog
            )
            self.history_tab.checkout_requested.connect(
                self.checkout_revision_ui)
            self.history_tab.pin_overlay_requested.connect(
                self._on_pin_compare_overlay)
            self._history_tab_idx = self.tabs.count()
            self._add_tab(self.history_tab, "tab_history")

        def _refresh_history_tab(self) -> None:
            if hasattr(self, "history_tab"):
                self.history_tab.set_document(
                    self.doc, pinned_rev_id=self._pinned_rev_id)

        def _clear_compare_overlay(self) -> None:
            self._pinned_rev_id = None
            if hasattr(self, "sweep_plot"):
                self.sweep_plot.set_compare_sweep(None)
            if hasattr(self, "smith_plot"):
                self.smith_plot.set_compare_trace([])
            if hasattr(self, "pattern_plot"):
                self.pattern_plot.set_compare_curve(None, None)

        def _current_metrics_summary(self) -> dict[str, Any] | None:
            """Return synced metrics summary from the latest solve, or None."""
            from ..model.hashing import document_model_hash

            if self.doc is None or not self._last_solve_payload:
                return None
            cur_h = f"sha256:{document_model_hash(self.doc)}"
            if self._last_solve_payload.get("model_hash") != cur_h:
                return None
            zin = self._last_solve_payload.get("zin")
            out: dict[str, Any] = {
                "freq_hz": float(self.doc.meta.freq_hz),
                "swr": float(self._last_solve_payload["swr"]),
            }
            if zin is not None:
                z = complex(zin)
                out["zin_ohm"] = {"r_ohm": z.real, "x_ohm": z.imag}
            if self._last_2d_raw and isinstance(self._last_2d_raw.get("ds"), object):
                ex = getattr(self._last_2d_raw["ds"], "extras", None) or {}
                if ex.get("max_gain_dbi") is not None:
                    out["max_gain_dbi"] = float(ex["max_gain_dbi"])
                if ex.get("fb_db") is not None:
                    out["fb_db"] = float(ex["fb_db"])
            return out

        def commit_revision_ui(self, message: str) -> str | None:
            from ..core.revisions import commit_revision

            if self.doc is None:
                self.log("error: no project loaded")
                return None
            try:
                rev_id = commit_revision(
                    self.doc, message, metrics=self._current_metrics_summary())
            except ValueError as exc:
                self.log(f"error: rev commit: {exc}")
                return None
            self._log_action(
                f'emfieldbench rev commit {self.project_path or "<project>"} '
                f'-m "{message}"')
            self._mark_project_dirty()
            self._refresh_history_tab()
            return rev_id

        def create_branch_ui(
            self, branch_name: str, from_rev_id: str | None = None
        ) -> str | None:
            from ..core.revisions import create_branch

            if self.doc is None:
                self.log("error: no project loaded")
                return None
            try:
                name = create_branch(
                    self.doc, branch_name, from_rev_id=from_rev_id)
            except ValueError as exc:
                self.log(f"error: rev branch: {exc}")
                return None
            flag = f" --from {from_rev_id}" if from_rev_id else ""
            self._log_action(
                f"emfieldbench rev branch {self.project_path or '<project>'} "
                f"{name}{flag}")
            self._mark_project_dirty()
            self._refresh_history_tab()
            return name

        def _default_sweep_span_for_doc(
            self, doc: AntennaDocument
        ) -> tuple[float, float, int]:
            """Compute default sweep ``(start_mhz, stop_mhz, n_pts)`` covering all limits."""
            from ..analysis.limits import parse_limits

            f0_mhz = float(doc.meta.freq_hz) / 1e6
            lo_mhz = f0_mhz * 0.98
            hi_mhz = f0_mhz * 1.02
            n_pts = 11
            raw_limits = list(doc.setup.limits or ())
            if not raw_limits:
                return lo_mhz, hi_mhz, n_pts
            try:
                rules = parse_limits(raw_limits)
            except Exception:
                return lo_mhz, hi_mhz, n_pts
            min_band_mhz: float | None = None
            expanded = False
            for r in rules:
                if r.f_min_hz is not None and r.f_min_hz > 0.0:
                    f_lo = float(r.f_min_hz) / 1e6
                    if f_lo < lo_mhz:
                        lo_mhz = f_lo
                        expanded = True
                if r.f_max_hz is not None and r.f_max_hz > 0.0:
                    f_hi = float(r.f_max_hz) / 1e6
                    if f_hi > hi_mhz:
                        hi_mhz = f_hi
                        expanded = True
                if (
                    r.f_min_hz is not None
                    and r.f_max_hz is not None
                    and r.f_max_hz > r.f_min_hz
                ):
                    bw = (float(r.f_max_hz) - float(r.f_min_hz)) / 1e6
                    if min_band_mhz is None or bw < min_band_mhz:
                        min_band_mhz = bw
            if expanded or min_band_mhz is not None:
                span = max(hi_mhz - lo_mhz, 1e-6)
                step_target = (
                    min_band_mhz / 2.0
                    if (min_band_mhz is not None and min_band_mhz > 0.0)
                    else span / 14.0
                )
                n_pts = max(15, min(31, int(math.ceil(span / max(step_target, 1e-6))) + 1))
            return lo_mhz, hi_mhz, n_pts

        def _apply_default_sweep_fields(self, doc: AntennaDocument) -> None:
            lo_mhz, hi_mhz, n_pts = self._default_sweep_span_for_doc(doc)
            self.sw_start.setText(f"{lo_mhz:g}")
            self.sw_stop.setText(f"{hi_mhz:g}")
            self.sw_points.setText(str(n_pts))

        @staticmethod
        def _augment_sweep_freqs_for_limits(
            doc: AntennaDocument, freqs: np.ndarray
        ) -> np.ndarray:
            """Ensure single-frequency pin rules inside ``[freqs[0], freqs[-1]]`` are sampled."""
            from ..analysis.limits import parse_limits

            raw_limits = list(doc.setup.limits or ())
            if not raw_limits or freqs.size == 0:
                return freqs
            try:
                rules = parse_limits(raw_limits)
            except Exception:
                return freqs
            f_lo = float(freqs[0])
            f_hi = float(freqs[-1])
            extras: list[float] = []
            for r in rules:
                if (
                    r.f_min_hz is not None
                    and r.f_max_hz is not None
                    and abs(float(r.f_max_hz) - float(r.f_min_hz)) <= 1.0
                ):
                    f_pin = float(r.f_min_hz)
                    if f_lo <= f_pin <= f_hi and not np.any(
                        np.abs(freqs - f_pin) <= 1.0
                    ):
                        extras.append(f_pin)
            if not extras:
                return freqs
            return np.sort(np.unique(np.concatenate([freqs, np.asarray(extras, dtype=float)])))

        def _sync_freq_zref_fields_from_doc(
            self, doc: AntennaDocument, *, default_pol: str | None = None
        ) -> None:
            """Sync Solve/Sweep frequency, Zref, and optional polarization fields."""
            self.freq_edit.setText(f"{doc.meta.freq_hz / 1e6:g}")
            self.zref_edit.setText(f"{doc.setup.zref_ohm:g}")
            self._apply_default_sweep_fields(doc)
            if default_pol is not None:
                self.set_polarization_mode(default_pol)

        def checkout_revision_ui(self, target: str) -> bool:
            from ..core.revisions import checkout_revision

            if self.doc is None:
                self.log("error: no project loaded")
                return False
            self._push_history()
            try:
                checkout_revision(self.doc, target)
            except ValueError as exc:
                if self._undo_stack:
                    self._undo_stack.pop()
                self.log(f"error: rev checkout: {exc}")
                return False
            self._clear_compare_overlay()
            self._sync_freq_zref_fields_from_doc(self.doc)
            self._log_action(
                f"emfieldbench rev checkout {self.project_path or '<project>'} "
                f"{target}")
            self._commit_doc(self.doc, f"checked out {target}")
            self._sync_preset_selection_for_doc(
                self.doc, from_external_load=True
            )
            self._reset_wire_table_selection_and_batch()
            return True

        def apply_preset_on_new_branch_ui(
            self,
            key: str,
            branch_name: str | None = None,
            *,
            force_auto: bool = False,
        ) -> str | None:
            """Apply preset ``key`` inside the current project on a new branch.

            Preserves ``self.project_path``, all existing branches/revisions,
            and snapshots any uncommitted changes on the current branch first.
            """
            from .. import presets as P
            from ..core.revisions import (
                apply_model_on_new_branch,
                unique_branch_name,
            )

            if self.doc is None:
                self.log("error: no project loaded")
                return None
            entry = P.find_preset(key)
            if entry is None:
                self.log(f"error: preset {key!r} not found")
                return None
            try:
                pdoc = P.preset_document(entry)
            except (ValueError, TypeError) as exc:
                self.log(f"error: preset {key}: {exc}")
                return None
            pdoc.meta.emfieldbench_version = __version__
            target_branch = (
                str(branch_name).strip()
                if branch_name and str(branch_name).strip()
                else unique_branch_name(self.doc, f"preset/{key}")
            )
            self._push_history()
            try:
                res = apply_model_on_new_branch(
                    self.doc,
                    pdoc,
                    target_branch,
                    message=f"Apply preset: {entry['title']} ({key})",
                    current_metrics=self._current_metrics_summary(),
                )
            except ValueError as exc:
                if self._undo_stack:
                    self._undo_stack.pop()
                self.log(f"error: preset branch: {exc}")
                return None

            if self._pinned_experimental_backend is not None:
                self._pinned_experimental_backend = None
                self._rebuild_backend_combos()
            self._clear_compare_overlay()
            self._sync_freq_zref_fields_from_doc(
                self.doc,
                default_pol=str(entry.get("default_pol") or "total"),
            )
            self._log_action(
                f"emfieldbench rev branch {self.project_path or '<project>'} "
                f"{res['branch']} --preset {key}"
            )
            self._commit_doc(
                self.doc,
                f"preset {key} applied on branch {res['branch']}",
            )
            self._reset_wire_table_selection_and_batch()
            self._set_last_applied_preset(key)
            self._update_window_title()
            if hasattr(self, "_toast"):
                self._toast.show_message(
                    self.T("toast_preset_branched").format(
                        preset=entry["title"], branch=res["branch"]
                    ),
                    kind="ok",
                )
            if force_auto or self._auto_compute:
                self.analyze_all(preserve_view=False)
            return str(res["branch"])

        def _build_preset_branch_dialog(
            self,
            preset_key: str | None = None,
            *,
            allow_replace: bool = False,
        ) -> tuple[QDialog, PresetComboBox, QLineEdit, dict[str, str | None]]:
            """Construct the grouped New-Branch-from-Preset modal dialog."""
            from PySide6.QtWidgets import QFormLayout

            from .. import presets as P
            from ..core.revisions import unique_branch_name

            grouped = P.grouped_presets()
            dlg = QDialog(self)
            dlg.setWindowTitle(self.T("hist_preset_dlg_title"))
            dlg.setMinimumWidth(460)
            vlay = QVBoxLayout(dlg)
            form = QFormLayout()
            combo = PresetComboBox(dlg, palette=self._pal)
            combo.setMinimumWidth(320)
            combo.set_on_collapsed_changed(self._on_preset_groups_changed)
            self._populate_preset_combo(combo, grouped)

            init_key = preset_key or self._preset_key() or "dipole_20m"
            self._select_combo_key(combo, init_key)
            combo.set_last_applied_key(self._last_applied_preset_key)

            branch_edit = QLineEdit(dlg)
            cur_k = str(combo.currentData() or init_key)
            branch_edit.setText(unique_branch_name(self.doc, f"preset/{cur_k}"))

            state: dict[str, str | None] = {"action": None, "last_key": cur_k}

            def _sync_default_branch() -> None:
                k = combo.currentData()
                if k:
                    state["last_key"] = str(k)
                    branch_edit.setText(
                        unique_branch_name(self.doc, f"preset/{k}")
                    )
                elif state["last_key"]:
                    self._select_combo_key(combo, state["last_key"])

            combo.currentIndexChanged.connect(lambda _i: _sync_default_branch())
            form.addRow(self.T("hist_preset_dlg_preset"), combo)
            form.addRow(self.T("hist_preset_dlg_branch"), branch_edit)
            vlay.addLayout(form)

            btn_row = QHBoxLayout()
            btn_row.setSpacing(8)
            if allow_replace:
                btn_replace = QPushButton(self.T("hist_preset_btn_replace"), dlg)
                btn_replace.setObjectName("ToolButton")
                btn_replace.setFixedHeight(28)

                def _choose_replace() -> None:
                    state["action"] = "replace"
                    dlg.accept()

                btn_replace.clicked.connect(_choose_replace)
                btn_row.addWidget(btn_replace)
            btn_row.addStretch(1)

            btn_cancel = QPushButton(self.T("tol_btn_cancel"), dlg)
            btn_cancel.setObjectName("ToolButton")
            btn_cancel.setFixedHeight(28)
            btn_cancel.clicked.connect(dlg.reject)

            btn_apply = QPushButton(self.T("hist_preset_btn_apply"), dlg)
            btn_apply.setObjectName("PrimaryButton")
            btn_apply.setDefault(True)
            btn_apply.setFixedHeight(28)

            def _choose_branch() -> None:
                state["action"] = "branch"
                dlg.accept()

            btn_apply.clicked.connect(_choose_branch)
            btn_row.addWidget(btn_cancel)
            btn_row.addWidget(btn_apply)
            vlay.addLayout(btn_row)
            return dlg, combo, branch_edit, state

        def _prompt_preset_branch_dialog(
            self,
            preset_key: str | None = None,
            *,
            allow_replace: bool = False,
        ) -> tuple[str, str, str] | None:
            """Execute the grouped preset-branch dialog.

            Returns ``("branch", key, branch_name)``, ``("replace", key, "")``,
            or ``None`` if cancelled.
            """
            if self.doc is None:
                self.log("error: no project loaded")
                return None
            dlg, combo, branch_edit, state = self._build_preset_branch_dialog(
                preset_key=preset_key, allow_replace=allow_replace
            )
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return None
            chosen_key = str(combo.currentData() or state.get("last_key") or "")
            if not chosen_key:
                return None
            if state.get("action") == "replace":
                return ("replace", chosen_key, "")
            chosen_branch = branch_edit.text().strip()
            if not chosen_branch:
                return None
            return ("branch", chosen_key, chosen_branch)

        def open_preset_branch_dialog(
            self,
            preset_key: str | None = None,
            *,
            allow_replace: bool = False,
            force_auto: bool = True,
        ) -> str | None:
            """Modal dialog to pick a grouped preset + branch name inside the current project."""
            res = self._prompt_preset_branch_dialog(
                preset_key=preset_key, allow_replace=allow_replace
            )
            if res is None:
                return None
            action, chosen_key, chosen_branch = res
            if action == "replace":
                self._select_combo_key(self.top_preset_combo, chosen_key)
                self._on_preset_pick()
                self._on_preset_load(force_auto=force_auto)
                return None
            return self.apply_preset_on_new_branch_ui(
                chosen_key, chosen_branch, force_auto=force_auto
            )

        def _on_pin_compare_overlay(self, rev_id: str | None) -> None:
            import copy as _copy

            if not rev_id or self.doc is None or rev_id not in self.doc.revisions:
                self._clear_compare_overlay()
                return
            self._pinned_rev_id = rev_id
            rec = self.doc.revisions[rev_id]
            mhash = rec["model_hash"]
            cached = self._compare_overlay_cache.get(mhash)
            if cached is not None:
                self._apply_compare_overlay_data(cached)
                return
            if self._last_sweep is None:
                if hasattr(self, "history_tab"):
                    self.history_tab.pinned_lbl.setText(
                        self.T("hist_pinned_badge").format(rev=rev_id)
                        + " — " + self.T("hist_solve_to_preview")
                    )
                return
            from ..analysis.sweep import sweep_frequencies
            from ..model.document import SCHEMA_ID

            snap = _copy.deepcopy(rec["model_snapshot"])
            try:
                clone_doc = AntennaDocument.from_dict(
                    {"schema": SCHEMA_ID, **snap,
                     "results": [], "optimizer_history": []})
            except ValueError as exc:
                self.log(f"error: compare overlay: {exc}")
                return
            freqs = [p.freq_hz for p in self._last_sweep.points]
            backend = self._last_sweep.backend
            zref = float(self.doc.setup.zref_ohm)

            def run():
                ds = sweep_frequencies(
                    clone_doc, freqs, backend_name=backend, far_field=False)
                return {"sweep": ds, "zref": zref, "model_hash": mhash}

            def show(payload: dict) -> None:
                self._compare_overlay_cache[payload["model_hash"]] = payload
                if self._pinned_rev_id == rev_id:
                    self._apply_compare_overlay_data(payload)

            self._start(run, show)

        def _apply_compare_overlay_data(self, payload: dict) -> None:
            ds = payload.get("sweep")
            if ds is not None and hasattr(self, "sweep_plot"):
                self.sweep_plot.set_compare_sweep(ds)
            if ds is not None and hasattr(self, "smith_plot"):
                zref = float(payload.get("zref", 50.0))
                self.smith_plot.set_compare_trace(
                    [smith_gamma(p.zin_ohm, zref) for p in ds.points])

        # -- AFB-02: Limit Masks Editor & Live Status Pill ---------------
        def open_tolerance_dialog(self, *, exec_dialog: bool = True):
            from .tolerance_dialog import ToleranceDialog

            if self.doc is None:
                self.log("error: no project loaded")
                return None
            if self.doc.has_surface:
                self.log("error: wire tolerance/Monte Carlo requires a wire model")
                return None
            dlg = ToleranceDialog(
                self.doc,
                parent=self,
                palette=self._pal,
                lang=self.lang,
            )
            self._tolerance_dlg = dlg
            if exec_dialog:
                dlg.exec()
            return dlg

        def open_limits_dialog(self) -> bool:
            from .limits_dialog import LimitsDialog

            if self.doc is None:
                self.log("error: no project loaded")
                return False
            dlg = LimitsDialog(
                list(self.doc.setup.limits),
                parent=self,
                palette=self._pal,
                lang=self.lang,
            )
            self._limits_dlg = dlg
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return False
            new_rules = dlg.rules()
            self._push_history()
            self.doc.setup.limits = new_rules
            if new_rules:
                lo_mhz, hi_mhz, n_pts = self._default_sweep_span_for_doc(self.doc)
                try:
                    cur_lo = float(self.sw_start.text())
                    cur_hi = float(self.sw_stop.text())
                    cur_n = int(float(self.sw_points.text()))
                except ValueError:
                    cur_lo, cur_hi, cur_n = lo_mhz, hi_mhz, n_pts
                if cur_lo > lo_mhz + 1e-6 or cur_hi < hi_mhz - 1e-6:
                    self.sw_start.setText(f"{min(cur_lo, lo_mhz):g}")
                    self.sw_stop.setText(f"{max(cur_hi, hi_mhz):g}")
                    if cur_n < n_pts:
                        self.sw_points.setText(str(n_pts))
            self._mark_project_dirty()
            self._log_action(
                f"emfieldbench check-limits {self.project_path or '<project>'} "
                f"({len(new_rules)} rule(s))")
            self._refresh_limits_ui()
            self._refresh_history_tab()
            return True

        def _refresh_limits_ui(self, *, clear_result: bool = False) -> None:
            from ..analysis.limits import LimitReport, evaluate_limits, parse_limits

            if clear_result:
                self._last_limit_report = None
            rules_raw = (
                list(self.doc.setup.limits) if self.doc is not None else []
            )
            if hasattr(self, "sweep_plot"):
                self.sweep_plot.set_limits(rules_raw)
            if not hasattr(self, "limit_pill_lbl"):
                return
            if not rules_raw:
                self._last_limit_report = None
                self.limit_pill_lbl.setVisible(False)
                self.limit_pill_lbl.setText("")
                return
            sc3_pat = self._last_3d_scenes.get("pattern") or {}
            ex2 = (
                (getattr(self._last_2d_raw["ds"], "extras", None) or {})
                if self._last_2d_raw
                else {}
            )
            ff_gain = sc3_pat.get("gmax_dbi")
            if ff_gain is None or not np.isfinite(ff_gain):
                ff_gain = ex2.get("max_gain_dbi")
            ff_fb = sc3_pat.get("fb_db")
            if ff_fb is None or not np.isfinite(ff_fb):
                ff_fb = ex2.get("fb_db")

            pts: list[dict[str, Any]] = []
            if self._last_sweep is not None and self._last_sweep.points:
                for p in self._last_sweep.points:
                    pts.append({
                        "freq_hz": p.freq_hz,
                        "zin_ohm": p.zin_ohm,
                        "swr": p.swr,
                        "gain_dbi": p.max_gain_dbi,
                        "fb_db": p.fb_db,
                    })
            elif self._last_solve_payload and self.doc is not None:
                pts.append({
                    "freq_hz": float(self.doc.meta.freq_hz),
                    "zin_ohm": self._last_solve_payload["zin"],
                    "swr": self._last_solve_payload["swr"],
                    "gain_dbi": ff_gain,
                    "fb_db": ff_fb,
                })
            if not pts:
                self._last_limit_report = None
                self.limit_pill_lbl.setText(self.T("lim_pill_none"))
                self.limit_pill_lbl.setStyleSheet(
                    f"padding: 1px 8px; border-radius: 9px; font-weight: 600; "
                    f"color: {self._pal['muted']}; "
                    f"background: {self._pal['pill_bg']};"
                )
                self.limit_pill_lbl.setVisible(True)
                return
            try:
                rules = parse_limits(rules_raw)
            except Exception as exc:
                self._last_limit_report = None
                self.limit_pill_lbl.setToolTip(str(exc))
                self.limit_pill_lbl.setText(
                    "Допуски: ошибка правил" if self.lang == "ru" else "Limits: invalid rule"
                )
                self.limit_pill_lbl.setStyleSheet(
                    f"padding: 1px 8px; border-radius: 9px; font-weight: 600; "
                    f"color: {self._pal['err_color']}; "
                    f"background: {self._pal['warn_bg']};"
                )
                self.limit_pill_lbl.setVisible(True)
                return

            rep_rules = []
            tip_lines: list[str] = []
            n_uncovered = 0
            for rule in rules:
                try:
                    r_rep = evaluate_limits([rule], pts)
                    rr = r_rep.rules[0]
                    rep_rules.append(rr)
                    if not rr.evaluable:
                        tip_lines.append(
                            f"? {rr.rule_id} ({rr.metric} {rr.op} {rr.threshold:g}): "
                            + (
                                "не измерено (нужен прогон ДН)"
                                if self.lang == "ru"
                                else "unmeasured (far-field sweep needed)"
                            )
                        )
                    else:
                        mark = "✓" if rr.passed else "✗"
                        f_s = (
                            f" @ {rr.worst_freq_hz / 1e6:.2f} MHz"
                            if rr.worst_freq_hz is not None
                            else ""
                        )
                        m_s = (
                            f"{rr.worst_margin:+.2f}"
                            if np.isfinite(rr.worst_margin)
                            else "n/a"
                        )
                        tip_lines.append(
                            f"{mark} {rr.rule_id} ({rr.metric} {rr.op} {rr.threshold:g}): "
                            f"margin {m_s}{f_s}"
                        )
                except ValueError:
                    n_uncovered += 1
                    f_rng = ""
                    if rule.f_min_hz is not None or rule.f_max_hz is not None:
                        lo_s = (
                            f"{rule.f_min_hz / 1e6:g}"
                            if rule.f_min_hz is not None
                            else "…"
                        )
                        hi_s = (
                            f"{rule.f_max_hz / 1e6:g}"
                            if rule.f_max_hz is not None
                            else "…"
                        )
                        f_rng = f" [{lo_s}–{hi_s} MHz]"
                    tip_lines.append(
                        f"? {rule.id}{f_rng}: "
                        + (
                            "вне диапазона прогона (расширьте прогон)"
                            if self.lang == "ru"
                            else "outside current sweep range (expand sweep)"
                        )
                    )

            n_viol = sum(1 for r in rep_rules if r.evaluable and not r.passed)
            n_unmeas = sum(1 for r in rep_rules if not r.evaluable)
            all_passed = bool(rep_rules) and n_viol == 0 and n_unmeas == 0 and n_uncovered == 0
            self._last_limit_report = LimitReport(passed=all_passed, rules=rep_rules)
            self.limit_pill_lbl.setToolTip("\n".join(tip_lines))
            if all_passed:
                worst = min(rep_rules, key=lambda r: r.worst_margin)
                margin_s = f"{worst.worst_margin:+.2f}"
                self.limit_pill_lbl.setText(
                    self.T("lim_pill_pass").format(margin=margin_s))
                self.limit_pill_lbl.setStyleSheet(
                    f"padding: 1px 8px; border-radius: 9px; font-weight: 600; "
                    f"color: {self._pal['sync_fg']}; "
                    f"background: {self._pal['sync_bg']};"
                )
            elif n_viol > 0:
                self.limit_pill_lbl.setText(
                    self.T("lim_pill_fail").format(n=n_viol))
                self.limit_pill_lbl.setStyleSheet(
                    f"padding: 1px 8px; border-radius: 9px; font-weight: 600; "
                    f"color: {self._pal['err_color']}; "
                    f"background: {self._pal['warn_bg']};"
                )
            elif n_uncovered > 0:
                self.limit_pill_lbl.setText(
                    f"Limits: expand sweep ({n_uncovered})"
                    if self.lang != "ru"
                    else f"Допуски: расширьте прогон ({n_uncovered})"
                )
                self.limit_pill_lbl.setStyleSheet(
                    f"padding: 1px 8px; border-radius: 9px; font-weight: 600; "
                    f"color: {self._pal['muted']}; "
                    f"background: {self._pal['pill_bg']};"
                )
            else:
                self.limit_pill_lbl.setText(
                    f"Limits: sweep needed ({n_unmeas})"
                    if self.lang != "ru"
                    else f"Допуски: нужен прогон ({n_unmeas})"
                )
                self.limit_pill_lbl.setStyleSheet(
                    f"padding: 1px 8px; border-radius: 9px; font-weight: 600; "
                    f"color: {self._pal['muted']}; "
                    f"background: {self._pal['pill_bg']};"
                )
            self.limit_pill_lbl.setVisible(True)

        def _refresh_trust_ui(self, *, clear_result: bool = False) -> None:
            from ..analysis.trust import audit_validity_envelope
            from ..model.hashing import document_model_hash

            if clear_result:
                self._last_validity_audit = None
                self._last_convergence_report = None
            if self.doc is None:
                if hasattr(self, "trust_pill_lbl"):
                    self.trust_pill_lbl.setVisible(False)
                    self.trust_pill_lbl.setText("")
                if hasattr(self, "trust_lbl"):
                    self.trust_lbl.setText("—")
                return

            cur_hash = document_model_hash(self.doc)
            if (
                self._last_convergence_report is not None
                and self._last_convergence_report.active_model_hash != cur_hash
            ):
                self._last_convergence_report = None

            audit = self._last_validity_audit
            if audit is None or audit.model_hash != cur_hash:
                try:
                    audit = audit_validity_envelope(self.doc, self._active_freq_hz())
                    self._last_validity_audit = audit
                except Exception:  # noqa: BLE001
                    audit = None

            if audit is None:
                if hasattr(self, "trust_pill_lbl"):
                    self.trust_pill_lbl.setVisible(False)
                if hasattr(self, "trust_lbl"):
                    self.trust_lbl.setText("—")
                return

            if audit.status == "trusted":
                pill_txt = self.T("trust_pill_trusted")
                fg, bg = self._pal["sync_fg"], self._pal["sync_bg"]
            elif audit.status == "caution":
                pill_txt = self.T("trust_pill_caution").format(n=audit.n_warn)
                fg, bg = self._pal["warn_fg"], self._pal["warn_bg"]
            else:
                pill_txt = self.T("trust_pill_warning").format(
                    n=audit.n_fail + audit.n_warn
                )
                fg, bg = self._pal["err_color"], self._pal["warn_bg"]

            tip_lines = [audit.headline(self.lang)]
            for fitem in audit.findings[:6]:
                tip_lines.append(f"[{fitem.severity.upper()}] {fitem.title(self.lang)}")
            if self._last_convergence_report is not None:
                tip_lines.append("")
                tip_lines.append(self._last_convergence_report.compact_stamp(self.lang))

            if hasattr(self, "trust_pill_lbl"):
                self.trust_pill_lbl.setText(pill_txt)
                self.trust_pill_lbl.setToolTip("\n".join(tip_lines))
                self.trust_pill_lbl.setStyleSheet(
                    f"QPushButton {{ padding: 1px 8px; border-radius: 9px; "
                    f"border: none; font-weight: 600; "
                    f"color: {fg}; background: {bg}; }}"
                    f"QPushButton:hover {{ opacity: 0.9; }}"
                )
                self.trust_pill_lbl.setVisible(True)

            if hasattr(self, "trust_lbl"):
                if self._last_convergence_report is not None:
                    self.trust_lbl.setText(
                        self._last_convergence_report.compact_stamp(self.lang)
                    )
                else:
                    self.trust_lbl.setText(
                        self.T("trust_mesh_unverified").format(status=pill_txt)
                    )

        def _refresh_embedded_smith(self, *, display_ds=None) -> None:
            tr = CATALOG[self.lang]
            is_surf = self._is_surface_doc()
            wire_tip = tr["cap_wire_only_tip"] if is_surf else ""
            if is_surf:
                if hasattr(self, "smith_apply_btn"):
                    self.smith_apply_btn.setEnabled(False)
                    self.smith_apply_btn.setToolTip(wire_tip)
                self.smith_plot.set_match_trace([], -1)
            elif hasattr(self, "smith_apply_btn"):
                self.smith_apply_btn.setToolTip("")
            for btn_name in ("smith_resonate_btn", "smith_pad_btn",
                             "smith_ladder_btn", "smith_clear_btn"):
                btn = getattr(self, btn_name, None)
                if btn is not None:
                    btn.setEnabled(not is_surf)
                    btn.setToolTip(wire_tip)
            self.smith_plot.set_scrub_enabled(not is_surf)
            zref = (float(self.doc.setup.zref_ohm)
                    if self.doc is not None else 50.0)
            bar = getattr(self, "smith_feedline_bar", None)
            is_shack = bool(bar is not None and bar.is_shack_plane())
            title = tr["smith_title"].format(zref=zref)
            if is_shack:
                title = f"{title} · {self.T('fl_plane_shack')}"
            if hasattr(self, "smith_hud_lbl") and (
                    not getattr(self, "_emb_smith_state", {}).get("dd")):
                self.smith_hud_lbl.setText(
                    tr["smith_surface_hint"] if is_surf else tr["smith_ready_hint"]
                )
            ds = display_ds if display_ds is not None else self._last_sweep
            if ds is None or self.doc is None:
                self.smith_plot.set_points([], zref, title,
                                           tr["smith_none"], "")
                self.smith_plot.set_match_trace([], -1)
                return
            gammas = [smith_gamma(p.zin_ohm, zref) for p in ds.points]
            freqs_hz = [p.freq_hz for p in ds.points]
            f0 = ds.points[0].freq_hz / 1e6
            f1 = ds.points[-1].freq_hz / 1e6
            foot = tr["smith_foot"].format(n=len(gammas), f0=f0, f1=f1)
            self.smith_plot.set_points(gammas, zref, title,
                                       tr["smith_none"], foot,
                                       freqs_hz=freqs_hz)

        def log(self, text: str) -> None:
            self.log_view.appendPlainText(text)
            self._log_entries += 1
            self._update_log_count()
            if text.startswith("error:"):
                detail = text[len("error:"):].strip()
                self._set_banner("error", detail=detail)

        def _log_blank_line(self) -> None:
            """Insert a blank separator line after each completed calculation
            without inflating the entry count or creating double blanks."""
            cur = self.log_view.toPlainText()
            if cur and not cur.endswith("\n"):
                self.log_view.appendPlainText("")

        def _log_action(self, cli: str) -> None:
            """Every GUI action records its exact CLI equivalent (parity)."""
            if hasattr(self, "cli_cmd_edit"):
                self.cli_cmd_edit.setText(cli)
                self.cli_cmd_edit.setCursorPosition(0)
            self.log(f"$ {cli}")

        # -- project I/O (FilterBench-style Documents folder + dirty tracking)
        def _update_window_title(self) -> None:
            star = "*" if self._project_dirty else ""
            if self.project_path:
                label = Path(self.project_path).name
            elif not self._project_name or self._project_name == "Untitled Project":
                label = self.T("proj_untitled")
            else:
                label = self._project_name
            self.setWindowTitle(
                f"EMFieldBench {__version__} — {label}{star} — workbench"
            )

        def _cancel_auto_save(self) -> None:
            if hasattr(self, "_autosave_timer") and self._autosave_timer.isActive():
                self._autosave_timer.stop()

        def _schedule_auto_save(self) -> None:
            """Schedule a debounced silent save when the project already has a path."""
            if (
                not self._settings.auto_save_project
                or not self.project_path
                or not (self._prompt_on_close or self._saved_once)
                or self.doc is None
                or not self._project_dirty
                or self._in_init
                or self._closing
            ):
                return
            if hasattr(self, "_autosave_timer"):
                self._autosave_timer.start()

        def _run_auto_save(self) -> bool:
            """Flush pending auto-save for a previously saved project."""
            self._cancel_auto_save()
            if (
                not self._settings.auto_save_project
                or not self.project_path
                or not (self._prompt_on_close or self._saved_once)
                or self.doc is None
                or not self._project_dirty
                or self._in_init
                or self._closing
            ):
                return False
            return self.save_project(quiet=True)

        def _mark_project_dirty(self) -> None:
            if self.doc is None or self._populating_tables:
                return
            self._project_dirty = True
            # Edits on an unsaved preset track as a brand-new unknown project
            # while keeping top_preset_combo displaying the last selected preset.
            if self.project_path is None:
                self._project_name = "Untitled Project"
            self._sync_doc_capability_states()
            self._update_window_title()
            self._update_status()
            self._sync_activity_pill()
            self._schedule_auto_save()

        def _sync_live_freq_zref_into_doc(self, doc: AntennaDocument) -> AntennaDocument:
            """Sync valid edited frequency / Zref fields into ``doc`` before saving."""
            dd = doc.to_dict()
            changed = False
            if hasattr(self, "freq_edit"):
                try:
                    f_mhz = float(self.freq_edit.text().strip())
                    if np.isfinite(f_mhz) and f_mhz > 0:
                        f_hz = f_mhz * 1e6
                        if abs(f_hz - float(doc.meta.freq_hz)) > 1e-6 * max(1.0, f_hz):
                            dd["meta"]["freq_hz"] = f_hz
                            changed = True
                except ValueError:
                    pass
            if hasattr(self, "zref_edit"):
                try:
                    zref = float(self.zref_edit.text().strip())
                    if (
                        np.isfinite(zref)
                        and zref > 0
                        and abs(zref - float(doc.setup.zref_ohm)) > 1e-9
                    ):
                        dd["setup"]["zref_ohm"] = zref
                        changed = True
                except ValueError:
                    pass
            if not changed:
                return doc
            try:
                cand = AntennaDocument.from_dict(dd)
                errs, _ = cand.audit()
                return cand if not errs else doc
            except (ValueError, TypeError):
                return doc

        def new_project(self) -> bool:
            self._cancel_auto_save()
            doc = new_default_project(
                name="Untitled Project",
                freq_hz=14.05e6,
            )
            doc.setup.zref_ohm = float(self._settings.default_zref_ohm)
            doc.meta.emfieldbench_version = __version__
            self._project_name = "Untitled Project"
            self._project_dirty = False
            if self._pinned_experimental_backend is not None:
                self._pinned_experimental_backend = None
                self._rebuild_backend_combos()
            will_auto = bool(self._auto_compute and not self._in_init)
            self._adopt(doc, None, "emfieldbench build dipole <new> "
                        "--freq 14.05e6", will_auto_solve=will_auto,
                        reset_backend=True)
            self._set_last_applied_preset(None)
            self._update_window_title()
            if will_auto:
                self.analyze_all(preserve_view=False)
            return True

        def open_project(self, path: str) -> bool:
            self._cancel_auto_save()
            if str(path).lower().endswith((".maa", ".mma")):
                return self.import_maa(path)
            try:
                doc = load_project(path)
            except Exception as exc:  # noqa: BLE001 — surfaced in the log
                self.log(f"error: {exc}")
                return False
            p_obj = Path(path)
            self._project_name = p_obj.name
            self._project_dirty = False
            proj_backend: str | None = None
            for res_entry in reversed(doc.results or []):
                if not isinstance(res_entry, dict):
                    continue
                prov = res_entry.get("provenance")
                cand = (
                    prov.get("backend")
                    if isinstance(prov, dict)
                    else res_entry.get("backend")
                )
                if isinstance(cand, str) and cand in VALID_BACKENDS:
                    proj_backend = cand
                    break
            from ..solver.gpu_dense import is_cuda_available

            if (
                proj_backend
                and not self._settings.show_experimental_solvers
                and is_experimental_backend(
                    proj_backend, cuda_available=bool(is_cuda_available())
                )
            ):
                self._pinned_experimental_backend = proj_backend
            else:
                self._pinned_experimental_backend = None
            self._rebuild_backend_combos(preferred=proj_backend)
            will_auto = bool(self._auto_compute and not self._in_init)
            self._adopt(doc, str(path), f"emfieldbench info {path}",
                        will_auto_solve=will_auto,
                        reset_backend=(proj_backend is None))
            self._set_last_applied_preset(None)
            self._update_window_title()
            if hasattr(self, "_toast") and not self._in_init:
                self._toast.show_message(
                    self.T("toast_opened_project").format(name=p_obj.name))
            if will_auto:
                self.analyze_all(preserve_view=False)
            return True

        def import_maa(self, path: str) -> bool:
            from ..io.maa import maa_to_document

            try:
                doc, report = maa_to_document(
                    Path(path).read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                self.log(f"error: {exc}")
                return False
            self._log_action(f"emfieldbench convert {path} <project>")
            self.log(f"imported .maa variant {report.variant}")
            if report.ground_soil_note:
                self.log(f"note: {report.ground_soil_note}")
            for w in report.warnings:
                self.log(f"warning: {w}")
            for s in report.ignored_sections:
                self.log(f"ignored: {s}")
            self._project_name = Path(path).stem or "Untitled Project"
            self._project_dirty = True
            if self._pinned_experimental_backend is not None:
                self._pinned_experimental_backend = None
                self._rebuild_backend_combos()
            will_auto = bool(self._auto_compute and not self._in_init)
            self._adopt(
                doc, None, cli=None, will_auto_solve=will_auto, reset_backend=True
            )  # CLI already logged
            self._set_last_applied_preset(None)
            self._project_dirty = True
            self._sync_doc_capability_states()
            self._update_window_title()
            self._update_status()
            if will_auto:
                self.analyze_all(preserve_view=False)
            return True

        def export_maa(self, path: str) -> bool:
            from ..io.maa import document_to_maa

            if self.doc is None:
                self.log("error: no project loaded")
                return False
            if self._is_surface_doc():
                self.log(
                    "error: .maa export is wire-only (the legacy .maa format does not "
                    "support solid 3D triangle meshes — save as .emfb.json)"
                )
                return False
            try:
                text = document_to_maa(self.doc)
                Path(path).write_text(text, encoding="utf-8")
            except Exception as exc:  # noqa: BLE001
                self.log(f"error: {exc}")
                return False
            self._log_action(f"emfieldbench convert <project> {path}")
            self.log(f"exported variant B: {path}")
            return True

        def _action_save(self) -> bool:
            if self.doc is None:
                self.log("error: no project loaded")
                return False
            if self.project_path:
                return self.save_project()
            self._dialog_save_as()
            return self.project_path is not None

        def save_project(
            self, path: str | None = None, *, quiet: bool = False
        ) -> bool:
            self._cancel_auto_save()
            if self.doc is None:
                self.log("error: no project loaded")
                return False
            target = path or self.project_path
            if not target:
                return False
            if not target.endswith((".json", PROJECT_EXTENSION)):
                target += PROJECT_EXTENSION
            self.doc = self._sync_live_freq_zref_into_doc(self.doc)
            try:
                save_project(self.doc, target)
            except Exception as exc:  # noqa: BLE001
                self.log(f"error: {exc}")
                return False
            p_obj = Path(target)
            self.project_path = target
            self._saved_once = True
            self._project_name = p_obj.name
            self._project_dirty = False
            if not quiet:
                self._log_action(f"emfieldbench export/save -> {target}")
            self._sync_doc_capability_states()
            self._update_window_title()
            self._update_status()
            self._sync_activity_pill()
            if not quiet and hasattr(self, "_toast"):
                self._toast.show_message(
                    self.T("toast_saved_project").format(name=p_obj.name))
            return True

        def _invalidate_cached_dialogs(self) -> None:
            for attr in ("_opt_lang", "_lad_lang", "_pad_lang",
                         "_match_lang", "_build_lang"):
                if hasattr(self, attr):
                    setattr(self, attr, None)
            self._match_new_dd = None
            self._match_base_hash = None

        def _clear_results_ui(self) -> None:
            self._last_sweep = None
            self._last_solve_payload = None
            self._last_3d_raw = None
            self._last_3d_scenes = {}
            self._last_3d_key = None
            self._last_3d_currents_key = None
            self._rendered_3d_step_deg = None
            if hasattr(self, "_emb_smith_state"):
                self._emb_smith_state["dd"] = None
                self._emb_smith_state["h"] = None
                self.smith_apply_btn.setEnabled(False)
                self.smith_plot.set_target(None)
            self.zin_lbl.setText("—")
            self.swr_lbl.setText("—")
            self.gain_lbl.setText("—")
            self.auto_lbl.setText("")
            self._last_validity_audit = None
            self._last_convergence_report = None
            if hasattr(self, "trust_lbl"):
                self.trust_lbl.setText("—")
            if hasattr(self, "trust_pill_lbl"):
                self.trust_pill_lbl.setVisible(False)
            self.sweep_table.setRowCount(0)
            self.pattern_plot.clear()
            self._refresh_embedded_smith()
            self.sweep_plot.clear()
            if hasattr(self, "tdr_plot"):
                self.tdr_plot.clear()
            self._refresh_v3d_hud()
            self._sync_doc_capability_states()

        def _adopt(self, doc: AntennaDocument, path: str | None,
                   cli: str | None, *,
                   will_auto_solve: bool = False,
                   default_pol: str = "total",
                   reset_backend: bool = False) -> None:
            if hasattr(self, "param_scrub_bar"):
                self.close_param_scrub_ui()
            if cli:
                self._log_action(cli)
            self.doc = doc
            self.project_path = path
            self._saved_once = False
            self._invalidate_cached_dialogs()
            self._clear_results_ui()
            # Brand-new project/preset resets chart zoom/pan/camera states
            self.pattern_plot.reset_view()
            self.smith_plot.reset_view()
            self.sweep_plot.reset_saved_view()
            if getattr(self, "viewport", None) is not None:
                self.viewport.clear_saved_cameras()
            self._reset_history()  # loading a file is not a user edit
            self._project_dirty = False
            self.freq_edit.setText(f"{doc.meta.freq_hz / 1e6:g}")
            self.zref_edit.setText(f"{doc.setup.zref_ohm:g}")
            self._apply_default_sweep_fields(doc)
            self._reset_transform_fields()
            self._alt_unit = "m"
            if hasattr(self, "gnd_alt_unit_combo"):
                self.gnd_alt_unit_combo.blockSignals(True)
                idx_m = self.gnd_alt_unit_combo.findData("m")
                if idx_m >= 0:
                    self.gnd_alt_unit_combo.setCurrentIndex(idx_m)
                self.gnd_alt_unit_combo.blockSignals(False)
            if hasattr(self, "cut_combo"):
                self.cut_combo.blockSignals(True)
                self.cut_combo.setCurrentIndex(0)
                self.cut_combo.blockSignals(False)
            pol_init = str(default_pol or "total").strip().lower()
            if pol_init not in ("total", "v", "h", "rhcp", "lhcp", "ar"):
                pol_init = "total"
            self._pol_mode = pol_init
            for cb_name in ("pat_pol_combo", "v3d_pol_combo"):
                cb = getattr(self, cb_name, None)
                if cb is not None:
                    cb.blockSignals(True)
                    idx_pol = cb.findData(pol_init)
                    if idx_pol >= 0:
                        cb.setCurrentIndex(idx_pol)
                    cb.blockSignals(False)
            if hasattr(self, "pat_overlay_chk"):
                self.pat_overlay_chk.blockSignals(True)
                self.pat_overlay_chk.setChecked(False)
                self.pat_overlay_chk.setEnabled(pol_init != "ar")
                self.pat_overlay_chk.blockSignals(False)
            if reset_backend:
                if self._is_surface_doc():
                    self._sync_backend_for_doc()
                else:
                    self._refresh_backend_availability()
                    self._sync_backend_default()
            else:
                self._sync_backend_for_doc()
            self._reset_wire_table_selection_and_batch()
            self._refresh_geometry_table()
            self._refresh_elements_tables()
            self._refresh_ground_bar()
            self._refresh_embedded_smith()
            self._clear_compare_overlay()
            self._refresh_history_tab()
            self._refresh_limits_ui(clear_result=True)
            self._refresh_trust_ui(clear_result=True)
            self._last_s_params = None
            self._last_mimo = None
            self._last_s_sweep = []
            self._stop_v3d_animation(reset_phase=True)
            if hasattr(self, "_v3d_surf_hidden_layers"):
                self._v3d_surf_hidden_layers.clear()
            self._sync_copilot_context()
            if hasattr(self, "v3d_explode_slider"):
                self.v3d_explode_slider.blockSignals(True)
                self.v3d_explode_slider.setValue(0)
                self.v3d_explode_slider.blockSignals(False)
                if hasattr(self, "v3d_explode_val_lbl"):
                    self.v3d_explode_val_lbl.setText("0%")
            self._sync_v3d_cur_surface_guard()
            self._set_3d_mode_ui(self._v3d_mode)
            self._sync_3d_display_options()
            self._refresh_feedline_views()
            self._refresh_multiport_tab()
            self._sync_doc_capability_states()
            self._update_status()
            self._update_undo_redo_ui()
            self._set_banner("pending")
            self._sync_activity_pill()
            # Keep the user's selected 3D sub-mode (Pattern 3D / Currents / Wires)
            # instead of flashing Wires first on every preset switch!
            if will_auto_solve:
                if self._v3d_mode == "wires":
                    self.update_view_wires(force_mode=False, reset_camera=True)
            else:
                no_scene_yet = (
                    getattr(self, "viewport", None) is not None
                    and self.viewport.scene is None
                )
                if no_scene_yet or self._v3d_mode == "wires":
                    self.update_view_wires(
                        force_mode=no_scene_yet, reset_camera=True)

        def _refresh_geometry_table(self) -> None:
            from ..model.elements import wire_real_dimensions

            self._wire_click_edit_timer.stop()
            self._pending_wire_edit_cell = None
            is_surf = self._is_surface_doc()
            if hasattr(self, "geom_body_stack"):
                self.geom_body_stack.setCurrentIndex(1 if is_surf else 0)
            if hasattr(self, "_geom_edit_btn"):
                self._geom_edit_btn.setVisible(True)
            if hasattr(self, "_geom_add_btn"):
                self._geom_add_btn.setVisible(not is_surf)
            if hasattr(self, "_geom_del_btn"):
                self._geom_del_btn.setVisible(not is_surf)
            if hasattr(self, "surface_defaults_btn"):
                is_imp = (
                    is_surf
                    and self.doc is not None
                    and self.doc.primary_surface is not None
                    and self.doc.primary_surface.template == "imported_mesh"
                )
                self.surface_defaults_btn.setVisible(is_surf and not is_imp)
            if hasattr(self, "geom_transform_row"):
                self.geom_transform_row.setVisible(not is_surf)
            if hasattr(self, "geom_table_bar"):
                self.geom_table_bar.setVisible(not is_surf)
            if is_surf and hasattr(self, "geom_curve_bar"):
                self.geom_curve_bar.setVisible(False)
            if hasattr(self, "wire_mat_lbl"):
                self.wire_mat_lbl.setText(
                    self.T("lbl_conductor_mat" if is_surf else "lbl_wire_mat")
                )
            if hasattr(self, "wires3d_btn"):
                self.wires3d_btn.setText(
                    self.T("v3d_btn_mesh" if is_surf else "v3d_btn_wires")
                )
            if is_surf:
                self._populating_tables = True
                try:
                    self.wire_table.clearSelection()
                    self.wire_table.setCurrentCell(-1, -1)
                    self.wire_table.setRowCount(0)
                finally:
                    self._populating_tables = False
                self._populate_surface_panel()
                self._refresh_geom_summary()
                self._update_wire_selection_bar()
                return
            wires = [w for a in (self.doc.antennas if self.doc else [])
                     for w in a.wires]
            if hasattr(self, "_geom_del_btn"):
                self._geom_del_btn.setEnabled(len(wires) > 1)
            umode = str(self.doc.meta.unit_mode) if self.doc else "m"
            freq_hz = float(self.doc.meta.freq_hz) if self.doc else 14.05e6
            self._populating_tables = True
            try:
                self.wire_table.setRowCount(len(wires))
                for i, w in enumerate(wires):
                    info = wire_real_dimensions(
                        {"p1": {"x": w.p1.x, "y": w.p1.y, "z": w.p1.z},
                         "p2": {"x": w.p2.x, "y": w.p2.y, "z": w.p2.z},
                         "radius_mm": w.radius_mm, "seg": int(w.seg)},
                        unit_mode=umode, freq_hz=freq_hz,
                    )
                    vals = [
                        str(w.id),
                        *(f"{v:g}" for v in (w.p1.x, w.p1.y, w.p1.z,
                                             w.p2.x, w.p2.y, w.p2.z)),
                        f"{w.radius_mm:g}",
                        str(int(w.seg)),
                        f"{info['length_m']:.3f}",
                        f"{info['diameter_mm']:g}",
                    ]
                    for j, v in enumerate(vals):
                        it = QTableWidgetItem(v)
                        if j in (0, 9, 10):
                            it.setFlags(self._id_flags)
                        self.wire_table.setItem(i, j, it)
            finally:
                self._populating_tables = False
            autosize_table_columns(self.wire_table, min_col_w=42, max_col_w=180)
            self._refresh_geom_summary()
            self._update_wire_selection_bar()
            self._refresh_curve_bar()

        def _refresh_curve_bar(self) -> None:
            if not hasattr(self, "geom_curve_bar"):
                return
            if self.doc is None or self._is_surface_doc():
                self.geom_curve_bar.setVisible(False)
                return
            state = parametric_controls_state(self.doc.to_dict())
            if state is None:
                self.geom_curve_bar.setVisible(False)
                return
            self._populating_curve_bar = True
            try:
                self.curve_lbl.setText(
                    self.T("lbl_curve_res").format(kind=state["label"]))
                self.curve_chords_lbl.setText(
                    self.T(state.get("chord_label_key") or "lbl_curve_elems"))
                self.curve_chords_spin.setRange(
                    int(state["chord_min"]), int(state["chord_max"]))
                self.curve_chords_spin.setSingleStep(
                    2 if state.get("chord_odd") else 1)
                self.curve_chords_spin.setValue(int(state["chord_val"]))
                has_sec = state.get("secondary_param") is not None
                has_tert = state.get("tertiary_param") is not None
                if has_tert:
                    self.curve_rings_lbl.setVisible(False)
                    self.curve_rings_spin.setVisible(False)
                    self.curve_net_row.setVisible(True)
                    self.curve_net_lbl.setText(
                        self.T(state.get("row2_label_key") or "lbl_curve_net"))
                    self.curve_net_ribs_lbl.setText(
                        self.T(state.get("sec_label_key") or "lbl_curve_ribs"))
                    self.curve_net_ribs_spin.setRange(
                        int(state["sec_min"]), int(state["sec_max"]))
                    self.curve_net_ribs_spin.setValue(int(state["sec_val"]))
                    self.curve_net_rings_lbl.setText(
                        self.T(state.get("tert_label_key") or "lbl_curve_rings"))
                    self.curve_net_rings_spin.setRange(
                        int(state["tert_min"]), int(state["tert_max"]))
                    self.curve_net_rings_spin.setValue(int(state["tert_val"]))
                else:
                    self.curve_net_row.setVisible(False)
                    self.curve_rings_lbl.setVisible(has_sec)
                    self.curve_rings_spin.setVisible(has_sec)
                    if has_sec:
                        self.curve_rings_lbl.setText(
                            self.T(state.get("sec_label_key") or "lbl_curve_rings"))
                        self.curve_rings_spin.setRange(
                            int(state["sec_min"]), int(state["sec_max"]))
                        self.curve_rings_spin.setValue(int(state["sec_val"]))
                self.curve_seg_spin.setRange(
                    int(state["seg_min"]), int(state["seg_max"]))
                self.curve_seg_spin.setSingleStep(
                    2 if state.get("seg_odd") else 1)
                self.curve_seg_spin.setValue(int(state["seg_val"]))
                wires = [w for a in self.doc.antennas for w in a.wires]
                try:
                    from ..discretization.segment import discretize_document
                    n_seg = int(discretize_document(
                        self.doc, self.doc.meta.freq_hz).n_segments)
                except Exception:
                    n_seg = sum(max(1, int(w.seg)) for w in wires)
                self.curve_total_lbl.setText(
                    self.T("lbl_curve_total").format(w=len(wires), s=n_seg))
                self.geom_curve_bar.setVisible(True)
            finally:
                self._populating_curve_bar = False

        def _on_curve_resolution_changed(self) -> None:
            if getattr(self, "_populating_curve_bar", False):
                return
            if self.doc is None or not self.doc.has_parametric:
                return
            chords = int(self.curve_chords_spin.value())
            seg = int(self.curve_seg_spin.value())
            if self.curve_net_row.isVisible():
                sec = int(self.curve_net_ribs_spin.value())
                tert = int(self.curve_net_rings_spin.value())
            else:
                sec = (
                    int(self.curve_rings_spin.value())
                    if self.curve_rings_spin.isVisible()
                    else None
                )
                tert = None
            try:
                dd = retessellate_parametric(
                    self.doc.to_dict(),
                    chord_count=chords,
                    seg_per_wire=seg,
                    secondary_count=sec,
                    tertiary_count=tert,
                )
            except ValueError as exc:
                self.log(f"error: {exc}")
                self.statusBar().showMessage(str(exc), 4000)
                self._refresh_curve_bar()
                return
            if tert is not None:
                tag = f"{chords}x{sec}x{tert}x{seg}"
            elif sec is not None:
                tag = f"{chords}x{sec}x{seg}"
            else:
                tag = f"{chords}x{seg}"
            self.apply_candidate(dd, f"curve resolution ({tag})")

        # -- elements (M9h): sources & loads tables, same guard chain --
        def _build_elements_tab(self) -> None:
            from .circuit_widget import AntennaCircuitWidget

            box = QWidget()
            box.setObjectName("TabPage")
            lay = QVBoxLayout(box)
            lay.setContentsMargins(8, 8, 8, 8)
            lay.setSpacing(6)

            # Summary banner card (total feeds, loads, active/total wires)
            self.el_note_lbl = QLabel("")
            self.el_note_lbl.setObjectName("HudValue")
            self.el_note_lbl.setWordWrap(True)
            self.el_note_lbl.setAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            )
            self.el_note_lbl.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
            )
            self._el_sum_card = _AutoHeightCard(self.el_note_lbl)
            self._reg(lambda: (
                self._refresh_elements_summary(),
            ))
            lay.addWidget(self._el_sum_card)

            # Quick-add toolbar above the collapsible sections (wires only)
            self._el_wire_qbar_widget = QWidget()
            self._el_wire_qbar_widget.setObjectName("TabPage")
            qbar = QHBoxLayout(self._el_wire_qbar_widget)
            qbar.setContentsMargins(0, 0, 0, 0)
            qbar.setSpacing(4)
            self.el_quick_btns: dict[str, QPushButton] = {}
            for pkind, _tkey in (
                ("source", "el_q_feed"),
                ("coil", "el_q_coil"),
                ("cap", "el_q_cap"),
                ("trap", "el_q_trap"),
                ("rjx", "el_q_rjx"),
            ):
                qb = QPushButton("")
                qb.setObjectName("ToolButton")
                qb.setFixedHeight(26)
                qb.clicked.connect(
                    lambda _=False, k=pkind: self._open_quick_add_element(k)
                )
                self.el_quick_btns[pkind] = qb
                qbar.addWidget(qb)
            qbar.addStretch(1)
            lay.addWidget(self._el_wire_qbar_widget)

            # Read-only Integral 3D RWG Feed Ports panel (shown for 3D surfaces)
            self._el_surf_ports_box = QWidget()
            self._el_surf_ports_box.setObjectName("TabPage")
            sp_lay = QVBoxLayout(self._el_surf_ports_box)
            sp_lay.setContentsMargins(0, 2, 0, 0)
            sp_lay.setSpacing(4)
            self._el_surf_ports_lbl = QLabel("")
            self._el_surf_ports_lbl.setObjectName("SectionHeader")
            self._reg(
                lambda: self._el_surf_ports_lbl.setText(
                    self.T("el_sec_surface_ports")
                )
            )
            sp_lay.addWidget(self._el_surf_ports_lbl)
            self.surf_ports_table = QTableWidget(0, 7)
            polish_data_table(
                self.surf_ports_table,
                row_height=26,
                alternating=True,
                show_vertical_header=False,
            )
            self._table_headers(
                self.surf_ports_table,
                [
                    "el_hdr_port",
                    "el_hdr_edge",
                    "el_hdr_pos",
                    "el_hdr_v",
                    "el_hdr_phase",
                    "el_hdr_active_zin",
                    "el_hdr_swr",
                ],
            )
            self.surf_ports_table.setEditTriggers(
                QAbstractItemView.EditTrigger.NoEditTriggers
            )
            self.surf_ports_table.setSelectionBehavior(
                QAbstractItemView.SelectionBehavior.SelectRows
            )
            self.surf_ports_table.setAlternatingRowColors(True)
            self.surf_ports_table.verticalHeader().setVisible(False)
            self.surf_ports_table.verticalHeader().setDefaultSectionSize(26)
            self.surf_ports_table.setWordWrap(False)
            sp_hdr = self.surf_ports_table.horizontalHeader()
            sp_hdr.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
            sp_hdr.setStretchLastSection(True)
            sp_hdr.setMinimumSectionSize(38)
            for ci, cw in enumerate((46, 86, 176, 52, 68, 118, 54)):
                self.surf_ports_table.setColumnWidth(ci, cw)
            sp_lay.addWidget(self.surf_ports_table, 1)
            self._el_surf_ports_box.setVisible(False)
            lay.addWidget(self._el_surf_ports_box, 1)

            # Vertical splitter with 3 collapsible sections: Schematic / Sources / Loads
            self.el_splitter = QSplitter(Qt.Orientation.Vertical)
            self.el_splitter.setChildrenCollapsible(False)
            self._el_sections: dict[str, dict[str, Any]] = {}
            _hdr_h = 34

            def _make_el_section(
                key: str,
                title_key: str,
                header_widgets: list[QWidget],
                body: QWidget,
                *,
                min_h: int,
                default_h: int,
            ) -> QWidget:
                sec = QWidget()
                sec.setObjectName("TabPage")
                slay = QVBoxLayout(sec)
                slay.setContentsMargins(0, 2, 0, 2)
                slay.setSpacing(4)

                hdr_bar = QFrame(sec)
                hdr_bar.setObjectName("SectionHeaderBar")
                hdr_bar.setFixedHeight(30)
                hrow = QHBoxLayout(hdr_bar)
                hrow.setContentsMargins(6, 2, 6, 2)
                hrow.setSpacing(4)
                tbtn = QPushButton("", hdr_bar)
                tbtn.setObjectName("SectionToggle")
                tbtn.setFlat(True)
                tbtn.setCursor(Qt.CursorShape.PointingHandCursor)
                tbtn.setFixedHeight(26)
                tbtn.setIconSize(QSize(16, 16))
                tbtn.clicked.connect(
                    lambda _=False, k=key: self.set_el_section_expanded(
                        k, not self.is_el_section_expanded(k)
                    )
                )
                hrow.addWidget(tbtn)
                hrow.addStretch(1)
                for hw in header_widgets:
                    hrow.addWidget(hw)
                slay.addWidget(hdr_bar)
                slay.addWidget(body, 1)

                entry: dict[str, Any] = {
                    "container": sec,
                    "toggle_btn": tbtn,
                    "body": body,
                    "title_key": title_key,
                    "expanded": True,
                    "min_h": int(min_h),
                    "default_h": int(default_h),
                    "saved_h": int(default_h),
                }
                self._el_sections[key] = entry
                self._reg(
                    lambda k=key: self._refresh_el_section_title(k)
                )
                return sec

            self.el_wire_filter_combo = CleanComboBox()
            self.el_wire_filter_combo.setObjectName("CompactCombo")
            self.el_wire_filter_combo.setMinimumWidth(92)
            self.el_wire_filter_combo.setMaximumWidth(128)
            self.el_wire_filter_combo.addItem("", "active")
            self.el_wire_filter_combo.addItem("", "all")
            self.el_wire_filter_combo.currentIndexChanged.connect(
                lambda _i: self._on_el_wire_filter_changed()
            )
            self.el_wire_filter_combo.setVisible(False)
            self.el_fit_width_btn = QPushButton("")
            self.el_fit_width_btn.setObjectName("ToolButton")
            self.el_fit_width_btn.setFixedHeight(26)
            self.el_fit_width_btn.clicked.connect(
                lambda _=False: self.circuit_widget.fit_width()
            )
            self.el_fit_btn = QPushButton("")
            self.el_fit_btn.setObjectName("ToolButton")
            self.el_fit_btn.setFixedHeight(26)
            self.el_fit_btn.clicked.connect(
                lambda _=False: self.circuit_widget.fit_all()
            )

            self.circuit_widget = AntennaCircuitWidget(
                palette=self._pal, lang=self.lang
            )
            self._reg(lambda: (
                self.el_quick_btns["source"].setText(self.T("el_q_feed")),
                self.el_quick_btns["coil"].setText(self.T("el_q_coil")),
                self.el_quick_btns["cap"].setText(self.T("el_q_cap")),
                self.el_quick_btns["trap"].setText(self.T("el_q_trap")),
                self.el_quick_btns["rjx"].setText(self.T("el_q_rjx")),
                self.el_fit_width_btn.setText(self.T("el_btn_fit_width")),
                self.el_fit_width_btn.setToolTip(self.T("el_btn_fit_width_tip")),
                self.el_fit_btn.setText(self.T("el_btn_fit")),
                self.el_fit_btn.setToolTip(self.T("el_btn_fit_tip")),
                self.el_wire_filter_combo.setItemText(
                    0, self.T("el_wire_filter_active")
                ),
                self.el_wire_filter_combo.setItemText(
                    1, self.T("el_wire_filter_all")
                ),
                self.circuit_widget.setToolTip(self.T("el_tip_circuit")),
            ))
            self.circuit_widget.source_edit_requested.connect(
                self.open_edit_source_dialog
            )
            self.circuit_widget.source_delete_requested.connect(
                self.delete_source_by_index
            )
            self.circuit_widget.load_edit_requested.connect(
                self.open_edit_load_dialog
            )
            self.circuit_widget.load_delete_requested.connect(
                self.delete_load_by_index
            )
            self.circuit_widget.add_element_requested.connect(
                lambda k, wid, p: self._open_quick_add_element(
                    k, wire_id=wid, pulse=p
                )
            )
            self.circuit_widget.setMinimumHeight(108)
            sch_sec = _make_el_section(
                "schematic",
                "el_sec_schematic",
                [self.el_wire_filter_combo, self.el_fit_width_btn, self.el_fit_btn],
                self.circuit_widget,
                min_h=140,
                default_h=240,
            )
            sch_sec.setMinimumHeight(140)
            self.el_splitter.addWidget(sch_sec)

            self.src_edit_btn = self._btn(
                "el_btn_edit_src",
                lambda _=False: self.open_edit_source_dialog())
            self.src_edit_btn.setObjectName("ToolButton")
            self.src_edit_btn.setFixedHeight(26)
            self.src_add_btn = QPushButton("+")
            self.src_add_btn.setObjectName("PresetActionButton")
            self.src_add_btn.setFixedSize(28, 26)
            self.src_add_btn.clicked.connect(
                lambda _=False: self.open_add_source_dialog())
            self._reg(lambda b=self.src_add_btn: b.setToolTip(
                self.T("el_btn_add_src")))
            self.src_del_btn = QPushButton("−")
            self.src_del_btn.setObjectName("PresetActionButton")
            self.src_del_btn.setFixedSize(28, 26)
            self.src_del_btn.clicked.connect(
                lambda _=False: self._on_remove_source_clicked())
            self._reg(lambda b=self.src_del_btn: b.setToolTip(
                self.T("el_btn_del_src")))

            self.src_table = QTableWidget(0, 4)
            polish_data_table(self.src_table, row_height=26, alternating=True)
            self._table_headers(self.src_table, ["el_hdr_wire",
                                                 "el_hdr_pulse",
                                                 "el_hdr_v",
                                                 "el_hdr_phase"])
            s_hdr = self.src_table.horizontalHeader()
            s_hdr.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
            s_hdr.setStretchLastSection(True)
            s_hdr.setMinimumSectionSize(48)
            for ci, cw in enumerate((120, 120, 120, 120)):
                self.src_table.setColumnWidth(ci, cw)
            self.src_table.setEditTriggers(
                QAbstractItemView.EditTrigger.EditKeyPressed
                | QAbstractItemView.EditTrigger.AnyKeyPressed
            )
            self.src_table.cellClicked.connect(
                lambda r, c: self._on_el_cell_clicked(self.src_table, r, c))
            self.src_table.cellDoubleClicked.connect(
                lambda r, _c: self._on_el_cell_double_clicked(
                    self.src_table, r))
            self.src_table.itemChanged.connect(
                lambda _it: self._mark_pending())
            self.src_table.itemDelegate().closeEditor.connect(
                lambda ed, hint: self._on_elements_inline_editor_closed(
                    self.src_table, ed, hint))
            self.src_table.setContextMenuPolicy(
                Qt.ContextMenuPolicy.CustomContextMenu)
            self.src_table.customContextMenuRequested.connect(
                self._show_src_table_context_menu)
            src_sec = _make_el_section(
                "sources",
                "el_sec_sources",
                [self.src_edit_btn, self.src_add_btn, self.src_del_btn],
                self.src_table,
                min_h=96,
                default_h=185,
            )
            src_sec.setMinimumHeight(96)
            self.el_splitter.addWidget(src_sec)

            self.ld_edit_btn = self._btn(
                "el_btn_edit_load",
                lambda _=False: self.open_edit_load_dialog())
            self.ld_edit_btn.setObjectName("ToolButton")
            self.ld_edit_btn.setFixedHeight(26)
            self.ld_add_btn = QPushButton("+")
            self.ld_add_btn.setObjectName("PresetActionButton")
            self.ld_add_btn.setFixedSize(28, 26)
            self.ld_add_btn.clicked.connect(
                lambda _=False: self.open_add_load_dialog())
            self._reg(lambda b=self.ld_add_btn: b.setToolTip(
                self.T("el_btn_add_load")))
            self.ld_del_btn = QPushButton("−")
            self.ld_del_btn.setObjectName("PresetActionButton")
            self.ld_del_btn.setFixedSize(28, 26)
            self.ld_del_btn.clicked.connect(
                lambda _=False: self._on_remove_load_clicked())
            self._reg(lambda b=self.ld_del_btn: b.setToolTip(
                self.T("el_btn_del_load")))

            self.ld_table = QTableWidget(0, 9)
            polish_data_table(self.ld_table, row_height=26, alternating=True)
            self._table_headers(
                self.ld_table,
                [
                    "el_hdr_kind",
                    "el_hdr_wire",
                    "el_hdr_pulse",
                    "el_hdr_r",
                    "el_hdr_x",
                    "el_hdr_l",
                    "el_hdr_c",
                    "el_hdr_q",
                    "el_hdr_zf",
                ],
            )
            ld_hdr = self.ld_table.horizontalHeader()
            ld_hdr.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
            ld_hdr.setStretchLastSection(True)
            ld_hdr.setMinimumSectionSize(34)
            for col_i, col_w in enumerate((68, 58, 64, 54, 54, 62, 62, 34, 96)):
                self.ld_table.setColumnWidth(col_i, col_w)
            self._reg(
                lambda: self._refresh_elements_tables()
                if (
                    getattr(self, "doc", None) is not None
                    and hasattr(self, "ld_table")
                    and not self._populating_tables
                )
                else None
            )
            self.ld_table.setEditTriggers(
                QAbstractItemView.EditTrigger.EditKeyPressed
                | QAbstractItemView.EditTrigger.AnyKeyPressed
            )
            self.ld_table.cellClicked.connect(
                lambda r, c: self._on_el_cell_clicked(self.ld_table, r, c))
            self.ld_table.cellDoubleClicked.connect(
                lambda r, _c: self._on_el_cell_double_clicked(
                    self.ld_table, r))
            self.ld_table.itemChanged.connect(
                lambda _it: self._mark_pending())
            self.ld_table.itemDelegate().closeEditor.connect(
                lambda ed, hint: self._on_elements_inline_editor_closed(
                    self.ld_table, ed, hint))
            self.ld_table.setContextMenuPolicy(
                Qt.ContextMenuPolicy.CustomContextMenu)
            self.ld_table.customContextMenuRequested.connect(
                self._show_ld_table_context_menu)
            ld_sec = _make_el_section(
                "loads",
                "el_sec_loads",
                [self.ld_edit_btn, self.ld_add_btn, self.ld_del_btn],
                self.ld_table,
                min_h=88,
                default_h=120,
            )
            ld_sec.setMinimumHeight(88)
            self.el_splitter.addWidget(ld_sec)

            from .load_cards import LoadCardsStrip

            self._bypassed_loads: dict[str, dict[str, Any]] = {}
            self.load_cards_strip = LoadCardsStrip(
                lang=self.lang, palette=self._pal
            )
            self.load_cards_strip.load_stepped.connect(
                self._on_load_card_stepped
            )
            self.load_cards_strip.load_bypass_toggled.connect(
                self._on_load_card_bypass_toggled
            )
            lc_sec = _make_el_section(
                "load_cards",
                "el_sec_load_cards",
                [],
                self.load_cards_strip,
                min_h=178,
                default_h=195,
            )
            lc_sec.setMinimumHeight(178)
            self.el_splitter.addWidget(lc_sec)

            self._el_hdr_h = _hdr_h
            self.el_splitter.setStretchFactor(0, 3)
            self.el_splitter.setStretchFactor(1, 2)
            self.el_splitter.setStretchFactor(2, 2)
            self.el_splitter.setStretchFactor(3, 3)
            self.el_splitter.setSizes([185, 130, 105, 195])
            lay.addWidget(self.el_splitter, 1)

            self._el_tail_stretch = QWidget()
            self._el_tail_stretch.setSizePolicy(
                QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding
            )
            self._el_tail_stretch.setVisible(False)
            lay.addWidget(self._el_tail_stretch, 1)

            self._add_tab(box, "tab_elements")

        def _refresh_el_section_title(self, key: str) -> None:
            entry = getattr(self, "_el_sections", {}).get(key)
            if not entry:
                return
            from .controls import make_disclosure_icon

            icon_col = (
                self._pal.get("accent", "#2E8BFF")
                if entry["expanded"]
                else self._pal.get("text", "#ECEEF2")
            )
            tbtn = entry["toggle_btn"]
            tbtn.setIcon(
                make_disclosure_icon(entry["expanded"], color=icon_col, size=16)
            )
            tbtn.setIconSize(QSize(16, 16))
            safe = self.T(entry["title_key"]).replace("&", "&&")
            tbtn.setText(safe)

        def is_el_section_expanded(self, key: str) -> bool:
            entry = getattr(self, "_el_sections", {}).get(key)
            return bool(entry["expanded"]) if entry else True

        def set_el_section_expanded(self, key: str, expanded: bool) -> None:
            sections = getattr(self, "_el_sections", None)
            if not sections or key not in sections:
                return
            keys = ("schematic", "sources", "loads", "load_cards")
            cur_sizes = self.el_splitter.sizes()
            for i, k in enumerate(keys):
                ent = sections[k]
                if ent["expanded"] and i < len(cur_sizes) and cur_sizes[i] > 42:
                    ent["saved_h"] = int(cur_sizes[i])

            entry = sections[key]
            want = bool(expanded)
            entry["expanded"] = want
            hdr_h = int(getattr(self, "_el_hdr_h", 34))
            if want:
                entry["container"].setMinimumHeight(int(entry["min_h"]))
                entry["container"].setMaximumHeight(16777215)
                entry["body"].setVisible(True)
            else:
                entry["body"].setVisible(False)
                entry["container"].setMinimumHeight(hdr_h)
                entry["container"].setMaximumHeight(hdr_h)
            self._refresh_el_section_title(key)

            any_exp = any(sections[k]["expanded"] for k in keys)
            if hasattr(self, "_el_tail_stretch"):
                self._el_tail_stretch.setVisible(not any_exp)

            total_h = sum(cur_sizes) if sum(cur_sizes) > 0 else max(
                self.el_splitter.height(), 500
            )
            if not any_exp:
                new_sizes = [hdr_h] * len(keys)
            else:
                fixed = sum(hdr_h for k in keys if not sections[k]["expanded"])
                avail = max(total_h - fixed, 120)
                exp_keys = [k for k in keys if sections[k]["expanded"]]
                weights = [max(int(sections[k]["saved_h"]), int(sections[k]["min_h"]))
                           for k in exp_keys]
                w_sum = sum(weights) or 1
                alloc = {
                    k: max(int(sections[k]["min_h"]), int(round(avail * w / w_sum)))
                    for k, w in zip(exp_keys, weights, strict=True)
                }
                new_sizes = [
                    alloc[k] if sections[k]["expanded"] else hdr_h for k in keys
                ]
            self.el_splitter.setSizes(new_sizes)
            self.el_splitter.updateGeometry()

        def _on_el_wire_filter_changed(self) -> None:
            if not hasattr(self, "circuit_widget"):
                return
            mode = str(self.el_wire_filter_combo.currentData() or "active")
            self.circuit_widget.set_show_all_wires(mode == "all")

        def _refresh_elements_summary(self) -> None:
            from ..model.circuit import circuit_summary_text

            if not hasattr(self, "el_note_lbl"):
                return
            is_surf = self._is_surface_doc()
            if is_surf:
                n_ports = len(self._cached_surface_ports())
                if n_ports <= 1:
                    self.el_note_lbl.setText(self.T("el_note_surface_single_port"))
                else:
                    self.el_note_lbl.setText(
                        self.T("el_note_surface_ports").format(n=n_ports)
                    )
            elif self.doc is None:
                self.el_note_lbl.setText(self.T("el_note"))
            else:
                self.el_note_lbl.setText(
                    circuit_summary_text(
                        self.doc.to_dict(),
                        freq_hz=self._active_freq_hz(),
                        lang=self.lang,
                    )
                )
            if hasattr(self, "_el_sum_card"):
                self._el_sum_card.sync_height()

        def _open_quick_add_element(
            self,
            preset_kind: str,
            *,
            wire_id: int | None = None,
            pulse: str = "C0",
        ) -> bool:
            if preset_kind == "source":
                return self.open_add_source_dialog(
                    wire_id=wire_id, pulse=pulse
                )
            presets: dict[str, tuple[str, dict[str, Any]]] = {
                "coil": ("rlc", {"r_ohm": 0.0, "l_h": 4.7e-6, "c_f": 0.0}),
                "cap": ("rlc", {"r_ohm": 0.0, "l_h": 0.0, "c_f": 100e-12}),
                "trap": ("trap", {"l_uh": 4.7, "c_pf": 27.0, "q": 150.0}),
                "rjx": ("rjx", {"r_ohm": 50.0, "x_ohm": 0.0}),
                "rlc": ("rlc", {"r_ohm": 5.0, "l_h": 2.2e-6, "c_f": 0.0}),
            }
            kind, params = presets.get(
                preset_kind, ("rjx", {"r_ohm": 50.0, "x_ohm": 0.0})
            )
            return self.open_add_load_dialog(
                wire_id=wire_id, pulse=pulse, kind=kind, params=params
            )

        def delete_source_by_index(self, idx: int) -> bool:
            if self.doc is None:
                return False
            dd = self.doc.to_dict()
            srcs = dd["antennas"][0]["sources"]
            if not (0 <= int(idx) < len(srcs)):
                return False
            srcs.pop(int(idx))
            return self.apply_candidate(dd, "source removed")

        def delete_load_by_index(self, idx: int) -> bool:
            if self.doc is None:
                return False
            dd = self.doc.to_dict()
            lds = dd["antennas"][0]["loads"]
            if not (0 <= int(idx) < len(lds)):
                return False
            lds.pop(int(idx))
            return self.apply_candidate(dd, "load removed")

        def _on_load_card_stepped(self, idx: int, updated_dict: dict) -> bool:
            """Apply one AFB-08 load card stepper delta via undo snapshot (no auto-solve)."""
            if self.doc is None:
                return False
            dd = self.doc.to_dict()
            lds = dd["antennas"][0]["loads"]
            if not (0 <= int(idx) < len(lds)):
                return False
            lds[int(idx)] = dict(updated_dict)
            return self.apply_candidate(dd, "load card stepped")

        def _on_load_card_bypass_toggled(self, slot_key: str, bypassed: bool) -> bool:
            """Bypass/restore a lumped load through the undoable pending-edit path (AFB-08)."""
            if self.doc is None:
                return False
            if not hasattr(self, "_bypassed_loads"):
                self._bypassed_loads = {}
            dd = self.doc.to_dict()
            lds = dd["antennas"][0]["loads"]
            if bypassed:
                match_i = next(
                    (
                        i
                        for i, ld in enumerate(lds)
                        if f"{ld.get('wire')}:{ld.get('pulse')}:{ld.get('kind')}" == slot_key
                    ),
                    None,
                )
                if match_i is None:
                    return False
                saved = dict(lds.pop(match_i))
                self._bypassed_loads[slot_key] = saved
                ok = self.apply_candidate(dd, f"load bypassed ({slot_key})")
                if not ok:
                    self._bypassed_loads.pop(slot_key, None)
                return ok
            saved = self._bypassed_loads.pop(slot_key, None)
            if saved is None:
                return False
            lds.append(saved)
            ok = self.apply_candidate(dd, f"load restored ({slot_key})")
            if not ok:
                self._bypassed_loads[slot_key] = saved
            return ok

        def _on_el_cell_clicked(
            self, table: QTableWidget, row: int, col: int
        ) -> None:
            it = table.item(row, col)
            if it is not None and bool(it.flags() & Qt.ItemFlag.ItemIsEditable):
                self._pending_el_edit = (table, row, col)
                self._el_click_edit_timer.start(
                    int(self._el_click_edit_delay_ms))
            else:
                self._el_click_edit_timer.stop()
                self._pending_el_edit = None

        def _begin_pending_el_cell_edit(self) -> None:
            pending = self._pending_el_edit
            self._pending_el_edit = None
            if pending is None:
                return
            table, row, col = pending
            if table.state() == QAbstractItemView.State.EditingState:
                return
            if table.currentRow() != row or table.currentColumn() != col:
                return
            it = table.item(row, col)
            if it is not None and bool(it.flags() & Qt.ItemFlag.ItemIsEditable):
                table.editItem(it)

        def _on_el_cell_double_clicked(
            self, table: QTableWidget, row: int
        ) -> None:
            self._el_click_edit_timer.stop()
            self._pending_el_edit = None
            self._close_inline_editor(table)
            self._commit_elements_if_changed(auto_solve=False)
            table.setCurrentCell(row, 0)
            if table is self.src_table:
                self.open_edit_source_dialog(row)
            else:
                self.open_edit_load_dialog(row)

        def open_add_source_dialog(
            self, *, wire_id: int | None = None, pulse: str = "C0"
        ) -> bool:
            from .elements_dialog import SourceEditDialog

            if self.doc is None:
                self.log("error: no project loaded")
                return False
            dlg = SourceEditDialog(
                self.doc,
                default_wire=wire_id,
                default_pulse=pulse,
                lang=self.lang,
                palette=self._pal,
                parent=self,
            )
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return False
            dd = self.doc.to_dict()
            dd["antennas"][0]["sources"].append(dlg.result_source())
            ok = self.apply_candidate(dd, "source added")
            return ok

        def open_edit_source_dialog(self, row: int | None = None) -> bool:
            from .elements_dialog import SourceEditDialog

            if self.doc is None:
                self.log("error: no project loaded")
                return False
            srcs = self.doc.to_dict()["antennas"][0]["sources"]
            if not srcs:
                return self.open_add_source_dialog()
            idx = self.src_table.currentRow() if row is None else int(row)
            if idx < 0 or idx >= len(srcs):
                idx = 0
            dlg = SourceEditDialog(
                self.doc, initial=srcs[idx], lang=self.lang,
                palette=self._pal, parent=self)
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return False
            dd = self.doc.to_dict()
            dd["antennas"][0]["sources"][idx] = dlg.result_source()
            ok = self.apply_candidate(dd, "source updated")
            return ok

        def open_add_load_dialog(
            self,
            *,
            wire_id: int | None = None,
            pulse: str = "C0",
            kind: str | None = None,
            params: dict[str, Any] | None = None,
        ) -> bool:
            from .elements_dialog import LoadEditDialog

            if self.doc is None:
                self.log("error: no project loaded")
                return False
            dlg = LoadEditDialog(
                self.doc,
                freq_hz=self._active_freq_hz(),
                default_wire=wire_id,
                default_pulse=pulse,
                default_kind=kind,
                default_params=params,
                lang=self.lang,
                palette=self._pal,
                parent=self,
            )
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return False
            dd = self.doc.to_dict()
            dd["antennas"][0]["loads"].append(dlg.result_load())
            ok = self.apply_candidate(dd, "load added")
            return ok

        def open_edit_load_dialog(self, row: int | None = None) -> bool:
            from .elements_dialog import LoadEditDialog

            if self.doc is None:
                self.log("error: no project loaded")
                return False
            lds = self.doc.to_dict()["antennas"][0]["loads"]
            if not lds:
                return self.open_add_load_dialog()
            idx = self.ld_table.currentRow() if row is None else int(row)
            if idx < 0 or idx >= len(lds):
                idx = 0
            dlg = LoadEditDialog(
                self.doc, freq_hz=self._active_freq_hz(),
                initial=lds[idx], lang=self.lang,
                palette=self._pal, parent=self)
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return False
            dd = self.doc.to_dict()
            dd["antennas"][0]["loads"][idx] = dlg.result_load()
            ok = self.apply_candidate(dd, "load updated")
            return ok

        def _on_remove_source_clicked(self) -> bool:
            if self.src_table.currentRow() < 0 and self.src_table.rowCount() > 0:
                self.src_table.setCurrentCell(self.src_table.rowCount() - 1, 0)
            if self.src_table.currentRow() < 0:
                return False
            self.remove_source_row()
            return self.apply_elements(auto_solve=False)

        def _on_remove_load_clicked(self) -> bool:
            if self.ld_table.currentRow() < 0 and self.ld_table.rowCount() > 0:
                self.ld_table.setCurrentCell(self.ld_table.rowCount() - 1, 0)
            if self.ld_table.currentRow() < 0:
                return False
            self.remove_load_row()
            return self.apply_elements(auto_solve=False)

        _LD_KIND_ROLE = int(Qt.ItemDataRole.UserRole) + 20
        _LD_PARAMS_ROLE = int(Qt.ItemDataRole.UserRole) + 21
        _LD_DISP_ROLE = int(Qt.ItemDataRole.UserRole) + 22
        _LD_RAW_ROLE = int(Qt.ItemDataRole.UserRole) + 23

        def _format_load_type_label(
            self, kind: str, params: dict[str, Any]
        ) -> str:
            from ..model.circuit import load_symbol_kind

            k = str(kind or "rjx").lower()
            ru = self.lang == "ru"
            sym = load_symbol_kind(k, params)
            if k == "rlc":
                if sym == "inductor":
                    return "Катушка" if ru else "Coil"
                if sym == "capacitor":
                    return "Конд." if ru else "Cap"
                return "RLC"
            if k == "trap":
                return "Трап" if ru else "Trap"
            if k == "rjx":
                return "R+jX"
            if k == "laplace":
                return "Лаплас" if ru else "Laplace"
            return str(kind)

        def _parse_load_kind_text(
            self,
            text: str,
            stored_kind: str | None = None,
            stored_display: str | None = None,
        ) -> str:
            t = str(text or "").strip()
            if stored_kind and stored_display and t == stored_display:
                return str(stored_kind)
            tl = t.lower()
            if tl in ("rjx", "r+jx", "resistor", "резистор"):
                return "rjx"
            if tl in (
                "rlc",
                "coil",
                "cap",
                "inductor",
                "capacitor",
                "катушка",
                "конд.",
                "конденсатор",
            ):
                return "rlc"
            if tl in ("trap", "trap (lc)", "lc", "трап", "трап (lc)"):
                return "trap"
            if tl in ("laplace", "z(s)", "лаплас"):
                return "laplace"
            return t

        def _set_load_row_items(
            self, row: int, ld: dict[str, Any], *, freq_hz: float
        ) -> None:
            from copy import deepcopy

            from PySide6.QtGui import QColor

            from ..model.circuit import format_load_short

            kind = str(ld.get("kind", "rjx")).lower()
            params = dict(ld.get("params") or {})
            muted_col = QColor(self._pal.get("muted", "#8E96A8"))
            tip_dbl = (
                "Двойной клик или «Изм.…» — полный редактор"
                if self.lang == "ru"
                else "Double-click or Edit… for full typed editor"
            )

            def _num_cell(raw_val: float, *, scale: float = 1.0) -> QTableWidgetItem:
                disp = f"{float(raw_val) * scale:g}"
                it = QTableWidgetItem(disp)
                it.setData(self._LD_RAW_ROLE, (float(raw_val), disp))
                it.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                return it

            def _dash_cell() -> QTableWidgetItem:
                it = QTableWidgetItem("—")
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                it.setForeground(muted_col)
                return it

            type_disp = self._format_load_type_label(kind, params)
            it_kind = QTableWidgetItem(type_disp)
            it_kind.setData(self._LD_KIND_ROLE, kind)
            it_kind.setData(self._LD_PARAMS_ROLE, deepcopy(params))
            it_kind.setData(self._LD_DISP_ROLE, type_disp)
            it_kind.setToolTip(tip_dbl)

            it_wire = QTableWidgetItem(str(int(ld.get("wire", 1))))
            it_wire.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            it_pulse = QTableWidgetItem(str(ld.get("pulse", "C0")))
            it_pulse.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            c_r = _dash_cell()
            c_x = _dash_cell()
            c_l = _dash_cell()
            c_c = _dash_cell()
            c_q = _dash_cell()

            if kind == "rjx":
                c_r = _num_cell(float(params.get("r_ohm", 0.0) or 0.0))
                c_x = _num_cell(float(params.get("x_ohm", 0.0) or 0.0))
            elif kind == "rlc":
                c_r = _num_cell(float(params.get("r_ohm", 0.0) or 0.0))
                c_l = _num_cell(
                    float(params.get("l_h", 0.0) or 0.0), scale=1e6
                )
                c_c = _num_cell(
                    float(params.get("c_f", 0.0) or 0.0), scale=1e12
                )
            elif kind == "trap":
                c_l = _num_cell(float(params.get("l_uh", 0.0) or 0.0))
                c_c = _num_cell(float(params.get("c_pf", 0.0) or 0.0))
                if "q" in params and params["q"] is not None:
                    c_q = _num_cell(float(params["q"]))
                else:
                    c_q = QTableWidgetItem("")
                    c_q.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight
                        | Qt.AlignmentFlag.AlignVCenter
                    )
                    c_q.setToolTip(
                        "Добротность Q (опц.)"
                        if self.lang == "ru"
                        else "Optional trap Q factor"
                    )

            try:
                _ref, short_val, z_str = format_load_short(
                    row, ld, freq_hz, lang=self.lang
                )
                zf_txt = (
                    f"{short_val} · {z_str}"
                    if (kind == "trap" and z_str and short_val)
                    else (z_str or short_val or "—")
                )
            except Exception:
                zf_txt = "—"
            it_zf = QTableWidgetItem(zf_txt)
            it_zf.setFlags(it_zf.flags() & ~Qt.ItemFlag.ItemIsEditable)
            it_zf.setForeground(muted_col)
            it_zf.setToolTip(tip_dbl)

            for c_idx, it_obj in enumerate(
                (it_kind, it_wire, it_pulse, c_r, c_x, c_l, c_c, c_q, it_zf)
            ):
                self.ld_table.setItem(row, c_idx, it_obj)

        def _parse_load_cell_float(
            self,
            row: int,
            col: int,
            *,
            scale: float = 1.0,
            default: float = 0.0,
        ) -> float:
            it = self.ld_table.item(row, col)
            txt = it.text().strip() if it is not None else ""
            if not txt or txt == "—":
                return float(default)
            raw_meta = it.data(self._LD_RAW_ROLE) if it is not None else None
            if (
                isinstance(raw_meta, tuple)
                and len(raw_meta) == 2
                and txt == raw_meta[1]
            ):
                return float(raw_meta[0])
            return float(txt) / scale

        def _read_load_row(self, row: int) -> dict[str, Any]:
            import json as _json
            from copy import deepcopy

            it0 = self.ld_table.item(row, 0)
            txt0 = it0.text().strip() if it0 is not None else ""
            stored_kind = it0.data(self._LD_KIND_ROLE) if it0 is not None else None
            stored_disp = it0.data(self._LD_DISP_ROLE) if it0 is not None else None
            stored_params = (
                it0.data(self._LD_PARAMS_ROLE) if it0 is not None else None
            )
            kind = self._parse_load_kind_text(txt0, stored_kind, stored_disp)
            wire = int(self._cell(self.ld_table, row, 1))
            pulse = self._cell(self.ld_table, row, 2)

            # Legacy JSON cell compatibility (e.g. unit tests writing raw JSON)
            c3_txt = self._cell(self.ld_table, row, 3)
            if c3_txt.startswith("{"):
                parsed = _json.loads(c3_txt)
                if not isinstance(parsed, dict):
                    raise ValueError("load params must be a JSON object")
                return {
                    "kind": kind,
                    "wire": wire,
                    "pulse": pulse,
                    "params": parsed,
                }

            if kind == "rjx":
                params: dict[str, Any] = {
                    "r_ohm": self._parse_load_cell_float(row, 3, default=0.0),
                    "x_ohm": self._parse_load_cell_float(row, 4, default=0.0),
                }
            elif kind == "rlc":
                params = {
                    "r_ohm": self._parse_load_cell_float(row, 3, default=0.0),
                    "l_h": self._parse_load_cell_float(
                        row, 5, scale=1e6, default=0.0
                    ),
                    "c_f": self._parse_load_cell_float(
                        row, 6, scale=1e12, default=0.0
                    ),
                }
            elif kind == "trap":
                params = {
                    "l_uh": self._parse_load_cell_float(row, 5, default=0.0),
                    "c_pf": self._parse_load_cell_float(row, 6, default=0.0),
                }
                q_txt = self._cell(self.ld_table, row, 7)
                if q_txt and q_txt != "—":
                    params["q"] = self._parse_load_cell_float(
                        row, 7, default=150.0
                    )
            elif kind == "laplace":
                params = (
                    deepcopy(stored_params)
                    if isinstance(stored_params, dict)
                    else {"a": [50.0], "b": [1.0]}
                )
            else:
                params = {}
            return {
                "kind": kind,
                "wire": wire,
                "pulse": pulse,
                "params": params,
            }

        @staticmethod
        def _load_params_equal(a: dict[str, Any], b: dict[str, Any]) -> bool:
            if set(a.keys()) != set(b.keys()):
                return False
            for k, va in a.items():
                vb = b[k]
                if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                    fa, fb = float(va), float(vb)
                    if not (np.isfinite(fa) and np.isfinite(fb)):
                        return False
                    tol = 1e-12 * max(1.0, abs(fa), abs(fb))
                    if abs(fa - fb) > tol:
                        return False
                elif va != vb:
                    return False
            return True

        def _refresh_elements_tables(self) -> None:
            self._el_click_edit_timer.stop()
            self._pending_el_edit = None
            is_surf = self._is_surface_doc()
            self._refresh_elements_summary()
            surf_tip = self.T("cap_elements_surface_tip") if is_surf else ""
            n_src = (
                sum(len(a.sources) for a in self.doc.antennas)
                if (self.doc is not None and not is_surf)
                else 0
            )
            n_loads = (
                sum(len(a.loads) for a in self.doc.antennas)
                if (self.doc is not None and not is_surf)
                else 0
            )
            for bname, ok_flag in (
                ("src_edit_btn", (not is_surf) and n_src > 0),
                ("src_add_btn", not is_surf),
                ("src_del_btn", (not is_surf) and n_src > 1),
                ("ld_edit_btn", (not is_surf) and n_loads > 0),
                ("ld_add_btn", not is_surf),
                ("ld_del_btn", (not is_surf) and n_loads > 0),
                ("el_fit_btn", not is_surf),
                ("el_fit_width_btn", not is_surf),
            ):
                b = getattr(self, bname, None)
                if b is not None:
                    b.setEnabled(ok_flag)
                    if is_surf:
                        b.setToolTip(surf_tip)
            if not is_surf:
                for bname, tkey in (
                    ("src_add_btn", "el_btn_add_src"),
                    ("src_del_btn", "el_btn_del_src"),
                    ("ld_add_btn", "el_btn_add_load"),
                    ("ld_del_btn", "el_btn_del_load"),
                    ("el_fit_btn", "el_btn_fit_tip"),
                    ("el_fit_width_btn", "el_btn_fit_width_tip"),
                ):
                    b = getattr(self, bname, None)
                    if b is not None:
                        b.setToolTip(self.T(tkey))
                for bname in ("src_edit_btn", "ld_edit_btn"):
                    b = getattr(self, bname, None)
                    if b is not None:
                        b.setToolTip("")
            for qb in (getattr(self, "el_quick_btns", None) or {}).values():
                qb.setEnabled(not is_surf)
                qb.setToolTip(surf_tip)
            for sec in (getattr(self, "_el_sections", None) or {}).values():
                tbtn = sec.get("toggle_btn")
                if tbtn is not None:
                    tbtn.setEnabled(not is_surf)
                    tbtn.setToolTip(surf_tip)
            for tbl in (
                getattr(self, "src_table", None),
                getattr(self, "ld_table", None),
            ):
                if tbl is not None:
                    tbl.setEnabled(not is_surf)
                    tbl.setToolTip(surf_tip)
            if hasattr(self, "circuit_widget"):
                self.circuit_widget.setEnabled(not is_surf)
                self.circuit_widget.setToolTip(
                    surf_tip if is_surf else self.T("el_tip_circuit")
                )
                self.circuit_widget.set_document(
                    None if is_surf else self.doc,
                    freq_hz=(self._active_freq_hz() if self.doc is not None else None),
                )
            if hasattr(self, "el_wire_filter_combo"):
                n_w = (
                    len(self.doc.to_dict()["antennas"][0]["wires"])
                    if (self.doc is not None and not is_surf)
                    else 0
                )
                self.el_wire_filter_combo.setVisible(n_w > 8)
            if hasattr(self, "_el_surf_ports_box"):
                self._el_surf_ports_box.setVisible(is_surf)
            if hasattr(self, "_el_wire_qbar_widget"):
                self._el_wire_qbar_widget.setVisible(not is_surf)
            if hasattr(self, "el_splitter"):
                self.el_splitter.setVisible(not is_surf)
            if hasattr(self, "_el_tail_stretch"):
                if is_surf:
                    self._el_tail_stretch.setVisible(False)
                else:
                    secs = getattr(self, "_el_sections", {}) or {}
                    any_exp = (
                        any(s.get("expanded", True) for s in secs.values())
                        if secs
                        else True
                    )
                    self._el_tail_stretch.setVisible(not any_exp)
            if is_surf and hasattr(self, "surf_ports_table"):
                ports = self._cached_surface_ports()
                max_coord = max(
                    (max(abs(c) for c in p.center_m) for p in ports),
                    default=0.0,
                )
                use_mm = max_coord < 0.5
                self.surf_ports_table.setRowCount(len(ports))
                for r_i, pt in enumerate(ports):
                    if len(pt.edge_indices) == 1:
                        edge_s = f"#{pt.edge_indices[0]} ({pt.axis_label})"
                    else:
                        edge_s = (
                            f"#{pt.edge_indices[0]}×{len(pt.edge_indices)} "
                            f"({pt.axis_label})"
                        )
                    cx, cy, cz = pt.center_m
                    if use_mm:
                        pos_s = f"({cx * 1e3:.1f}, {cy * 1e3:.1f}, {cz * 1e3:.1f}) mm"
                        pos_tip = f"({cx * 1e3:.3f}, {cy * 1e3:.3f}, {cz * 1e3:.3f}) mm"
                    else:
                        pos_s = f"({cx:.3f}, {cy:.3f}, {cz:.3f}) m"
                        pos_tip = f"({cx:.4f}, {cy:.4f}, {cz:.4f}) m"
                    v_s = f"{pt.voltage_v:.2f}"
                    ph_s = f"{pt.phase_deg:+.1f}°" if abs(pt.phase_deg) > 1e-6 else "0.0°"
                    if pt.zin_ohm is not None:
                        z_s = f"{pt.zin_ohm.real:.1f}{pt.zin_ohm.imag:+.1f}j"
                        z_tip = f"{_fmt_c(pt.zin_ohm)} Ω"
                    else:
                        z_s = "—"
                        z_tip = ""
                    swr_s = (
                        f"{pt.swr:.2f}"
                        if (pt.swr is not None and math.isfinite(pt.swr))
                        else ("∞" if pt.swr is not None else "—")
                    )
                    for c_i, txt in enumerate(
                        (f"#{pt.port_index}", edge_s, pos_s, v_s, ph_s, z_s, swr_s)
                    ):
                        it = QTableWidgetItem(txt)
                        if c_i in (0, 3, 4, 5, 6):
                            it.setTextAlignment(
                                Qt.AlignmentFlag.AlignRight
                                | Qt.AlignmentFlag.AlignVCenter
                            )
                        if c_i == 2:
                            it.setToolTip(pos_tip)
                        elif c_i == 5 and z_tip:
                            it.setToolTip(z_tip)
                        self.surf_ports_table.setItem(r_i, c_i, it)
                autosize_table_columns(
                    self.surf_ports_table, min_col_w=48, max_col_w=320
                )
            elif hasattr(self, "surf_ports_table"):
                self.surf_ports_table.setRowCount(0)
            self._populating_tables = True
            try:
                if self.doc is None:
                    self.src_table.setRowCount(0)
                    self.ld_table.setRowCount(0)
                    return
                ant = self.doc.to_dict()["antennas"][0]
                self.src_table.setRowCount(len(ant["sources"]))
                for i, s in enumerate(ant["sources"]):
                    for c, v in enumerate([s["wire"], s["pulse"],
                                           s["voltage_v"], s["phase_deg"]]):
                        self.src_table.setItem(i, c, QTableWidgetItem(
                            str(v) if not isinstance(v, float)
                            else f"{v:g}"))
                loads = ant["loads"]
                freq_hz = self._active_freq_hz()
                self.ld_table.setRowCount(len(loads))
                for i, ld in enumerate(loads):
                    self._set_load_row_items(i, ld, freq_hz=freq_hz)
            finally:
                self._populating_tables = False
            autosize_table_columns(self.src_table, min_col_w=64, max_col_w=200)
            autosize_table_columns(self.ld_table, min_col_w=44, max_col_w=240)
            if hasattr(self, "load_cards_strip"):
                self.load_cards_strip.set_loads(
                    loads if (self.doc is not None and not is_surf) else [],
                    f_center_hz=freq_hz if self.doc is not None else 14.05e6,
                    bypassed_map=getattr(self, "_bypassed_loads", {}),
                    is_surface=is_surf,
                )

        def _cell(self, table, row, col, default=""):
            item = table.item(row, col)
            return item.text().strip() if item is not None else default

        def add_source_row(self) -> None:
            r = self.src_table.rowCount()
            self.src_table.insertRow(r)
            for c, v in enumerate(["1", "C0", "1", "0"]):
                self.src_table.setItem(r, c, QTableWidgetItem(v))
            autosize_table_columns(self.src_table, min_col_w=64, max_col_w=200)

        def remove_source_row(self) -> None:
            r = self.src_table.currentRow()
            if r >= 0:
                self.src_table.removeRow(r)

        def add_load_row(self) -> None:
            r = self.ld_table.rowCount()
            self.ld_table.insertRow(r)
            freq_hz = (
                self._active_freq_hz() if self.doc is not None else 14.05e6
            )
            self._populating_tables = True
            try:
                self._set_load_row_items(
                    r,
                    {
                        "kind": "rjx",
                        "wire": 1,
                        "pulse": "C0",
                        "params": {"r_ohm": 50.0, "x_ohm": 0.0},
                    },
                    freq_hz=freq_hz,
                )
            finally:
                self._populating_tables = False

        def remove_load_row(self) -> None:
            r = self.ld_table.currentRow()
            if r >= 0:
                self.ld_table.removeRow(r)

        def _elements_tables_differ_from_doc(self) -> bool:
            if self.doc is None:
                return False
            ant = self.doc.to_dict()["antennas"][0]
            doc_srcs = ant["sources"]
            doc_lds = ant["loads"]
            if (self.src_table.rowCount() != len(doc_srcs)
                    or self.ld_table.rowCount() != len(doc_lds)):
                return True
            for i, s in enumerate(doc_srcs):
                try:
                    wire = int(self._cell(self.src_table, i, 0))
                    pulse = self._cell(self.src_table, i, 1)
                    v_txt = self._cell(self.src_table, i, 2, "1")
                    p_txt = self._cell(self.src_table, i, 3, "0")
                    v_orig = float(s["voltage_v"])
                    p_orig = float(s["phase_deg"])
                    v_disp = f"{v_orig:g}"
                    p_disp = f"{p_orig:g}"
                    v_val = v_orig if v_txt == v_disp else float(v_txt)
                    p_val = p_orig if p_txt == p_disp else float(p_txt)
                except (ValueError, TypeError):
                    return True
                if (not np.isfinite(v_val) or not np.isfinite(p_val)
                        or wire != int(s["wire"])
                        or pulse != str(s["pulse"])
                        or (abs(v_val - v_orig) > 1e-12
                            and abs(v_val - float(v_disp)) > 1e-12)
                        or (abs(p_val - p_orig) > 1e-12
                            and abs(p_val - float(p_disp)) > 1e-12)):
                    return True
            for i, ld in enumerate(doc_lds):
                try:
                    parsed = self._read_load_row(i)
                except (ValueError, TypeError):
                    return True
                if (
                    parsed["kind"] != str(ld["kind"])
                    or parsed["wire"] != int(ld["wire"])
                    or parsed["pulse"] != str(ld["pulse"])
                    or not self._load_params_equal(
                        parsed["params"], dict(ld["params"])
                    )
                ):
                    return True
            return False

        def _on_elements_inline_editor_closed(
            self, table: QTableWidget, _editor, hint
        ) -> None:
            if self._populating_tables or self._committing_elements_tables:
                return
            if hint == QAbstractItemDelegate.EndEditHint.RevertModelCache:
                return
            self._elements_inline_close_table = table
            self._elements_inline_close_hint = hint
            QTimer.singleShot(0, self._commit_elements_if_changed)

        def _commit_elements_if_changed(
            self, *, auto_solve: bool = False
        ) -> bool:
            if self._populating_tables or self._committing_elements_tables:
                return False
            if self.doc is None:
                return False
            table = self._elements_inline_close_table
            hint = self._elements_inline_close_hint
            self._elements_inline_close_table = None
            self._elements_inline_close_hint = None
            cur_row = table.currentRow() if table is not None else -1
            cur_col = table.currentColumn() if table is not None else -1
            was_editing_next = (
                table is not None
                and hint in (
                    QAbstractItemDelegate.EndEditHint.EditNextItem,
                    QAbstractItemDelegate.EndEditHint.EditPreviousItem,
                )
                and table.state() == QAbstractItemView.State.EditingState
            )
            if not self._elements_tables_differ_from_doc():
                self._restore_synced_banner_if_unchanged()
                return False
            self._committing_elements_tables = True
            try:
                if was_editing_next and table is not None:
                    self._close_inline_editor(table)
                ok = self.apply_elements(auto_solve=auto_solve)
            finally:
                self._committing_elements_tables = False
            if not ok:
                self._restore_synced_banner_if_unchanged()
                return False
            if (table is not None
                    and 0 <= cur_row < table.rowCount()
                    and 0 <= cur_col < table.columnCount()):
                table.blockSignals(True)
                table.setCurrentCell(cur_row, cur_col)
                table.blockSignals(False)
                if was_editing_next:
                    it = table.item(cur_row, cur_col)
                    if it is not None:
                        table.editItem(it)
            return True

        def apply_elements(self, *, auto_solve: bool = False) -> bool:
            if self.doc is None:
                self.log("error: no project loaded")
                return False
            dd = self.doc.to_dict()
            ant = dd["antennas"][0]
            try:
                sources = []
                for i in range(self.src_table.rowCount()):
                    sources.append({
                        "wire": int(self._cell(self.src_table, i, 0)),
                        "pulse": self._cell(self.src_table, i, 1),
                        "voltage_v": float(
                            self._cell(self.src_table, i, 2, "1")),
                        "phase_deg": float(
                            self._cell(self.src_table, i, 3, "0")),
                    })
                loads = [
                    self._read_load_row(i)
                    for i in range(self.ld_table.rowCount())
                ]
            except (ValueError, TypeError) as exc:
                self.log(f"error: elements: {exc} — document NOT "
                         "modified")
                self._refresh_elements_tables()
                return False
            ant["sources"] = sources
            ant["loads"] = loads
            ok = self.apply_candidate(dd, "elements applied")
            if ok and auto_solve:
                self.analyze_all(preserve_view=True)
            return ok

        # -- document mutations (M9d) -----------------------------------
        def _guard_candidate(self, dd: dict) -> AntennaDocument:
            new_doc = AntennaDocument.from_dict(dd)
            errors, _warnings = new_doc.audit()
            if errors:
                raise ValueError("check FAILED: " + "; ".join(errors))
            if new_doc.has_surface and not any(
                a.wires for a in new_doc.antennas
            ):
                from ..formulation.rwg_meshes import (
                    build_surface_mesh_from_spec,
                )

                spec = new_doc.primary_surface
                assert spec is not None
                build_surface_mesh_from_spec(spec, new_doc.meta.freq_hz)
                return new_doc
            from ..discretization.segment import discretize_document

            try:
                discretize_document(new_doc, new_doc.meta.freq_hz)
            except NotImplementedError as exc:
                raise ValueError(f"discretization refused: {exc}") \
                    from None
            return new_doc

        def _push_history(self) -> None:
            assert self.doc is not None
            self._undo_stack.append(self.doc.to_dict())
            if len(self._undo_stack) > self._history_limit:
                del self._undo_stack[0]
            self._redo_stack.clear()

        def _refresh_efficiency_label(self, ds) -> None:
            if not hasattr(self, "eff_lbl"):
                return
            if ds is None:
                self.eff_lbl.setText("—")
                return
            import math as _math

            from ..formulation.conductor import material_key_for_conductivity

            p_rad = ds.extras.get("p_rad_w")
            p_acc = ds.extras.get("p_acc_w")
            if p_rad is None or p_acc is None or float(p_acc) <= 0.0:
                self.eff_lbl.setText("—")
                return
            eta = float(p_rad) / float(p_acc)
            if not _math.isfinite(eta) or eta <= 0.0:
                self.eff_lbl.setText("—")
                return
            raw_pct = eta * 100.0
            has_lossy_load = False
            if self.doc is not None:
                for ant in self.doc.antennas:
                    for ld in ant.loads:
                        if float(getattr(ld, "r_ohm", 0.0) or 0.0) > 0.0:
                            has_lossy_load = True
                            break
            sig = (
                self.doc.setup.wire_conductivity_s_per_m
                if self.doc is not None
                else None
            )
            is_lossless_pec = (sig is None) and (not has_lossy_load)
            # A passive lossless PEC antenna has 100.0% physical radiation
            # efficiency; P_rad/P_acc deviations from 1.0 are numerical mesh
            # / quadrature residuals and are shown in the tooltip instead of
            # reporting unphysical >100% efficiency.
            pct = 100.0 if is_lossless_pec else min(100.0, raw_pct)
            db_u = "дБ" if self.lang == "ru" else "dB"
            loss_part = (
                f" ({10.0 * _math.log10(max(pct / 100.0, 1e-12)):+.2f} {db_u})"
                if pct < 99.5
                else ""
            )
            mat_part = ""
            if self.doc is not None:
                mkey = material_key_for_conductivity(sig)
                if mkey == "custom" and sig is not None:
                    mat_part = " · " + self.T("mat_custom").format(
                        sigma=float(sig)
                    )
                else:
                    mat_part = " · " + self.T(f"mat_{mkey}")
            self.eff_lbl.setText(f"{pct:.1f}%{loss_part}{mat_part}")
            self.eff_lbl.setToolTip(
                f"P_rad / P_acc = {raw_pct:.2f}% "
                f"(Δ = {abs(raw_pct - 100.0):.2f}%)"
            )

        def _commit_doc(self, new_doc: AntennaDocument, action: str) -> None:
            from ..model.hashing import document_model_hash

            self.doc = new_doc
            self._last_sweep = None
            self._last_solve_payload = None
            self._last_3d_raw = None
            self._last_3d_scenes = {}
            self._last_3d_key = None
            self._last_3d_currents_key = None
            self._rendered_3d_step_deg = None
            if hasattr(self, "_emb_smith_state"):
                self._emb_smith_state["dd"] = None
                self._emb_smith_state["h"] = None
                self.smith_apply_btn.setEnabled(False)
                self.smith_plot.set_target(None)
            self.sweep_table.setRowCount(0)
            if hasattr(self, "eff_lbl"):
                self.eff_lbl.setText("—")
            self._sync_backend_for_doc()
            self._refresh_embedded_smith()
            self.sweep_plot.clear()
            if hasattr(self, "tdr_plot"):
                self.tdr_plot.clear()
            if (
                hasattr(self, "param_scrub_bar")
                and self.param_scrub_bar.isVisible()
                and self._scrub_cache is None
            ):
                self.param_scrub_bar.set_document(new_doc)
            self._refresh_geometry_table()
            self._refresh_elements_tables()
            self._refresh_ground_bar()
            self._refresh_history_tab()
            self._refresh_limits_ui(clear_result=True)
            self._refresh_trust_ui(clear_result=True)
            self._last_s_params = None
            self._last_mimo = None
            self._last_s_sweep = []
            self._refresh_multiport_tab()
            self._sync_v3d_cur_surface_guard()
            self._sync_doc_capability_states()
            self._sync_preset_selection_for_doc(
                new_doc, from_external_load=False
            )
            # Track edits as an unsaved/unknown project while keeping
            # top_preset_combo on the active preset only when geometry remains
            # related to it (otherwise switch to Custom / Manual).
            self._mark_project_dirty()
            self._update_undo_redo_ui()
            self._set_banner("pending")
            self._sync_activity_pill()
            # Keep user's current 3D mode & camera pose across edits!
            if self._v3d_mode == "wires":
                self.update_view_wires(force_mode=False, reset_camera=False)
            self.log(f"{action}; model hash now "
                     f"{document_model_hash(new_doc)[:18]}…")
            self._sync_copilot_context()

        def _reset_history(self) -> None:
            self._undo_stack.clear()
            self._redo_stack.clear()
            if hasattr(self, "_bypassed_loads"):
                self._bypassed_loads.clear()

        def apply_candidate(self, dd: dict, action: str) -> bool:
            if self.doc is None:
                self.log("error: no project loaded")
                return False
            try:
                new_doc = self._guard_candidate(dd)
            except (ValueError, TypeError) as exc:
                self.log(f"error: {exc} — document NOT modified")
                self._refresh_geometry_table()
                self._refresh_elements_tables()
                self._refresh_ground_bar()
                return False
            self._push_history()
            self._log_action(
                f"emfieldbench check {self.project_path or '<project>'} "
                f"(verification of GUI: {action})")
            self._commit_doc(new_doc, action)
            return True

        def undo(self) -> bool:
            return self._step_history(self._undo_stack, self._redo_stack,
                                      "undo")

        def redo(self) -> bool:
            return self._step_history(self._redo_stack, self._undo_stack,
                                      "redo")

        def _step_history(self, src: list, dst: list, what: str) -> bool:
            if self.doc is None:
                self.log("error: no project loaded")
                return False
            if not src:
                self.log(f"{what}: nothing to {what}")
                return False
            dst.append(self.doc.to_dict())
            snap = src.pop()
            try:
                new_doc = AntennaDocument.from_dict(snap)
                errors, _ = new_doc.audit()
                if errors:
                    raise ValueError("; ".join(errors))
            except ValueError as exc:
                src.append(dst.pop())
                self.log(f"error: {what} snapshot rejected: {exc} "
                         "— document NOT modified")
                return False
            self._commit_doc(new_doc, what)
            return True

        def add_wire(self) -> bool:
            if self.doc is None:
                self.log("error: no project loaded")
                return False
            dd = self.doc.to_dict()
            ant = dd["antennas"][0]
            wires = ant["wires"]
            feed_id = ant["sources"][0]["wire"]
            fw = next((w for w in wires if w["id"] == feed_id), wires[0])
            new_id = max(w["id"] for w in wires) + 1
            p1 = dict(fw["p2"])
            p2 = {ax: fw["p2"][ax] + (fw["p2"][ax] - fw["p1"][ax])
                  for ax in ("x", "y", "z")}
            wires.append({"id": new_id, "p1": p1, "p2": p2,
                          "radius_mm": fw["radius_mm"], "seg": fw["seg"]})
            ant.pop("parametric", None)
            return self.apply_candidate(dd, f"wire {new_id} added")

        def delete_selected_wire(self, *, auto_solve: bool = False) -> bool:
            from ..model.elements import delete_wires_by_ids

            if self.doc is None:
                self.log("error: no project loaded")
                return False
            wids = sorted({
                wid
                for idx in self.wire_table.selectedIndexes()
                if (wid := self._wire_id_for_row(idx.row())) is not None
            })
            if len(wids) > 1:
                try:
                    dd = delete_wires_by_ids(self.doc.to_dict(), wids)
                except ValueError as exc:
                    self.log(f"error: {exc}")
                    return False
                dd["antennas"][0].pop("parametric", None)
                ok = self.apply_candidate(dd, f"{len(wids)} wires deleted")
                if ok and auto_solve:
                    self.analyze_all(preserve_view=True)
                return ok
            row = self.wire_table.currentRow()
            if row < 0:
                self.log("error: select a wire row first")
                return False
            return self.delete_wire_row(row, auto_solve=auto_solve)

        def delete_wire_row(
            self, row: int, *, auto_solve: bool = False
        ) -> bool:
            if self.doc is None:
                self.log("error: no project loaded")
                return False
            item = self.wire_table.item(row, 0)
            if item is None:
                self.log("error: cannot resolve wire id for row")
                return False
            wire_id = int(item.text())
            dd = self.doc.to_dict()
            ant = dd["antennas"][0]
            ant["wires"] = [w for w in ant["wires"] if w["id"] != wire_id]
            ant.pop("parametric", None)
            ok = self.apply_candidate(dd, f"wire {wire_id} deleted")
            if ok and auto_solve:
                self.analyze_all(preserve_view=True)
            return ok

        def eventFilter(self, obj, event) -> bool:
            if (
                event.type() == QEvent.Type.Wheel
                and (event.modifiers() & Qt.KeyboardModifier.AltModifier)
                and hasattr(self, "param_scrub_bar")
                and not self.param_scrub_bar.isHidden()
                and self._scrub_cache is not None
                and obj in (
                    getattr(self, "viewport", None),
                    getattr(getattr(self, "viewport", None), "_interactor", None),
                )
            ):
                pd = event.pixelDelta().y()
                ad = event.angleDelta().y()
                raw = pd if pd != 0 else ad
                if raw != 0:
                    self.param_scrub_bar.step_frame(1 if raw > 0 else -1)
                    return True
            if (
                obj in self._help_widgets
                and event.type() in (QEvent.Type.FocusIn, QEvent.Type.Enter)
            ):
                self.show_context_help(self._help_widgets[obj])
            if (
                obj is self.wire_table
                and event.type() == QEvent.Type.KeyPress
                and self.wire_table.state()
                != QAbstractItemView.State.EditingState
            ):
                if event.matches(QKeySequence.StandardKey.Copy):
                    self._copy_wire_table_selection()
                    return True
                if event.matches(QKeySequence.StandardKey.Paste):
                    self._paste_wire_table_selection()
                    return True
            return super().eventFilter(obj, event)

        @staticmethod
        def _parse_tbl_float(text: str) -> float:
            s = str(text).strip()
            if "," in s and "." not in s:
                s = s.replace(",", ".")
            val = float(s)
            if not math.isfinite(val):
                raise ValueError(f"value must be finite, got {val!r}")
            return val

        def _sync_tbl_op_hints(self) -> None:
            if not hasattr(self, "tbl_op_combo"):
                return
            for i in range(self.tbl_op_combo.count()):
                code = str(self.tbl_op_combo.itemData(i) or "pct")
                tip_key = f"tip_tbl_op_{code}"
                if tip_key in CATALOG[self.lang]:
                    self.tbl_op_combo.setItemData(
                        i, self.T(tip_key), Qt.ItemDataRole.ToolTipRole)
            op = str(self.tbl_op_combo.currentData() or "pct")
            ph_map = {
                "pct": "100",
                "mul": "1.0",
                "add": "0",
                "set": self.T("ph_tbl_val_set"),
            }
            self.tbl_val_edit.setPlaceholderText(ph_map.get(op, ""))
            tip_key = f"tip_tbl_op_{op}"
            if tip_key in CATALOG[self.lang]:
                self.tbl_val_edit.setToolTip(self.T(tip_key))

        def _on_tbl_op_changed(self) -> None:
            op = str(self.tbl_op_combo.currentData() or "pct")
            self.tbl_prop_chk.setEnabled(op in ("pct", "mul"))
            if self.tbl_val_edit.text().strip() in ("", "100", "1", "1.0", "0"):
                if op == "pct":
                    self.tbl_val_edit.setText("100")
                elif op == "mul":
                    self.tbl_val_edit.setText("1.0")
                elif op == "add":
                    self.tbl_val_edit.setText("0")
            self._sync_tbl_op_hints()

        def _focus_tbl_op(self, op: str, *, prop: bool = False) -> None:
            idx = self.tbl_op_combo.findData(op)
            if idx >= 0:
                self.tbl_op_combo.setCurrentIndex(idx)
            self.tbl_prop_chk.setChecked(prop and op in ("pct", "mul"))
            self.tbl_val_edit.setFocus()
            self.tbl_val_edit.selectAll()

        def _selected_wire_cells(self) -> list[tuple[int, int]]:
            out: list[tuple[int, int]] = []
            seen: set[tuple[int, int]] = set()
            for idx in self.wire_table.selectedIndexes():
                wid = self._wire_id_for_row(idx.row())
                if wid is None:
                    continue
                key = (wid, idx.column())
                if key not in seen:
                    seen.add(key)
                    out.append(key)
            return out

        def _plural_word(self, n: int, prefix: str) -> str:
            if self.lang == "ru":
                mod10, mod100 = n % 10, n % 100
                if mod10 == 1 and mod100 != 11:
                    suffix = "one"
                elif 2 <= mod10 <= 4 and not (12 <= mod100 <= 14):
                    suffix = "few"
                else:
                    suffix = "many"
            else:
                suffix = "one" if n == 1 else "many"
            return self.T(f"{prefix}_{suffix}")

        def _reset_wire_table_selection_and_batch(self) -> None:
            """Clear wire/element table selections and reset batch-edit controls."""
            if hasattr(self, "wire_table"):
                self._close_inline_editor(self.wire_table)
                self.wire_table.blockSignals(True)
                try:
                    self.wire_table.clearSelection()
                    self.wire_table.setCurrentCell(-1, -1)
                finally:
                    self.wire_table.blockSignals(False)
            for attr in ("sources_table", "loads_table"):
                tbl = getattr(self, attr, None)
                if tbl is not None:
                    tbl.blockSignals(True)
                    try:
                        tbl.clearSelection()
                        tbl.setCurrentCell(-1, -1)
                    finally:
                        tbl.blockSignals(False)
            if hasattr(self, "tbl_op_combo"):
                self.tbl_op_combo.blockSignals(True)
                idx_pct = self.tbl_op_combo.findData("pct")
                self.tbl_op_combo.setCurrentIndex(max(0, idx_pct))
                self.tbl_op_combo.blockSignals(False)
            if hasattr(self, "tbl_val_edit"):
                self.tbl_val_edit.blockSignals(True)
                self.tbl_val_edit.setText("100")
                self.tbl_val_edit.blockSignals(False)
            if hasattr(self, "tbl_prop_chk"):
                self.tbl_prop_chk.blockSignals(True)
                self.tbl_prop_chk.setChecked(False)
                self.tbl_prop_chk.blockSignals(False)
            if hasattr(self, "_sync_tbl_op_hints"):
                self._sync_tbl_op_hints()
            self._update_wire_selection_bar()

        def _update_wire_selection_bar(self) -> None:
            if not hasattr(self, "tbl_sel_lbl"):
                return
            editable = [
                (w, c) for w, c in self._selected_wire_cells() if 1 <= c <= 10
            ]
            if not editable:
                self.tbl_sel_lbl.setText(self.T("lbl_tbl_sel_none"))
                self.tbl_apply_btn.setEnabled(False)
            else:
                n_cells = len(editable)
                n_wires = len({w for w, _ in editable})
                cell_word = self._plural_word(n_cells, "lbl_tbl_cell")
                wire_word = self._plural_word(n_wires, "lbl_tbl_wire")
                self.tbl_sel_lbl.setText(
                    f"{n_cells} {cell_word} · {n_wires} {wire_word}"
                )
                self.tbl_apply_btn.setEnabled(True)

        def _restore_wire_table_selection(
            self, row_cols: list[tuple[int, int]]
        ) -> None:
            sm = self.wire_table.selectionModel()
            model = self.wire_table.model()
            if sm is None or model is None:
                return
            try:
                self.wire_table.blockSignals(True)
                sm.clearSelection()
                for r, c in row_cols:
                    if 0 <= r < self.wire_table.rowCount() and \
                            0 <= c < self.wire_table.columnCount():
                        sm.select(
                            model.index(r, c),
                            QItemSelectionModel.SelectionFlag.Select,
                        )
            finally:
                self.wire_table.blockSignals(False)
            self._update_wire_selection_bar()

        def _apply_wire_table_batch(self) -> bool:
            from ..model.elements import transform_wire_cells

            if self.doc is None:
                return False
            editable = [
                (w, c) for w, c in self._selected_wire_cells() if 1 <= c <= 10
            ]
            if not editable:
                msg = self.T("err_tbl_no_sel")
                self.log(f"error: {msg}")
                self.statusBar().showMessage(msg, 4000)
                return False
            try:
                val = self._parse_tbl_float(self.tbl_val_edit.text())
            except ValueError:
                msg = self.T("err_tbl_bad_val")
                self.log(f"error: {msg}")
                self.statusBar().showMessage(msg, 4000)
                return False
            op = str(self.tbl_op_combo.currentData() or "pct")
            prop = bool(self.tbl_prop_chk.isChecked()) and op in ("pct", "mul")
            saved_rc = [
                (idx.row(), idx.column())
                for idx in self.wire_table.selectedIndexes()
            ]
            try:
                dd = transform_wire_cells(
                    self.doc.to_dict(),
                    editable,
                    op=op,
                    value=val,
                    proportional=prop,
                )
            except ValueError as exc:
                self.log(f"error: {exc}")
                self.statusBar().showMessage(str(exc), 4000)
                return False
            ok = self.apply_candidate(
                dd, f"table {op} {val:g}{' prop' if prop else ''}"
            )
            if ok:
                self._restore_wire_table_selection(saved_rc)
            return ok

        def _copy_wire_table_selection(self) -> str:
            sel = self.wire_table.selectedIndexes()
            if not sel:
                return ""
            min_r = min(i.row() for i in sel)
            max_r = max(i.row() for i in sel)
            min_c = min(i.column() for i in sel)
            max_c = max(i.column() for i in sel)
            selected_set = {(i.row(), i.column()) for i in sel}
            grid: list[list[str]] = []
            for r in range(min_r, max_r + 1):
                row_vals: list[str] = []
                for c in range(min_c, max_c + 1):
                    item = self.wire_table.item(r, c)
                    if (r, c) in selected_set and item is not None:
                        row_vals.append(item.text())
                    else:
                        row_vals.append("")
                grid.append(row_vals)
            tsv = format_tsv_selection(grid)
            QApplication.clipboard().setText(tsv)
            return tsv

        def _paste_wire_table_selection(
            self, text: str | None = None
        ) -> bool:
            if self.doc is None:
                return False
            raw = (
                QApplication.clipboard().text() if text is None else text
            )
            grid = parse_tsv_clipboard(raw)
            if not grid:
                return False
            sel = self.wire_table.selectedIndexes()
            r0 = (
                min(i.row() for i in sel) if sel
                else max(0, self.wire_table.currentRow())
            )
            c0 = (
                min(i.column() for i in sel) if sel
                else max(1, self.wire_table.currentColumn())
            )
            dd = copy.deepcopy(self.doc.to_dict())
            wires_by_id = {
                int(w["id"]): w
                for a in dd.get("antennas") or []
                for w in a.get("wires") or []
            }
            changed = False
            for dr, row_vals in enumerate(grid):
                for dc, cell_str in enumerate(row_vals):
                    r, c = r0 + dr, c0 + dc
                    if (
                        r >= self.wire_table.rowCount()
                        or c >= 11
                        or c in (0, 9)
                        or not cell_str.strip()
                    ):
                        continue
                    wid = self._wire_id_for_row(r)
                    if wid is None or wid not in wires_by_id:
                        continue
                    try:
                        val = self._parse_tbl_float(cell_str)
                    except ValueError:
                        msg = self.T("err_tbl_bad_val")
                        self.log(f"error: {msg}")
                        self.statusBar().showMessage(msg, 4000)
                        return False
                    w = wires_by_id[wid]
                    if c == 1:
                        w["p1"]["x"] = val
                    elif c == 2:
                        w["p1"]["y"] = val
                    elif c == 3:
                        w["p1"]["z"] = val
                    elif c == 4:
                        w["p2"]["x"] = val
                    elif c == 5:
                        w["p2"]["y"] = val
                    elif c == 6:
                        w["p2"]["z"] = val
                    elif c == 7:
                        w["radius_mm"] = val
                    elif c == 8:
                        seg = int(round(val))
                        if seg < -3:
                            msg = self.T("err_tbl_bad_val")
                            self.log(f"error: {msg}")
                            self.statusBar().showMessage(msg, 4000)
                            return False
                        w["seg"] = seg
                    elif c == 10:
                        if val < 0:
                            msg = self.T("err_tbl_bad_val")
                            self.log(f"error: {msg}")
                            self.statusBar().showMessage(msg, 4000)
                            return False
                        r_old = float(w.get("radius_mm", 1.0))
                        sign = -1.0 if r_old < 0 else 1.0
                        w["radius_mm"] = sign * abs(val) * 0.5
                    changed = True
            if not changed:
                return False
            return self.apply_candidate(dd, "table paste")

        def _show_wire_table_context_menu(self, pos) -> None:
            menu = polish_menu_popup(QMenu(self.wire_table))
            menu.addAction(self.T("ctx_copy"),
                          self._copy_wire_table_selection)
            menu.addAction(
                self.T("ctx_paste"),
                lambda: self._paste_wire_table_selection(),
            )
            menu.addSeparator()
            menu.addAction(
                self.T("ctx_scale_pct"),
                lambda: self._focus_tbl_op("pct", prop=False),
            )
            menu.addAction(
                self.T("ctx_scale_mul"),
                lambda: self._focus_tbl_op("mul", prop=False),
            )
            menu.addAction(
                self.T("ctx_scale_prop"),
                lambda: self._focus_tbl_op("pct", prop=True),
            )
            menu.addAction(
                self.T("ctx_add_val"),
                lambda: self._focus_tbl_op("add", prop=False),
            )
            menu.addAction(
                self.T("ctx_set_val"),
                lambda: self._focus_tbl_op("set", prop=False),
            )
            menu.addSeparator()
            menu.addAction(self.T("ctx_edit_wire"), self.edit_selected_wire)
            menu.addAction(
                self.T("ctx_scrub_param"),
                lambda: self._scrub_from_wire_table(pos),
            )
            menu.addAction(
                self.T("ctx_del_wires"),
                lambda: self.delete_selected_wire(auto_solve=False),
            )
            menu.addSeparator()
            menu.addAction(
                self.T("m_import_wires"),
                lambda: self.import_wires_table_dialog(),
            )
            menu.addAction(
                self.T("m_export_wires"),
                lambda: self.export_wires_table_dialog(),
            )
            menu.exec(self.wire_table.viewport().mapToGlobal(pos))

        # -- AFB-04: Dynamic Parameter Scrub -------------------------------
        def _on_alt_wheel_scrub(self, delta: int) -> None:
            if (
                hasattr(self, "param_scrub_bar")
                and not self.param_scrub_bar.isHidden()
                and self._scrub_cache is not None
            ):
                self.param_scrub_bar.step_frame(delta)

        def _scrub_from_wire_table(self, pos) -> None:
            from ..analysis.param_scrub import ParamTarget

            if self.doc is None or not self.doc.antennas:
                return
            idx = self.wire_table.indexAt(pos)
            row = idx.row() if idx.isValid() else self.wire_table.currentRow()
            col = idx.column() if idx.isValid() else self.wire_table.currentColumn()
            wires = [w for a in self.doc.antennas for w in a.wires]
            if not (0 <= row < len(wires)):
                self.open_param_scrub_ui()
                return
            wid = int(wires[row].id)
            col_map = {
                1: ("p1", "x"),
                2: ("p1", "y"),
                3: ("p1", "z"),
                4: ("p2", "x"),
                5: ("p2", "y"),
                6: ("p2", "z"),
            }
            if col in col_map:
                ep, ax = col_map[col]
                tgt = ParamTarget(
                    kind="wire_coord", wire_id=wid, endpoint=ep, axis=ax
                )
            else:
                tgt = ParamTarget(
                    kind="wire_coord", wire_id=wid, endpoint="p1", axis="length"
                )
            self.open_param_scrub_ui(target=tgt)

        def _show_src_table_context_menu(self, pos) -> None:
            from ..analysis.param_scrub import ParamTarget

            menu = polish_menu_popup(QMenu(self.src_table))
            idx = self.src_table.indexAt(pos)
            row = idx.row() if idx.isValid() else self.src_table.currentRow()
            col = idx.column() if idx.isValid() else self.src_table.currentColumn()
            if (
                self.doc is not None
                and self.doc.antennas
                and 0 <= row < len(self.doc.antennas[0].sources)
            ):
                param = "phase_deg" if col == 3 else "voltage_v"
                tgt = ParamTarget(
                    kind="source_value", source_index=row, param=param
                )
                menu.addAction(
                    self.T("ctx_scrub_param"),
                    lambda t=tgt: self.open_param_scrub_ui(target=t),
                )
            if menu.actions():
                menu.exec(self.src_table.viewport().mapToGlobal(pos))

        def _show_ld_table_context_menu(self, pos) -> None:
            from ..analysis.param_scrub import ParamTarget

            menu = polish_menu_popup(QMenu(self.ld_table))
            idx = self.ld_table.indexAt(pos)
            row = idx.row() if idx.isValid() else self.ld_table.currentRow()
            col = idx.column() if idx.isValid() else self.ld_table.currentColumn()
            if (
                self.doc is not None
                and self.doc.antennas
                and 0 <= row < len(self.doc.antennas[0].loads)
            ):
                ld = self.doc.antennas[0].loads[row]
                if ld.kind == "rlc":
                    param = {3: "r_ohm", 5: "l_h", 6: "c_f"}.get(col, "l_h")
                elif ld.kind == "trap":
                    param = {5: "l_uh", 6: "c_pf", 7: "q"}.get(col, "l_uh")
                else:
                    param = "x_ohm" if col == 4 else "r_ohm"
                tgt = ParamTarget(kind="load_value", load_index=row, param=param)
                menu.addAction(
                    self.T("ctx_scrub_param"),
                    lambda t=tgt: self.open_param_scrub_ui(target=t),
                )
            if menu.actions():
                menu.exec(self.ld_table.viewport().mapToGlobal(pos))

        def open_param_scrub_ui(self, target=None) -> bool:
            if self.doc is None:
                self.log("error: no project loaded")
                return False
            if self._is_surface_doc():
                msg = self.T("scrub_surface_err")
                self.log(f"error: {msg}")
                if hasattr(self, "_toast"):
                    self._toast.show_message(msg, kind="error")
                return False
            self.param_scrub_bar.set_document(self.doc)
            if target is not None:
                self.param_scrub_bar.select_target(target, self.doc)
            self.param_scrub_bar.setVisible(True)
            self.param_scrub_bar.setFocus()
            return True

        def run_param_scrub_ui(
            self,
            target,
            v_min: float,
            v_max: float,
            n_steps: int,
            *,
            synchronous: bool = False,
        ) -> bool:
            from ..analysis.param_scrub import (
                build_parametric_cache,
                format_param_target,
            )

            if self.doc is None or self._is_surface_doc():
                return False
            doc_snap = self.doc
            backend = (
                self.backend_combo.current_backend()
                if hasattr(self, "backend_combo")
                else "galerkin_pws"
            )
            if not backend or backend == "auto":
                backend = "galerkin_pws"
            self._scrub_params = (target, float(v_min), float(v_max), int(n_steps), backend)
            spec = format_param_target(target)
            cli_tgt = str(self.project_path) if self.project_path else "<project>"
            self._log_action(
                f"emfieldbench param-sweep {cli_tgt} --target {spec} "
                f"--min {v_min:g} --max {v_max:g} --steps {int(n_steps)} "
                f"--backend {backend}"
            )
            self.param_scrub_bar.set_busy(True)

            def on_ok(cache) -> None:
                self.param_scrub_bar.set_busy(False)
                self._scrub_cache = cache
                self._scrub_last_valid_idx = None
                zref = (
                    float(self.doc.setup.zref_ohm)
                    if self.doc is not None
                    else 50.0
                )
                locus: list[complex | None] = []
                for f in cache.frames:
                    if f.status == "ok" and f.zin_ohm is not None:
                        try:
                            locus.append(smith_gamma(f.zin_ohm, zref))
                        except ZeroDivisionError:
                            locus.append(None)
                    else:
                        locus.append(None)
                self._scrub_locus_gammas = locus
                self.param_scrub_bar.set_cache(cache)
                init_idx = int(self.param_scrub_bar._current_idx)
                self.smith_plot.set_scrub_locus(locus, init_idx)
                self._on_scrub_frame_selected(init_idx)
                self._set_banner(
                    "synced_all" if self._last_solve_payload is not None else "pending"
                )
                self._sync_activity_pill()
                self.log(
                    f"param-sweep {spec}: {len(cache.frames)} frames "
                    f"(ok={sum(1 for f in cache.frames if f.status == 'ok')}, "
                    f"refused={sum(1 for f in cache.frames if f.status != 'ok')})"
                )

            def on_fail(msg: str) -> None:
                self.param_scrub_bar.set_busy(False)
                self._on_failed(msg)

            def on_cancel() -> None:
                self.param_scrub_bar.set_busy(False)
                self._scrub_cache = None
                self.param_scrub_bar.clear_cache()
                self.smith_plot.set_scrub_locus([], -1)
                self.log(self.T("scrub_cancelled"))
                if hasattr(self, "_toast"):
                    self._toast.show_message(self.T("scrub_cancelled"), kind="info")
                self._on_cancelled()

            if synchronous:
                try:
                    cache = build_parametric_cache(
                        doc_snap,
                        target,
                        float(v_min),
                        float(v_max),
                        n_steps=int(n_steps),
                        backend_name=backend,
                    )
                except Exception as exc:  # noqa: BLE001
                    on_fail(str(exc))
                    return False
                on_ok(cache)
                return True

            def run(report_progress):
                worker_ref = self._worker
                cancel_check = (
                    worker_ref.is_cancelled
                    if worker_ref is not None
                    else (lambda: False)
                )
                return build_parametric_cache(
                    doc_snap,
                    target,
                    float(v_min),
                    float(v_max),
                    n_steps=int(n_steps),
                    backend_name=backend,
                    progress_cb=lambda pct, stage: report_progress(int(pct), stage),
                    cancel_check=cancel_check,
                )

            return bool(
                self._start(
                    run,
                    on_ok,
                    on_fail=on_fail,
                    on_cancel=on_cancel,
                    pass_progress=True,
                )
            )

        def cancel_param_scrub_ui(self) -> None:
            if self._worker is not None:
                self._worker.request_cancel()

        def _on_scrub_frame_selected(self, idx: int) -> None:
            """Update Smith marker + 2D pattern + readouts from cache ONLY (0 solves)."""
            cache = self._scrub_cache
            if cache is None or not (0 <= int(idx) < len(cache.frames)):
                return
            frame = cache.frames[int(idx)]
            if frame.status != "ok":
                # Refused frame: retain last valid plots; never display stale numbers as current
                self.smith_plot.set_scrub_active_index(-1)
                if hasattr(self, "zin_lbl"):
                    self.zin_lbl.setText("—")
                if hasattr(self, "swr_lbl"):
                    self.swr_lbl.setText("—")
                if hasattr(self, "gain_lbl"):
                    self.gain_lbl.setText("—")
                return

            self._scrub_last_valid_idx = int(idx)
            self.smith_plot.set_scrub_active_index(int(idx))
            if hasattr(self, "zin_lbl") and frame.zin_ohm is not None:
                self.zin_lbl.setText(_fmt_c(frame.zin_ohm))
            if hasattr(self, "swr_lbl") and frame.swr is not None:
                self.swr_lbl.setText(f"{frame.swr:.3f}")
            if (
                hasattr(self, "gain_lbl")
                and frame.max_gain_dbi is not None
                and math.isfinite(frame.max_gain_dbi)
            ):
                self.gain_lbl.setText(f"{frame.max_gain_dbi:.2f} dBi")
            if frame.ff_2d and hasattr(self, "pattern_plot"):
                cut_idx = self.cut_combo.currentIndex() if hasattr(self, "cut_combo") else 0
                if cut_idx == 1 and "el_angles_deg" in frame.ff_2d:
                    angs = frame.ff_2d["el_angles_deg"]
                    gains = frame.ff_2d["el_gain_dbi"]
                else:
                    angs = frame.ff_2d.get("az_angles_deg") or frame.ff_2d["azimuth_deg"]
                    gains = frame.ff_2d.get("az_gain_dbi") or frame.ff_2d["gain_dbi"]
                from .param_scrub_bar import format_scrub_value

                val_txt = format_scrub_value(cache.target, frame.value)
                gmax = frame.max_gain_dbi if frame.max_gain_dbi is not None else 0.0
                self.pattern_plot.set_cut(
                    angs,
                    gains,
                    f"scrub {val_txt} · max {gmax:.2f} dBi".strip(),
                )

        def apply_param_scrub_frame_ui(self, idx: int) -> bool:
            from ..analysis.param_scrub import format_param_target

            cache = self._scrub_cache
            if cache is None or not (0 <= int(idx) < len(cache.frames)):
                return False
            frame = cache.frames[int(idx)]
            if frame.status != "ok" or frame.doc_snapshot is None:
                return False
            spec = format_param_target(cache.target)
            if self._scrub_params is not None:
                _t, v_min, v_max, n_steps, backend = self._scrub_params
                cli_tgt = str(self.project_path) if self.project_path else "<project>"
                self._log_action(
                    f"emfieldbench param-sweep {cli_tgt} --target {spec} "
                    f"--min {v_min:g} --max {v_max:g} --steps {n_steps} "
                    f"--backend {backend}  # applied {spec}={frame.value:g}"
                )
            ok = self.apply_candidate(
                copy.deepcopy(frame.doc_snapshot),
                f"scrub {spec}={frame.value:g}",
            )
            if not ok:
                return False
            if self.doc is not None and getattr(self.doc, "revisions", None):
                self.commit_revision_ui(f"Scrub {spec} -> {frame.value:g}")
            if hasattr(self, "_toast"):
                self._toast.show_message(
                    self.T("scrub_applied").format(spec=spec, val=frame.value),
                    kind="ok",
                )
            self.close_param_scrub_ui()
            return True

        def close_param_scrub_ui(self) -> None:
            self._scrub_cache = None
            self._scrub_params = None
            self._scrub_last_valid_idx = None
            self._scrub_locus_gammas = []
            if hasattr(self, "param_scrub_bar"):
                self.param_scrub_bar.set_busy(False)
                self.param_scrub_bar.clear_cache()
                self.param_scrub_bar.setVisible(False)
            if hasattr(self, "smith_plot"):
                self.smith_plot.set_scrub_locus([], -1)

        def export_wires_table_dialog(self, path: str | None = None) -> bool:
            if self.doc is None:
                return False
            if path is None:
                stem = (
                    Path(self.project_path).name.removesuffix(".emfb.json")
                    if getattr(self, "project_path", None)
                    else "antenna"
                )
                stem = Path(stem).stem or "antenna"
                path, _ = QFileDialog.getSaveFileName(
                    self,
                    self.T("dlg_export_wires"),
                    self._default_export_path(f"{stem}_wires", ".xlsx", for_export=True),
                    "Excel Workbook (*.xlsx);;CSV UTF-8 (*.csv);;"
                    "TSV (*.tsv)",
                )
                if not path:
                    return False
            try:
                n = export_wires_table(self.doc.to_dict(), path)
            except Exception as exc:
                self.log(f"error: {exc}")
                self.statusBar().showMessage(str(exc), 4000)
                return False
            self.log(f"exported {n} wires to {Path(path).name}")
            self.statusBar().showMessage(
                f"{self.T('toast_exported')} "
                f"({n} wires -> {Path(path).name})",
                4000,
            )
            return True

        def import_wires_table_dialog(self, path: str | None = None) -> bool:
            if self.doc is None:
                return False
            if path is None:
                path, _ = QFileDialog.getOpenFileName(
                    self,
                    self.T("dlg_import_wires"),
                    str(default_documents_dir()),
                    "Excel / CSV (*.xlsx *.csv *.tsv *.txt);;"
                    "Excel Workbook (*.xlsx);;CSV UTF-8 (*.csv);;"
                    "TSV (*.tsv)",
                )
                if not path:
                    return False
            try:
                wires = import_wires_table(path)
                dd = apply_imported_wires(self.doc.to_dict(), wires,
                                          append=False)
                ok = self.apply_candidate(dd, f"imported {len(wires)} wires")
            except Exception as exc:
                self.log(f"error: {exc}")
                self.statusBar().showMessage(str(exc), 4000)
                return False
            if ok:
                msg = self.T("toast_imported_wires").format(
                    n=len(wires), name=Path(path).name
                )
                self.log(msg)
                self.statusBar().showMessage(msg, 4000)
            return ok

        def _reset_transform_fields(self) -> None:
            self._resetting_transform = True
            try:
                for edit in (self.tr_dx, self.tr_dy, self.tr_dz,
                             self.tr_rx, self.tr_ry, self.tr_rz):
                    edit.blockSignals(True)
                    edit.setText("0")
                    edit.setCursorPosition(0)
                    edit.blockSignals(False)
            finally:
                self._resetting_transform = False

        def _on_transform_committed(self) -> None:
            """Auto-apply delta translation/rotation when any transform field
            changes to a non-zero finite value, then reset deltas back to 0."""
            if self._resetting_transform or self.doc is None:
                return
            edits = (
                (self.tr_dx, "dx"), (self.tr_dy, "dy"), (self.tr_dz, "dz"),
                (self.tr_rx, "rx"), (self.tr_ry, "ry"), (self.tr_rz, "rz"),
            )
            any_nonzero = False
            for edit, key in edits:
                raw = edit.text().strip()
                try:
                    val = float(raw or 0.0)
                except ValueError:
                    self.log(f"error: {key} is not a number: {edit.text()!r}")
                    self._reset_transform_fields()
                    return
                if not np.isfinite(val):
                    self.log(f"error: {key} must be finite")
                    self._reset_transform_fields()
                    return
                if abs(val) > 1e-12:
                    any_nonzero = True
            if not any_nonzero:
                if any(e.text() != "0" for e, _ in edits):
                    self._reset_transform_fields()
                return
            if not self.transform_geometry(auto_solve=False):
                self._reset_transform_fields()

        def _move_step_meters(self) -> float:
            from ..constants import C0

            if not hasattr(self, "tr_move_step_combo"):
                return 0.5
            step = float(self.tr_move_step_combo.currentData() or 0.5)
            unit = (
                str(self.tr_move_unit_combo.currentData() or "m")
                if hasattr(self, "tr_move_unit_combo")
                else "m"
            )
            if unit == "lambda":
                lam = C0 / max(self._active_freq_hz(), 1.0)
                return step * lam
            return step

        def _rot_step_deg(self) -> float:
            if not hasattr(self, "tr_rot_step_combo"):
                return 45.0
            return float(self.tr_rot_step_combo.currentData() or 45.0)

        def _nudge_translate(self, axis: str, sign: float) -> bool:
            if self.doc is None:
                return False
            step_m = self._move_step_meters() * float(sign)
            if abs(step_m) <= 1e-12:
                return False
            dx = step_m if axis == "x" else 0.0
            dy = step_m if axis == "y" else 0.0
            dz = step_m if axis == "z" else 0.0
            if axis == "z" and self.doc.ground.mode != "free":
                from ..model.elements import antenna_altitude_m

                z_min, _z_max = antenna_altitude_m(self.doc)
                min_clear = 0.01 if self.doc.ground.mode == "real" else 0.0
                if z_min + dz < min_clear:
                    dz = min_clear - z_min
                    if abs(dz) <= 1e-9:
                        return False
            dd = self.doc.to_dict()
            if self._is_surface_doc():
                for a in dd["antennas"]:
                    surf = a.get("surface")
                    if surf is not None:
                        off = list(surf.get("offset_m") or [0.0, 0.0, 0.0])
                        off[0] = round(float(off[0]) + dx, 9)
                        off[1] = round(float(off[1]) + dy, 9)
                        off[2] = round(float(off[2]) + dz, 9)
                        if any(abs(v) > 1e-12 for v in off):
                            surf["offset_m"] = off
                        else:
                            surf.pop("offset_m", None)
            else:
                for a in dd["antennas"]:
                    for w in a["wires"]:
                        for pt in ("p1", "p2"):
                            w[pt]["x"] = float(w[pt]["x"]) + dx
                            w[pt]["y"] = float(w[pt]["y"]) + dy
                            w[pt]["z"] = float(w[pt]["z"]) + dz
            return self.apply_candidate(
                dd, f"move d=({dx:g},{dy:g},{dz:g}) m"
            )

        def _nudge_rotate(self, axis: str, deg: float) -> bool:
            from ..model.elements import rotate_antenna_3d

            if self.doc is None:
                return False
            ang = float(deg)
            if abs(ang) <= 1e-12:
                return False
            dd = rotate_antenna_3d(
                self.doc.to_dict(),
                rx_deg=ang if axis == "x" else 0.0,
                ry_deg=ang if axis == "y" else 0.0,
                rz_deg=ang if axis == "z" else 0.0,
                preserve_altitude=True,
            )
            return self.apply_candidate(
                dd, f"rotate {axis}={ang:+g}° (center)"
            )

        def center_antenna_xy(self) -> bool:
            if self.doc is None or self._is_surface_doc():
                return False
            pts = [
                (float(w.p1.x), float(w.p1.y))
                for a in self.doc.antennas
                for w in a.wires
            ] + [
                (float(w.p2.x), float(w.p2.y))
                for a in self.doc.antennas
                for w in a.wires
            ]
            if not pts:
                return False
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            dx = -0.5 * (min(xs) + max(xs))
            dy = -0.5 * (min(ys) + max(ys))
            if abs(dx) <= 1e-9 and abs(dy) <= 1e-9:
                return False
            dd = self.doc.to_dict()
            for a in dd["antennas"]:
                for w in a["wires"]:
                    for pt in ("p1", "p2"):
                        w[pt]["x"] = float(w[pt]["x"]) + dx
                        w[pt]["y"] = float(w[pt]["y"]) + dy
            return self.apply_candidate(
                dd, f"center XY d=({dx:g},{dy:g},0) m"
            )

        def center_antenna_z(self) -> bool:
            if (
                self.doc is None
                or self._is_surface_doc()
                or self.doc.ground.mode != "free"
            ):
                return False
            zs = [
                float(w.p1.z) for a in self.doc.antennas for w in a.wires
            ] + [
                float(w.p2.z) for a in self.doc.antennas for w in a.wires
            ]
            if not zs:
                return False
            dz = -0.5 * (min(zs) + max(zs))
            if abs(dz) <= 1e-9:
                return False
            dd = self.doc.to_dict()
            for a in dd["antennas"]:
                for w in a["wires"]:
                    for pt in ("p1", "p2"):
                        w[pt]["z"] = float(w[pt]["z"]) + dz
            return self.apply_candidate(dd, f"center Z dz={dz:g} m")

        def transform_geometry(self, *, auto_solve: bool = False) -> bool:
            from ..model.elements import rotate_antenna_3d

            if self.doc is None:
                self.log("error: no project loaded")
                return False
            vals = {}
            for edit, key in ((self.tr_dx, "dx"), (self.tr_dy, "dy"),
                              (self.tr_dz, "dz"), (self.tr_rx, "rx"),
                              (self.tr_ry, "ry"), (self.tr_rz, "rz")):
                try:
                    vals[key] = float(edit.text() or 0.0)
                except ValueError:
                    self.log(f"error: {key} is not a number: "
                             f"{edit.text()!r}")
                    return False
                if not np.isfinite(vals[key]):
                    self.log(f"error: {key} must be finite")
                    return False
            if self._is_surface_doc():
                dd = rotate_antenna_3d(
                    self.doc.to_dict(),
                    rx_deg=vals["rx"],
                    ry_deg=vals["ry"],
                    rz_deg=vals["rz"],
                    preserve_altitude=(abs(vals["dz"]) <= 1e-12),
                )
                for a in dd["antennas"]:
                    surf = a.get("surface")
                    if surf is not None:
                        off = list(surf.get("offset_m") or [0.0, 0.0, 0.0])
                        off[0] = round(float(off[0]) + vals["dx"], 9)
                        off[1] = round(float(off[1]) + vals["dy"], 9)
                        off[2] = round(float(off[2]) + vals["dz"], 9)
                        if any(abs(v) > 1e-12 for v in off):
                            surf["offset_m"] = off
                        else:
                            surf.pop("offset_m", None)
            elif abs(vals["rx"]) > 1e-12 or abs(vals["ry"]) > 1e-12:
                dd = rotate_antenna_3d(
                    self.doc.to_dict(),
                    rx_deg=vals["rx"],
                    ry_deg=vals["ry"],
                    rz_deg=vals["rz"],
                    preserve_altitude=(abs(vals["dz"]) <= 1e-12),
                )
                for a in dd["antennas"]:
                    for w in a["wires"]:
                        for pt in ("p1", "p2"):
                            w[pt]["x"] = float(w[pt]["x"]) + vals["dx"]
                            w[pt]["y"] = float(w[pt]["y"]) + vals["dy"]
                            w[pt]["z"] = float(w[pt]["z"]) + vals["dz"]
            else:
                ang = np.radians(vals["rz"])
                cos_a, sin_a = float(np.cos(ang)), float(np.sin(ang))
                dd = self.doc.to_dict()
                for a in dd["antennas"]:
                    for w in a["wires"]:
                        for pt in ("p1", "p2"):
                            x, y, z = (w[pt][ax] for ax in ("x", "y", "z"))
                            w[pt]["x"] = cos_a * x - sin_a * y + vals["dx"]
                            w[pt]["y"] = sin_a * x + cos_a * y + vals["dy"]
                            w[pt]["z"] = z + vals["dz"]
            ok = self.apply_candidate(
                dd,
                f"transform r=({vals['rx']:g},{vals['ry']:g},{vals['rz']:g})° "
                f"d=({vals['dx']:g},{vals['dy']:g},{vals['dz']:g})")
            if ok:
                self._reset_transform_fields()
                if auto_solve:
                    self.analyze_all(preserve_view=True)
            return ok

        def _apply_geometry(self, *, auto_solve: bool = False) -> bool:
            if self.doc is None:
                self.log("error: no project loaded")
                return False
            dd = self.doc.to_dict()
            wires = [w for a in dd["antennas"] for w in a["wires"]]
            if self.wire_table.rowCount() != len(wires):
                self.log("error: geometry table out of sync — reopen")
                return False
            pts = (("p1", "x"), ("p1", "y"), ("p1", "z"),
                   ("p2", "x"), ("p2", "y"), ("p2", "z"))
            try:
                for i, w in enumerate(wires):
                    for col, (pt, ax) in enumerate(pts, start=1):
                        item = self.wire_table.item(i, col)
                        if item is not None:
                            txt = item.text().strip()
                            if txt and txt != f"{float(w[pt][ax]):g}":
                                w[pt][ax] = float(txt)
                    r = self.wire_table.item(i, 7)
                    if r is not None:
                        rtxt = r.text().strip()
                        if rtxt and rtxt != f"{float(w['radius_mm']):g}":
                            w["radius_mm"] = float(rtxt)
                    s = self.wire_table.item(i, 8)
                    if s is not None:
                        stxt = s.text().strip()
                        if stxt and stxt != str(int(w["seg"])):
                            try:
                                w["seg"] = int(stxt)
                            except ValueError:
                                raise ValueError(
                                    f"segment count must be an integer, got "
                                    f"{s.text()!r}") from None
                new_doc = self._guard_candidate(dd)
            except (ValueError, TypeError) as exc:
                self.log(f"error: {exc} — document NOT modified")
                self._refresh_geometry_table()
                return False
            self._push_history()
            self._log_action(
                f"emfieldbench check {self.project_path or '<project>'} "
                f"(verification of GUI-applied geometry)")
            self._commit_doc(new_doc, "geometry applied")
            if auto_solve:
                self.analyze_all(preserve_view=True)
            return True

        def _update_status(self) -> None:
            from ..model.hashing import document_model_hash

            if self.doc is None:
                self.statusBar().showMessage(
                    f"schema {SCHEMA_ID} · {self.T('status_none')}")
                return
            star = "*" if self._project_dirty else ""
            if self.project_path:
                loc = f"{self.project_path}{star}"
            elif self._project_dirty:
                loc = f"{self.T('proj_untitled')}* ({self.T('proj_unsaved')})"
            else:
                loc = self.T("proj_unsaved")
            self.statusBar().showMessage(
                f"schema {SCHEMA_ID} · {loc} · "
                f"model {document_model_hash(self.doc)[:18]}…")

        # -- computation (worker threads) -------------------------------
        def _start(self, fn, on_ok, on_fail=None, *,
                   on_cancel=None,
                   pass_progress: bool = False) -> bool:
            if self._worker is not None:
                self.log("note: a computation is already running")
                return False
            self._hide_stop_button()
            self._calc_t0 = time.perf_counter()
            self._last_calc_elapsed_s = None
            self._set_banner("solving")
            worker = ComputeWorker(
                fn, parent=self, pass_progress=pass_progress)
            self._worker = worker
            worker.finished_ok.connect(
                on_ok, Qt.ConnectionType.QueuedConnection)
            worker.failed.connect(
                on_fail or self._on_failed, Qt.ConnectionType.QueuedConnection)
            worker.cancelled.connect(
                on_cancel or self._on_cancelled,
                Qt.ConnectionType.QueuedConnection)
            worker.progress.connect(
                self._on_worker_progress, Qt.ConnectionType.QueuedConnection)
            worker.finished.connect(
                self._on_worker_finished, Qt.ConnectionType.QueuedConnection)
            worker.start()
            self._stop_btn_timer.start(int(self._stop_btn_delay_ms))
            return True

        def _on_worker_finished(self) -> None:
            w = self.sender()
            if self._worker is w:
                self._worker = None
                self._hide_stop_button()
                self._calc_elapsed_timer.stop()
            if w is not None:
                w.deleteLater()
            if self._banner_state != "solving":
                self._set_progress_ui(False, 0, "")
            QTimer.singleShot(0, self._drain_pending_analyze)

        def _on_cancelled(self) -> None:
            self._hide_stop_button()
            if self.zin_lbl.text() in (
                    CATALOG["en"]["status_solving"],
                    CATALOG["ru"]["status_solving"]):
                if self._last_solve_payload is not None:
                    self.zin_lbl.setText(
                        _fmt_c(self._last_solve_payload["zin"]))
                else:
                    self.zin_lbl.setText("—")
            self._set_banner("stopped")
            self.log("calc: stopped by user")
            self._log_blank_line()
            self._sync_activity_pill()

        def _drain_pending_analyze(self) -> None:
            if self._worker is not None:
                return
            kw = self._pending_analyze_kw
            if kw is not None and self.doc is not None:
                self._pending_analyze_kw = None
                self.analyze_all(**kw)
                return
            wf_req = self._pending_waterfall_req
            if wf_req is not None and self.doc is not None:
                self._pending_waterfall_req = None
                self._on_run_waterfall(wf_req)

        def _on_failed(self, msg: str) -> None:
            if self.zin_lbl.text() in (
                    CATALOG["en"]["status_solving"],
                    CATALOG["ru"]["status_solving"]):
                self.zin_lbl.setText("—")
            self._set_banner("error", detail=msg)
            self.log(msg)
            self._log_blank_line()

        def wait_for_work(self, timeout_ms: int = 120_000) -> bool:
            import time as _time

            ok = True
            deadline = _time.monotonic() + max(timeout_ms / 1000.0, 0.1)
            while _time.monotonic() < deadline:
                QApplication.processEvents()
                w = self._worker
                if w is None:
                    if (
                        self._pending_analyze_kw is None
                        and self._pending_waterfall_req is None
                    ):
                        break
                    self._drain_pending_analyze()
                    QApplication.processEvents()
                    continue
                if w.isRunning():
                    rem_ms = max(10, int((deadline - _time.monotonic()) * 1000))
                    ok = w.wait(rem_ms)
                    QApplication.processEvents()
                    if not ok:
                        return False
                else:
                    # Worker thread exited; pump events so queued finished_ok
                    # and _on_thread_done slots run on the GUI main thread.
                    _time.sleep(0.005)
                    QApplication.processEvents()
            QApplication.processEvents()
            return (
                ok
                and self._worker is None
                and self._pending_analyze_kw is None
                and self._pending_waterfall_req is None
            )

        def _read_float(self, edit: QLineEdit, what: str) -> float | None:
            try:
                v = float(edit.text())
            except ValueError:
                self.log(f"error: {what} is not a number: {edit.text()!r}")
                return None
            if not np.isfinite(v):
                self.log(f"error: {what} must be finite")
                return None
            return v

        def _solve_params(self):
            if self.doc is None:
                self.log("error: no project loaded")
                return None
            freq_mhz = self._read_float(self.freq_edit, "frequency [MHz]")
            zref = self._read_float(self.zref_edit, "zref [ohm]")
            if freq_mhz is None or zref is None or freq_mhz <= 0 or zref <= 0:
                return None
            return freq_mhz * 1e6, zref, self.backend_combo.current_backend()

        def _active_freq_hz(self) -> float:
            assert self.doc is not None
            try:
                val = float(self.freq_edit.text())
                if np.isfinite(val) and val > 0:
                    return val * 1e6
            except ValueError:
                pass
            return float(self.doc.meta.freq_hz)

        def analyze_all(
            self,
            *,
            include_sweep: bool | None = None,
            step_3d_deg: float | None = None,
            preserve_view: bool = True,
        ) -> bool:
            """Compute solve, 2D pattern cut, 3D radiation surface at the
            active angular step (default 5°, preserving user-selected 3°/1°/10°),
            and frequency sweep + Smith + Sweep charts in a single background
            pass while preserving the active chart tab, 3D mode, zoom,
            rotation, and pan."""
            from ..model.hashing import document_model_hash

            self._clear_solve_tab_field_focus()
            if self._worker is not None:
                self._pending_analyze_kw = {
                    "include_sweep": include_sweep,
                    "step_3d_deg": step_3d_deg,
                    "preserve_view": preserve_view,
                }
                return True
            params = self._solve_params()
            if params is None:
                return False
            freq_hz, zref, backend = params
            doc = self.doc
            assert doc is not None
            doc_hash = document_model_hash(doc)
            azimuth_cut = self.cut_combo.currentIndex() == 0
            db_floor = self._current_3d_floor_db()
            ui_step = self._current_3d_step_deg()

            # Read sweep inputs with safe defaults if user cleared a box
            try:
                sw_start = float(self.sw_start.text())
                sw_stop = float(self.sw_stop.text())
                sw_n = int(float(self.sw_points.text()))
                if not (0 < sw_start < sw_stop and sw_n >= 2):
                    raise ValueError
            except ValueError:
                f_mhz = freq_hz / 1e6
                sw_start, sw_stop, sw_n = f_mhz * 0.98, f_mhz * 1.02, 11

            self._log_action(
                f"emfieldbench solve+farfield+sweep "
                f"{self.project_path or '<project>'} --freq {freq_hz:g} "
                f"--backend {backend}")

            lbl_sol = self.T("prog_solving")
            lbl_p2 = self.T("prog_pattern_2d")
            lbl_sw = self.T("prog_sweep")
            lbl_p3_tpl = self.T("prog_pattern_3d")

            def run(report_progress):
                from ..analysis.derived import gain_dbi, swr_from_zin
                from ..analysis.sweep import sweep_frequencies
                from ..constants import C0
                from ..discretization.segment import discretize_document
                from ..fields.farfield import (
                    compute_far_field,
                    compute_surface_far_field,
                )
                from ..formulation.rwg import (
                    compute_surface_hotspots,
                    rwg_triangle_charges,
                    rwg_triangle_currents,
                )
                from ..formulation.rwg_meshes import build_surface_mesh_from_spec
                from ..solver import get_backend
                from ..solver.protocol import SolveProblem, SolverOptions

                # Pure headless NumPy/EM computation ONLY on the worker thread;
                # PyVista/VTK scene meshes are constructed on the GUI main
                # thread inside show() so VTK never collides with QtInteractor.
                report_progress(4, lbl_sol)
                is_surf = bool(
                    doc.has_surface and not any(a.wires for a in doc.antennas)
                )
                do_sweep = True if include_sweep is None else bool(include_sweep)
                eff_step = (
                    float(step_3d_deg) if step_3d_deg is not None else ui_step
                )
                eff_backend = (
                    backend
                    if (is_surf and backend in ("gpu_metal", "gpu_dense", "hmat", "auto"))
                    else ("rwg_surface" if is_surf else backend)
                )
                if is_surf:
                    spec = doc.primary_surface
                    assert spec is not None
                    s_prebuilt = build_surface_mesh_from_spec(
                        spec, doc.meta.freq_hz
                    )
                    s_verts, s_tris, s_edges, s_feeds, _s_meta = s_prebuilt
                    model = None
                    n_seg = len(s_edges)
                else:
                    s_prebuilt = None
                    s_verts = s_tris = s_edges = s_feeds = None
                    model = discretize_document(doc, freq_hz)
                    n_seg = int(model.n_segments)

                sol_extra = (
                    {"prebuilt_surface_mesh": s_prebuilt}
                    if s_prebuilt is not None
                    else {}
                )
                sol = get_backend(eff_backend).solve(
                    SolveProblem(document=doc, freq_hz=freq_hz),
                    SolverOptions(
                        backend=eff_backend, precision="fp64", extra=sol_extra
                    ),
                )
                report_progress(14, lbl_p2)
                prov = sol.provenance
                solve_payload = {
                    "zin": complex(sol.zin),
                    "swr": swr_from_zin(sol.zin, zref),
                    "zin_per_source": [
                        complex(z) for z in sol.diagnostics.get("zin_per_source", [])
                    ],
                    "backend_used": prov.backend if prov else eff_backend,
                    "formulation": prov.formulation if prov else "?",
                    "model_hash": prov.model_hash if prov else doc_hash,
                    "auto_selection": dict(
                        sol.diagnostics.get("auto_selection", {})),
                }

                # 2D pattern cut using the same solved currents (also computes
                # the canonical radiated power once for reuse by the 3D grid)
                if azimuth_cut:
                    zen2 = np.full(72, 90.0)
                    az2 = np.linspace(0.0, 355.0, 72)
                else:
                    zen2 = np.linspace(0.0, 180.0, 73)
                    az2 = np.zeros(73)
                eff_cur = sol.effective_currents()
                if is_surf:
                    p_acc_s = float(sol.diagnostics.get("p_acc_w", 0.0))
                    vis_mesh = sol.diagnostics.get("surface_mesh")
                    if vis_mesh is not None and len(vis_mesh) >= 3:
                        s_verts, s_tris, s_edges = vis_mesh[0], vis_mesh[1], vis_mesh[2]
                        if len(vis_mesh) >= 4:
                            s_feeds = vis_mesh[3]
                    s_ff_mesh = (
                        (s_verts, s_tris, s_edges)
                        if vis_mesh is not None
                        else s_prebuilt
                    )
                    vis_cur = sol.diagnostics.get("vis_edge_currents")
                    cur_for_vis = (
                        np.asarray(vis_cur, dtype=np.complex128)
                        if vis_cur is not None
                        else eff_cur
                    )
                    s_cents, _a, s_j_tri = rwg_triangle_currents(
                        s_verts, s_tris, s_edges, cur_for_vis
                    )
                    s_j_mag = np.linalg.norm(s_j_tri, axis=-1)
                    s_rho_tri = rwg_triangle_charges(
                        s_verts, s_tris, s_edges, cur_for_vis, freq_hz
                    )
                    s_hotspots = compute_surface_hotspots(
                        s_cents, s_j_mag, np.abs(s_rho_tri)
                    )
                    ds2 = compute_surface_far_field(
                        doc, eff_cur, sol.provenance,
                        freq_hz=freq_hz, p_acc_w=p_acc_s,
                        zenith_deg=zen2, azimuth_deg=az2,
                        rear_sector_deg=float(doc.setup.fb_rear_sector_deg),
                        progress_cb=lambda f: report_progress(
                            14 + int(34 * f), lbl_p2),
                        surface_mesh=s_ff_mesh,
                    )
                else:
                    s_cents = s_j_tri = s_j_mag = s_rho_tri = s_hotspots = None
                    ds2 = compute_far_field(
                        model, eff_cur, sol.provenance, zin=sol.zin,
                        feed_segment=int(model.feeds[0].segment),
                        zenith_deg=zen2, azimuth_deg=az2,
                        rear_sector_deg=float(doc.setup.fb_rear_sector_deg),
                        progress_cb=lambda f: report_progress(
                            14 + int(34 * f), lbl_p2),
                    )
                gain2 = gain_dbi(ds2.e_theta, ds2.e_phi,
                                 float(ds2.extras["p_acc_w"]))
                gain2 = np.where(np.asarray(ds2.valid), gain2, np.nan)
                ang2 = ds2.azimuth_deg if azimuth_cut else ds2.zenith_deg
                pat2_payload = {
                    "ds": ds2,
                    "angles": [float(a) for a in ang2],
                    "gain": [float(g) for g in gain2],
                    "max_gain": ds2.extras["max_gain_dbi"],
                    "fb_db": ds2.extras["fb_db"],
                }

                # 3D radiation surface arrays using the same solved currents
                # and the exact canonical p_rad already computed above
                lbl_p3 = lbl_p3_tpl.format(step=eff_step)
                report_progress(48, lbl_p3)
                n_zen3 = max(7, int(round(180.0 / eff_step)) + 1)
                n_az3 = max(12, int(round(360.0 / eff_step)))
                zen3 = np.repeat(np.linspace(0.0, 180.0, n_zen3), n_az3)
                az3 = np.tile(
                    np.linspace(0.0, 360.0 - 360.0 / n_az3, n_az3), n_zen3)
                p3_span = 30 if do_sweep else 48
                pre_prad = (
                    float(ds2.extras["p_rad_w"]),
                    ds2.extras.get("p_rad_combined_w"),
                )
                if is_surf:
                    ds3 = compute_surface_far_field(
                        doc, eff_cur, sol.provenance,
                        freq_hz=freq_hz, p_acc_w=p_acc_s,
                        zenith_deg=zen3, azimuth_deg=az3,
                        rear_sector_deg=float(doc.setup.fb_rear_sector_deg),
                        precomputed_p_rad=pre_prad,
                        progress_cb=lambda f: report_progress(
                            48 + int(p3_span * f), lbl_p3),
                        surface_mesh=s_ff_mesh,
                    )
                else:
                    ds3 = compute_far_field(
                        model, eff_cur, sol.provenance, zin=sol.zin,
                        feed_segment=int(model.feeds[0].segment),
                        zenith_deg=zen3, azimuth_deg=az3,
                        rear_sector_deg=float(doc.setup.fb_rear_sector_deg),
                        precomputed_p_rad=pre_prad,
                        progress_cb=lambda f: report_progress(
                            48 + int(p3_span * f), lbl_p3),
                    )
                gain3 = gain_dbi(ds3.e_theta, ds3.e_phi,
                                 float(ds3.extras["p_acc_w"]))

                # On a fresh load (preserve_view=False), if the 3D main beam
                # points toward zenith/nadir (<= 30° from Z) so the default
                # horizon azimuth cut (el=0°) sits >= 6 dB down in an edge
                # null, automatically switch the 2D cut to Elevation (az=0°).
                eff_azimuth_cut = azimuth_cut
                if not preserve_view and azimuth_cut:
                    pk_z3 = ds3.extras.get("max_gain_direction_zenith_deg")
                    mg3_val = ds3.extras.get("max_gain_dbi")
                    mg2_val = pat2_payload.get("max_gain")
                    if (
                        pk_z3 is not None
                        and (float(pk_z3) <= 30.0 or float(pk_z3) >= 150.0)
                        and mg3_val is not None
                        and mg2_val is not None
                        and (float(mg3_val) - float(mg2_val)) >= 6.0
                    ):
                        zen_el = np.linspace(0.0, 180.0, 73)
                        az_el = np.zeros(73)
                        if is_surf:
                            ds2_el = compute_surface_far_field(
                                doc, eff_cur, sol.provenance,
                                freq_hz=freq_hz, p_acc_w=p_acc_s,
                                zenith_deg=zen_el, azimuth_deg=az_el,
                                rear_sector_deg=float(doc.setup.fb_rear_sector_deg),
                                precomputed_p_rad=pre_prad,
                                surface_mesh=s_ff_mesh,
                            )
                        else:
                            ds2_el = compute_far_field(
                                model, eff_cur, sol.provenance, zin=sol.zin,
                                feed_segment=int(model.feeds[0].segment),
                                zenith_deg=zen_el, azimuth_deg=az_el,
                                rear_sector_deg=float(doc.setup.fb_rear_sector_deg),
                                precomputed_p_rad=pre_prad,
                            )
                        g2_el = gain_dbi(
                            ds2_el.e_theta, ds2_el.e_phi,
                            float(ds2_el.extras["p_acc_w"]),
                        )
                        g2_el = np.where(np.asarray(ds2_el.valid), g2_el, np.nan)
                        eff_azimuth_cut = False
                        pat2_payload = {
                            "ds": ds2_el,
                            "angles": [float(a) for a in ds2_el.zenith_deg],
                            "gain": [float(g) for g in g2_el],
                            "max_gain": ds2_el.extras["max_gain_dbi"],
                            "fb_db": ds2_el.extras["fb_db"],
                        }

                sweep_ds = None
                if do_sweep:
                    report_progress(78, lbl_sw)
                    freqs = self._augment_sweep_freqs_for_limits(
                        doc, np.linspace(sw_start * 1e6, sw_stop * 1e6, sw_n)
                    )
                    need_ff = any(
                        str(r.get("metric", "")) in ("gain_dbi", "fb_db")
                        for r in (doc.setup.limits or ())
                    )
                    sweep_ds = sweep_frequencies(
                        doc, freqs, backend_name=eff_backend,
                        far_field=need_ff,
                        zenith_step_deg=10.0,
                        azimuth_step_deg=15.0,
                        progress_cb=lambda f: report_progress(
                            78 + int(20 * f), lbl_sw),
                        prebuilt_surface_mesh=s_prebuilt,
                        precomputed_solution=(freq_hz, sol),
                    )
                report_progress(100, lbl_p3)

                surf_bundle = None
                if is_surf and s_verts is not None and s_tris is not None:
                    g_eps = g_sig = None
                    if doc.ground.mode == "real" and doc.ground.layers:
                        g_eps = float(doc.ground.layers[0]["eps"])
                        g_sig = float(doc.ground.layers[0]["sigma_ms_per_m"]) * 1e-3
                    surf_bundle = {
                        "verts": s_verts,
                        "tris": s_tris,
                        "j_mag": s_j_mag,
                        "j_tri": s_j_tri,
                        "rho_tri": s_rho_tri,
                        "centroids": s_cents,
                        "hotspots": s_hotspots,
                        "edges": s_edges,
                        "feeds": s_feeds,
                        "n_edges": len(s_edges or ()),
                        "ground_mode": doc.ground.mode,
                        "ground_eps_r": g_eps,
                        "ground_sigma_s_per_m": g_sig,
                        "wavelength_m": float(C0 / freq_hz),
                        "template": doc.primary_surface.template
                        if doc.primary_surface is not None else "",
                    }

                from ..analysis.trust import audit_validity_envelope

                try:
                    solve_payload["validity_audit"] = audit_validity_envelope(
                        doc,
                        freq_hz,
                        solution=sol,
                        farfield_extras=dict(ds3.extras),
                    )
                except Exception:  # noqa: BLE001
                    solve_payload["validity_audit"] = None

                return {
                    "doc_hash": doc_hash,
                    "freq_hz": freq_hz,
                    "freq_mhz": freq_hz / 1e6,
                    "azimuth_cut": eff_azimuth_cut,
                    "n_segments": n_seg,
                    "eff_step": eff_step,
                    "db_floor": db_floor,
                    "solve": solve_payload,
                    "pat2": pat2_payload,
                    "ds3": ds3,
                    "gain3": gain3,
                    "model": model,
                    "surface": surf_bundle,
                    "currents": np.asarray(eff_cur),
                    "sweep": sweep_ds,
                }

            def show(bundle: dict) -> None:
                from .view3d import pattern_scene, surface_scene, wires_scene

                if (self.doc is None
                        or document_model_hash(self.doc)
                        != bundle["doc_hash"]):
                    if self._pending_analyze_kw is None:
                        self._set_banner(
                            "pending" if self.doc is not None else "ready")
                    return  # stale result after rapid preset switch
                sp = bundle["solve"]
                self._last_solve_payload = sp
                self.zin_lbl.setText(_fmt_c(sp["zin"]))
                self.swr_lbl.setText(f"{sp['swr']:.4f}")
                sel = sp["auto_selection"]
                self.auto_lbl.setText(
                    f"auto → {sel['chosen']}: {sel['reason']}" if sel else
                    f"backend {sp['backend_used']} · {sp['formulation']} · "
                    f"hash {sp['model_hash'][:18]}…")
                self._last_solve_ok = True

                # Build PyVista 3D scenes strictly on the GUI main thread!
                sb = bundle.get("surface")
                if sb is not None:
                    sm_pair = (sb["verts"], sb["tris"])
                    sc3 = pattern_scene(
                        bundle["ds3"], bundle["gain3"],
                        db_floor=bundle["db_floor"],
                        surface_mesh=sm_pair,
                        pol=self._pol_mode,
                    )
                    scene_currents = surface_scene(
                        sb["verts"], sb["tris"],
                        j_mag=sb["j_mag"],
                        j_tri=sb.get("j_tri"),
                        rho_tri=sb.get("rho_tri"),
                        centroids=sb.get("centroids"),
                        hotspots=sb.get("hotspots"),
                        edges=sb.get("edges"),
                        feeds=sb.get("feeds"),
                        n_edges=sb["n_edges"],
                        ground_mode=sb["ground_mode"],
                        ground_eps_r=sb["ground_eps_r"],
                        ground_sigma_s_per_m=sb["ground_sigma_s_per_m"],
                        wavelength_m=sb["wavelength_m"],
                        template=sb["template"],
                    )
                    scene_wires = surface_scene(
                        sb["verts"], sb["tris"],
                        j_mag=None,
                        edges=sb.get("edges"),
                        feeds=sb.get("feeds"),
                        n_edges=sb["n_edges"],
                        ground_mode=sb["ground_mode"],
                        ground_eps_r=sb["ground_eps_r"],
                        ground_sigma_s_per_m=sb["ground_sigma_s_per_m"],
                        wavelength_m=sb["wavelength_m"],
                        template=sb["template"],
                    )
                    self._populate_v3d_surf_layers(
                        scene_wires.get("layer_infos")
                    )
                else:
                    sm_pair = None
                    sc3 = pattern_scene(
                        bundle["ds3"], bundle["gain3"],
                        db_floor=bundle["db_floor"], wires_model=bundle["model"],
                        pol=self._pol_mode,
                    )
                    scene_currents = wires_scene(
                        bundle["model"], bundle["currents"])
                    scene_wires = wires_scene(bundle["model"])

                # 2D Pattern (cached for instant zero-re-solve polarization switch!)
                p2 = bundle["pat2"]
                eff_az_cut = bool(bundle["azimuth_cut"])
                if hasattr(self, "cut_combo"):
                    want_idx = 0 if eff_az_cut else 1
                    if self.cut_combo.currentIndex() != want_idx:
                        self.cut_combo.blockSignals(True)
                        self.cut_combo.setCurrentIndex(want_idx)
                        self.cut_combo.blockSignals(False)
                self._last_2d_raw = {
                    "ds": p2["ds"],
                    "azimuth_cut": eff_az_cut,
                    "freq_mhz": bundle["freq_mhz"],
                }
                self._render_2d_pattern_from_cache()
                mg3 = sc3.get("gmax_dbi")
                fb3 = sc3.get("fb_db")
                mg2 = p2["max_gain"]
                disp_mg = mg3 if (mg3 is not None and np.isfinite(mg3)) else mg2
                disp_fb = fb3 if (fb3 is not None and np.isfinite(fb3)) else p2["fb_db"]
                if disp_mg is not None and np.isfinite(disp_mg):
                    g_unit = (
                        "dBic" if self._pol_mode in ("rhcp", "lhcp") else "dBi"
                    )
                    fb_txt = (f"{float(disp_fb):.2f} dB"
                              if (disp_fb is not None and np.isfinite(disp_fb))
                              else "n/a")
                    self.gain_lbl.setText(
                        f"{float(disp_mg):.3f} {g_unit} · F/B {fb_txt}")
                else:
                    self.gain_lbl.setText("n/a")
                self._refresh_efficiency_label(p2["ds"])

                # 3D Scene + HUD (preserve selected 3D mode & camera on Solve!)
                self._last_3d_raw = (
                    bundle["ds3"], bundle["gain3"], bundle["model"], sm_pair)
                self._last_3d_scenes = {
                    "pattern": sc3,
                    "currents": scene_currents,
                    "wires": scene_wires,
                }
                self._last_3d_key = (
                    bundle["doc_hash"],
                    bundle["freq_hz"],
                    bundle["eff_step"],
                    bundle["db_floor"],
                )
                self._last_3d_currents_key = (
                    bundle["doc_hash"],
                    bundle["freq_hz"],
                )
                self._rendered_3d_step_deg = float(bundle["eff_step"])
                self._set_3d_step_combo(bundle["eff_step"])
                # Keep user's selected 3D sub-mode (Pattern 3D / Currents / Wires)
                # across both re-solves and preset switches!
                target_mode = (
                    self._v3d_mode
                    if self._v3d_mode in self._last_3d_scenes
                    else "pattern"
                )
                active_scene = self._last_3d_scenes.get(target_mode, sc3)
                if self.viewport is not None:
                    self.viewport.show_scene(
                        active_scene,
                        reset_camera=(
                            None
                            if (preserve_view or target_mode == "wires")
                            else True
                        ),
                    )
                self._refresh_v3d_hud()

                # Sweep + Smith + Sweep chart
                sw = bundle["sweep"]
                if sw is not None:
                    self.sweep_table.setRowCount(len(sw.points))
                    for i, pt in enumerate(sw.points):
                        z = pt.zin_ohm
                        vals = [f"{pt.freq_hz / 1e6:.6f}", f"{z.real:.4f}",
                                f"{z.imag:+.4f}", f"{abs(z):.4f}",
                                f"{pt.swr:.4f}"]
                        for j, v in enumerate(vals):
                            self.sweep_table.setItem(
                                i, j, QTableWidgetItem(v))
                    autosize_table_columns(
                        self.sweep_table, min_col_w=76, max_col_w=200
                    )
                    self._last_sweep = sw
                    self._refresh_feedline_views()
                self._stop_v3d_animation(reset_phase=True)
                self._sync_v3d_cur_surface_guard()
                if self._is_surface_doc():
                    self._refresh_elements_tables()
                self._sync_doc_capability_states()

                self.log(
                    f"analyze: Zin {_fmt_c(sp['zin'])} Ω, SWR {sp['swr']:.4f}, "
                    f"Gmax {sc3['gmax_dbi']:+.2f} dBi "
                    f"(3D {bundle['eff_step']:g} deg)"
                    + (f", sweep {len(sw.points)} pts"
                       if sw is not None else ""))

                self._set_banner("synced_all")
                self._last_validity_audit = sp.get("validity_audit")
                self._refresh_limits_ui()
                self._refresh_trust_ui()
                if self._is_waterfall_visible() and hasattr(self, "waterfall_view"):
                    self._pending_waterfall_req = self.waterfall_view.current_request()
                self._refresh_history_tab()
                self._log_blank_line()
                self._sync_activity_pill()

            if self._start(run, show, pass_progress=True):
                self.zin_lbl.setText(self.T("status_solving"))
                return True
            return False

        def _on_solve(self) -> None:
            params = self._solve_params()
            if params is None:
                return
            freq_hz, zref, backend = params
            doc = self.doc
            self._log_action(
                f"emfieldbench solve {self.project_path or '<project>'} "
                f"--freq {freq_hz:g} --backend {backend}")

            def run():
                from ..analysis.derived import swr_from_zin
                from ..solver import get_backend
                from ..solver.protocol import SolveProblem, SolverOptions

                sol = get_backend(backend).solve(
                    SolveProblem(document=doc, freq_hz=freq_hz),
                    SolverOptions(backend=backend, precision="fp64"))
                prov = sol.provenance
                from ..analysis.trust import audit_validity_envelope

                try:
                    va = audit_validity_envelope(doc, freq_hz, solution=sol)
                except Exception:  # noqa: BLE001
                    va = None
                return {
                    "zin": complex(sol.zin),
                    "swr": swr_from_zin(sol.zin, zref),
                    "zin_per_source": [
                        complex(z) for z in sol.diagnostics.get("zin_per_source", [])
                    ],
                    "backend_used": prov.backend if prov else backend,
                    "formulation": prov.formulation if prov else "?",
                    "model_hash": prov.model_hash if prov else "?",
                    "auto_selection": dict(
                        sol.diagnostics.get("auto_selection", {})),
                    "validity_audit": va,
                }

            if self._start(run, self._show_solve_result):
                self.zin_lbl.setText(self.T("status_solving"))

        def _show_solve_result(self, payload: dict) -> None:
            self._last_solve_payload = payload
            self.zin_lbl.setText(_fmt_c(payload["zin"]))
            self.swr_lbl.setText(f"{payload['swr']:.4f}")
            sel = payload["auto_selection"]
            self.auto_lbl.setText(
                f"auto → {sel['chosen']}: {sel['reason']}" if sel else
                f"backend {payload['backend_used']} · "
                f"{payload['formulation']} · hash {payload['model_hash'][:18]}…")
            self.log(f"solve: Zin {_fmt_c(payload['zin'])} Ω, "
                     f"SWR {payload['swr']:.4f} via {payload['backend_used']}")
            self._log_blank_line()
            self._last_solve_ok = True
            self._last_validity_audit = payload.get("validity_audit")
            self._set_banner("synced")
            if self._is_surface_doc():
                self._refresh_elements_tables()
            self._refresh_limits_ui()
            self._refresh_trust_ui()
            self._refresh_history_tab()
            self._sync_activity_pill()

        def _on_sweep(self) -> None:
            self._clear_solve_tab_field_focus()
            if self.doc is None:
                self.log("error: no project loaded")
                return
            start = self._read_float(self.sw_start, "start [MHz]")
            stop = self._read_float(self.sw_stop, "stop [MHz]")
            n = self._read_float(self.sw_points, "points")
            if start is None or stop is None or n is None:
                return
            if not (0 < start < stop) or int(n) < 2:
                self.log("error: need 0 < start < stop and points >= 2")
                return
            n = int(n)
            backend = self.backend_combo.current_backend()
            doc = self.doc
            self._log_action(
                f"emfieldbench sweep {self.project_path or '<project>'} "
                f"--range {start * 1e6:g} {stop * 1e6:g} {n} "
                f"--backend {backend}")

            lbl_sw = self.T("prog_sweep")

            def run(report_progress):
                from ..analysis.sweep import sweep_frequencies

                report_progress(5, lbl_sw)
                freqs = self._augment_sweep_freqs_for_limits(
                    doc, np.linspace(start * 1e6, stop * 1e6, n)
                )
                need_ff = any(
                    str(r.get("metric", "")) in ("gain_dbi", "fb_db")
                    for r in (doc.setup.limits or ())
                )
                is_surf = bool(
                    doc.has_surface and not any(a.wires for a in doc.antennas)
                )
                eff_backend = (
                    backend
                    if (is_surf and backend in ("gpu_metal", "gpu_dense", "hmat", "auto"))
                    else ("rwg_surface" if is_surf else backend)
                )
                ds = sweep_frequencies(
                    doc, freqs, backend_name=eff_backend,
                    far_field=need_ff,
                    zenith_step_deg=10.0,
                    azimuth_step_deg=15.0,
                    progress_cb=lambda f: report_progress(
                        5 + int(95 * f), lbl_sw),
                )
                report_progress(100, lbl_sw)
                return ds

            def show(ds) -> None:
                self.sweep_table.setRowCount(len(ds.points))
                for i, p in enumerate(ds.points):
                    z = p.zin_ohm
                    vals = [f"{p.freq_hz / 1e6:.6f}", f"{z.real:.4f}",
                            f"{z.imag:+.4f}", f"{abs(z):.4f}",
                            f"{p.swr:.4f}"]
                    for j, v in enumerate(vals):
                        self.sweep_table.setItem(i, j, QTableWidgetItem(v))
                autosize_table_columns(
                    self.sweep_table, min_col_w=76, max_col_w=200
                )
                self._last_sweep = ds
                self._refresh_feedline_views()
                self._sync_doc_capability_states()
                self._set_banner("synced")
                self._refresh_limits_ui()
                self.log(f"sweep: {len(ds.points)} points via {ds.backend}")
                self._log_blank_line()
                if self._is_waterfall_visible() and hasattr(self, "waterfall_view"):
                    self._pending_waterfall_req = self.waterfall_view.current_request()

            self._start(run, show, pass_progress=True)

        def _on_smith(self) -> None:
            """Interactive Smith chart popup (exact engine sweep + scrub)."""
            from ..model.hashing import document_model_hash

            tr = CATALOG[self.lang]
            zref = (float(self.doc.setup.zref_ohm)
                    if self.doc is not None else 50.0)
            dlg = QDialog(self)
            title = tr["smith_title"].format(zref=zref)
            dlg.setWindowTitle(title)
            plot = SmithPlot(palette=self._pal)
            ds = self._last_sweep
            foot = ""
            if ds is None or self.doc is None:
                plot.set_points([], zref, title, tr["smith_none"], "")
            else:
                gammas = [smith_gamma(p.zin_ohm, zref) for p in ds.points]
                freqs_hz = [p.freq_hz for p in ds.points]
                f0 = ds.points[0].freq_hz / 1e6
                f1 = ds.points[-1].freq_hz / 1e6
                foot = tr["smith_foot"].format(n=len(gammas), f0=f0, f1=f1)
                plot.set_points(gammas, zref, title, tr["smith_none"], foot,
                                freqs_hz=freqs_hz)
                mdd = getattr(self, "_match_new_dd", None)
                if mdd is not None and (
                        self._match_base_hash
                        == document_model_hash(self.doc)):
                    from ..analysis.sweep import sweep_frequencies

                    try:
                        mds = sweep_frequencies(
                            AntennaDocument.from_dict(mdd),
                            ds.freqs_hz,
                            backend_name=ds.backend)
                    except (ValueError, NotImplementedError) as exc:
                        self.log(f"smith: candidate re-sweep refused "
                                 f"({exc}) — trace skipped")
                        mds = None
                    if mds is not None:
                        mg = [smith_gamma(p.zin_ohm, zref)
                              for p in mds.points]
                        fdes = self.doc.meta.freq_hz
                        idx = min(
                            range(len(ds.points)),
                            key=lambda i: abs(ds.points[i].freq_hz - fdes))
                        plot.set_match_trace(mg, idx)
                        plot.set_points(
                            gammas, zref, title, tr["smith_none"],
                            foot + tr["smith_foot_match"].format(
                                x=self._match_report["x_ohm"]),
                            freqs_hz=freqs_hz)
            lay = QVBoxLayout(dlg)
            lay.setContentsMargins(12, 12, 12, 12)
            lay.setSpacing(8)
            lay.addWidget(plot, 1)
            hint_lbl = QLabel(tr["smith_hint"])
            hint_lbl.setWordWrap(True)
            hint_lbl.setObjectName("MutedLabel")
            lay.addWidget(hint_lbl)
            report = QLabel("")
            report.setObjectName("smith_report")
            report.setWordWrap(True)
            lay.addWidget(report)
            apply_btn = QPushButton(tr["smith_btn_apply_target"])
            apply_btn.setObjectName("PrimaryButton")
            apply_btn.setEnabled(False)
            lay.addWidget(apply_btn)

            state = {"dd": None, "h": None, "zbase": None}

            def do_press(gamma: complex) -> None:
                state["zbase"] = None
                if self.doc is None:
                    return
                from ..solver import get_backend
                from ..solver.protocol import SolveProblem, SolverOptions

                try:
                    cur_b = self.backend_combo.current_backend()
                    sol = get_backend(cur_b).solve(
                        SolveProblem(document=self.doc,
                                     freq_hz=self.doc.meta.freq_hz),
                        SolverOptions(backend=cur_b))
                    state["zbase"] = complex(sol.zin)
                except (ValueError, NotImplementedError):
                    state["zbase"] = None

            def do_propose(gamma: complex) -> None:
                zb = state["zbase"]
                if zb is None:
                    return
                try:
                    z_t = smith_z_from_gamma(gamma, zref)
                except ZeroDivisionError:
                    return
                report.setText(
                    f"{tr['smith_lbl_proposed']} "
                    f"r={z_t.real - zb.real:.4g}, "
                    f"x={z_t.imag - zb.imag:+.4g}  "
                    f"{tr['smith_unverified']}")
                apply_btn.setEnabled(False)

            def do_target(gamma: complex) -> None:
                if self.doc is None:
                    report.setText(tr["we_err_refused"].format(
                        reason="no project"))
                    return
                try:
                    z_t = smith_z_from_gamma(gamma, zref)
                except ZeroDivisionError:
                    report.setText(tr["we_err_refused"].format(
                        reason="G = 1 (open circuit)"))
                    return
                from ..analysis.matching import series_to_target

                try:
                    new_doc, rep = series_to_target(
                        self.doc, self.doc.meta.freq_hz, z_t)
                except ValueError as exc:
                    state["dd"] = state["h"] = None
                    apply_btn.setEnabled(False)
                    report.setText(tr["we_err_refused"].format(
                        reason=str(exc)))
                    return
                el, t, v = (rep["element"], rep["target"],
                            rep["zin_verified"])
                state["dd"] = new_doc.to_dict()
                state["h"] = document_model_hash(self.doc)
                report.setText(
                    f"{tr['smith_lbl_target']} {t['r_ohm']:.4g}"
                    f"{t['x_ohm']:+.4g}j\n"
                    f"{tr['match_lbl_element']} "
                    f"r={el['r_ohm']:.4g}, x={el['x_ohm']:+.4g}\n"
                    f"{tr['smith_lbl_verified']} {v['r_ohm']:.4g}"
                    f"{v['x_ohm']:+.4g}j "
                    f"(rel {rep['verify_rel_err']:.2g})")
                apply_btn.setEnabled(True)

            def do_apply() -> None:
                if (self.doc is None or state["dd"] is None
                        or state["h"] != document_model_hash(self.doc)):
                    report.setText(tr["we_err_refused"].format(
                        reason="stale candidate"))
                    return
                if self.apply_candidate(state["dd"],
                                        "target rjx element applied"):
                    report.setText(tr["smith_applied_target"])
                    apply_btn.setEnabled(False)
                    state["dd"] = state["h"] = None
                else:
                    report.setText(tr["we_err_refused"].format(
                        reason="see log"))

            apply_btn.clicked.connect(do_apply)
            plot.enable_scrub(do_press, do_propose, do_target)
            dlg.resize(480, 540)
            self._smith_dlg = dlg
            dlg.show()

        def _on_pattern(self) -> None:
            if self.doc is None:
                self.log("error: no project loaded")
                return
            azimuth_cut = self.cut_combo.currentIndex() == 0
            freq_mhz = self._read_float(self.freq_edit, "frequency [MHz]")
            if freq_mhz is None or freq_mhz <= 0:
                return
            doc = self.doc
            backend = self.backend_combo.current_backend()
            self._log_action(
                f"emfieldbench farfield {self.project_path or '<project>'} "
                f"--freq {freq_mhz * 1e6:g} --backend {backend}")

            def run():
                from ..analysis.derived import gain_dbi
                from ..discretization.segment import discretize_document
                from ..fields.farfield import (
                    compute_far_field,
                    compute_surface_far_field,
                )
                from ..solver import get_backend
                from ..solver.protocol import SolveProblem, SolverOptions

                is_surf = bool(
                    doc.has_surface and not any(a.wires for a in doc.antennas)
                )
                eff_b = (
                    backend
                    if (is_surf and backend in ("gpu_metal", "gpu_dense", "hmat", "auto"))
                    else ("rwg_surface" if is_surf else backend)
                )
                sol = get_backend(eff_b).solve(
                    SolveProblem(document=doc, freq_hz=freq_mhz * 1e6),
                    SolverOptions(backend=eff_b, precision="fp64"))
                if azimuth_cut:
                    zen = np.full(72, 90.0)
                    az = np.linspace(0.0, 355.0, 72)
                else:
                    zen = np.linspace(0.0, 180.0, 73)
                    az = np.zeros(73)
                if is_surf:
                    ds = compute_surface_far_field(
                        doc, sol.effective_currents(), sol.provenance,
                        freq_hz=freq_mhz * 1e6,
                        p_acc_w=float(sol.diagnostics.get("p_acc_w", 0.0)),
                        zenith_deg=zen, azimuth_deg=az,
                        rear_sector_deg=doc.setup.fb_rear_sector_deg)
                else:
                    model = discretize_document(doc, freq_mhz * 1e6)
                    ds = compute_far_field(
                        model, sol.effective_currents(), sol.provenance,
                        zin=sol.zin,
                        feed_segment=int(model.feeds[0].segment),
                        zenith_deg=zen, azimuth_deg=az,
                        rear_sector_deg=doc.setup.fb_rear_sector_deg)
                gain = gain_dbi(ds.e_theta, ds.e_phi,
                                float(ds.extras["p_acc_w"]))
                gain = np.where(np.asarray(ds.valid), gain, np.nan)
                angles = (ds.azimuth_deg if azimuth_cut else ds.zenith_deg)
                return {
                    "ds": ds,
                    "angles": [float(a) for a in angles],
                    "gain": [float(g) for g in gain],
                    "max_gain": ds.extras["max_gain_dbi"],
                    "fb_db": ds.extras["fb_db"],
                }

            def show(payload) -> None:
                cut_key = "cut_az" if azimuth_cut else "cut_el"
                mg = payload["max_gain"]
                fb = payload["fb_db"]
                self._last_2d_raw = {
                    "ds": payload["ds"],
                    "azimuth_cut": azimuth_cut,
                    "freq_mhz": freq_mhz,
                }
                self._render_2d_pattern_from_cache()
                if mg is None or not np.isfinite(mg):
                    self.gain_lbl.setText("n/a")
                    self.log(f"pattern: {CATALOG['en'][cut_key]} @ "
                             f"{freq_mhz:g} MHz (no finite gain samples)")
                    self._log_blank_line()
                    self._set_banner("synced")
                    return
                fmt = dict(freq=freq_mhz, gmax=float(mg))
                fb_txt = (f"{float(fb):.2f} dB"
                          if (fb is not None and np.isfinite(fb)) else "n/a")
                g_unit = (
                    "dBic" if self._pol_mode in ("rhcp", "lhcp") else "dBi"
                )
                self.gain_lbl.setText(
                    f"{float(mg):.3f} {g_unit} · F/B {fb_txt}"
                )
                self._refresh_efficiency_label(payload["ds"])
                en = CATALOG["en"]
                self.log("pattern: " + en["pat_title"].format(
                    cut=en[cut_key], **fmt))
                self._log_blank_line()
                self._set_banner("synced")

            self._start(run, show)

        # -- 3D view (M8i) ----------------------------------------------
        def update_view_wires(
            self,
            *,
            force_mode: bool = True,
            reset_camera: bool | None = None,
        ) -> None:
            if self.viewport is None or self.doc is None:
                return
            try:
                if self._is_surface_doc():
                    from ..constants import C0
                    from ..formulation.rwg_meshes import (
                        build_surface_mesh_from_spec,
                    )
                    from .view3d import surface_scene

                    spec = self.doc.primary_surface
                    assert spec is not None
                    verts, tris, edges, feeds, _meta = (
                        build_surface_mesh_from_spec(
                            spec, self.doc.meta.freq_hz
                        )
                    )
                    g_eps = g_sig = None
                    if self.doc.ground.mode == "real" and self.doc.ground.layers:
                        g_eps = float(self.doc.ground.layers[0]["eps"])
                        g_sig = (
                            float(self.doc.ground.layers[0]["sigma_ms_per_m"])
                            * 1e-3
                        )
                    if force_mode:
                        self._set_3d_mode_ui("wires")
                    self.viewport._selected_wire_id = None
                    sc_surf = surface_scene(
                        verts,
                        tris,
                        j_mag=None,
                        edges=edges,
                        feeds=feeds,
                        n_edges=len(edges),
                        ground_mode=self.doc.ground.mode,
                        ground_eps_r=g_eps,
                        ground_sigma_s_per_m=g_sig,
                        wavelength_m=float(C0 / self._active_freq_hz()),
                        template=spec.template,
                    )
                    self._populate_v3d_surf_layers(sc_surf.get("layer_infos"))
                    self._sync_3d_display_options()
                    self.viewport.show_scene(
                        sc_surf,
                        reset_camera=reset_camera,
                    )
                    self._refresh_v3d_hud()
                    return

                from ..discretization.segment import discretize_document
                from .view3d import wires_scene

                model = discretize_document(self.doc, self._active_freq_hz())
                if force_mode:
                    self._set_3d_mode_ui("wires")
                sel_wid = self._wire_id_for_row(self.wire_table.currentRow())
                if sel_wid is None and model.wires:
                    sel_wid = int(model.wires[0].wire_id)
                self.viewport._selected_wire_id = sel_wid
                self.viewport.show_scene(
                    wires_scene(model), reset_camera=reset_camera)
                self._refresh_v3d_hud()
            except (ImportError, ValueError, NotImplementedError) as exc:
                self.log(f"3d wires: {exc}")

        def _view_worker(self, compute, kind: str,
                         build_scene=None, *,
                         pass_progress: bool = False) -> None:
            from ..model.hashing import document_model_hash

            if self.doc is None:
                self.log("error: no project loaded")
                return
            expected_hash = document_model_hash(self.doc)

            def run(report_progress=None):
                return (compute(report_progress)
                        if pass_progress else compute())

            def show(payload) -> None:
                try:
                    if (self.doc is None
                            or document_model_hash(self.doc) != expected_hash):
                        if self._pending_analyze_kw is None:
                            self._set_banner(
                                "pending" if self.doc is not None else "ready")
                        return  # discard stale 3D result after preset switch
                    scene = (build_scene(payload)
                             if build_scene is not None else payload)
                    if (isinstance(scene, dict)
                            and "_raw_3d" in scene):
                        self._last_3d_raw = scene.pop("_raw_3d")
                    if (isinstance(scene, dict)
                            and "_cache_key" in scene):
                        self._last_3d_key = scene.pop("_cache_key")
                    if (isinstance(scene, dict)
                            and "_currents_key" in scene):
                        self._last_3d_currents_key = scene.pop(
                            "_currents_key")
                    if isinstance(scene, dict):
                        self._last_3d_scenes[kind] = scene
                        if kind == "pattern" and scene.get("step_zen_deg"):
                            self._rendered_3d_step_deg = float(
                                scene["step_zen_deg"])
                    self.viewport.show_scene(scene, reset_camera=None)
                    self._refresh_v3d_hud()
                    if isinstance(scene, dict) and kind == "pattern":
                        gm = scene.get("gmax_dbi")
                        st = scene.get("step_zen_deg")
                        if gm is not None and np.isfinite(float(gm)):
                            st_txt = f" ({float(st):g} deg)" if st else ""
                            self.log(
                                f"3d pattern: Gmax {float(gm):+.2f} dBi{st_txt}"
                            )
                        else:
                            self.log("3d pattern: ready")
                    elif isinstance(scene, dict) and kind == "currents":
                        ipk = scene.get("max_current_a")
                        jpk = scene.get("max_j_a_per_m")
                        if ipk is not None and np.isfinite(float(ipk)):
                            ipk_f = float(ipk)
                            if ipk_f >= 1.0:
                                cur_txt = f"{ipk_f:.3g} A"
                            elif ipk_f >= 1e-3:
                                cur_txt = f"{ipk_f * 1e3:.3g} mA"
                            else:
                                cur_txt = f"{ipk_f * 1e6:.3g} µA"
                            self.log(f"3d currents: peak |I| {cur_txt}")
                        elif jpk is not None and np.isfinite(float(jpk)):
                            jpk_f = float(jpk)
                            if jpk_f >= 1.0:
                                j_txt = f"{jpk_f:.3g} A/m"
                            elif jpk_f >= 1e-3:
                                j_txt = f"{jpk_f * 1e3:.3g} mA/m"
                            else:
                                j_txt = f"{jpk_f * 1e6:.3g} µA/m"
                            self.log(f"3d currents: peak |J_s| {j_txt}")
                        else:
                            self.log("3d currents: ready")
                    self._log_blank_line()
                    self._set_banner("synced")
                except (ImportError, ValueError) as exc:
                    self.log(f"3d {kind}: {exc}")
                    self._log_blank_line()

            if self._start(run, show, pass_progress=pass_progress):
                self.log(f"3d {kind}: computing…")

        def _on_view_pattern(self) -> None:
            if self.viewport is None:
                self.log("error: 3D viewport unavailable")
                return
            if self.doc is None:
                self.log("error: no project loaded")
                return
            self._set_3d_mode_ui("pattern")
            doc = self.doc
            freq = self._active_freq_hz()
            backend = self.backend_combo.current_backend()
            step = self._current_3d_step_deg()
            db_floor = self._current_3d_floor_db()
            lbl_sol = self.T("prog_solving")
            lbl_p3 = self.T("prog_pattern_3d").format(step=step)
            self._log_action(
                f"emfieldbench farfield {self.project_path or '<project>'}"
                f" --freq {freq:g} --zenith-step {step:g} "
                f"--azimuth-step {step:g} (3D surface grid)")

            def compute(report_progress):
                from ..analysis.derived import gain_dbi
                from ..discretization.segment import discretize_document
                from ..fields.farfield import (
                    compute_far_field,
                    compute_surface_far_field,
                )
                from ..formulation.rwg_meshes import build_surface_mesh_from_spec
                from ..model.hashing import document_model_hash
                from ..solver import get_backend
                from ..solver.protocol import SolveProblem, SolverOptions

                is_surf = bool(
                    doc.has_surface and not any(a.wires for a in doc.antennas)
                )
                eff_b = (
                    backend
                    if (is_surf and backend in ("gpu_metal", "gpu_dense", "hmat", "auto"))
                    else ("rwg_surface" if is_surf else backend)
                )
                report_progress(5, lbl_sol)
                sol = get_backend(eff_b).solve(
                    SolveProblem(document=doc, freq_hz=freq),
                    SolverOptions(backend=eff_b, precision="fp64"))
                report_progress(15, lbl_p3)
                n_zen = max(7, int(round(180.0 / step)) + 1)
                n_az = max(12, int(round(360.0 / step)))
                zen = np.repeat(np.linspace(0.0, 180.0, n_zen), n_az)
                az = np.tile(
                    np.linspace(0.0, 360.0 - 360.0 / n_az, n_az), n_zen)
                if is_surf:
                    spec = doc.primary_surface
                    assert spec is not None
                    s_verts, s_tris, _se, _sf, _sm = (
                        build_surface_mesh_from_spec(spec, doc.meta.freq_hz)
                    )
                    model = None
                    surf_mesh = (s_verts, s_tris)
                    ds = compute_surface_far_field(
                        doc, sol.effective_currents(), sol.provenance,
                        freq_hz=freq,
                        p_acc_w=float(sol.diagnostics.get("p_acc_w", 0.0)),
                        zenith_deg=zen, azimuth_deg=az,
                        rear_sector_deg=float(doc.setup.fb_rear_sector_deg),
                        progress_cb=lambda f: report_progress(
                            15 + int(83 * f), lbl_p3),
                    )
                else:
                    model = discretize_document(doc, freq)
                    surf_mesh = None
                    ds = compute_far_field(
                        model, sol.effective_currents(), sol.provenance,
                        zin=sol.zin,
                        feed_segment=int(model.feeds[0].segment),
                        zenith_deg=zen, azimuth_deg=az,
                        rear_sector_deg=float(doc.setup.fb_rear_sector_deg),
                        progress_cb=lambda f: report_progress(
                            15 + int(83 * f), lbl_p3),
                    )
                gain = gain_dbi(ds.e_theta, ds.e_phi,
                                float(ds.extras["p_acc_w"]))
                report_progress(100, lbl_p3)
                return {
                    "ds": ds,
                    "gain": gain,
                    "model": model,
                    "surf_mesh": surf_mesh,
                    "db_floor": db_floor,
                    "cache_key": (document_model_hash(doc), freq, step,
                                  db_floor),
                }

            def build_scene(raw: dict) -> dict:
                from .view3d import pattern_scene

                sc = pattern_scene(
                    raw["ds"], raw["gain"],
                    db_floor=raw["db_floor"],
                    wires_model=raw["model"],
                    surface_mesh=raw["surf_mesh"],
                    pol=self._pol_mode,
                )
                sc["_raw_3d"] = (
                    raw["ds"], raw["gain"], raw["model"], raw["surf_mesh"]
                )
                sc["_cache_key"] = raw["cache_key"]
                return sc

            self._view_worker(
                compute, "pattern", build_scene=build_scene,
                pass_progress=True)

        def _on_view_currents(self) -> None:
            if self.viewport is None:
                self.log("error: 3D viewport unavailable")
                return
            if self.doc is None:
                self.log("error: no project loaded")
                return
            self._set_3d_mode_ui("currents")
            doc = self.doc
            freq = self._active_freq_hz()
            backend = self.backend_combo.current_backend()
            lbl_cur = self.T("prog_currents")
            self._log_action(
                f"emfieldbench solve {self.project_path or '<project>'}"
                f" --freq {freq:g} --backend {backend} (current magnitudes)")

            def compute(report_progress):
                from ..constants import C0
                from ..discretization.segment import discretize_document
                from ..formulation.rwg import (
                    compute_surface_hotspots,
                    rwg_triangle_charges,
                    rwg_triangle_currents,
                )
                from ..formulation.rwg_meshes import build_surface_mesh_from_spec
                from ..model.hashing import document_model_hash
                from ..solver import get_backend
                from ..solver.protocol import SolveProblem, SolverOptions

                is_surf = bool(
                    doc.has_surface and not any(a.wires for a in doc.antennas)
                )
                eff_b = (
                    backend
                    if (is_surf and backend in ("gpu_metal", "gpu_dense", "hmat", "auto"))
                    else ("rwg_surface" if is_surf else backend)
                )
                report_progress(10, lbl_cur)
                sol = get_backend(eff_b).solve(
                    SolveProblem(document=doc, freq_hz=freq),
                    SolverOptions(backend=eff_b, precision="fp64"))
                if is_surf:
                    spec = doc.primary_surface
                    assert spec is not None
                    verts, tris, edges, feeds, _meta = (
                        build_surface_mesh_from_spec(spec, doc.meta.freq_hz)
                    )
                    vis_mesh = sol.diagnostics.get("surface_mesh")
                    if vis_mesh is not None and len(vis_mesh) >= 3:
                        verts, tris, edges = vis_mesh[0], vis_mesh[1], vis_mesh[2]
                        if len(vis_mesh) >= 4:
                            feeds = vis_mesh[3]
                    vis_cur = sol.diagnostics.get("vis_edge_currents")
                    eff_c = (
                        np.asarray(vis_cur, dtype=np.complex128)
                        if vis_cur is not None
                        else sol.effective_currents()
                    )
                    s_cents, _a, j_tri = rwg_triangle_currents(
                        verts, tris, edges, eff_c
                    )
                    s_j_mag = np.linalg.norm(j_tri, axis=-1)
                    s_rho_tri = rwg_triangle_charges(
                        verts, tris, edges, eff_c, freq
                    )
                    s_hotspots = compute_surface_hotspots(
                        s_cents, s_j_mag, np.abs(s_rho_tri)
                    )
                    g_eps = g_sig = None
                    if doc.ground.mode == "real" and doc.ground.layers:
                        g_eps = float(doc.ground.layers[0]["eps"])
                        g_sig = float(doc.ground.layers[0]["sigma_ms_per_m"]) * 1e-3
                    report_progress(100, lbl_cur)
                    return {
                        "surface": {
                            "verts": verts,
                            "tris": tris,
                            "j_mag": s_j_mag,
                            "j_tri": j_tri,
                            "rho_tri": s_rho_tri,
                            "centroids": s_cents,
                            "hotspots": s_hotspots,
                            "edges": edges,
                            "feeds": feeds,
                            "n_edges": len(edges),
                            "ground_mode": doc.ground.mode,
                            "ground_eps_r": g_eps,
                            "ground_sigma_s_per_m": g_sig,
                            "wavelength_m": float(C0 / freq),
                            "template": spec.template,
                        },
                        "currents_key": (document_model_hash(doc), freq),
                    }
                model = discretize_document(doc, freq)
                report_progress(100, lbl_cur)
                return {
                    "model": model,
                    "currents": np.asarray(sol.effective_currents()),
                    "currents_key": (document_model_hash(doc), freq),
                }

            def build_scene(raw: dict) -> dict:
                from .view3d import surface_scene, wires_scene

                if "surface" in raw:
                    sb = raw["surface"]
                    sc = surface_scene(
                        sb["verts"], sb["tris"],
                        j_mag=sb["j_mag"],
                        j_tri=sb.get("j_tri"),
                        rho_tri=sb.get("rho_tri"),
                        centroids=sb.get("centroids"),
                        hotspots=sb.get("hotspots"),
                        edges=sb.get("edges"),
                        feeds=sb.get("feeds"),
                        n_edges=sb["n_edges"],
                        ground_mode=sb["ground_mode"],
                        ground_eps_r=sb["ground_eps_r"],
                        ground_sigma_s_per_m=sb["ground_sigma_s_per_m"],
                        wavelength_m=sb["wavelength_m"],
                        template=sb["template"],
                    )
                else:
                    sc = wires_scene(raw["model"], raw["currents"])
                sc["_currents_key"] = raw["currents_key"]
                return sc

            self._view_worker(
                compute, "currents", build_scene=build_scene,
                pass_progress=True)

        # -- dialogs (thin wrappers over programmatic methods) ----------
        def open_hf_tools(self):
            from .hf_tools import build_hf_tools_dialog

            if getattr(self, "_hf_lang", None) != self.lang:
                old = getattr(self, "_hf_dlg", None)
                if old is not None:
                    old.close()
                self._hf_dlg = build_hf_tools_dialog(
                    self, title=self.T("hf_title"), lang=self.lang)
                self._hf_lang = self.lang
                self._log_action(
                    "Tools > HF calculators — closed-form parity surface, "
                    "no CLI equivalent (formulas: analysis/hfcalc.py)")
            return self._hf_dlg

        def open_build_dialog(self):
            from .element_dialog import AddElementDialog

            if getattr(self, "_build_lang", None) != self.lang:
                old = getattr(self, "_build_dlg", None)
                if old is not None:
                    old.close()
                self._build_dlg = AddElementDialog(
                    self,
                    lang=self.lang,
                    palette=self._pal,
                    initial_kind=(
                        getattr(self, "_last_element_kind", None) or "dipole"
                    ),
                )
                self._build_lang = self.lang
            else:
                self._build_dlg.apply_palette(self._pal)
                last_k = getattr(self, "_last_element_kind", None)
                if last_k and self._build_dlg.current_key() != last_k:
                    self._build_dlg.select_item(last_k)
                self._build_dlg.sync_from_doc()
            return self._build_dlg

        def build_antenna(self, template: str, freq_text: str,
                          params_text: str) -> bool:
            import json as _json

            from ..model import builders

            try:
                freq = float(freq_text)
                params = _json.loads(params_text or "{}")
                if not isinstance(params, dict):
                    raise ValueError("params must be a JSON object")
                fn = getattr(builders, f"build_{template}", None)
                if fn is None:
                    raise ValueError(f"unknown template {template!r}")
                doc = fn(freq, **params)
            except (ValueError, TypeError) as exc:
                self.log(f"error: build {template}: {exc}")
                return False
            doc.meta.emfieldbench_version = __version__
            from ..model.hashing import document_model_hash

            param_str = _json.dumps(params, sort_keys=True)
            self._adopt(doc, None,
                        f"emfieldbench build {template} <unsaved> "
                        f"--freq {freq:g}"
                        + (f"  # params {param_str}" if params else ""))
            self._set_last_applied_preset(None)
            self._mark_project_dirty()
            self.log(f"built {template}: model hash now "
                     f"{document_model_hash(doc)[:18]}…")
            return True

        # -- preset library (M9s: single top preset picker + description tab)
        def _build_presets_tab(self) -> None:
            box = QWidget()
            box.setObjectName("TabPage")
            lay = QVBoxLayout(box)
            lay.setContentsMargins(8, 8, 8, 8)
            lay.setSpacing(6)

            hdr_row = QHBoxLayout()
            hdr_row.setSpacing(6)
            note = self._lbl("pre_note")
            note.setWordWrap(True)
            note.setObjectName("MutedLabel")
            hdr_row.addWidget(note, 1)
            self.btn_preset_new_branch = self._btn(
                "pre_btn_new_branch", self._on_preset_apply_new_branch_clicked
            )
            self.btn_preset_new_branch.setObjectName("ToolButton")
            self.btn_preset_new_branch.setFixedHeight(26)
            self._reg(
                lambda: self.btn_preset_new_branch.setToolTip(
                    self.T("pre_btn_new_branch_tip")
                )
            )
            hdr_row.addWidget(self.btn_preset_new_branch, 0, Qt.AlignTop)
            b_copy_pre = self._btn("pre_copy_desc", self._copy_preset_desc)
            b_copy_pre.setObjectName("ToolButton")
            b_copy_pre.setFixedHeight(26)
            hdr_row.addWidget(b_copy_pre, 0, Qt.AlignTop)
            lay.addLayout(hdr_row)

            scroll = QScrollArea(box)
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.NoFrame)
            self.preset_info = QLabel("", scroll)
            self.preset_info.setWordWrap(True)
            self.preset_info.setAlignment(Qt.AlignTop | Qt.AlignLeft)
            self.preset_info.setObjectName("preset_info")
            self.preset_info.setTextInteractionFlags(
                Qt.TextSelectableByMouse)
            scroll.setWidget(self.preset_info)
            lay.addWidget(scroll, 1)

            self._add_tab(box, "tab_presets")
            self._refresh_presets()

        def _copy_preset_desc(self) -> None:
            cb = QApplication.clipboard()
            if cb is not None and hasattr(self, "preset_info"):
                cb.setText(self.preset_info.text())
                self._toast.show_message(
                    self.T("toast_copied_desc"), kind="info")

        def _populate_preset_combo(self, combo: PresetComboBox,
                                   grouped) -> None:
            from PySide6.QtGui import (
                QColor,
                QFont,
                QStandardItem,
                QStandardItemModel,
            )

            combo.blockSignals(True)
            try:
                model = QStandardItemModel(combo)
                first = QStandardItem(self.T("pre_custom"))
                first.setData(None, Qt.ItemDataRole.UserRole)
                model.appendRow(first)

                hdr_font = QFont()
                hdr_font.setBold(True)
                hdr_color = QColor(self._pal.get("accent", "#0A84FF"))

                for group, items in grouped:
                    head = QStandardItem(f"▾  {group} ({len(items)})")
                    head.setFlags(Qt.ItemFlag.ItemIsEnabled)
                    head.setFont(hdr_font)
                    head.setForeground(hdr_color)
                    head.setData(None, Qt.ItemDataRole.UserRole)
                    head.setData(True, PRESET_ROLE_IS_GROUP)
                    head.setData(str(group), PRESET_ROLE_GROUP_NAME)
                    head.setData(len(items), PRESET_ROLE_GROUP_COUNT)
                    model.appendRow(head)
                    for e in items:
                        is_user = bool(e.get("is_user"))
                        clean = str(e["preset_label"])
                        disp = f"{clean} ★" if is_user else clean
                        row = QStandardItem(disp)
                        row.setData(e["key"], Qt.ItemDataRole.UserRole)
                        row.setData(is_user, PRESET_ROLE_IS_USER)
                        row.setData(clean, PRESET_ROLE_LABEL)
                        row.setData(True, PRESET_ROLE_IS_ITEM)
                        row.setData(str(group), PRESET_ROLE_GROUP_NAME)
                        model.appendRow(row)

                combo.setModel(model)
                combo.set_collapsed_groups(
                    self._settings.collapsed_preset_groups, notify=False)
                combo.set_last_applied_key(self._last_applied_preset_key)
            finally:
                combo.blockSignals(False)

        def _on_preset_groups_changed(self, collapsed: list[str]) -> None:
            self._settings.collapsed_preset_groups = list(collapsed)
            self._save_settings_if_enabled()

        def _select_combo_key(self, combo: QComboBox,
                              key: str | None) -> None:
            combo.blockSignals(True)
            if key:
                idx = combo.findData(key)
                combo.setCurrentIndex(max(0, idx))
            else:
                combo.setCurrentIndex(0)
            combo.blockSignals(False)

        def _update_preset_actions(self) -> None:
            """Enable preset removal (−) only when a custom user preset is
            selected, with FilterBench-style protective tooltips."""
            if not hasattr(self, "hdr_preset_del_btn"):
                return
            from .. import presets as P

            key = self._preset_key()
            ent = P.find_preset(key) if key else None
            is_user = bool(ent and ent.get("is_user"))
            self.hdr_preset_del_btn.setEnabled(is_user)
            if is_user and ent is not None:
                self.hdr_preset_del_btn.setToolTip(
                    self.T("hdr_preset_del_tip_user").format(
                        title=ent["title"]
                    )
                )
            elif ent is not None:
                self.hdr_preset_del_btn.setToolTip(
                    self.T("hdr_preset_del_tip_builtin")
                )
            else:
                self.hdr_preset_del_btn.setToolTip(
                    self.T("hdr_preset_del_tip")
                )

        def _invalidate_preset_sig_cache(self) -> None:
            self._preset_sig_cache.clear()
            self._preset_hash_index = None

        def _preset_signature(
            self, key: str
        ) -> tuple[bool, str, str, float, str] | None:
            """Return cached ``(is_surface, tpl, name, freq_hz, model_hash)``."""
            if not key:
                return None
            cached = self._preset_sig_cache.get(key)
            if cached is not None:
                return cached
            from .. import presets as P
            from ..model.hashing import document_model_hash

            entry = P.find_preset(key)
            if entry is None:
                return None
            try:
                pdoc = P.preset_document(entry)
            except Exception:  # noqa: BLE001
                return None
            is_surf = bool(pdoc.has_surface and pdoc.primary_surface is not None)
            tpl = (
                str(pdoc.primary_surface.template or "").strip()
                if is_surf and pdoc.primary_surface is not None
                else ""
            )
            sig = (
                is_surf,
                tpl,
                str(pdoc.meta.name or "").strip(),
                float(pdoc.meta.freq_hz or 0.0),
                document_model_hash(pdoc),
            )
            self._preset_sig_cache[key] = sig
            return sig

        def _find_exact_preset_key(self, doc: AntennaDocument) -> str | None:
            """Return preset key if ``doc`` exactly matches a built-in/user preset."""
            from .. import presets as P
            from ..model.hashing import document_model_hash

            target_hash = document_model_hash(doc)
            if self._preset_hash_index is None:
                idx_map: dict[str, str] = {}
                for entry in P.all_presets():
                    ekey = str(entry.get("key") or "")
                    sig = self._preset_signature(ekey)
                    if sig is not None and sig[4] not in idx_map:
                        idx_map[sig[4]] = ekey
                self._preset_hash_index = idx_map
            return self._preset_hash_index.get(target_hash)

        def _is_doc_related_to_preset(
            self,
            doc: AntennaDocument,
            preset_key: str | None,
            *,
            strict: bool = False,
        ) -> bool:
            """True if ``doc`` still belongs to the same antenna geometry/band as ``preset_key``."""
            if not preset_key:
                return False
            sig = self._preset_signature(preset_key)
            if sig is None:
                return False
            pre_is_surf, pre_tpl, pre_name, pre_freq, pre_hash = sig
            from ..model.hashing import document_model_hash

            if document_model_hash(doc) == pre_hash:
                return True
            doc_is_surf = bool(doc.has_surface and doc.primary_surface is not None)
            if doc_is_surf != pre_is_surf:
                return False
            if doc_is_surf and doc.primary_surface is not None:
                doc_tpl = str(doc.primary_surface.template or "").strip()
                if doc_tpl != pre_tpl:
                    return False
            doc_freq = float(doc.meta.freq_hz or 0.0)
            if pre_freq > 0.0 and doc_freq > 0.0:
                ratio = doc_freq / pre_freq
                lo, hi = (0.75, 1.35) if strict else (0.65, 1.50)
                if not (lo <= ratio <= hi):
                    return False
            doc_name = str(doc.meta.name or "").strip()
            return not (
                doc_name
                and pre_name
                and doc_name != pre_name
                and (strict or doc_name != "Untitled Project")
            )

        def _sync_preset_selection_for_doc(
            self,
            doc: AntennaDocument | None,
            *,
            from_external_load: bool = False,
        ) -> None:
            """Keep top preset picker honest: show Custom / Manual whenever geometry
            no longer relates to the displayed preset."""
            if doc is None:
                if self._last_applied_preset_key is not None:
                    self._set_last_applied_preset(None)
                return
            if from_external_load:
                exact_key = self._find_exact_preset_key(doc)
                if exact_key is not None:
                    if self._last_applied_preset_key != exact_key:
                        self._set_last_applied_preset(exact_key)
                    return
            cur_key = self._last_applied_preset_key
            if not cur_key:
                return
            if not self._is_doc_related_to_preset(
                doc, cur_key, strict=from_external_load
            ):
                self._set_last_applied_preset(None)

        def _set_last_applied_preset(self, key: str | None) -> None:
            """Record the last applied preset and update ✓ marker & selection
            in the top HeaderBar preset combo (FilterBench style)."""
            self._last_applied_preset_key = str(key) if key else None
            if hasattr(self, "top_preset_combo"):
                self.top_preset_combo.set_last_applied_key(
                    self._last_applied_preset_key)
                self._select_combo_key(
                    self.top_preset_combo, self._last_applied_preset_key)
            self._update_preset_actions()
            self._on_preset_pick()

        def _refresh_presets(self, keep: str | None = None) -> None:
            from .. import presets as P

            keep = keep if keep is not None else self._last_applied_preset_key
            grouped = P.grouped_presets()
            self._populate_preset_combo(self.top_preset_combo, grouped)
            self._select_combo_key(self.top_preset_combo, keep)
            self._on_preset_pick()

        def _preset_key(self) -> str | None:
            i = self.top_preset_combo.currentIndex()
            return self.top_preset_combo.itemData(i) if i >= 0 else None

        def _on_preset_pick(self) -> None:
            from .. import presets as P

            key = self._preset_key()
            entry = P.find_preset(key) if key else None
            self._update_preset_actions()
            if not hasattr(self, "preset_info"):
                return
            if entry is None:
                self.preset_info.setText(self.T("pre_empty_desc"))
                return
            lines = [
                entry["title"],
                f"[{entry['badge']}]  ({entry.get('group', '')})",
            ]
            if entry.get("summary"):
                lines.append("")
                lines.append(entry["summary"])
            if entry.get("specs"):
                lines.append("")
                lines.append(entry["specs"])
            if entry.get("cli"):
                lines.append("")
                lines.append("$ " + entry["cli"])
            self.preset_info.setText("\n".join(lines))

        def _is_active_versioned_project(self) -> bool:
            """True when working inside a saved project file or one with revisions."""
            if self.doc is None:
                return False
            return bool(self.project_path or getattr(self.doc, "revisions", None))

        def _on_preset_apply_new_branch_clicked(self) -> None:
            self.open_preset_branch_dialog(preset_key=self._preset_key())

        def _on_top_preset_activated(self, idx: int) -> None:
            from .. import presets as P

            key = self.top_preset_combo.itemData(idx)
            if not key:
                self._select_combo_key(
                    self.top_preset_combo, self._last_applied_preset_key)
                return
            entry = P.find_preset(key)
            preset_title = str(entry["title"]) if entry else str(key)
            if (
                not self._project_dirty
                and self._prompt_on_close
                and self._is_active_versioned_project()
            ):
                res = self._prompt_preset_branch_dialog(
                    preset_key=str(key), allow_replace=True
                )
                if res is None:
                    self._select_combo_key(
                        self.top_preset_combo, self._last_applied_preset_key
                    )
                    self._on_preset_pick()
                    return
                action, chosen_key, chosen_branch = res
                self._select_combo_key(self.top_preset_combo, chosen_key)
                self._on_preset_pick()
                if action == "branch":
                    self.apply_preset_on_new_branch_ui(
                        chosen_key, chosen_branch, force_auto=True
                    )
                else:
                    self._on_preset_load(force_auto=True)
                return
            decision = self._confirm_overwrite_for_preset(preset_title)
            if not decision:
                self._select_combo_key(
                    self.top_preset_combo, self._last_applied_preset_key)
                self._on_preset_pick()
                return
            if decision == "new_branch":
                res = self._prompt_preset_branch_dialog(
                    preset_key=str(key), allow_replace=False
                )
                if res is None:
                    self._select_combo_key(
                        self.top_preset_combo, self._last_applied_preset_key
                    )
                    self._on_preset_pick()
                    return
                _action, chosen_key, chosen_branch = res
                self._select_combo_key(self.top_preset_combo, chosen_key)
                self._on_preset_pick()
                self.apply_preset_on_new_branch_ui(
                    chosen_key, chosen_branch, force_auto=True
                )
                return
            self._select_combo_key(self.top_preset_combo, key)
            self._on_preset_pick()
            self._on_preset_load(force_auto=True)

        def _load_preset_by_key(
            self,
            key: str,
            *,
            force_auto: bool = False,
            confirm_unsaved: bool = False,
        ) -> bool:
            from .. import presets as P

            if confirm_unsaved:
                entry = P.find_preset(key)
                preset_title = str(entry["title"]) if entry else str(key)
                if (
                    not self._project_dirty
                    and self._prompt_on_close
                    and self._is_active_versioned_project()
                ):
                    res = self._prompt_preset_branch_dialog(
                        preset_key=str(key), allow_replace=True
                    )
                    if res is None:
                        self._select_combo_key(
                            self.top_preset_combo, self._last_applied_preset_key
                        )
                        self._on_preset_pick()
                        return False
                    action, chosen_key, chosen_branch = res
                    self._select_combo_key(self.top_preset_combo, chosen_key)
                    self._on_preset_pick()
                    if action == "branch":
                        return bool(
                            self.apply_preset_on_new_branch_ui(
                                chosen_key, chosen_branch, force_auto=force_auto
                            )
                        )
                    self._on_preset_load(force_auto=force_auto)
                    return True
                decision = self._confirm_overwrite_for_preset(preset_title)
                if not decision:
                    self._select_combo_key(
                        self.top_preset_combo, self._last_applied_preset_key)
                    self._on_preset_pick()
                    return False
                if decision == "new_branch":
                    res = self._prompt_preset_branch_dialog(
                        preset_key=str(key), allow_replace=False
                    )
                    if res is None:
                        self._select_combo_key(
                            self.top_preset_combo, self._last_applied_preset_key
                        )
                        self._on_preset_pick()
                        return False
                    _action, chosen_key, chosen_branch = res
                    self._select_combo_key(self.top_preset_combo, chosen_key)
                    self._on_preset_pick()
                    return bool(
                        self.apply_preset_on_new_branch_ui(
                            chosen_key, chosen_branch, force_auto=force_auto
                        )
                    )
            self._select_combo_key(self.top_preset_combo, key)
            self._on_preset_pick()
            self._on_preset_load(force_auto=force_auto)
            return True

        def _on_preset_load(self, _checked: bool = False, *,
                            force_auto: bool = False) -> None:
            from .. import presets as P
            from ..model.hashing import document_model_hash

            key = self._preset_key()
            entry = P.find_preset(key) if key else None
            if entry is None:
                self.log("error: preset: no selection")
                return
            try:
                doc = P.preset_document(entry)
            except (ValueError, TypeError) as exc:
                self.log(f"error: preset {key}: {exc}")
                return
            doc.meta.emfieldbench_version = __version__
            if self._pinned_experimental_backend is not None:
                self._pinned_experimental_backend = None
                self._rebuild_backend_combos()
            self._cancel_auto_save()
            will_auto = bool(force_auto or self._auto_compute)
            self._project_name = str(entry["title"])
            self._project_dirty = False
            self._adopt(doc, None,
                        f"emfieldbench presets build {key} <memory>",
                        will_auto_solve=will_auto,
                        default_pol=str(entry.get("default_pol") or "total"),
                        reset_backend=True)
            self._set_last_applied_preset(key)
            self._update_window_title()
            self.log(f"preset {key} loaded: model hash now "
                     f"{document_model_hash(doc)[:18]}…")
            if will_auto:
                self.analyze_all(preserve_view=False)

        def _on_preset_save(self) -> None:
            from PySide6.QtWidgets import QInputDialog

            from .. import presets as P

            if self.doc is None:
                self.log("error: preset save: no project loaded")
                return
            name, ok = QInputDialog.getText(
                self, self.T("pre_save_title"),
                self.T("pre_save_label"))
            if not ok or not name.strip():
                return
            snap_doc = self._sync_live_freq_zref_into_doc(self.doc)
            try:
                entry = P.save_user_preset(name, snap_doc.to_dict())
            except (ValueError, TypeError) as exc:
                self.log(f"error: preset save: {exc}")
                return
            self._invalidate_preset_sig_cache()
            self._last_applied_preset_key = entry["key"]
            self._refresh_presets(keep=entry["key"])
            self._set_last_applied_preset(entry["key"])
            self.log(f"preset saved: {entry['key']}")
            if hasattr(self, "_toast"):
                self._toast.show_message(
                    self.T("toast_preset_saved").format(title=entry["title"]))

        def _on_preset_delete_clicked(self) -> None:
            from .. import presets as P

            key = self._preset_key()
            if key is None and hasattr(self, "top_preset_combo"):
                key = self.top_preset_combo.currentData()
            entry = P.find_preset(key) if key else None
            if not entry or not entry.get("is_user"):
                QMessageBox.information(
                    self,
                    self.T("pre_del_title"),
                    self.T("pre_del_protected"),
                )
                return
            box = QMessageBox(self)
            box.setWindowTitle(self.T("pre_del_title"))
            box.setIcon(QMessageBox.Icon.Question)
            box.setText(
                self.T("pre_del_confirm").format(title=entry["title"])
            )
            box.setInformativeText(self.T("pre_del_info"))
            btn_rm = box.addButton(
                self.T("btn_remove_preset"),
                QMessageBox.ButtonRole.DestructiveRole,
            )
            btn_cancel = box.addButton(QMessageBox.StandardButton.Cancel)
            box.setDefaultButton(btn_cancel)
            box.exec()
            if box.clickedButton() is btn_rm:
                self._on_preset_delete()

        def _on_preset_delete(self) -> None:
            from .. import presets as P

            key = self._preset_key()
            if key is None and hasattr(self, "top_preset_combo"):
                key = self.top_preset_combo.currentData()
            if key is None:
                return
            ent = P.find_preset(key)
            title = ent["title"] if ent is not None else str(key)
            if P.delete_user_preset(key):
                self._invalidate_preset_sig_cache()
                if self._last_applied_preset_key == key:
                    self._last_applied_preset_key = None
                self.log(f"preset deleted: {key}")
                self._refresh_presets(keep=self._last_applied_preset_key)
                self._set_last_applied_preset(self._last_applied_preset_key)
                if hasattr(self, "_toast"):
                    self._toast.show_message(
                        self.T("toast_preset_removed").format(title=title))
            else:
                self.log(f"error: preset delete: {key} is a built-in "
                         "(protected) or unknown — nothing removed")

        # -- matching advisor (M9k) -------------------------------------
        def match_advisor(self, freq_hz: float | None = None,
                          backend: str | None = None,
                          multi_source: str = "refuse",
                          replace_source_loads: bool = False) -> bool:
            from ..analysis.matching import match_series_reactance
            from ..model.hashing import document_model_hash

            if self.doc is None:
                self.log("error: no project loaded")
                return False
            if self._is_surface_doc():
                self.log(
                    "error: lumped wire matching applies to wire antennas — "
                    "tune 3D surface dimensions or feed offset in Geometry"
                )
                return False
            f_hz = self.doc.meta.freq_hz if freq_hz is None else float(freq_hz)
            be = "reference_dense" if backend is None else backend
            self._last_match_error = ""
            try:
                new_doc, rep = match_series_reactance(
                    self.doc, f_hz, backend=be,
                    multi_source=multi_source,
                    replace_source_loads=replace_source_loads)
            except ValueError as exc:
                self._last_match_error = str(exc)
                self.log(f"error: match: {exc}")
                return False
            b, a = rep["zin_before"], rep["zin_after"]
            self.log(
                f"$ emfieldbench match <memory> --freq "
                f"{rep['freq_hz']:g} --zref {rep['zref_ohm']:g} "
                f"--backend {rep['backend']}  # zin {b['r_ohm']:g}"
                f"{b['x_ohm']:+g}j SWR {rep['swr_before']:g} -> "
                f"X {rep['x_ohm']:+g} -> zin {a['r_ohm']:g}{a['x_ohm']:+g}j "
                f"SWR {rep['swr_after']:g} ({rep['n_evals']} evals)")
            self._log_blank_line()
            self._match_new_dd = new_doc.to_dict()
            self._match_report = rep
            self._match_base_hash = document_model_hash(self.doc)
            return True

        def open_match_dialog(self):
            from ..model.hashing import document_model_hash

            if self._is_surface_doc():
                self.log(
                    "error: match advisor applies to wire antennas — tune "
                    "3D surface dimensions or feed offset in Geometry"
                )
                return None

            if getattr(self, "_match_lang", None) == self.lang:
                self._match_dlg.setStyleSheet(build_qss(self._pal))
                return self._match_dlg
            old = getattr(self, "_match_dlg", None)
            if old is not None:
                old.close()
            dlg = QDialog(self)
            dlg.setStyleSheet(build_qss(self._pal))
            tr = CATALOG[self.lang]
            dlg.setWindowTitle(tr["match_title"])
            dlg.resize(460, 260)
            lay = QVBoxLayout(dlg)
            lay.setContentsMargins(14, 14, 14, 14)
            lay.setSpacing(10)
            note = QLabel(tr["match_note"])
            note.setWordWrap(True)
            note.setObjectName("MutedLabel")
            lay.addWidget(note)
            report = QLabel("")
            report.setWordWrap(True)
            lay.addWidget(report)

            def el_str(rep) -> str:
                el = rep["element"]
                if el["kind"] == "series L":
                    return (f"L = {el['value_H'] * 1e6:.4g} uH "
                            f"({el['ohms']:+.4g} ohm)")
                if el["kind"] == "series C":
                    return (f"C = {el['value_F'] * 1e12:.4g} pF "
                            f"({el['ohms']:+.4g} ohm)")
                return tr["match_noop"]

            def do_analyze() -> None:
                if not self.match_advisor():
                    report.setText(tr["we_err_refused"].format(
                        reason="see log"))
                    return
                rep = self._match_report
                b, a = rep["zin_before"], rep["zin_after"]
                report.setText(
                    f"{tr['match_lbl_before']} {b['r_ohm']:.4g}"
                    f"{b['x_ohm']:+.4g}j, SWR {rep['swr_before']:.4g}\n"
                    f"{tr['match_lbl_element']} {el_str(rep)}\n"
                    f"{tr['match_lbl_after']} {a['r_ohm']:.4g}"
                    f"{a['x_ohm']:+.4g}j, SWR {rep['swr_after']:.4g}\n"
                    f"{tr['match_lbl_evals']} {rep['n_evals']}")
                apply_btn.setEnabled(True)

            def do_apply() -> None:
                if (self.doc is None
                        or getattr(self, "_match_new_dd", None) is None
                        or getattr(self, "_match_base_hash", None)
                        != document_model_hash(self.doc)):
                    report.setText(tr["we_err_refused"].format(
                        reason="stale candidate"))
                    return
                if self.apply_candidate(
                        self._match_new_dd, "matched rjx load applied"):
                    report.setText(tr["match_applied"])
                    apply_btn.setEnabled(False)

            run_btn = QPushButton(tr["match_btn_run"])
            run_btn.setObjectName("PrimaryButton")
            apply_btn = QPushButton(tr["match_btn_apply"])
            apply_btn.setEnabled(False)
            run_btn.clicked.connect(do_analyze)
            apply_btn.clicked.connect(do_apply)
            lay.addWidget(run_btn)
            lay.addWidget(apply_btn)
            self._match_dlg = dlg
            self._match_lang = self.lang
            return dlg

        # -- series ladder (M9q) ----------------------------------------
        def _ladder_default_positions(self) -> str:
            if self.doc is None:
                return "1:B4,1:B12"
            ant = self.doc.antennas[0]
            if not ant.sources or not ant.wires:
                return "1:B4,1:B12"
            w_id = ant.sources[0].wire
            wire = next((x for x in ant.wires if x.id == w_id), ant.wires[0])
            seg = wire.seg
            if seg >= 8 or seg <= 0:
                q = max(1, (seg if seg > 0 else 16) // 4)
                return f"{wire.id}:B{q},{wire.id}:B{3 * q}"
            # Short wire (e.g. QFH seg=5): quarter points would collide.
            if any(w.id == wire.id + 1 for w in ant.wires):
                return f"{wire.id}:B1,{wire.id + 1}:B1"
            return f"{wire.id}:B1,{wire.id}:B2"

        def open_ladder_dialog(self):
            if self._is_surface_doc():
                self.log(
                    "error: wire series ladder applies to wire antennas — "
                    "tune 3D surface dimensions in Geometry"
                )
                return None
            cur_sig = None
            if self.doc is not None and self.doc.antennas:
                a0 = self.doc.antennas[0]
                cur_sig = (
                    tuple((w.id, w.seg) for w in a0.wires),
                    tuple((s.wire, s.pulse) for s in a0.sources),
                )
            if getattr(self, "_lad_lang", None) == self.lang:
                self._lad_dlg.setStyleSheet(build_qss(self._pal))
                if getattr(self, "_lad_topo_sig", None) != cur_sig:
                    self._lad_pos_edit.setText(self._ladder_default_positions())
                    self._lad_report.setText("")
                    self._lad_new_dd = self._lad_base_hash = None
                    self._lad_apply_btn.setEnabled(False)
                    self._lad_topo_sig = cur_sig
                return self._lad_dlg
            old = getattr(self, "_lad_dlg", None)
            if old is not None:
                old.close()
            dlg = QDialog(self)
            dlg.setStyleSheet(build_qss(self._pal))
            tr = CATALOG[self.lang]
            dlg.setWindowTitle(tr["lad_title"])
            dlg.resize(460, 340)
            lay = QVBoxLayout(dlg)
            lay.setContentsMargins(14, 14, 14, 14)
            lay.setSpacing(8)
            note = QLabel(tr["lad_note"])
            note.setWordWrap(True)
            note.setObjectName("MutedLabel")
            lay.addWidget(note)
            form = QFormLayout()
            form.setSpacing(6)
            tgt = QLineEdit("50+0j")
            tgt.setPlaceholderText("50+0j")
            pos = QLineEdit(self._ladder_default_positions())
            pos.setPlaceholderText("1:B4,1:B12")
            ev = QLineEdit("160")
            ev.setPlaceholderText("160")
            for key, wid in (("lad_lbl_target", tgt),
                             ("lad_lbl_positions", pos),
                             ("lad_lbl_evals", ev)):
                form.addRow(tr[key], wid)
            lay.addLayout(form)
            report = QLabel("")
            report.setObjectName("lad_report")
            report.setWordWrap(True)
            lay.addWidget(report)

            def do_run() -> None:
                self._lad_new_dd = self._lad_base_hash = None
                apply_btn.setEnabled(False)
                if self.doc is None:
                    report.setText(tr["we_err_refused"].format(
                        reason="no project"))
                    return
                try:
                    target = complex(tgt.text())
                    positions = []
                    for raw in pos.text().split(","):
                        w, _, p = raw.partition(":")
                        positions.append((int(w.strip()), p.strip()))
                    budget = int(ev.text())
                except ValueError as exc:
                    report.setText(tr["we_err_refused"].format(
                        reason=str(exc)))
                    return
                from ..analysis.matching import match_series_ladder
                from ..model.hashing import document_model_hash

                try:
                    new_doc, rep = match_series_ladder(
                        self.doc, self._active_freq_hz(), target,
                        positions, max_evals=budget,
                        backend=self._matching_backend(),
                        multi_source="symmetric",
                        replace_source_loads=True)
                except ValueError as exc:
                    report.setText(tr["we_err_refused"].format(
                        reason=str(exc)))
                    return
                self._lad_new_dd = new_doc.to_dict()
                self._lad_base_hash = document_model_hash(self.doc)
                lines = [f"{tr['smith_lbl_target']} "
                         f"{target.real:.4g}{target.imag:+.4g}j"]
                for el in rep["elements"]:
                    lines.append(
                        f"wire {el['wire']} pulse {el['pulse']}: "
                        f"x = {el['x_ohm']:+.4g}")
                v = rep["zin_verified"]
                lines.append(
                    f"{tr['smith_lbl_verified']} {v['r_ohm']:.4g}"
                    f"{v['x_ohm']:+.4g}j "
                    f"(rel {rep['verify_rel_err']:.2g}, "
                    f"{tr['match_lbl_evals']} {rep['n_evals']})")
                report.setText("\n".join(lines))
                apply_btn.setEnabled(True)
                # Sync ladder candidate with embedded Smith chart & Apply Match button
                st = self._emb_smith_state
                st["dd"] = self._lad_new_dd
                st["h"] = self._lad_base_hash
                st["action"] = "ladder rjx loads applied (Smith)"
                zref = float(self.doc.setup.zref_ohm)
                self.smith_plot.set_target(
                    smith_gamma(complex(v["r_ohm"], v["x_ohm"]), zref))
                self._overlay_smith_match_trace(self._lad_new_dd)
                hud = (
                    f"{tr['smith_lbl_verified']} {v['r_ohm']:.4g}"
                    f"{v['x_ohm']:+.4g}j Ω "
                    f"(rel {rep['verify_rel_err']:.2g})"
                )
                if rep.get("n_sources", 1) > 1:
                    hud += f" (×{rep['n_sources']} ports)"
                self.smith_hud_lbl.setText(hud)
                self.smith_apply_btn.setEnabled(True)

            def do_apply() -> None:
                from ..model.hashing import document_model_hash

                if (self.doc is None or self._lad_new_dd is None
                        or self._lad_base_hash
                        != document_model_hash(self.doc)):
                    report.setText(tr["we_err_refused"].format(
                        reason="stale candidate"))
                    return
                saved_mg, saved_midx = self.smith_plot.match_data()
                saved_sweep = self._last_sweep
                saved_target = getattr(self.smith_plot, "_target", None)
                if self.apply_candidate(
                        self._lad_new_dd, "ladder rjx loads applied"):
                    report.setText(tr["lad_applied"])
                    apply_btn.setEnabled(False)
                    self._lad_new_dd = self._lad_base_hash = None
                    self._emb_smith_state["dd"] = None
                    self._emb_smith_state["h"] = None
                    self.smith_apply_btn.setEnabled(False)
                    if saved_sweep is not None and saved_mg:
                        tr2 = CATALOG[self.lang]
                        zref = (float(self.doc.setup.zref_ohm)
                                if self.doc is not None else 50.0)
                        gammas = [smith_gamma(p.zin_ohm, zref)
                                  for p in saved_sweep.points]
                        freqs_hz = [p.freq_hz for p in saved_sweep.points]
                        foot = tr2["smith_foot"].format(
                            n=len(gammas),
                            f0=saved_sweep.points[0].freq_hz / 1e6,
                            f1=saved_sweep.points[-1].freq_hz / 1e6)
                        self.smith_plot.set_points(
                            gammas, zref,
                            tr2["smith_title"].format(zref=zref),
                            tr2["smith_none"], foot, freqs_hz=freqs_hz)
                        self.smith_plot.set_match_trace(saved_mg, saved_midx)
                        self.smith_plot.set_target(saved_target)
                    self.smith_hud_lbl.setText(tr["smith_applied_target"])

            run_btn = QPushButton(tr["match_btn_run"])
            run_btn.setObjectName("PrimaryButton")
            apply_btn = QPushButton(tr["lad_btn_apply"])
            apply_btn.setEnabled(False)
            run_btn.clicked.connect(do_run)
            apply_btn.clicked.connect(do_apply)
            lay.addWidget(run_btn)
            lay.addWidget(apply_btn)
            self._lad_pos_edit = pos
            self._lad_report = report
            self._lad_apply_btn = apply_btn
            self._lad_topo_sig = cur_sig
            self._lad_dlg = dlg
            self._lad_lang = self.lang
            return dlg

        # -- lossy pad (M9r) --------------------------------------------
        def open_pad_dialog(self):
            if self._is_surface_doc():
                self.log(
                    "error: wire lossy pad applies to wire antennas"
                )
                return None
            if getattr(self, "_pad_lang", None) == self.lang:
                self._pad_dlg.setStyleSheet(build_qss(self._pal))
                return self._pad_dlg
            old = getattr(self, "_pad_dlg", None)
            if old is not None:
                old.close()
            dlg = QDialog(self)
            dlg.setStyleSheet(build_qss(self._pal))
            tr = CATALOG[self.lang]
            dlg.setWindowTitle(tr["pad_title"])
            dlg.resize(440, 260)
            lay = QVBoxLayout(dlg)
            lay.setContentsMargins(14, 14, 14, 14)
            lay.setSpacing(8)
            note = QLabel(tr["pad_note"])
            note.setWordWrap(True)
            note.setObjectName("MutedLabel")
            lay.addWidget(note)
            form = QFormLayout()
            form.setSpacing(6)
            zr = QLineEdit(
                f"{self.doc.setup.zref_ohm:g}" if self.doc else "50")
            zr.setPlaceholderText("50")
            form.addRow(tr["pad_lbl_zref"], zr)
            lay.addLayout(form)
            report = QLabel("")
            report.setObjectName("pad_report")
            report.setWordWrap(True)
            lay.addWidget(report)

            def do_run() -> None:
                self._pad_new_dd = self._pad_base_hash = None
                apply_btn.setEnabled(False)
                if self.doc is None:
                    report.setText(tr["we_err_refused"].format(
                        reason="no project"))
                    return
                try:
                    zref = float(zr.text())
                except ValueError as exc:
                    report.setText(tr["we_err_refused"].format(
                        reason=str(exc)))
                    return
                from ..analysis.matching import pad_match
                from ..model.hashing import document_model_hash

                try:
                    new_doc, rep = pad_match(
                        self.doc, self.doc.meta.freq_hz, zref_ohm=zref)
                except ValueError as exc:
                    report.setText(tr["we_err_refused"].format(
                        reason=str(exc)))
                    return
                self._pad_new_dd = new_doc.to_dict()
                self._pad_base_hash = document_model_hash(self.doc)
                p, a = rep["pad"], rep["zin_after"]
                report.setText(
                    f"{tr['pad_lbl_pad']} r={p['r_ohm']:.4g}, "
                    f"x={p['x_ohm']:+.4g}\n"
                    f"{tr['pad_lbl_eff']} "
                    f"{rep['efficiency'] * 100:.4g}% "
                    f"({tr['pad_lbl_loss']} "
                    f"{rep['pad_dissipated_fraction'] * 100:.4g}%)\n"
                    f"{tr['smith_lbl_verified']} {a['r_ohm']:.4g}"
                    f"{a['x_ohm']:+.4g}j "
                    f"(rel {rep['verify_rel_err']:.2g})")
                apply_btn.setEnabled(True)

            def do_apply() -> None:
                from ..model.hashing import document_model_hash

                if (self.doc is None or self._pad_new_dd is None
                        or self._pad_base_hash
                        != document_model_hash(self.doc)):
                    report.setText(tr["we_err_refused"].format(
                        reason="stale candidate"))
                    return
                if self.apply_candidate(
                        self._pad_new_dd, "pad rjx load applied"):
                    report.setText(tr["pad_applied"])
                    apply_btn.setEnabled(False)
                    self._pad_new_dd = self._pad_base_hash = None

            run_btn = QPushButton(tr["match_btn_run"])
            run_btn.setObjectName("PrimaryButton")
            apply_btn = QPushButton(tr["pad_btn_apply"])
            apply_btn.setEnabled(False)
            run_btn.clicked.connect(do_run)
            apply_btn.clicked.connect(do_apply)
            lay.addWidget(run_btn)
            lay.addWidget(apply_btn)
            self._pad_dlg = dlg
            self._pad_lang = self.lang
            return dlg

        # -- modal wire / 3D surface editor (M9f+) ----------------------
        def edit_selected_wire(self):
            from .wire_editor import (
                build_surface_editor_dialog,
                build_wire_editor_dialog,
            )

            if self._is_surface_doc():
                prev = getattr(self, "_wire_editor_dlg", None)
                if prev is not None:
                    with contextlib.suppress(Exception):
                        prev.close()
                dlg = build_surface_editor_dialog(self, lang=self.lang)
                if dlg is not None:
                    self._wire_editor_dlg = dlg
                    self._present_dialog(dlg)
                return dlg
            self._wire_click_edit_timer.stop()
            self._pending_wire_edit_cell = None
            self._close_wire_inline_editor()
            self._commit_wire_table_if_changed(auto_solve=False)
            row = self.wire_table.currentRow()
            if row < 0 and self.wire_table.rowCount() >= 1:
                row = 0
                self.wire_table.setCurrentCell(0, 0)
                self.wire_table.selectRow(0)
            dlg = build_wire_editor_dialog(self, row, lang=self.lang)
            if dlg is not None:
                self._wire_editor_dlg = dlg
                self._present_dialog(dlg)
            return dlg

        def open_compare_dialog(self):
            from .compare_dialog import CompareSolversDialog

            dlg = getattr(self, "_compare_dlg", None)
            if dlg is None:
                dlg = CompareSolversDialog(
                    self, self, palette=self._pal, lang=self.lang
                )
                dlg.backend_chosen.connect(self._on_compare_backend_chosen)
                self._compare_dlg = dlg
            else:
                dlg.apply_palette(self._pal)
                dlg.retranslate_ui(self.lang)
                dlg._rows = []
                dlg.table.setRowCount(0)
            return dlg

        def open_verify_mesh_dialog(
            self, *, initial_tab: int = 0, auto_run: bool = False
        ):
            from ..model.hashing import document_model_hash
            from .verify_mesh_dialog import VerifyMeshDialog

            if self.doc is None:
                self.log("error: no project loaded")
                return None
            cur_hash = document_model_hash(self.doc)
            init_rep = (
                self._last_convergence_report
                if (
                    self._last_convergence_report is not None
                    and self._last_convergence_report.active_model_hash == cur_hash
                )
                else None
            )
            init_audit = (
                self._last_validity_audit
                if (
                    self._last_validity_audit is not None
                    and self._last_validity_audit.model_hash == cur_hash
                )
                else None
            )
            freq = self._active_freq_hz()
            backend = self.backend_combo.current_backend()
            self._log_action(
                f"emfieldbench verify-mesh {self.project_path or '<project>'} "
                f"--freq {freq:g} --backend {backend}"
            )
            dlg = VerifyMeshDialog(
                self.doc,
                freq,
                backend=backend,
                initial_audit=init_audit,
                initial_report=init_rep,
                initial_tab=initial_tab,
                auto_run=auto_run,
                lang=self.lang,
                pal=self._pal,
                parent=self,
            )
            dlg.verification_completed.connect(self._on_verify_mesh_completed)
            dlg.apply_refined_requested.connect(self._on_apply_refined_mesh)
            self._verify_mesh_dlg = dlg
            return dlg

        def _on_apply_refined_mesh(self, refined_doc) -> None:
            if refined_doc is None or self.doc is None:
                return
            self._push_history()
            self._commit_doc(refined_doc, "verify-mesh apply refined")
            self.analyze_all()

        def _on_verify_mesh_completed(self, report) -> None:
            self._last_convergence_report = report
            is_coarsen = report.refinement_details.get("direction") == "coarsen"
            self._last_validity_audit = (
                report.refined_audit if is_coarsen else report.baseline_audit
            )
            self._refresh_trust_ui()
            self.log(f"verify-mesh: {report.compact_stamp('en')}")

        def _on_compare_backend_chosen(self, code: str) -> None:
            if not self.backend_combo.is_backend_enabled(code):
                return
            self.backend_combo.set_backend(code)
            if self.doc is not None:
                self._mark_pending()

        # -- optimizer window (M9e) -------------------------------------
        def open_optimizer(self):
            from .optimizer_dlg import build_optimizer_dialog

            if self._is_surface_doc():
                self.log(
                    "error: wire endpoint optimizer applies to wire antennas — "
                    "adjust 3D surface dimensions directly in Geometry"
                )
                return None
            if getattr(self, "_opt_lang", None) != self.lang:
                old = getattr(self, "_opt_dlg", None)
                if old is not None:
                    old.close()
                self._opt_dlg = build_optimizer_dialog(
                    self, self, lang=self.lang)
                self._opt_lang = self.lang
            else:
                self._opt_dlg.setStyleSheet(build_qss(self._pal))
                self._opt_dlg.refresh_from_doc()
            return self._opt_dlg

        def _optimizer_specs(self, dlg):
            from ..analysis.optimizer import WireCoordParam

            specs = []
            for i in range(dlg.param_table.rowCount()):
                try:
                    cells = [dlg.param_table.item(i, c)
                             and dlg.param_table.item(i, c).text().strip()
                             for c in range(5)]
                    if not all(cells):
                        raise ValueError("all five fields are required")
                    specs.append(WireCoordParam(
                        int(cells[0]), cells[1], cells[2],
                        (float(cells[3]), float(cells[4]))))
                except (ValueError, TypeError) as exc:
                    self.log(f"error: optimizer param row {i + 1}: {exc}")
                    return None
            if not specs:
                self.log("error: optimizer needs at least one parameter")
                return None
            return specs

        def optimize_start(self, dlg) -> bool:
            from ..model.hashing import document_model_hash

            if self.doc is None:
                self.log("error: no project loaded")
                return False
            specs = self._optimizer_specs(dlg)
            if specs is None:
                return False
            freq_mhz = self._read_float(dlg.freq_edit, "frequency [MHz]")
            zref = self._read_float(dlg.zref_edit, "zref [ohm]")
            evals = self._read_float(dlg.evals_edit, "max evaluations")
            if not freq_mhz or not zref or not evals or int(evals) < 1:
                return False
            freq_hz, zref, max_evals = freq_mhz * 1e6, zref, int(evals)
            backend = dlg.backend_combo.current_backend()
            doc = self.doc
            dlg._base_hash = document_model_hash(doc)
            param_strs = [f"{s.wire_id}:{s.endpoint}:{s.axis}:"
                          f"{s.bounds[0]:g}:{s.bounds[1]:g}" for s in specs]
            self._log_action(
                f"emfieldbench optimize "
                f"{self.project_path or '<project>'} "
                + " ".join(f"--param {p}" for p in param_strs)
                + f" --freq {freq_hz:g} --zref {zref:g}"
                  f" --max-evals {max_evals} --backend {backend}")

            def run():
                from ..analysis.optimizer import optimize_swr

                return optimize_swr(
                    doc, specs, freq_hz=freq_hz, zref_ohm=zref,
                    max_evals=max_evals, backend=backend)

            def on_ok(res) -> None:
                dlg.show_result(res)
                self.log(
                    f"optimize: best SWR {res.swr:.4f} in "
                    f"{res.evals} evals"
                )
                self._log_blank_line()
                self._set_banner("synced")

            def on_fail(msg: str) -> None:
                dlg.show_failure(msg)
                self._on_failed(msg)

            def on_cancel() -> None:
                dlg.show_failure("stopped by user")
                self._on_cancelled()

            ok = self._start(run, on_ok, on_fail, on_cancel=on_cancel)
            if ok:
                self.log(f"optimize: {max_evals}-eval budget via "
                         f"{backend} (each eval = full gated solve)")
            return ok

        def optimize_apply_best(self, dlg) -> bool:
            from ..model.hashing import document_model_hash

            best = getattr(dlg, "_best_doc", None)
            if best is None or self.doc is None:
                self.log("error: no optimizer result to apply")
                return False
            base_h = getattr(dlg, "_base_hash", None)
            if base_h is not None and base_h != document_model_hash(self.doc):
                self.log("error: optimizer result is stale (document changed) "
                         "— nothing committed")
                return False
            self._push_history()
            self._log_action(
                f"emfieldbench check {self.project_path or '<project>'} "
                f"(verification of GUI-applied optimizer result)")
            self._commit_doc(best, "optimizer best applied")
            return True

        # -- File & Export Dialogs (FilterBench Documents-folder convention) --
        def _default_save_dir(self, *, for_export: bool = False) -> Path:
            """Default directory for Open/Save/Export dialogs (matches FilterBench):
            - Exports: last_export_dir -> open project folder -> Documents
            - Projects: open project folder -> Documents (~/Documents, fallback ~)
            """
            if for_export:
                raw = str(self._settings.last_export_dir or "").strip()
                if raw:
                    cand = Path(raw).expanduser()
                    if cand.is_dir():
                        return cand
            if self.project_path:
                parent = Path(self.project_path).parent
                if parent.is_dir():
                    return parent
            return default_documents_dir()

        def _start_dir(self, *, for_export: bool = True) -> str:
            return str(self._default_save_dir(for_export=for_export))

        def _remember_dir(self, path: str) -> None:
            folder = Path(path).expanduser().parent
            if folder.is_dir():
                self._settings.last_export_dir = str(folder)
                self._save_settings_if_enabled()

        def _stamped_filename(
            self,
            stem: str,
            ext: str,
            *,
            now: datetime.datetime | None = None,
        ) -> str:
            """Return ``<stem>_YYYYMMDD_HHMMSS<ext>`` when timestamping is enabled."""
            clean_ext = ext if (not ext or ext.startswith(".")) else f".{ext}"
            if getattr(self._settings, "timestamp_filenames", True):
                ts = (now or datetime.datetime.now()).strftime("%Y%m%d_%H%M%S")
                return f"{stem}_{ts}{clean_ext}"
            return f"{stem}{clean_ext}"

        def _default_export_path(
            self,
            stem: str,
            ext: str,
            *,
            for_export: bool = True,
        ) -> str:
            base_dir = self._default_save_dir(for_export=for_export)
            return str(base_dir / self._stamped_filename(stem, ext))

        def _default_project_save_path(self) -> str:
            if self.project_path:
                return str(Path(self.project_path))
            base_dir = self._default_save_dir(for_export=False)
            raw_stem = (
                self._last_applied_preset_key
                or (self.doc.meta.name if self.doc is not None else "")
                or "antenna"
            )
            slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(raw_stem).strip()).strip("_").lower()
            if not slug or slug in ("untitled_project", "untitled_dipole"):
                slug = "antenna"
            if self.doc is not None:
                f_mhz = self._active_freq_hz() / 1e6
                stem = f"emfieldbench_{slug}_{f_mhz:g}MHz"
            else:
                stem = f"emfieldbench_{slug}"
            fname = self._stamped_filename(stem, PROJECT_EXTENSION)
            return str(base_dir / fname)

        def _dialog_open(self) -> None:
            path, _ = QFileDialog.getOpenFileName(
                self, self.T("dlg_open_title"),
                str(self._default_save_dir(for_export=False)),
                f"EMFieldBench projects (*{PROJECT_EXTENSION} *.afb.json *.json);;"
                "Wire antenna models (*.maa *.mma);;All files (*)",
            )
            if path:
                self.open_project(path)

        def import_cad_mesh_document(
            self,
            doc: AntennaDocument,
            *,
            cli_args: list[str] | None = None,
            source_path: str | Path | None = None,
        ) -> bool:
            """Adopt a validated ``imported_mesh`` document and log exact CLI parity."""
            import shlex

            if cli_args:
                self._log_action(" ".join(shlex.quote(str(a)) for a in cli_args))
            elif source_path:
                self._log_action(
                    f"emfieldbench import-mesh {shlex.quote(str(source_path))} <project>"
                )
            self._project_name = str(doc.meta.name or "imported-mesh")
            self._project_dirty = True
            if self._pinned_experimental_backend is not None:
                self._pinned_experimental_backend = None
                self._rebuild_backend_combos()
            will_auto = bool(self._auto_compute and not self._in_init)
            self._adopt(
                doc, None, cli=None, will_auto_solve=will_auto, reset_backend=True
            )
            self._set_last_applied_preset(None)
            self._project_dirty = True
            self._sync_doc_capability_states()
            self._update_window_title()
            self._update_status()
            if will_auto:
                self.analyze_all(preserve_view=False)
            return True

        def import_cad_mesh_dialog(
            self, initial_path: str | Path | None = None
        ) -> bool:
            """Open the modal 3D CAD surface mesh import dialog (.stl / .obj)."""
            from .cad_import_dialog import CadMeshImportDialog

            dlg = CadMeshImportDialog(
                default_freq_hz=self._active_freq_hz(),
                default_zref_ohm=(
                    float(self.doc.setup.zref_ohm)
                    if self.doc is not None
                    else float(self._settings.default_zref_ohm)
                ),
                initial_path=initial_path,
                palette=self._pal,
                lang=self.lang,
                parent=self,
            )
            if dlg.exec() != QDialog.DialogCode.Accepted or dlg.result_document is None:
                return False
            src = dlg.ed_path.text().strip()
            if src:
                self._remember_dir(src)
            return self.import_cad_mesh_document(
                dlg.result_document,
                cli_args=dlg.result_cli_args,
                source_path=src or None,
            )

        def _dialog_open_maa(self) -> None:
            path, _ = QFileDialog.getOpenFileName(
                self, self.T("dlg_import_maa"),
                str(self._default_save_dir(for_export=True)),
                "Wire antenna models (*.maa *.mma);;All files (*)",
            )
            if path:
                self._remember_dir(path)
                self.import_maa(path)

        def _dialog_save_as(self) -> None:
            default = self._default_project_save_path()
            path, _ = QFileDialog.getSaveFileName(
                self, self.T("dlg_save_title"), default,
                f"EMFieldBench projects (*{PROJECT_EXTENSION});;"
                "JSON files (*.json);;All files (*)",
            )
            if path:
                self.save_project(path)

        def _dialog_export_maa(self) -> None:
            path, _ = QFileDialog.getSaveFileName(
                self, self.T("dlg_export_maa"),
                self._default_export_path("model", ".maa", for_export=True),
                "Wire antenna models (*.maa)",
            )
            if path:
                self._remember_dir(path)
                if self.export_maa(path):
                    self._toast.show_message(self.T("toast_exported"))

        def export_pdf(self, path: str) -> bool:
            if self.doc is None:
                self.log("error: no project loaded")
                return False
            doc = self.doc
            freq = self._active_freq_hz()
            backend = self.backend_combo.current_backend()
            lang = self.lang
            self._log_action(
                f"emfieldbench report {self.project_path or '<project>'} "
                f"--out {path} --freq {freq:g} --backend {backend} "
                f"--lang {lang}")

            from ..model.hashing import document_model_hash

            cur_hash = document_model_hash(doc)
            pre_conv = (
                self._last_convergence_report.to_dict()
                if (
                    self._last_convergence_report is not None
                    and self._last_convergence_report.active_model_hash == cur_hash
                )
                else None
            )

            def run():
                from ..io.report import collect_report_data, write_pdf_report

                payload = collect_report_data(
                    doc,
                    freq_hz=freq,
                    backend=backend,
                    precomputed_convergence=pre_conv,
                )
                return write_pdf_report(payload, path, lang=lang)

            def ok(out_p) -> None:
                self.log(f"report written: {out_p}")
                self._set_banner("synced")
                self._toast.show_message(self.T("toast_exported"))

            return self._start(run, ok)

        def _dialog_export_pdf(self) -> None:
            if self.doc is None:
                self.log("error: no project loaded")
                return
            path, _ = QFileDialog.getSaveFileName(
                self, self.T("dlg_export_pdf"),
                self._default_export_path("report", ".pdf", for_export=True),
                "PDF documents (*.pdf)")
            if not path:
                return
            self._remember_dir(path)
            self.export_pdf(path)

        def export_s1p(self, path: str) -> bool:
            if self.doc is None:
                self.log("error: no project loaded")
                return False
            if self._last_sweep is None:
                self.log("error: export s1p: run a sweep first")
                return False
            from ..io.exports import write_touchstone_s1p

            ds = self._last_sweep
            try:
                write_touchstone_s1p(
                    path,
                    [p.freq_hz for p in ds.points],
                    [p.zin_ohm for p in ds.points],
                    ds.zref_ohm,
                )
            except Exception as exc:  # noqa: BLE001
                self.log(f"error: export s1p: {exc}")
                return False
            self._log_action(
                f"emfieldbench export {self.project_path or '<project>'} "
                f"touchstone --out {path}")
            self.log(f"exported Touchstone .s1p: {path}")
            self._toast.show_message(self.T("toast_exported"))
            return True

        def _dialog_export_s1p(self) -> None:
            if self.doc is None:
                self.log("error: no project loaded")
                return
            if self._last_sweep is None:
                self.log("error: export s1p: run a sweep first")
                return
            path, _ = QFileDialog.getSaveFileName(
                self, self.T("dlg_export_s1p"),
                self._default_export_path("antenna", ".s1p", for_export=True),
                "Touchstone 1-port (*.s1p)")
            if not path:
                return
            self._remember_dir(path)
            self.export_s1p(path)

        def export_sweep_csv(self, path: str) -> bool:
            if self.doc is None or self._last_sweep is None:
                self.log("error: export sweep CSV: run a sweep first")
                return False
            from ..io.exports import write_sweep_csv

            try:
                write_sweep_csv(self._last_sweep, path)
            except Exception as exc:  # noqa: BLE001
                self.log(f"error: export sweep CSV: {exc}")
                return False
            self._log_action(
                f"emfieldbench sweep {self.project_path or '<project>'} "
                f"--out {path}")
            self.log(f"exported sweep CSV: {path}")
            self._toast.show_message(self.T("toast_exported"))
            return True

        def _dialog_export_sweep(self) -> None:
            if self.doc is None or self._last_sweep is None:
                self.log("error: export sweep CSV: run a sweep first")
                return
            path, _ = QFileDialog.getSaveFileName(
                self, self.T("dlg_export_csv"),
                self._default_export_path("sweep", ".csv", for_export=True),
                "CSV files (*.csv)")
            if not path:
                return
            self._remember_dir(path)
            self.export_sweep_csv(path)

        def export_currents_csv(self, path: str) -> bool:
            if self.doc is None:
                self.log("error: no project loaded")
                return False
            if self._is_surface_doc():
                self.log(
                    "error: wire currents CSV export applies to wire models only"
                )
                return False
            doc = self.doc
            freq = self._active_freq_hz()
            backend = self.backend_combo.current_backend()
            self._log_action(
                f"emfieldbench export {self.project_path or '<project>'} "
                f"currents --backend {backend} --out {path}")

            def run():
                from ..discretization.segment import discretize_document
                from ..io.exports import write_currents_csv
                from ..solver import get_backend
                from ..solver.protocol import SolveProblem, SolverOptions

                sol = get_backend(backend).solve(
                    SolveProblem(document=doc, freq_hz=freq),
                    SolverOptions(backend=backend, precision="fp64"))
                model = discretize_document(doc, freq)
                return write_currents_csv(
                    model, sol.currents, path, provenance=sol.provenance)

            def ok(out_p) -> None:
                self.log(f"exported currents CSV: {out_p}")
                self._set_banner("synced")
                self._toast.show_message(self.T("toast_exported"))

            return self._start(run, ok)

        def _dialog_export_currents(self) -> None:
            if self.doc is None:
                self.log("error: no project loaded")
                return
            path, _ = QFileDialog.getSaveFileName(
                self, self.T("dlg_export_csv"),
                self._default_export_path("currents", ".csv", for_export=True),
                "CSV files (*.csv)")
            if not path:
                return
            self._remember_dir(path)
            self.export_currents_csv(path)

        def export_farfield_csv(self, path: str) -> bool:
            if self.doc is None:
                self.log("error: no project loaded")
                return False
            doc = self.doc
            freq = self._active_freq_hz()
            backend = self.backend_combo.current_backend()
            self._log_action(
                f"emfieldbench farfield {self.project_path or '<project>'} "
                f"--freq {freq:g} --backend {backend} --out {path}")

            def run():
                from ..discretization.segment import discretize_document
                from ..fields.farfield import (
                    compute_far_field,
                    compute_surface_far_field,
                )
                from ..io.exports import write_farfield_csv
                from ..solver import get_backend
                from ..solver.protocol import SolveProblem, SolverOptions

                zen = np.repeat(np.linspace(0.0, 180.0, 37), 72)
                az = np.tile(np.linspace(0.0, 355.0, 72), 37)
                sol = get_backend(backend).solve(
                    SolveProblem(document=doc, freq_hz=freq),
                    SolverOptions(backend=backend, precision="fp64"))
                if doc.has_surface and not any(a.wires for a in doc.antennas):
                    ds = compute_surface_far_field(
                        doc,
                        sol.effective_currents(),
                        sol.provenance,
                        freq_hz=freq,
                        p_acc_w=float(sol.diagnostics.get("p_acc_w", 0.0)),
                        zenith_deg=zen,
                        azimuth_deg=az,
                        rear_sector_deg=float(doc.setup.fb_rear_sector_deg),
                    )
                else:
                    model = discretize_document(doc, freq)
                    ds = compute_far_field(
                        model, sol.effective_currents(), sol.provenance, zin=sol.zin,
                        feed_segment=int(model.feeds[0].segment),
                        zenith_deg=zen, azimuth_deg=az,
                        rear_sector_deg=float(doc.setup.fb_rear_sector_deg))
                return write_farfield_csv(ds, path)

            def ok(out_p) -> None:
                self.log(f"exported far-field CSV: {out_p}")
                self._set_banner("synced")
                self._toast.show_message(self.T("toast_exported"))

            return self._start(run, ok)

        def _dialog_export_farfield(self) -> None:
            if self.doc is None:
                self.log("error: no project loaded")
                return
            path, _ = QFileDialog.getSaveFileName(
                self, self.T("dlg_export_csv"),
                self._default_export_path("farfield", ".csv", for_export=True),
                "CSV files (*.csv)")
            if not path:
                return
            self._remember_dir(path)
            self.export_farfield_csv(path)

        # -- Context-aware chart export handlers (RESULTS Export ▾) --------
        def export_pattern_png(self, path: str) -> bool:
            if not hasattr(self, "pattern_plot") or not self.pattern_plot.has_data():
                return False
            ok = bool(self.pattern_plot.save_png(path))
            if ok:
                self.log(f"exported pattern PNG: {path}")
                self._toast.show_message(self.T("toast_exported"))
            return ok

        def _dialog_export_pattern_png(self) -> None:
            path, _ = QFileDialog.getSaveFileName(
                self,
                self.T("res_exp_png"),
                self._default_export_path("pattern_2d", ".png", for_export=True),
                "PNG images (*.png)",
            )
            if not path:
                return
            self._remember_dir(path)
            self.export_pattern_png(path)

        def export_pattern_cut_csv(self, path: str) -> bool:
            if not hasattr(self, "pattern_plot") or not self.pattern_plot.has_data():
                return False
            ok = bool(self.pattern_plot.save_cut_csv(path))
            if ok:
                self.log(f"exported pattern cut CSV: {path}")
                self._toast.show_message(self.T("toast_exported"))
            return ok

        def _dialog_export_pattern_cut_csv(self) -> None:
            path, _ = QFileDialog.getSaveFileName(
                self,
                self.T("res_exp_pat_cut_csv"),
                self._default_export_path("pattern_cut", ".csv", for_export=True),
                "CSV files (*.csv)",
            )
            if not path:
                return
            self._remember_dir(path)
            self.export_pattern_cut_csv(path)

        def export_3d_png(self, path: str) -> bool:
            vp = getattr(self, "viewport", None)
            if vp is None or vp.scene is None:
                return False
            ok = bool(vp.save_screenshot(path))
            if ok:
                self.log(f"exported 3D view PNG: {path}")
                self._toast.show_message(self.T("toast_exported"))
            return ok

        def _dialog_export_3d_png(self) -> None:
            mode = getattr(self, "_v3d_mode", "pattern")
            stem = (
                "pattern_3d"
                if mode == "pattern"
                else ("currents_3d" if mode == "currents" else "mesh_3d")
            )
            path, _ = QFileDialog.getSaveFileName(
                self,
                self.T("res_exp_png"),
                self._default_export_path(stem, ".png", for_export=True),
                "PNG images (*.png)",
            )
            if not path:
                return
            self._remember_dir(path)
            self.export_3d_png(path)

        def export_surface_currents_csv(self, path: str) -> bool:
            vp = getattr(self, "viewport", None)
            sc = vp.scene if vp is not None else None
            if (
                sc is None
                or sc.get("kind") != "surface"
                or sc.get("j_mag") is None
            ):
                return False
            from ..io.exports import write_surface_currents_csv

            ctrs = sc.get("tri_centroids")
            if ctrs is None:
                topo = sc.get("topology")
                ctrs = (
                    topo.tri_centroids
                    if topo is not None
                    else np.zeros((len(sc["j_mag"]), 3), dtype=float)
                )
            write_surface_currents_csv(
                ctrs, sc["j_mag"], path, rho_mag=sc.get("rho_mag")
            )
            self.log(f"exported surface currents CSV: {path}")
            self._toast.show_message(self.T("toast_exported"))
            return True

        def _dialog_export_surface_currents_csv(self) -> None:
            path, _ = QFileDialog.getSaveFileName(
                self,
                self.T("res_exp_surf_currents_csv"),
                self._default_export_path("surface_currents", ".csv", for_export=True),
                "CSV files (*.csv)",
            )
            if not path:
                return
            self._remember_dir(path)
            self.export_surface_currents_csv(path)

        def export_surface_mesh_stl(self, path: str) -> bool:
            vp = getattr(self, "viewport", None)
            sc = vp.scene if vp is not None else None
            topo = sc.get("topology") if sc is not None else None
            if topo is None or len(topo.tris) == 0:
                return False
            from ..io.exports import write_surface_mesh_stl

            write_surface_mesh_stl(
                topo.verts,
                topo.tris,
                path,
                solid_name=str(sc.get("template") or "emfieldbench_surface"),
            )
            self.log(f"exported 3D surface STL: {path}")
            self._toast.show_message(self.T("toast_exported"))
            return True

        def _dialog_export_surface_mesh_stl(self) -> None:
            path, _ = QFileDialog.getSaveFileName(
                self,
                self.T("res_exp_mesh_stl"),
                self._default_export_path("antenna_mesh", ".stl", for_export=True),
                "STL 3D Mesh (*.stl)",
            )
            if not path:
                return
            self._remember_dir(path)
            self.export_surface_mesh_stl(path)

        def export_smith_png(self, path: str) -> bool:
            if not hasattr(self, "smith_plot") or not self.smith_plot.has_data():
                return False
            ok = bool(self.smith_plot.save_png(path))
            if ok:
                self.log(f"exported Smith chart PNG: {path}")
                self._toast.show_message(self.T("toast_exported"))
            return ok

        def _dialog_export_smith_png(self) -> None:
            path, _ = QFileDialog.getSaveFileName(
                self,
                self.T("res_exp_png"),
                self._default_export_path("smith_chart", ".png", for_export=True),
                "PNG images (*.png)",
            )
            if not path:
                return
            self._remember_dir(path)
            self.export_smith_png(path)

        def export_sweep_png(self, path: str) -> bool:
            if not hasattr(self, "sweep_plot") or self._last_sweep is None:
                return False
            ok = bool(self.sweep_plot.save_png(path))
            if ok:
                self.log(f"exported sweep chart PNG: {path}")
                self._toast.show_message(self.T("toast_exported"))
            return ok

        def _dialog_export_sweep_png(self) -> None:
            path, _ = QFileDialog.getSaveFileName(
                self,
                self.T("res_exp_png"),
                self._default_export_path("sweep_swr", ".png", for_export=True),
                "PNG images (*.png)",
            )
            if not path:
                return
            self._remember_dir(path)
            self.export_sweep_png(path)

        def export_tdr_png(self, path: str) -> bool:
            if not hasattr(self, "tdr_plot") or not self.tdr_plot.has_data():
                return False
            ok = bool(self.tdr_plot.save_png(path))
            if ok:
                self.log(f"exported TDR chart PNG: {path}")
                self._toast.show_message(self.T("toast_exported"))
            return ok

        def _dialog_export_tdr_png(self) -> None:
            is_spec = bool(
                hasattr(self, "tdr_plot")
                and getattr(self.tdr_plot, "_view_mode", "profile") == "spectrogram"
            )
            stem = "tdr_wavelet" if is_spec else "tdr_profile"
            path, _ = QFileDialog.getSaveFileName(
                self,
                self.T("res_exp_png"),
                self._default_export_path(stem, ".png", for_export=True),
                "PNG images (*.png)",
            )
            if not path:
                return
            self._remember_dir(path)
            self.export_tdr_png(path)

        def export_tdr_csv(self, path: str) -> bool:
            if not hasattr(self, "tdr_plot") or not self.tdr_plot.has_data():
                return False
            ok = bool(self.tdr_plot.save_csv(path))
            if ok:
                self.log(f"exported TDR CSV: {path}")
                self._toast.show_message(self.T("toast_exported"))
            return ok

        def _dialog_export_tdr_csv(self) -> None:
            is_spec = bool(
                hasattr(self, "tdr_plot")
                and getattr(self.tdr_plot, "_view_mode", "profile") == "spectrogram"
            )
            stem = "tdr_wavelet" if is_spec else "tdr_profile"
            title = self.T("res_exp_wavelet_csv" if is_spec else "res_exp_tdr_csv")
            path, _ = QFileDialog.getSaveFileName(
                self,
                title,
                self._default_export_path(stem, ".csv", for_export=True),
                "CSV files (*.csv)",
            )
            if not path:
                return
            self._remember_dir(path)
            self.export_tdr_csv(path)

        def export_multiport_csv(self, path: str) -> bool:
            if self._last_s_params is None:
                return False
            from ..io.exports import write_multiport_csv

            write_multiport_csv(
                self._last_s_params, path, mimo_report=self._last_mimo
            )
            self.log(f"exported Multi-Port S-Matrix / MIMO CSV: {path}")
            self._toast.show_message(self.T("toast_exported"))
            return True

        def _dialog_export_multiport_csv(self) -> None:
            path, _ = QFileDialog.getSaveFileName(
                self,
                self.T("res_exp_mimo_csv"),
                self._default_export_path("multiport_s_mimo", ".csv", for_export=True),
                "CSV files (*.csv)",
            )
            if not path:
                return
            self._remember_dir(path)
            self.export_multiport_csv(path)

        def export_multiport_sparam_png(self, path: str) -> bool:
            mp = getattr(self, "multiport_tab", None)
            if mp is None or not mp.sweep_plot.has_data():
                return False
            ok = bool(mp.sweep_plot.save_png(path))
            if ok:
                self.log(f"exported S-parameter chart PNG: {path}")
                self._toast.show_message(self.T("toast_exported"))
            return ok

        def _dialog_export_multiport_sparam_png(self) -> None:
            path, _ = QFileDialog.getSaveFileName(
                self,
                self.T("res_exp_sparam_png"),
                self._default_export_path("sparam_sweep", ".png", for_export=True),
                "PNG images (*.png)",
            )
            if not path:
                return
            self._remember_dir(path)
            self.export_multiport_sparam_png(path)

    return WorkbenchWindow


def build_main_window(
    project_path: str | None = None,
    lang: str = "en",
    *,
    theme: str | None = None,
    settings: AppSettings | None = None,
    persist_settings: bool = False,
    auto_compute: bool = False,
):
    """Construct the workbench window (caller owns the QApplication)."""
    cls = _make_workbench_class()
    return cls(
        project_path,
        lang=lang,
        theme=theme,
        settings=settings,
        persist_settings=persist_settings,
        auto_compute=auto_compute,
    )


def build_file_open_filter(parent=None):
    """Create a macOS Finder QEvent.FileOpen filter for EMFieldBench project/antenna files."""
    from PySide6.QtCore import QEvent, QObject

    class _EMFileOpenFilter(QObject):
        def __init__(self, _parent=None) -> None:
            super().__init__(_parent)
            self._window = None
            self._pending: list[Path] = []

        def _is_supported(self, p: Path) -> bool:
            return p.is_file() and p.suffix.lower() in (".json", ".emfb", ".maa", ".mma", ".nec")

        def _dispatch(self, p: Path) -> bool:
            if self._window is None or not self._is_supported(p):
                return False
            suf = p.suffix.lower()
            if suf in (".maa", ".mma"):
                ok = bool(self._window.import_maa(str(p)))
            else:
                ok = bool(self._window.open_project(str(p)))
            if ok:
                if self._window.isMinimized():
                    self._window.showNormal()
                self._window.raise_()
                self._window.activateWindow()
            return ok

        def attach(self, window) -> bool:
            self._window = window
            opened_any = False
            while self._pending:
                if self._dispatch(self._pending.pop(0)):
                    opened_any = True
            return opened_any

        def eventFilter(self, obj, event) -> bool:  # noqa: N802
            if event.type() == QEvent.Type.FileOpen:
                raw_fn = getattr(event, "file", None)
                fp = str(raw_fn() if callable(raw_fn) else "").strip()
                if fp:
                    p = Path(fp).expanduser()
                    if self._is_supported(p):
                        if self._window is None:
                            self._pending.append(p)
                        else:
                            self._dispatch(p)
                        event.accept()
                        return True
            return super().eventFilter(obj, event)

    return _EMFileOpenFilter(parent)


def run_gui(project_path: str | None = None, lang: str | None = None) -> int:
    """Launch the workbench. Returns a process exit code."""
    import sys

    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        print(
            'error: GUI requires the optional "gui" extra — install with: '
            'pip install "emfieldbench[gui]"',
            file=sys.stderr,
        )
        return 2
    from ..solver.gpu_dense import is_cuda_available
    from ..solver.gpu_metal import is_metal_available

    saved = load_settings()
    safe_default = effective_default_backend(
        saved,
        cuda_available=bool(is_cuda_available()),
        metal_available=bool(is_metal_available()),
    )
    if saved.default_backend != safe_default:
        saved.default_backend = safe_default
        with contextlib.suppress(OSError):
            save_settings(saved)
    active_lang = lang if lang in CATALOG else saved.language
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    from .controls import (
        install_global_no_wheel_guard,
        install_global_popup_polish,
    )

    install_global_no_wheel_guard(app)
    install_global_popup_polish(app)
    file_open_filter = build_file_open_filter(app)
    app.installEventFilter(file_open_filter)
    app._emfb_file_open_filter = file_open_filter
    win = build_main_window(
        project_path,
        lang=active_lang,
        theme=saved.theme,
        settings=saved,
        persist_settings=True,
        auto_compute=saved.auto_compute_on_preset,
    )
    win.show()
    opened_from_finder = file_open_filter.attach(win)
    if project_path is None and not opened_from_finder:
        win._load_preset_by_key("yagi_5el_20m",
                                force_auto=saved.auto_compute_on_preset)
    elif saved.auto_compute_on_preset:
        win.analyze_all()
    if not saved.suppress_cuda_prompt and sys.platform != "darwin":
        from PySide6.QtCore import QTimer

        QTimer.singleShot(350, win.maybe_prompt_cuda_setup)
    return int(app.exec())
