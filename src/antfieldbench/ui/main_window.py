"""Desktop workbench window for AntFieldBench (PySide6).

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
``src/antfieldbench/ui/`` (headless-core rule).
"""
from __future__ import annotations

import contextlib
import copy
import ctypes
import math
import re
import sys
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
    is_experimental_backend,
    load_settings,
    save_settings,
    visible_backend_groups,
)
from .i18n import CATALOG
from .pattern_view import PatternPlot
from .theme import THEME_ORDER, build_qss, get_palette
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
        PresetComboBox,
        ToastNotification,
        disable_wheel_scroll,
        make_cmap_swatch_icon,
        make_docs_icon,
        make_gear_icon,
        make_sidebar_icon,
        make_undo_icon,
    )
    from .smith_view import SmithPlot, smith_gamma, smith_z_from_gamma
    from .sweep_plot import SweepPlotCanvas
    from .viewport_qt import CMAP_GROUPS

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
            lh_q = self._label.heightForWidth(inner_w)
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
            lh, h = self._measure_label_height(w)
            if self._label.minimumHeight() != lh:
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
                from ..solver.nec2c import configure_tool_paths

                configure_tool_paths(
                    nec2c_path=self._settings.nec2c_path,
                    brew_path=self._settings.brew_path,
                    git_path=self._settings.git_path,
                )
            self._pal: dict[str, Any] = get_palette(self._settings.theme)
            self.lang = lang
            self._retranslators: list = []

            # Window title keeps the required AntFieldBench + workbench tokens
            self.setWindowTitle(f"AntFieldBench {__version__} — workbench")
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
            self._alt_unit: str = "m"
            self._refreshing_ground_bar: bool = False
            self._resetting_transform: bool = False
            self._ground_bar_snapshot: tuple[str, str, str, str, str] | None = None
            self._log_entries: int = 0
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
            self._help_widgets: dict[QWidget, str] = {}
            self._context_topic: str = "geometry"
            self._quick_topic_btns: list[tuple[QPushButton, str, str, str]] = []
            self._last_wire_backend: str | None = None
            self._surface_param_spins: dict[str, QDoubleSpinBox] = {}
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
            self._build_logs_tab()
            self._build_pattern_tab()
            self._build_view3d_tab()
            self._build_smith_tab()
            self._build_sweep_chart_tab()

            self._toast = ToastNotification(self, palette=self._pal)
            self._install_shortcuts()
            self.apply_theme(self._settings.theme, persist=False)
            self.set_layout_mode(self._settings.default_layout, persist=False)
            self.set_transcript_visible(
                self._settings.show_transcript, persist=False)
            self._wire_context_help_hooks()
            self.set_context_help_visible(
                self._settings.show_context_help, persist=False)
            self.show_context_help("geometry")
            self._sync_backend_default()
            self._update_undo_redo_ui()
            self._update_status()
            self._sync_banner()
            self._sync_activity_pill()
            disable_wheel_scroll(self)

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
            if self._settings_dlg is not None:
                self._settings_dlg.retranslate_ui(code)
            if self._docs_dlg is not None:
                self._docs_dlg.retranslate_ui(code)
            if getattr(self, "_compare_dlg", None) is not None:
                self._compare_dlg.retranslate_ui(code)
            if hasattr(self, "eff_lbl") and self._last_2d_raw is not None:
                self._refresh_efficiency_label(self._last_2d_raw["ds"])
            self._update_window_title()
            self._update_status()
            self._sync_banner()
            self._sync_activity_pill()
            self._save_settings_if_enabled()
            # Action log stays English for CLI parity
            self.log(f"language -> {code} "
                     "(action log stays English: CLI parity)")

        # -- Theme & Workspace Preferences ------------------------------
        def apply_theme(self, name: str, *, persist: bool = True) -> None:
            pal = get_palette(name)
            self._pal = pal
            self._settings.theme = pal["name"]
            qss = build_qss(pal)
            self.setStyleSheet(qss)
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
            if getattr(self, "viewport", None) is not None:
                self.viewport.set_palette(pal)
            if hasattr(self, "circuit_widget"):
                self.circuit_widget.set_palette(pal)
            if hasattr(self, "_el_sections"):
                for _k in list(self._el_sections):
                    self._refresh_el_section_title(_k)
            if hasattr(self, "_toast"):
                self._toast.set_palette(pal)
            if hasattr(self, "top_preset_combo"):
                self.top_preset_combo.set_palette(pal)
                self._refresh_presets(keep=self._last_applied_preset_key)
            if hasattr(self, "backend_combo"):
                self.backend_combo.set_palette(pal)
            opt = getattr(self, "_opt_dlg", None)
            if opt is not None and hasattr(opt, "backend_combo"):
                opt.backend_combo.set_palette(pal)
            if hasattr(self, "v3d_cmap_combo"):
                self._populate_v3d_cmap_combo()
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
                self.panes.setSizes([580, 680])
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
                        self._body_lay.setContentsMargins(8, 8, 8, 6)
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
            target = self._settings.default_backend
            if (
                not self._settings.show_experimental_solvers
                and target in EXPERIMENTAL_BACKENDS
            ):
                target = BEST_DEFAULT_BACKEND
            if not self.backend_combo.is_backend_enabled(target):
                for fb in (BEST_DEFAULT_BACKEND, "auto"):
                    if self.backend_combo.is_backend_enabled(fb):
                        target = fb
                        break
            self.backend_combo.set_backend(target)
            if self._is_surface_doc():
                self._sync_backend_for_doc()

        def _save_settings_if_enabled(self) -> None:
            if self._persist_settings:
                with contextlib.suppress(OSError):
                    save_settings(self._settings)

        def _apply_settings_object(self, s: AppSettings) -> None:
            from ..solver.nec2c import configure_tool_paths

            s = s.normalized()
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
            if s.theme != self._pal["name"]:
                self.apply_theme(s.theme, persist=False)
            self.set_layout_mode(s.default_layout, persist=False)
            self.set_transcript_visible(s.show_transcript, persist=False)
            self._auto_compute = bool(s.auto_compute_on_preset)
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

        def open_docs(self):
            from .docs_dialog import DocsDialog

            if self._docs_dlg is None:
                dlg = DocsDialog(palette=self._pal, parent=self,
                                 lang=self.lang)
                dlg.preset_requested.connect(self._load_preset_by_key)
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
            mb = self.menuBar()
            m_file = mb.addMenu("")
            self._reg(lambda: m_file.setTitle(self.T("menu_file")))
            for key, fn, sc in (
                ("m_new", self.new_project, "Ctrl+N"),
                ("m_open", self._dialog_open, "Ctrl+O"),
                ("m_import_maa", self._dialog_open_maa, None),
                ("m_import_wires", self.import_wires_table_dialog, None),
                ("m_save", self._action_save, "Ctrl+S"),
                ("m_save_as", self._dialog_save_as, "Ctrl+Shift+S"),
                ("m_save_preset", self._on_preset_save, None),
            ):
                act = m_file.addAction("")
                self._reg(lambda k=key, a=act: a.setText(self.T(k)))
                if sc:
                    act.setShortcut(sc)
                act.triggered.connect(lambda _=False, f=fn: f())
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
                ("m_compare", lambda: self._present_dialog(self.open_compare_dialog())),
            ):
                act = m_tools.addAction("")
                self._reg(lambda k=key, a=act: a.setText(self.T(k)))
                act.triggered.connect(lambda _=False, f=slot: f())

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

            brand = QLabel("AntFieldBench", hdr)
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
            self.top_preset_combo.setMinimumWidth(190)
            # Allow long array names and frequencies to fit without eliding.
            self.top_preset_combo.setMaximumWidth(420)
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
            hlay.addWidget(self.top_preset_combo)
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

            # Center ActivityPill
            self.activity_pill = QFrame(hdr)
            self.activity_pill.setObjectName("ActivityPill")
            self.activity_pill.setFixedHeight(30)
            play = QHBoxLayout(self.activity_pill)
            play.setContentsMargins(10, 0, 10, 0)
            self.activity_lbl = QLabel("", self.activity_pill)
            self.activity_lbl.setObjectName("ActivityText")
            play.addWidget(self.activity_lbl)
            hlay.addWidget(self.activity_pill)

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
            body_lay.setContentsMargins(8, 8, 8, 6)
            body_lay.setSpacing(6)

            self.tabs = QTabWidget()
            self.tabs_out = QTabWidget()
            self.tabs_out.currentChanged.connect(self._on_result_tab_changed)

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

            self.pane_left = self._pane("panel_left", self.tabs)
            self.pane_right = self._pane(
                "panel_right",
                self.tabs_out,
                extra_header=[self.chart_detach_btn, self.chart_fullscreen_btn],
            )
            self.panes = QSplitter(Qt.Orientation.Horizontal)
            # A vertical splitter's minimum size hint sums both panes' minimum
            # heights. Let it shrink to the available workspace instead of
            # growing the top-level window when switching to Stacked mode.
            self.panes.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored
            )
            self.panes.addWidget(self.pane_left)
            self.panes.addWidget(self.pane_right)
            self.panes.setSizes([560, 592])

            # ---- Right Context Help Sidebar (FilterBench pattern) ----
            self.pane_help = QFrame(body)
            self.pane_help.setObjectName("WorkPane")
            self.pane_help.setMinimumWidth(248)
            self.pane_help.setMaximumWidth(380)
            hp_lay = QVBoxLayout(self.pane_help)
            hp_lay.setContentsMargins(8, 8, 8, 8)
            hp_lay.setSpacing(8)

            hp_head = QHBoxLayout()
            hp_head.setSpacing(6)
            hp_title = self._lbl("panel_help")
            hp_title.setObjectName("PaneTitle")
            hp_head.addWidget(hp_title, 1)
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

            self.context_help_card = QFrame(self.pane_help)
            self.context_help_card.setObjectName("ContextHelpCard")
            ch_lay = QVBoxLayout(self.context_help_card)
            ch_lay.setContentsMargins(10, 10, 10, 10)
            ch_lay.setSpacing(8)

            self.lbl_ctx_title = QLabel("", self.context_help_card)
            self.lbl_ctx_title.setObjectName("PaneTitle")
            self.lbl_ctx_title.setWordWrap(True)
            ch_lay.addWidget(self.lbl_ctx_title)

            ctx_scroll = QScrollArea(self.context_help_card)
            ctx_scroll.setWidgetResizable(True)
            ctx_scroll.setFrameShape(QFrame.Shape.NoFrame)
            self.lbl_context_help = QLabel("", self.context_help_card)
            self.lbl_context_help.setWordWrap(True)
            self.lbl_context_help.setTextFormat(Qt.TextFormat.RichText)
            self.lbl_context_help.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            self.lbl_context_help.setAlignment(
                Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft
            )
            ctx_scroll.setWidget(self.lbl_context_help)
            ch_lay.addWidget(ctx_scroll, 1)

            self.btn_ctx_docs = self._btn(
                "ctx_btn_open_docs", self._open_context_in_docs
            )
            self.btn_ctx_docs.setObjectName("ToolButton")
            self.btn_ctx_docs.setFixedHeight(26)
            ch_lay.addWidget(self.btn_ctx_docs)
            hp_lay.addWidget(self.context_help_card, 1)

            self.ctx_topics_box = QGroupBox("", self.pane_help)
            self._reg(lambda: self.ctx_topics_box.setTitle(
                self.T("ctx_quick_topics")))
            tgrid = QGridLayout(self.ctx_topics_box)
            tgrid.setContentsMargins(6, 6, 6, 6)
            tgrid.setSpacing(5)
            for idx, (tkey, en_lbl, ru_lbl) in enumerate(QUICK_TOPICS):
                tb = QPushButton(en_lbl.replace("&", "&&"), self.ctx_topics_box)
                tb.setObjectName("ToolButton")
                tb.setFixedHeight(25)
                tb.setStyleSheet(
                    "QPushButton#ToolButton {"
                    " padding: 2px 4px; font-size: 10px; }"
                )
                tb.clicked.connect(
                    lambda _c=False, k=tkey: self.show_context_help(k)
                )
                tgrid.addWidget(tb, idx // 2, idx % 2)
                self._quick_topic_btns.append((tb, tkey, en_lbl, ru_lbl))
            hp_lay.addWidget(self.ctx_topics_box)

            tip_box = QFrame(self.pane_help)
            tip_box.setObjectName("HelpTipBox")
            tip_lay = QVBoxLayout(tip_box)
            tip_lay.setContentsMargins(8, 7, 8, 7)
            self.lbl_help_tip = QLabel("", tip_box)
            self.lbl_help_tip.setObjectName("MutedLabel")
            self.lbl_help_tip.setWordWrap(True)
            self.lbl_help_tip.setTextFormat(Qt.TextFormat.RichText)
            tip_lay.addWidget(self.lbl_help_tip)
            hp_lay.addWidget(tip_box)

            self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
            self.main_splitter.addWidget(self.panes)
            self.main_splitter.addWidget(self.pane_help)
            self.main_splitter.setStretchFactor(0, 1)
            self.main_splitter.setStretchFactor(1, 0)
            self.main_splitter.setSizes([1152, 268])
            body_lay.addWidget(self.main_splitter, 1)
            self._retranslators.append(self._retranslate_context_help)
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
            self._sc_esc_main = QShortcut(QKeySequence("Escape"), self)
            self._sc_esc_main.setEnabled(False)
            self._sc_esc_main.activated.connect(
                lambda: self.set_chart_fullscreen(False))

        def _ask_save_before_close(self):
            """FilterBench-style Save / Discard / Cancel prompt on close."""
            proj_label = (
                Path(self.project_path).name
                if self.project_path
                else (
                    self.T("proj_untitled")
                    if self._project_name == "Untitled Project"
                    else self._project_name
                )
            )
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

        def closeEvent(self, event) -> None:  # noqa: N802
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
            self._pending_analyze_kw = None
            self._stop_btn_timer.stop()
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
                str(self._default_save_dir(for_export=True) / "antfieldbench.log"),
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
            w.request_cancel()
            self._sync_stop_button_ui()
            if hasattr(self, "pending_lbl"):
                self.pending_lbl.setText(self.T("banner_stopping"))
            return True

        def _on_worker_progress(self, pct: int, stage: str) -> None:
            if self._banner_state != "solving" or self._stop_requested:
                return
            self._set_progress_ui(True, pct, stage)
            msg = stage or self.T("banner_solving")
            self.pending_lbl.setText(f"{msg}  {self._progress_pct}%")

        def _set_banner(self, state: str, detail: str = "") -> None:
            self._banner_state = state
            if state == "error":
                if detail:
                    self._banner_error_detail = detail
            else:
                self._banner_error_detail = ""
            if state == "solving":
                self._set_progress_ui(True, 0, self.T("banner_solving"))
            else:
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
            if state == "error" and self._banner_error_detail:
                short = self._banner_error_detail.strip().splitlines()[0]
                if len(short) > 84:
                    short = short[:81] + "…"
                self.pending_lbl.setText(f"{base_msg} ({short})")
            elif state == "solving" and self._stop_requested:
                self.pending_lbl.setText(self.T("banner_stopping"))
            elif state == "solving" and self._progress_pct > 0:
                st_msg = self._progress_stage or base_msg
                self.pending_lbl.setText(
                    f"{st_msg}  {self._progress_pct}%")
            else:
                self.pending_lbl.setText(base_msg)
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
                name = (
                    Path(self.project_path).name
                    if self.project_path
                    else (
                        f"{self.T('proj_untitled')}*"
                        if self._project_dirty
                        else (self.doc.meta.name or self.T("proj_unsaved"))
                    )
                )
                self.activity_lbl.setText(
                    f"{name} · {f_mhz:g} MHz · {n_w} W · "
                    f"{self.doc.ground.mode}")

        def _update_undo_redo_ui(self) -> None:
            can_u = bool(self._undo_stack)
            can_r = bool(self._redo_stack)
            if hasattr(self, "hdr_undo_btn"):
                self.hdr_undo_btn.setEnabled(can_u)
                self.hdr_redo_btn.setEnabled(can_r)

        # -- Pane & Widget Helpers --------------------------------------
        def _pane(self, key: str, inner, extra_header: list | None = None):
            f = QFrame()
            f.setObjectName("WorkPane")
            lay = QVBoxLayout(f)
            lay.setContentsMargins(8, 6, 8, 8)
            lay.setSpacing(6)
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
            self._reg(lambda i=i, k=key, t=tabs: t.setTabText(i, self.T(k)))

        def _table_headers(self, table, keys: list[str]) -> None:
            self._reg(lambda t=table, ks=keys: t.setHorizontalHeaderLabels(
                [self.T(k) for k in ks]))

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
            self._table_headers(self.wire_table, [
                "hdr_id", "hdr_x1", "hdr_y1", "hdr_z1", "hdr_x2",
                "hdr_y2", "hdr_z2", "hdr_r", "hdr_seg",
                "hdr_len_m", "hdr_diam_mm"])
            self.wire_table.horizontalHeader().setSectionResizeMode(
                QHeaderView.Stretch)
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

            self._surface_params_card = QFrame()
            self._surface_params_card.setObjectName("InfoCard")
            self.surface_param_form = QFormLayout(self._surface_params_card)
            self.surface_param_form.setContentsMargins(12, 10, 12, 10)
            self.surface_param_form.setSpacing(8)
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
            lay.setContentsMargins(8, 8, 8, 8)
            lay.setSpacing(8)

            # Live Ground & Position summary card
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
            elay.setContentsMargins(12, 10, 12, 10)
            elay.setSpacing(8)
            env_title = self._lbl("gnd_sec_env")
            env_title.setObjectName("HudValue")
            elay.addWidget(env_title)

            # Row 1: Ground mode, Height h (widened so 0.2502 fits), Orient.
            # Compact spacing keeps the Russian labels separated at the minimum layout width.
            grow = QHBoxLayout()
            grow.setSpacing(3)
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
                QComboBox.SizeAdjustPolicy.AdjustToContents)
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
            self.gnd_z_edit.setFixedWidth(64)
            self.gnd_z_edit.returnPressed.connect(
                self._on_geom_ground_fields_committed)
            self.gnd_z_edit.editingFinished.connect(
                self._on_geom_ground_fields_committed)
            self.gnd_alt_unit_combo = CleanComboBox()
            self.gnd_alt_unit_combo.setObjectName("CompactCombo")
            self.gnd_alt_unit_combo.setFixedWidth(48)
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
            self.geom_orient_combo.setMaximumWidth(184)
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

            self._retranslators.append(fill)
            fill()

        def _rebuild_surface_param_rows(self, template: str) -> None:
            from ..formulation.rwg_meshes import SURFACE_PARAM_SPECS

            while self.surface_param_form.rowCount() > 0:
                self.surface_param_form.removeRow(0)
            self._surface_param_spins.clear()
            self._surface_param_labels.clear()
            self._surface_tpl_active = template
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

        def _populate_surface_panel(self) -> None:
            from ..formulation.rwg_meshes import (
                SURFACE_PARAM_SPECS,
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
                defaults = default_surface_params(
                    spec.template, self.doc.meta.freq_hz
                )
                merged = {**defaults, **spec.params}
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
            finally:
                self._populating_surface_panel = False

        def _read_surface_panel_params(self) -> dict[str, float]:
            from ..formulation.rwg_meshes import SURFACE_PARAM_SPECS

            out: dict[str, float] = {}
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
            freq_hz = self._active_freq_hz()
            dd = self.doc.to_dict()
            dd["meta"]["freq_hz"] = float(freq_hz)
            for ant in dd["antennas"]:
                if ant.get("surface") is not None:
                    ant["surface"] = {
                        "template": spec.template,
                        "params": default_surface_params(
                            spec.template, freq_hz
                        ),
                    }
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
            if hasattr(self, "tr_center_z_btn"):
                can_cz = not has_gnd and not self._is_surface_doc()
                self.tr_center_z_btn.setEnabled(can_cz)
                self.tr_center_z_btn.setToolTip(
                    self.T(
                        "tr_btn_center_z_tip"
                        if not has_gnd
                        else "tr_btn_center_z_ground_tip"
                    )
                )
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
            if self._is_surface_doc():
                return {
                    code: (
                        code == "rwg_surface"
                        or (code == "gpu_metal" and metal_ok)
                    )
                    for code in VALID_BACKENDS
                }
            cuda_ok = bool(is_cuda_available())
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
                    if code == "rwg_surface":
                        continue
                    if code == "gpu_metal" and is_metal_available():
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
            solid 3D surface documents (keeping ``gpu_metal`` enabled when
            supported); restore the prior wire solver when returning."""
            if not hasattr(self, "backend_combo"):
                return
            if self._is_surface_doc():
                cur = self.backend_combo.current_backend()
                if cur and cur not in ("rwg_surface", "gpu_metal"):
                    self._last_wire_backend = cur
                self._refresh_backend_availability()
                if cur != "gpu_metal" or not self.backend_combo.is_backend_enabled("gpu_metal"):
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
            self.freq_edit.setMaximumWidth(84)
            self.freq_edit.textEdited.connect(
                lambda _t: (self._mark_pending(), self._mark_project_dirty()))
            self.freq_edit.editingFinished.connect(
                lambda: self._refresh_ground_bar()
                if self._alt_unit == "lambda" and self.doc is not None else None
            )
            self.zref_edit = QLineEdit()
            self.zref_edit.setMaximumWidth(64)
            self.zref_edit.textEdited.connect(
                lambda _t: (self._mark_pending(), self._mark_project_dirty()))
            self.backend_combo = BackendComboBox(min_popup_width=360)
            self.backend_combo.setMinimumWidth(200)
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
            form.addRow(self._lbl("lbl_zin"), self.zin_lbl)
            form.addRow(self._lbl("lbl_swr"), self.swr_lbl)
            form.addRow(self._lbl("lbl_gain_fb"), self.gain_lbl)
            form.addRow(self._lbl("lbl_eff"), self.eff_lbl)
            form.addRow(self._lbl("lbl_auto"), self.auto_lbl)
            group = QGroupBox()
            self._reg(lambda g=group: g.setTitle(self.T("grp_results")))
            group.setLayout(form)
            lay.addWidget(group)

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
            for k, w in (("lbl_sw_start", self.sw_start),
                         ("lbl_sw_stop", self.sw_stop),
                         ("lbl_sw_points", self.sw_points)):
                srow.addWidget(self._lbl(k))
                srow.addWidget(w)
            srow.addWidget(self.sweep_btn)
            srow.addStretch(1)
            lay.addLayout(srow)

            self.sweep_table = QTableWidget(0, 5)
            self._table_headers(self.sweep_table, [
                "hdr_f", "hdr_r_ohm", "hdr_jx", "hdr_absz", "hdr_swr"])
            self.sweep_table.horizontalHeader().setSectionResizeMode(
                QHeaderView.Stretch)
            self.sweep_table.setEditTriggers(
                QAbstractItemView.EditTrigger.NoEditTriggers)
            self.sweep_table.setSelectionBehavior(
                QAbstractItemView.SelectionBehavior.SelectRows)
            lay.addWidget(self.sweep_table, 1)

            self._add_tab(box, "tab_solve")

        # -- Right Tabs: Pattern, 3D View, Smith, Sweep Chart -----------
        def _on_result_tab_changed(self, idx: int) -> None:
            """Edits stay pending until the user explicitly presses Solve."""
            topics = ("pattern_2d", "view_3d", "smith", "sweep")
            if 0 <= idx < len(topics):
                self.show_context_help(topics[idx])

        # -- Right Context Help Sidebar (FilterBench pattern) -----------
        def _register_help(self, widget: QWidget | None, topic: str) -> None:
            if widget is None or topic not in HELP:
                return
            self._help_widgets[widget] = topic
            widget.installEventFilter(self)

        def _wire_context_help_hooks(self) -> None:
            left_topics = (
                "geometry",
                "elements",
                "ground",
                "solvers",
                "presets",
                "logs",
            )
            self.tabs.currentChanged.connect(
                lambda i: self.show_context_help(left_topics[i])
                if 0 <= i < len(left_topics)
                else None
            )
            for attr, topic in (
                ("wire_table", "geometry"),
                ("_geom_edit_btn", "wire_editor"),
                ("wire_mat_combo", "materials"),
                ("circuit_widget", "elements"),
                ("src_table", "elements"),
                ("ld_table", "elements"),
                ("gnd_kind_combo", "ground"),
                ("gnd_soil_combo", "ground"),
                ("geom_orient_combo", "transform"),
                ("geom_transform_card", "transform"),
                ("backend_combo", "solvers"),
                ("compare_btn", "compare"),
                ("sw_btn", "sweep"),
                ("top_preset_combo", "presets"),
                ("btn_split", "layout"),
                ("btn_stack", "layout"),
                ("btn_model", "layout"),
                ("btn_chart", "layout"),
                ("chart_detach_btn", "layout"),
                ("chart_fullscreen_btn", "layout"),
            ):
                self._register_help(getattr(self, attr, None), topic)

        def show_context_help(self, key: str) -> None:
            if key not in HELP or not hasattr(self, "lbl_context_help"):
                return
            self._context_topic = key
            if self.lang == "ru":
                title = HELP_TITLES_RU.get(key, HELP_TITLES.get(key, key))
                body = HELP_RU.get(key, HELP[key])
            else:
                title = HELP_TITLES.get(key, key)
                body = HELP[key]
            prefix = self.T("panel_help")
            self.lbl_ctx_title.setText(f"{prefix} · {title}")
            self.lbl_context_help.setText(body)

        def _retranslate_context_help(self) -> None:
            for btn, _k, en_lbl, ru_lbl in self._quick_topic_btns:
                label = ru_lbl if self.lang == "ru" else en_lbl
                btn.setText(label.replace("&", "&&"))
            if hasattr(self, "lbl_help_tip"):
                self.lbl_help_tip.setText(
                    TIPS_HTML_RU if self.lang == "ru" else TIPS_HTML_EN
                )
            self.show_context_help(self._context_topic)

        def set_context_help_visible(
            self, visible: bool, *, persist: bool = True
        ) -> None:
            vis = bool(visible)
            self._settings.show_context_help = vis
            if hasattr(self, "pane_help"):
                self.pane_help.setVisible(vis)
            if hasattr(self, "hdr_help_btn"):
                self.hdr_help_btn.blockSignals(True)
                self.hdr_help_btn.setChecked(vis)
                self.hdr_help_btn.blockSignals(False)
            if hasattr(self, "_act_context_help"):
                self._act_context_help.setChecked(vis)
            self._refresh_header_icons()
            if persist:
                self._save_settings_if_enabled()

        def toggle_context_help(self) -> None:
            self.set_context_help_visible(not self._settings.show_context_help)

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
            self.cut_combo.setMinimumWidth(175)
            self.cut_combo.setMaximumWidth(220)
            self._reg_cut_items()
            self.cut_combo.activated.connect(self._on_cut_switched)
            row.addWidget(self.cut_combo)

            row.addWidget(self._lbl("lbl_pol"))
            self.pat_pol_combo = CleanComboBox()
            self.pat_pol_combo.setObjectName("CompactCombo")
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
            lay.addLayout(row)
            self.pattern_plot = PatternPlot(palette=self._pal)
            self._reg(lambda: self.pattern_plot.set_texts(
                self.T("pat_none"), self.T("pat_foot")))
            lay.addWidget(self.pattern_plot, 1)
            self._add_tab(box, "tab_pattern", out=True)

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

            # Contextual Panel A: Pattern / Currents display options
            self._v3d_pat_opts_box = QWidget(box)
            self._v3d_pat_opts_box.setObjectName("RowWrap")
            polay = QVBoxLayout(self._v3d_pat_opts_box)
            polay.setContentsMargins(0, 0, 0, 0)
            polay.setSpacing(5)

            row2 = QHBoxLayout()
            row2.setSpacing(5)
            self._v3d_style_lbl = self._lbl("v3d_lbl_style")
            row2.addWidget(self._v3d_style_lbl)
            self.v3d_style_combo = CleanComboBox()
            self.v3d_style_combo.setObjectName("CompactCombo")
            self._reg_v3d_style_items()
            self.v3d_style_combo.setCurrentIndex(1)  # default: Net (Grid)
            self.v3d_style_combo.currentIndexChanged.connect(
                self._sync_3d_display_options)
            row2.addWidget(self.v3d_style_combo)

            row2.addWidget(self._lbl("v3d_lbl_cmap"))
            self.v3d_cmap_combo = CleanComboBox()
            self.v3d_cmap_combo.setObjectName("CompactCombo")
            self.v3d_cmap_combo.setIconSize(QSize(34, 12))
            self.v3d_cmap_combo.setMinimumWidth(128)
            self.v3d_cmap_combo.view().setMinimumWidth(205)
            self._reg_v3d_cmap_items()
            self.v3d_cmap_combo.currentIndexChanged.connect(
                self._sync_3d_display_options)
            row2.addWidget(self.v3d_cmap_combo)

            self._v3d_floor_lbl = self._lbl("v3d_lbl_floor")
            row2.addWidget(self._v3d_floor_lbl)
            self.v3d_floor_combo = CleanComboBox()
            self.v3d_floor_combo.setObjectName("CompactCombo")
            for fl in (10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0):
                self.v3d_floor_combo.addItem(f"{fl:.0f} dB", fl)
            self.v3d_floor_combo.setCurrentIndex(3)  # default: 30 dB
            self.v3d_floor_combo.currentIndexChanged.connect(
                self._on_v3d_floor_changed)
            row2.addWidget(self.v3d_floor_combo)

            self._v3d_step_lbl = self._lbl("v3d_lbl_step")
            row2.addWidget(self._v3d_step_lbl)
            self.v3d_step_combo = CleanComboBox()
            self.v3d_step_combo.setObjectName("CompactCombo")
            for st in (1.0, 3.0, 5.0, 10.0):
                self.v3d_step_combo.addItem(f"{st:.0f}°", st)
            self.v3d_step_combo.setCurrentIndex(2)  # default: 5° (1° & 3° ready!)
            self.v3d_step_combo.activated.connect(
                lambda _i: self._on_v3d_step_changed())
            row2.addWidget(self.v3d_step_combo)

            self._v3d_pol_lbl = self._lbl("lbl_pol")
            row2.addWidget(self._v3d_pol_lbl)
            self.v3d_pol_combo = CleanComboBox()
            self.v3d_pol_combo.setObjectName("CompactCombo")
            self.v3d_pol_combo.setMinimumWidth(88)
            self._reg_pol_items(self.v3d_pol_combo)
            self.v3d_pol_combo.currentIndexChanged.connect(
                lambda _i: self.set_polarization_mode(
                    str(self.v3d_pol_combo.currentData() or "total")))
            row2.addWidget(self.v3d_pol_combo)

            row2.addStretch(1)
            polay.addLayout(row2)
            lay.addWidget(self._v3d_pat_opts_box)

            # Row 3: Shared 3D display toggles (Axes+Net and Ground stay
            # visible on Pattern 3D, Currents, AND Wires)
            row3 = QHBoxLayout()
            row3.setSpacing(12)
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
            self.v3d_chk_ortho = QCheckBox("")
            self.v3d_chk_ortho.setChecked(False)
            self._reg(lambda: self.v3d_chk_ortho.setText(
                self.T("v3d_chk_ortho")))
            self._reg(lambda: self.v3d_chk_ortho.setToolTip(
                self.T("v3d_chk_ortho_tip")))
            for chk in (self.v3d_chk_axes, self.v3d_chk_peaks,
                        self.v3d_chk_antenna, self.v3d_chk_trans,
                        self.v3d_chk_ground, self.v3d_chk_focus,
                        self.v3d_chk_sources, self.v3d_chk_ortho):
                chk.toggled.connect(self._sync_3d_display_options)
                row3.addWidget(chk)
            row3.addStretch(1)
            lay.addLayout(row3)
            self._refresh_v3d_ground_controls()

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
            self._v3d_pat_opts_box.setVisible(not is_wire)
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
            for chk in (self.v3d_chk_peaks, self.v3d_chk_antenna,
                        self.v3d_chk_trans):
                chk.setVisible(is_pat)
            if hasattr(self, "v3d_chk_focus"):
                self.v3d_chk_focus.setVisible(mode in ("currents", "wires"))
            if hasattr(self, "v3d_chk_sources"):
                self.v3d_chk_sources.setVisible(mode in ("currents", "wires"))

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

        def _populate_v3d_cmap_combo(self) -> None:
            from PySide6.QtGui import (
                QColor,
                QFont,
                QStandardItem,
                QStandardItemModel,
            )

            cur_cm = (self.v3d_cmap_combo.currentData() or "inferno")
            self.v3d_cmap_combo.blockSignals(True)
            try:
                model = QStandardItemModel(self.v3d_cmap_combo)
                hdr_font = QFont()
                hdr_font.setBold(True)
                hdr_color = QColor(self._pal.get("accent", "#0A84FF"))
                for grp_key, cmaps in CMAP_GROUPS:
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
            self.viewport.set_display_options(
                mesh_style=(self.v3d_style_combo.currentData() or "net"),
                cmap=(self.v3d_cmap_combo.currentData() or "inferno"),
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
            lay.addLayout(row)

            self.smith_plot = SmithPlot(palette=self._pal)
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

        def _emb_smith_commit(self, gamma: complex) -> None:
            from ..analysis.matching import series_to_target
            from ..model.hashing import document_model_hash

            tr = CATALOG[self.lang]
            st = self._emb_smith_state
            if self.doc is None:
                self.smith_hud_lbl.setText(
                    tr["we_err_refused"].format(reason="no project"))
                return
            zref = float(self.doc.setup.zref_ohm)
            try:
                z_t = smith_z_from_gamma(gamma, zref)
            except ZeroDivisionError:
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
                st["dd"] = st["h"] = None
                self.smith_apply_btn.setEnabled(False)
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
                self.smith_hud_lbl.setText(
                    tr["we_err_refused"].format(reason="see log"))
                return
            rep = self._match_report
            b, a, el = rep["zin_before"], rep["zin_after"], rep["element"]
            st = self._emb_smith_state
            is_noop = str(el.get("kind", "")).startswith("none")
            if is_noop:
                st["dd"] = st["h"] = None
                self.smith_plot.set_target(None)
                self.smith_plot.set_match_trace([], -1)
                self.smith_apply_btn.setEnabled(False)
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
                self.log("error: no project loaded")
                return
            zref = float(self.doc.setup.zref_ohm)
            try:
                new_doc, rep = pad_match(
                    self.doc, self._active_freq_hz(), zref_ohm=zref,
                    backend=self._matching_backend(prefer_active=True),
                    multi_source="symmetric",
                    replace_source_loads=True)
            except ValueError as exc:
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
            box = QWidget()
            box.setObjectName("TabPage")
            lay = QVBoxLayout(box)
            lay.setContentsMargins(8, 8, 8, 8)
            lay.setSpacing(6)
            self.sweep_plot = SweepPlotCanvas(
                palette=self._pal, lang=self.lang)
            lay.addWidget(self.sweep_plot, 1)
            self._add_tab(box, "tab_sweep_chart", out=True)

        def _refresh_embedded_smith(self) -> None:
            tr = CATALOG[self.lang]
            is_surf = self._is_surface_doc()
            if is_surf:
                if hasattr(self, "smith_apply_btn"):
                    self.smith_apply_btn.setEnabled(False)
                self.smith_plot.set_match_trace([], -1)
            for btn_name in ("smith_resonate_btn", "smith_pad_btn",
                             "smith_ladder_btn"):
                btn = getattr(self, btn_name, None)
                if btn is not None:
                    btn.setEnabled(not is_surf)
            zref = (float(self.doc.setup.zref_ohm)
                    if self.doc is not None else 50.0)
            title = tr["smith_title"].format(zref=zref)
            if hasattr(self, "smith_hud_lbl") and (
                    not getattr(self, "_emb_smith_state", {}).get("dd")):
                self.smith_hud_lbl.setText(tr["smith_ready_hint"])
            ds = self._last_sweep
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
                f"AntFieldBench {__version__} — {label}{star} — workbench"
            )

        def _mark_project_dirty(self) -> None:
            if self.doc is None or self._populating_tables:
                return
            self._project_dirty = True
            # Edits on an unsaved preset track as a brand-new unknown project
            # while keeping top_preset_combo displaying the last selected preset.
            if self.project_path is None:
                self._project_name = "Untitled Project"
            self._update_window_title()
            self._update_status()
            self._sync_activity_pill()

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
            doc = new_default_project(
                name="Untitled Project",
                freq_hz=14.05e6,
            )
            doc.setup.zref_ohm = float(self._settings.default_zref_ohm)
            doc.meta.antfieldbench_version = __version__
            self._project_name = "Untitled Project"
            self._project_dirty = False
            will_auto = bool(self._auto_compute and not self._in_init)
            self._adopt(doc, None, "antfieldbench build dipole <new> "
                        "--freq 14.05e6", will_auto_solve=will_auto)
            self._set_last_applied_preset(None)
            self._update_window_title()
            if will_auto:
                self.analyze_all(preserve_view=False)
            return True

        def open_project(self, path: str) -> bool:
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
            self._adopt(doc, str(path), f"antfieldbench info {path}",
                        will_auto_solve=will_auto)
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
            self._log_action(f"antfieldbench convert {path} <project>")
            self.log(f"imported .maa variant {report.variant}")
            if report.ground_soil_note:
                self.log(f"note: {report.ground_soil_note}")
            for w in report.warnings:
                self.log(f"warning: {w}")
            for s in report.ignored_sections:
                self.log(f"ignored: {s}")
            self._project_name = Path(path).stem or "Untitled Project"
            self._project_dirty = True
            self._adopt(doc, None, cli=None)  # CLI already logged
            self._set_last_applied_preset(None)
            self._project_dirty = True
            self._update_window_title()
            self._update_status()
            return True

        def export_maa(self, path: str) -> bool:
            from ..io.maa import document_to_maa

            if self.doc is None:
                self.log("error: no project loaded")
                return False
            if self._is_surface_doc():
                self.log(
                    "error: .maa export is wire-only (MMANA-GAL does not "
                    "support solid 3D triangle meshes — save as .afb.json)"
                )
                return False
            try:
                text = document_to_maa(self.doc)
                Path(path).write_text(text, encoding="utf-8")
            except Exception as exc:  # noqa: BLE001
                self.log(f"error: {exc}")
                return False
            self._log_action(f"antfieldbench convert <project> {path}")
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

        def save_project(self, path: str | None = None) -> bool:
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
            self._project_name = p_obj.name
            self._project_dirty = False
            self._log_action(f"antfieldbench export/save -> {target}")
            self._update_window_title()
            self._update_status()
            self._sync_activity_pill()
            if hasattr(self, "_toast"):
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
            self.sweep_table.setRowCount(0)
            self.pattern_plot.clear()
            self._refresh_embedded_smith()
            self.sweep_plot.clear()
            self._refresh_v3d_hud()

        def _adopt(self, doc: AntennaDocument, path: str | None,
                   cli: str | None, *,
                   will_auto_solve: bool = False,
                   default_pol: str = "total") -> None:
            if cli:
                self._log_action(cli)
            self.doc = doc
            self.project_path = path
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
            self.sw_start.setText(f"{doc.meta.freq_hz / 1e6 * 0.98:g}")
            self.sw_stop.setText(f"{doc.meta.freq_hz / 1e6 * 1.02:g}")
            self.sw_points.setText("11")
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
            self._sync_backend_for_doc()
            self._refresh_geometry_table()
            self._refresh_elements_tables()
            self._refresh_ground_bar()
            self._refresh_embedded_smith()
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
                self.surface_defaults_btn.setVisible(is_surf)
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
                    self.wire_table.setRowCount(0)
                finally:
                    self._populating_tables = False
                self._populate_surface_panel()
                self._refresh_geom_summary()
                return
            wires = [w for a in (self.doc.antennas if self.doc else [])
                     for w in a.wires]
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

            # Quick-add toolbar above the collapsible sections
            qbar = QHBoxLayout()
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
            lay.addLayout(qbar)

            # Vertical splitter with 3 collapsible sections: Schematic / Sources / Loads
            self.el_splitter = QSplitter(Qt.Orientation.Vertical)
            self.el_splitter.setChildrenCollapsible(False)
            self._el_sections: dict[str, dict[str, Any]] = {}
            _hdr_h = 30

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

                hrow = QHBoxLayout()
                hrow.setContentsMargins(0, 0, 0, 0)
                hrow.setSpacing(4)
                tbtn = QPushButton("")
                tbtn.setObjectName("SectionToggle")
                tbtn.setFlat(True)
                tbtn.setCursor(Qt.CursorShape.PointingHandCursor)
                tbtn.setFixedHeight(26)
                tbtn.setIconSize(QSize(14, 14))
                tbtn.clicked.connect(
                    lambda _=False, k=key: self.set_el_section_expanded(
                        k, not self.is_el_section_expanded(k)
                    )
                )
                hrow.addWidget(tbtn)
                hrow.addStretch(1)
                for hw in header_widgets:
                    hrow.addWidget(hw)
                slay.addLayout(hrow)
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
            self._table_headers(self.src_table, ["el_hdr_wire",
                                                 "el_hdr_pulse",
                                                 "el_hdr_v",
                                                 "el_hdr_phase"])
            self.src_table.horizontalHeader().setSectionResizeMode(
                QHeaderView.Stretch)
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
            for col_i, col_w in enumerate((68, 58, 64, 54, 54, 62, 62, 34)):
                ld_hdr.setSectionResizeMode(
                    col_i, QHeaderView.ResizeMode.Interactive
                )
                self.ld_table.setColumnWidth(col_i, col_w)
            ld_hdr.setSectionResizeMode(8, QHeaderView.ResizeMode.Stretch)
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
            ld_sec = _make_el_section(
                "loads",
                "el_sec_loads",
                [self.ld_edit_btn, self.ld_add_btn, self.ld_del_btn],
                self.ld_table,
                min_h=88,
                default_h=130,
            )
            ld_sec.setMinimumHeight(88)
            self.el_splitter.addWidget(ld_sec)

            self._el_hdr_h = _hdr_h
            self.el_splitter.setStretchFactor(0, 4)
            self.el_splitter.setStretchFactor(1, 3)
            self.el_splitter.setStretchFactor(2, 2)
            self.el_splitter.setSizes([240, 185, 130])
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

            icon_col = self._pal.get("muted", "#7A8294")
            tbtn = entry["toggle_btn"]
            tbtn.setIcon(
                make_disclosure_icon(entry["expanded"], color=icon_col, size=14)
            )
            tbtn.setIconSize(QSize(14, 14))
            safe = self.T(entry["title_key"]).replace("&", "&&")
            tbtn.setText(safe)

        def is_el_section_expanded(self, key: str) -> bool:
            entry = getattr(self, "_el_sections", {}).get(key)
            return bool(entry["expanded"]) if entry else True

        def set_el_section_expanded(self, key: str, expanded: bool) -> None:
            sections = getattr(self, "_el_sections", None)
            if not sections or key not in sections:
                return
            keys = ("schematic", "sources", "loads")
            cur_sizes = self.el_splitter.sizes()
            for i, k in enumerate(keys):
                ent = sections[k]
                if ent["expanded"] and i < len(cur_sizes) and cur_sizes[i] > 42:
                    ent["saved_h"] = int(cur_sizes[i])

            entry = sections[key]
            want = bool(expanded)
            entry["expanded"] = want
            hdr_h = int(getattr(self, "_el_hdr_h", 30))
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
                new_sizes = [hdr_h, hdr_h, hdr_h]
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
                self.el_note_lbl.setText(self.T("el_note_surface"))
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
            for bname in (
                "src_edit_btn", "src_add_btn", "src_del_btn",
                "ld_edit_btn", "ld_add_btn", "ld_del_btn",
                "el_fit_btn", "el_fit_width_btn",
            ):
                b = getattr(self, bname, None)
                if b is not None:
                    b.setEnabled(not is_surf)
            for qb in (getattr(self, "el_quick_btns", None) or {}).values():
                qb.setEnabled(not is_surf)
            if hasattr(self, "circuit_widget"):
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

        def _cell(self, table, row, col, default=""):
            item = table.item(row, col)
            return item.text().strip() if item is not None else default

        def add_source_row(self) -> None:
            r = self.src_table.rowCount()
            self.src_table.insertRow(r)
            for c, v in enumerate(["1", "C0", "1", "0"]):
                self.src_table.setItem(r, c, QTableWidgetItem(v))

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
            pct = eta * 100.0
            db_u = "дБ" if self.lang == "ru" else "dB"
            loss_part = (
                f" ({10.0 * _math.log10(max(eta, 1e-12)):+.2f} {db_u})"
                if pct < 99.5
                else ""
            )
            mat_part = ""
            if self.doc is not None:
                sig = self.doc.setup.wire_conductivity_s_per_m
                mkey = material_key_for_conductivity(sig)
                if mkey == "custom" and sig is not None:
                    mat_part = " · " + self.T("mat_custom").format(
                        sigma=float(sig)
                    )
                else:
                    mat_part = " · " + self.T(f"mat_{mkey}")
            self.eff_lbl.setText(f"{pct:.1f}%{loss_part}{mat_part}")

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
            self._refresh_geometry_table()
            self._refresh_elements_tables()
            self._refresh_ground_bar()
            # Track edits as an unsaved/unknown project while keeping
            # top_preset_combo showing the last selected preset.
            self._mark_project_dirty()
            self._update_undo_redo_ui()
            self._set_banner("pending")
            self._sync_activity_pill()
            # Keep user's current 3D mode & camera pose across edits!
            if self._v3d_mode == "wires":
                self.update_view_wires(force_mode=False, reset_camera=False)
            self.log(f"{action}; model hash now "
                     f"{document_model_hash(new_doc)[:18]}…")

        def _reset_history(self) -> None:
            self._undo_stack.clear()
            self._redo_stack.clear()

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
                f"antfieldbench check {self.project_path or '<project>'} "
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
            menu = QMenu(self.wire_table)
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

        def export_wires_table_dialog(self, path: str | None = None) -> bool:
            if self.doc is None:
                return False
            if path is None:
                stem = (
                    Path(self.project_path).stem
                    if getattr(self, "project_path", None)
                    else "antenna"
                )
                path, _ = QFileDialog.getSaveFileName(
                    self,
                    self.T("dlg_export_wires"),
                    str(default_documents_dir() / f"{stem}_wires.xlsx"),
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
                f"antfieldbench check {self.project_path or '<project>'} "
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
                    if self._pending_analyze_kw is None:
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
            return ok and self._worker is None and self._pending_analyze_kw is None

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
                f"antfieldbench solve+farfield+sweep "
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
                from ..formulation.rwg import rwg_triangle_currents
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
                    if (is_surf and backend == "gpu_metal")
                    else ("rwg_surface" if is_surf else backend)
                )
                if is_surf:
                    spec = doc.primary_surface
                    assert spec is not None
                    s_verts, s_tris, s_edges, _s_feeds, _s_meta = (
                        build_surface_mesh_from_spec(spec, doc.meta.freq_hz)
                    )
                    model = None
                    n_seg = len(s_edges)
                else:
                    s_verts = s_tris = s_edges = None
                    model = discretize_document(doc, freq_hz)
                    n_seg = int(model.n_segments)

                sol = get_backend(eff_backend).solve(
                    SolveProblem(document=doc, freq_hz=freq_hz),
                    SolverOptions(backend=eff_backend, precision="fp64"))
                report_progress(14, lbl_p2)
                prov = sol.provenance
                solve_payload = {
                    "zin": complex(sol.zin),
                    "swr": swr_from_zin(sol.zin, zref),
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
                    _c, _a, j_tri = rwg_triangle_currents(
                        s_verts, s_tris, s_edges, eff_cur
                    )
                    s_j_mag = np.linalg.norm(j_tri, axis=-1)
                    ds2 = compute_surface_far_field(
                        doc, eff_cur, sol.provenance,
                        freq_hz=freq_hz, p_acc_w=p_acc_s,
                        zenith_deg=zen2, azimuth_deg=az2,
                        rear_sector_deg=float(doc.setup.fb_rear_sector_deg),
                        progress_cb=lambda f: report_progress(
                            14 + int(34 * f), lbl_p2),
                    )
                else:
                    s_j_mag = None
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

                sweep_ds = None
                if do_sweep:
                    report_progress(78, lbl_sw)
                    freqs = np.linspace(sw_start * 1e6, sw_stop * 1e6, sw_n)
                    sweep_ds = sweep_frequencies(
                        doc, freqs, backend_name=eff_backend,
                        progress_cb=lambda f: report_progress(
                            78 + int(20 * f), lbl_sw),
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
                        "n_edges": len(s_edges or ()),
                        "ground_mode": doc.ground.mode,
                        "ground_eps_r": g_eps,
                        "ground_sigma_s_per_m": g_sig,
                        "wavelength_m": float(C0 / freq_hz),
                        "template": doc.primary_surface.template
                        if doc.primary_surface is not None else "",
                    }

                return {
                    "doc_hash": doc_hash,
                    "freq_hz": freq_hz,
                    "freq_mhz": freq_hz / 1e6,
                    "azimuth_cut": azimuth_cut,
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
                        n_edges=sb["n_edges"],
                        ground_mode=sb["ground_mode"],
                        ground_eps_r=sb["ground_eps_r"],
                        ground_sigma_s_per_m=sb["ground_sigma_s_per_m"],
                        wavelength_m=sb["wavelength_m"],
                        template=sb["template"],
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
                self._last_2d_raw = {
                    "ds": p2["ds"],
                    "azimuth_cut": bundle["azimuth_cut"],
                    "freq_mhz": bundle["freq_mhz"],
                }
                self._render_2d_pattern_from_cache()
                mg3 = sc3.get("gmax_dbi")
                fb3 = sc3.get("fb_db")
                mg2 = p2["max_gain"]
                disp_mg = mg3 if (mg3 is not None and np.isfinite(mg3)) else mg2
                disp_fb = fb3 if (fb3 is not None and np.isfinite(fb3)) else p2["fb_db"]
                if disp_mg is not None and np.isfinite(disp_mg):
                    fb_txt = (f"{float(disp_fb):.2f} dB"
                              if (disp_fb is not None and np.isfinite(disp_fb))
                              else "n/a")
                    self.gain_lbl.setText(
                        f"{float(disp_mg):.3f} dBi · F/B {fb_txt}")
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
                    self._last_sweep = sw
                    self._refresh_embedded_smith()
                    self.sweep_plot.set_sweep(sw)

                self.log(
                    f"analyze: Zin {_fmt_c(sp['zin'])} Ω, SWR {sp['swr']:.4f}, "
                    f"Gmax {sc3['gmax_dbi']:+.2f} dBi "
                    f"(3D {bundle['eff_step']:g} deg)"
                    + (f", sweep {len(sw.points)} pts"
                       if sw is not None else ""))

                self._set_banner("synced_all")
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
                f"antfieldbench solve {self.project_path or '<project>'} "
                f"--freq {freq_hz:g} --backend {backend}")

            def run():
                from ..analysis.derived import swr_from_zin
                from ..solver import get_backend
                from ..solver.protocol import SolveProblem, SolverOptions

                sol = get_backend(backend).solve(
                    SolveProblem(document=doc, freq_hz=freq_hz),
                    SolverOptions(backend=backend, precision="fp64"))
                prov = sol.provenance
                return {
                    "zin": complex(sol.zin),
                    "swr": swr_from_zin(sol.zin, zref),
                    "backend_used": prov.backend if prov else backend,
                    "formulation": prov.formulation if prov else "?",
                    "model_hash": prov.model_hash if prov else "?",
                    "auto_selection": dict(
                        sol.diagnostics.get("auto_selection", {})),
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
            self._set_banner("synced")
            self._sync_activity_pill()

        def _on_sweep(self) -> None:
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
                f"antfieldbench sweep {self.project_path or '<project>'} "
                f"--range {start * 1e6:g} {stop * 1e6:g} {n} "
                f"--backend {backend}")

            lbl_sw = self.T("prog_sweep")

            def run(report_progress):
                from ..analysis.sweep import sweep_frequencies

                report_progress(5, lbl_sw)
                freqs = np.linspace(start * 1e6, stop * 1e6, n)
                ds = sweep_frequencies(
                    doc, freqs, backend_name=backend,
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
                self._last_sweep = ds
                self._refresh_embedded_smith()
                self.sweep_plot.set_sweep(ds)
                self._set_banner("synced")
                self.log(f"sweep: {len(ds.points)} points via {ds.backend}")
                self._log_blank_line()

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
                f"antfieldbench farfield {self.project_path or '<project>'} "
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
                    if (is_surf and backend == "gpu_metal")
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
                self.gain_lbl.setText(f"{float(mg):.3f} dBi · F/B {fb_txt}")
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
                    verts, tris, edges, _feeds, _meta = (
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
                    self.viewport.show_scene(
                        surface_scene(
                            verts,
                            tris,
                            j_mag=None,
                            n_edges=len(edges),
                            ground_mode=self.doc.ground.mode,
                            ground_eps_r=g_eps,
                            ground_sigma_s_per_m=g_sig,
                            wavelength_m=float(C0 / self._active_freq_hz()),
                            template=spec.template,
                        ),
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
                f"antfieldbench farfield {self.project_path or '<project>'}"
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
                    if (is_surf and backend == "gpu_metal")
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
                f"antfieldbench solve {self.project_path or '<project>'}"
                f" --freq {freq:g} --backend {backend} (current magnitudes)")

            def compute(report_progress):
                from ..constants import C0
                from ..discretization.segment import discretize_document
                from ..formulation.rwg import rwg_triangle_currents
                from ..formulation.rwg_meshes import build_surface_mesh_from_spec
                from ..model.hashing import document_model_hash
                from ..solver import get_backend
                from ..solver.protocol import SolveProblem, SolverOptions

                is_surf = bool(
                    doc.has_surface and not any(a.wires for a in doc.antennas)
                )
                eff_b = (
                    backend
                    if (is_surf and backend == "gpu_metal")
                    else ("rwg_surface" if is_surf else backend)
                )
                report_progress(10, lbl_cur)
                sol = get_backend(eff_b).solve(
                    SolveProblem(document=doc, freq_hz=freq),
                    SolverOptions(backend=eff_b, precision="fp64"))
                if is_surf:
                    spec = doc.primary_surface
                    assert spec is not None
                    verts, tris, edges, _feeds, _meta = (
                        build_surface_mesh_from_spec(spec, doc.meta.freq_hz)
                    )
                    _c, _a, j_tri = rwg_triangle_currents(
                        verts, tris, edges, sol.effective_currents()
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
                            "j_mag": np.linalg.norm(j_tri, axis=-1),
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
            doc.meta.antfieldbench_version = __version__
            from ..model.hashing import document_model_hash

            param_str = _json.dumps(params, sort_keys=True)
            self._adopt(doc, None,
                        f"antfieldbench build {template} <unsaved> "
                        f"--freq {freq:g}"
                        + (f"  # params {param_str}" if params else ""))
            self._set_last_applied_preset(None)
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

        def _on_top_preset_activated(self, idx: int) -> None:
            key = self.top_preset_combo.itemData(idx)
            if not key:
                self._select_combo_key(
                    self.top_preset_combo, self._last_applied_preset_key)
                return
            self._select_combo_key(self.top_preset_combo, key)
            self._on_preset_pick()
            self._on_preset_load(force_auto=True)

        def _load_preset_by_key(self, key: str, *,
                                force_auto: bool = False) -> None:
            self._select_combo_key(self.top_preset_combo, key)
            self._on_preset_pick()
            self._on_preset_load(force_auto=force_auto)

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
            doc.meta.antfieldbench_version = __version__
            if self._pinned_experimental_backend is not None:
                self._pinned_experimental_backend = None
                self._rebuild_backend_combos()
            will_auto = bool(force_auto or self._auto_compute)
            self._project_name = str(entry["title"])
            self._project_dirty = False
            self._adopt(doc, None,
                        f"antfieldbench presets build {key} <memory>",
                        will_auto_solve=will_auto,
                        default_pol=str(entry.get("default_pol") or "total"))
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
            try:
                new_doc, rep = match_series_reactance(
                    self.doc, f_hz, backend=be,
                    multi_source=multi_source,
                    replace_source_loads=replace_source_loads)
            except ValueError as exc:
                self.log(f"error: match: {exc}")
                return False
            b, a = rep["zin_before"], rep["zin_after"]
            self.log(
                f"$ antfieldbench match <memory> --freq "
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
                f"antfieldbench optimize "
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
                f"antfieldbench check {self.project_path or '<project>'} "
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
                fname = f"antfieldbench_{slug}_{f_mhz:g}MHz{PROJECT_EXTENSION}"
            else:
                fname = f"antfieldbench_{slug}{PROJECT_EXTENSION}"
            return str(base_dir / fname)

        def _dialog_open(self) -> None:
            path, _ = QFileDialog.getOpenFileName(
                self, self.T("dlg_open_title"),
                str(self._default_save_dir(for_export=False)),
                f"AntFieldBench projects (*{PROJECT_EXTENSION} *.json);;"
                "MMANA models (*.maa *.mma);;All files (*)",
            )
            if path:
                self.open_project(path)

        def _dialog_open_maa(self) -> None:
            path, _ = QFileDialog.getOpenFileName(
                self, self.T("dlg_import_maa"),
                str(self._default_save_dir(for_export=True)),
                "MMANA models (*.maa *.mma);;All files (*)",
            )
            if path:
                self._remember_dir(path)
                self.import_maa(path)

        def _dialog_save_as(self) -> None:
            default = self._default_project_save_path()
            path, _ = QFileDialog.getSaveFileName(
                self, self.T("dlg_save_title"), default,
                f"AntFieldBench projects (*{PROJECT_EXTENSION});;"
                "JSON files (*.json);;All files (*)",
            )
            if path:
                self.save_project(path)

        def _dialog_export_maa(self) -> None:
            path, _ = QFileDialog.getSaveFileName(
                self, self.T("dlg_export_maa"),
                str(self._default_save_dir(for_export=True) / "model.maa"),
                "MMANA models (*.maa)",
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
                f"antfieldbench report {self.project_path or '<project>'} "
                f"--out {path} --freq {freq:g} --backend {backend} "
                f"--lang {lang}")

            def run():
                from ..io.report import collect_report_data, write_pdf_report

                payload = collect_report_data(
                    doc, freq_hz=freq, backend=backend)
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
                str(Path(self._start_dir() or ".") / "report.pdf"),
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
                f"antfieldbench export {self.project_path or '<project>'} "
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
                str(Path(self._start_dir() or ".") / "antenna.s1p"),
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
                f"antfieldbench sweep {self.project_path or '<project>'} "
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
                str(Path(self._start_dir() or ".") / "sweep.csv"),
                "CSV files (*.csv)")
            if not path:
                return
            self._remember_dir(path)
            self.export_sweep_csv(path)

        def export_currents_csv(self, path: str) -> bool:
            if self.doc is None:
                self.log("error: no project loaded")
                return False
            doc = self.doc
            freq = self._active_freq_hz()
            backend = self.backend_combo.current_backend()
            self._log_action(
                f"antfieldbench export {self.project_path or '<project>'} "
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
                str(Path(self._start_dir() or ".") / "currents.csv"),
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
                f"antfieldbench farfield {self.project_path or '<project>'} "
                f"--freq {freq:g} --backend {backend} --out {path}")

            def run():
                from ..discretization.segment import discretize_document
                from ..fields.farfield import compute_far_field
                from ..io.exports import write_farfield_csv
                from ..solver import get_backend
                from ..solver.protocol import SolveProblem, SolverOptions

                sol = get_backend(backend).solve(
                    SolveProblem(document=doc, freq_hz=freq),
                    SolverOptions(backend=backend, precision="fp64"))
                model = discretize_document(doc, freq)
                zen = np.repeat(np.linspace(0.0, 180.0, 37), 72)
                az = np.tile(np.linspace(0.0, 355.0, 72), 37)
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
                str(Path(self._start_dir() or ".") / "farfield.csv"),
                "CSV files (*.csv)")
            if not path:
                return
            self._remember_dir(path)
            self.export_farfield_csv(path)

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


def run_gui(project_path: str | None = None, lang: str | None = None) -> int:
    """Launch the workbench. Returns a process exit code."""
    import sys

    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        print(
            'error: GUI requires the optional "gui" extra — install with: '
            'pip install "antfieldbench[gui]"',
            file=sys.stderr,
        )
        return 2
    saved = load_settings()
    if (
        not saved.show_experimental_solvers
        and saved.default_backend in EXPERIMENTAL_BACKENDS
    ):
        saved.default_backend = BEST_DEFAULT_BACKEND
        with contextlib.suppress(OSError):
            save_settings(saved)
    active_lang = lang if lang in CATALOG else saved.language
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    win = build_main_window(
        project_path,
        lang=active_lang,
        theme=saved.theme,
        settings=saved,
        persist_settings=True,
        auto_compute=saved.auto_compute_on_preset,
    )
    win.show()
    if project_path is None:
        win._load_preset_by_key("yagi_5el_20m",
                                force_auto=saved.auto_compute_on_preset)
    elif saved.auto_compute_on_preset:
        win.analyze_all()
    return int(app.exec())
