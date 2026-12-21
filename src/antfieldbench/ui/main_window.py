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
from ..model.document import SCHEMA_ID, AntennaDocument
from ..settings import AppSettings, load_settings, save_settings
from .i18n import CATALOG
from .pattern_view import PatternPlot
from .theme import THEME_ORDER, build_qss, get_palette
from .workers import ComputeWorker

BACKENDS = ("auto", "reference_dense", "mixed_dense", "matrix_free",
            "hmat", "nec2c")

HEAVY_SEGMENT_THRESHOLD = 180
HEAVY_REAL_GROUND_SEGMENTS = 90


def _is_heavy_model(doc: AntennaDocument, n_segments: int) -> bool:
    """Detect computationally heavier models where full sweep + 5° 3D should
    run on user confirmation after a fast core + preview pass."""
    if n_segments >= HEAVY_SEGMENT_THRESHOLD:
        return True
    return (doc.ground.mode == "real"
            and n_segments >= HEAVY_REAL_GROUND_SEGMENTS)


def _fmt_c(z: complex) -> str:
    return f"{z.real:+.4f}{z.imag:+.4f}j"


def _make_workbench_class():
    """Build the Workbench QMainWindow class (imports PySide6 here)."""
    from PySide6.QtCore import QSize, Qt
    from PySide6.QtGui import QAction, QKeySequence, QShortcut
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QDialog,
        QFileDialog,
        QFormLayout,
        QFrame,
        QGroupBox,
        QHBoxLayout,
        QHeaderView,
        QLabel,
        QLineEdit,
        QMainWindow,
        QMessageBox,
        QPlainTextEdit,
        QPushButton,
        QSplitter,
        QTableWidget,
        QTableWidgetItem,
        QTabWidget,
        QVBoxLayout,
        QWidget,
    )

    from .branding import create_app_icon, render_logo_pixmap
    from .controls import (
        CleanComboBox,
        ToastNotification,
        disable_wheel_scroll,
        make_docs_icon,
        make_gear_icon,
        make_undo_icon,
    )
    from .smith_view import SmithPlot, smith_gamma, smith_z_from_gamma
    from .sweep_plot import SweepPlotCanvas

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
                    auto_compute_on_preset=bool(auto_compute),
                )
            )
            if theme is not None:
                self._settings.theme = theme
            self._settings.language = lang
            self._pal: dict[str, Any] = get_palette(self._settings.theme)
            self.lang = lang
            self._retranslators: list = []

            # Window title keeps the required AntFieldBench + workbench tokens
            self.setWindowTitle(f"AntFieldBench {__version__} — workbench")
            self.setWindowIcon(create_app_icon())

            self.doc: AntennaDocument | None = None
            self._last_sweep = None
            self._last_solve_payload: dict[str, Any] | None = None
            self._last_3d_raw: tuple | None = None
            self._heavy_segs: int = 0
            self._pending_analyze_kw: dict[str, Any] | None = None
            self.project_path: str | None = None
            self._worker: ComputeWorker | None = None
            self._banner_state = "ready"

            # M9d edit history: full validated document snapshots
            self._undo_stack: list[dict] = []
            self._redo_stack: list[dict] = []
            self._history_limit = 50

            self._settings_dlg = None
            self._docs_dlg = None
            self._smith_dlg = None

            self._build_menus()
            self._build_shell()
            self._build_geometry_tab()
            self._build_elements_tab()
            self._build_solve_tab()
            self._build_presets_tab()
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
            self._sync_backend_default()
            self._update_undo_redo_ui()
            self._update_status()
            self._sync_banner()
            self._sync_activity_pill()
            disable_wheel_scroll(self)

            self.resize(1340, 860)
            if project_path:
                self.open_project(project_path)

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
            if self._settings_dlg is not None:
                self._settings_dlg.retranslate_ui(code)
            if self._docs_dlg is not None:
                self._docs_dlg.retranslate_ui(code)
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
            if hasattr(self, "_toast"):
                self._toast.set_palette(pal)
            if self._smith_dlg is not None:
                sp = self._smith_dlg.findChild(SmithPlot)
                if sp is not None:
                    sp.set_palette(pal)
                self._smith_dlg.setStyleSheet(qss)
            if self._settings_dlg is not None:
                self._settings_dlg.apply_palette(pal)
            if self._docs_dlg is not None:
                self._docs_dlg.apply_palette(pal)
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
                self.hdr_settings_btn.setIcon(make_gear_icon(ic_col, 15))

        def set_layout_mode(self, mode: str, *, persist: bool = True) -> None:
            stacked = mode == "stacked"
            self._settings.default_layout = (
                "stacked" if stacked else "side_by_side")
            self.panes.setOrientation(
                Qt.Orientation.Vertical if stacked
                else Qt.Orientation.Horizontal)
            self.panes.setSizes([420, 420] if stacked else [580, 680])
            self.btn_split.setChecked(not stacked)
            self.btn_stack.setChecked(stacked)
            if hasattr(self, "_act_lay_split"):
                self._act_lay_split.setChecked(not stacked)
                self._act_lay_stack.setChecked(stacked)
            if persist:
                self._save_settings_if_enabled()

        def set_transcript_visible(self, visible: bool, *,
                                   persist: bool = True) -> None:
            self._settings.show_transcript = bool(visible)
            self.pane_log.setVisible(bool(visible))
            if hasattr(self, "_act_transcript"):
                self._act_transcript.setChecked(bool(visible))
            if persist:
                self._save_settings_if_enabled()

        def _sync_backend_default(self) -> None:
            idx = self.backend_combo.findText(self._settings.default_backend)
            if idx >= 0:
                self.backend_combo.setCurrentIndex(idx)

        def _save_settings_if_enabled(self) -> None:
            if self._persist_settings:
                with contextlib.suppress(OSError):
                    save_settings(self._settings)

        def _apply_settings_object(self, s: AppSettings) -> None:
            s = s.normalized()
            old_lang = self.lang
            self._settings = s
            if s.language != old_lang:
                self.set_lang(s.language)
            if s.theme != self._pal["name"]:
                self.apply_theme(s.theme, persist=False)
            self.set_layout_mode(s.default_layout, persist=False)
            self.set_transcript_visible(s.show_transcript, persist=False)
            self._auto_compute = bool(s.auto_compute_on_preset)
            self._sync_backend_default()
            self._save_settings_if_enabled()

        def open_settings(self):
            from .settings_dialog import SettingsDialog

            if self._settings_dlg is None:
                dlg = SettingsDialog(
                    self._settings, palette=self._pal,
                    parent=self, lang=self.lang)
                dlg.settings_changed.connect(self._apply_settings_object)
                self._settings_dlg = dlg
            else:
                self._settings_dlg.apply_palette(self._pal)
                self._settings_dlg.load_from_settings(self._settings)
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
                ("m_save", self._action_save, "Ctrl+S"),
                ("m_save_as", self._dialog_save_as, "Ctrl+Shift+S"),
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

            m_tools = mb.addMenu("")
            self._reg(lambda: m_tools.setTitle(self.T("menu_tools")))
            for key, slot in (
                ("m_hf", lambda: self.open_hf_tools().show()),
                ("m_build", lambda: self.open_build_dialog().show()),
                ("m_match", lambda: self.open_match_dialog().show()),
                ("m_ladder", lambda: self.open_ladder_dialog().show()),
                ("m_pad", lambda: self.open_pad_dialog().show()),
                ("m_optimizer", lambda: self.open_optimizer().show()),
            ):
                act = m_tools.addAction("")
                self._reg(lambda k=key, a=act: a.setText(self.T(k)))
                act.triggered.connect(lambda _=False, f=slot: f())

            m_settings = mb.addMenu("")
            self._reg(lambda: m_settings.setTitle(self.T("menu_settings")))
            act_pref = m_settings.addAction("")
            self._reg(lambda: act_pref.setText(self.T("m_open_settings")))
            act_pref.setShortcut("Ctrl+,")
            act_pref.triggered.connect(
                lambda _=False: self.open_settings().show())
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
                lambda _=False: self.open_docs().show())
            act_about = m_help.addAction("")
            self._reg(lambda: act_about.setText(self.T("m_about")))
            act_about.triggered.connect(lambda _=False: self._show_about())

        def _build_shell(self) -> None:
            root = QWidget(self)
            rlay = QVBoxLayout(root)
            rlay.setContentsMargins(0, 0, 0, 0)
            rlay.setSpacing(0)

            # ---- Frosted Unified HeaderBar ----
            hdr = QFrame(root)
            hdr.setObjectName("HeaderBar")
            hdr.setFixedHeight(48)
            hlay = QHBoxLayout(hdr)
            hlay.setContentsMargins(12, 6, 12, 6)
            hlay.setSpacing(8)

            logo_lbl = QLabel("", hdr)
            logo_lbl.setPixmap(render_logo_pixmap(28, dpr=2.0))
            logo_lbl.setFixedSize(28, 28)
            hlay.addWidget(logo_lbl)

            brand = QLabel("AntFieldBench", hdr)
            brand.setObjectName("BrandTitle")
            hlay.addWidget(brand)

            ver = QLabel(f"v{__version__}", hdr)
            ver.setObjectName("BrandBadge")
            hlay.addWidget(ver)

            hlay.addSpacing(4)

            self.hdr_solve_btn = self._btn("hdr_solve", self.analyze_all)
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

            # FilterBench-style top preset selector + Save (+) / Delete (−)
            hlay.addSpacing(2)
            self.top_preset_combo = CleanComboBox(hdr)
            self.top_preset_combo.setObjectName("PresetCombo")
            self.top_preset_combo.setFixedHeight(28)
            self.top_preset_combo.setMinimumWidth(220)
            self.top_preset_combo.setMaximumWidth(295)
            self.top_preset_combo.activated.connect(
                self._on_top_preset_activated)
            self._reg(lambda: self.top_preset_combo.setToolTip(
                self.T("hdr_preset_tip")))
            hlay.addWidget(self.top_preset_combo)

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
            self.hdr_preset_del_btn.clicked.connect(self._on_preset_delete)
            self._reg(lambda: self.hdr_preset_del_btn.setToolTip(
                self.T("hdr_preset_del_tip")))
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

            # Split / Stack Segmented Control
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
            slay.addWidget(self.btn_split)
            slay.addWidget(self.btn_stack)
            hlay.addWidget(seg)

            self.hdr_docs_btn = self._btn(
                "hdr_docs", lambda: self.open_docs().show())
            self.hdr_docs_btn.setObjectName("ToolButton")
            self.hdr_docs_btn.setFixedHeight(28)
            self.hdr_docs_btn.setIconSize(QSize(14, 14))
            hlay.addWidget(self.hdr_docs_btn)

            self.hdr_settings_btn = QPushButton("", hdr)
            self.hdr_settings_btn.setObjectName("ToolButton")
            self.hdr_settings_btn.setFixedSize(30, 28)
            self.hdr_settings_btn.setIconSize(QSize(15, 15))
            self.hdr_settings_btn.clicked.connect(
                lambda _=False: self.open_settings().show())
            self._reg(lambda: self.hdr_settings_btn.setToolTip(
                self.T("hdr_settings")))
            hlay.addWidget(self.hdr_settings_btn)

            rlay.addWidget(hdr)

            # ---- Sync / Pending / Heavy / Error Banner Strip ----
            self.pending_banner = QFrame(root)
            self.pending_banner.setObjectName("PendingBanner")
            self.pending_banner.setFixedHeight(28)
            blay = QHBoxLayout(self.pending_banner)
            blay.setContentsMargins(14, 0, 14, 0)
            blay.setSpacing(10)
            self.pending_lbl = QLabel("", self.pending_banner)
            self.pending_lbl.setObjectName("PendingLabel")
            blay.addWidget(self.pending_lbl)
            blay.addStretch(1)
            self.banner_action_btn = self._btn(
                "btn_run_heavy", self._on_run_heavy)
            self.banner_action_btn.setObjectName("BannerFixButton")
            self.banner_action_btn.setFixedHeight(20)
            self.banner_action_btn.setVisible(False)
            blay.addWidget(self.banner_action_btn)
            rlay.addWidget(self.pending_banner)

            # ---- Main 3-WorkPane / 2-QSplitter Workspace ----
            body = QWidget(root)
            body_lay = QVBoxLayout(body)
            body_lay.setContentsMargins(8, 8, 8, 6)
            body_lay.setSpacing(6)

            self.tabs = QTabWidget()
            self.tabs_out = QTabWidget()
            self.tabs_out.currentChanged.connect(self._on_result_tab_changed)
            self.pane_left = self._pane("panel_left", self.tabs)
            self.pane_right = self._pane("panel_right", self.tabs_out)
            self.panes = QSplitter(Qt.Orientation.Horizontal)
            self.panes.addWidget(self.pane_left)
            self.panes.addWidget(self.pane_right)
            self.panes.setSizes([580, 680])

            self.log_view = QPlainTextEdit()
            self.log_view.setObjectName("LogConsole")
            self.log_view.setReadOnly(True)
            btn_copy = self._btn("hdr_copy_log", self._copy_log)
            btn_copy.setObjectName("ToolButton")
            btn_clear = self._btn("hdr_clear_log", self.log_view.clear)
            btn_clear.setObjectName("ToolButton")
            self.pane_log = self._pane(
                "panel_log", self.log_view, extra_header=[btn_copy, btn_clear])

            self._vsplit = QSplitter(Qt.Orientation.Vertical)
            self._vsplit.addWidget(self.panes)
            self._vsplit.addWidget(self.pane_log)
            self._vsplit.setSizes([590, 155])
            body_lay.addWidget(self._vsplit, 1)
            rlay.addWidget(body, 1)
            self.setCentralWidget(root)

        def _install_shortcuts(self) -> None:
            sc_solve = QShortcut(QKeySequence("Ctrl+Return"), self)
            sc_solve.activated.connect(self.analyze_all)

        def closeEvent(self, event) -> None:  # noqa: N802
            self._pending_analyze_kw = None
            if self._worker is not None and self._worker.isRunning():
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

        def _set_banner(self, state: str) -> None:
            self._banner_state = state
            self._sync_banner()

        def _sync_banner(self) -> None:
            state = self._banner_state
            if state == "heavy":
                self.pending_lbl.setText(
                    self.T("banner_heavy").format(segs=self._heavy_segs))
                if hasattr(self, "banner_action_btn"):
                    self.banner_action_btn.setVisible(True)
            else:
                key_map = {
                    "ready": "banner_ready",
                    "synced": "banner_synced",
                    "synced_all": "banner_synced_all",
                    "pending": "banner_pending",
                    "solving": "banner_solving",
                    "error": "banner_error",
                }
                self.pending_lbl.setText(
                    self.T(key_map.get(state, "banner_ready")))
                if hasattr(self, "banner_action_btn"):
                    self.banner_action_btn.setVisible(False)
            is_pend = ("true" if state in ("pending", "solving", "heavy")
                       else "false")
            err_st = "error" if state == "error" else "normal"
            for w in (self.pending_banner, self.pending_lbl,
                      self.activity_pill):
                w.setProperty("pending", is_pend)
                w.setProperty("state", err_st)
                w.style().unpolish(w)
                w.style().polish(w)

        def _sync_activity_pill(self) -> None:
            if self.doc is None:
                self.activity_lbl.setText(self.T("pill_empty"))
                return
            n_w = sum(len(a.wires) for a in self.doc.antennas)
            f_mhz = self.doc.meta.freq_hz / 1e6
            if self._last_solve_payload is not None:
                z = self._last_solve_payload["zin"]
                swr = self._last_solve_payload["swr"]
                self.activity_lbl.setText(
                    f"{f_mhz:g} MHz · Zin {z.real:.1f}"
                    f"{z.imag:+.1f}j Ω · SWR {swr:.2f}")
            else:
                name = (Path(self.project_path).name if self.project_path
                        else (self.doc.meta.name or "unsaved"))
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
            self.wire_table.cellDoubleClicked.connect(
                lambda _r, _c: self.edit_selected_wire())
            self.wire_table.currentCellChanged.connect(
                self._on_wire_table_row_changed)
            self._id_flags = Qt.ItemIsEnabled | Qt.ItemIsSelectable

            # Real-world physical summary bar
            sum_card = QFrame()
            sum_card.setObjectName("InfoCard")
            slay = QHBoxLayout(sum_card)
            slay.setContentsMargins(10, 5, 10, 5)
            self.geom_summary_lbl = QLabel("")
            self.geom_summary_lbl.setObjectName("HudValue")
            self.geom_summary_lbl.setWordWrap(True)
            slay.addWidget(self.geom_summary_lbl, 1)

            # Simplified single action toolbar (Undo/Redo live in HeaderBar)
            brow = QHBoxLayout()
            brow.setSpacing(6)
            apply_btn = self._btn("apply_edits", self._apply_geometry)
            apply_btn.setObjectName("PrimaryButton")
            brow.addWidget(apply_btn)
            edit_btn = self._btn("btn_edit_wire", self.edit_selected_wire)
            edit_btn.setObjectName("ToolButton")
            brow.addWidget(edit_btn)
            add_el_btn = self._btn("btn_add_element", self.open_add_element)
            add_el_btn.setObjectName("ToolButton")
            brow.addWidget(add_el_btn)
            aconn_btn = self._btn(
                "btn_auto_connect", self.auto_connect_wires)
            aconn_btn.setObjectName("ToolButton")
            brow.addWidget(aconn_btn)
            del_btn = self._btn("btn_del_wire", self.delete_selected_wire)
            del_btn.setObjectName("ToolButton")
            brow.addWidget(del_btn)
            brow.addStretch(1)

            # Transform row
            trow = QHBoxLayout()
            trow.setSpacing(6)
            self.tr_dx = QLineEdit("0")
            self.tr_dy = QLineEdit("0")
            self.tr_dz = QLineEdit("0")
            self.tr_rz = QLineEdit("0")
            for key, w in (("lbl_dx", self.tr_dx), ("lbl_dy", self.tr_dy),
                           ("lbl_dz", self.tr_dz), ("lbl_rz", self.tr_rz)):
                w.setMaximumWidth(64)
                trow.addWidget(self._lbl(key))
                trow.addWidget(w)
            tr_btn = self._btn("btn_transform", self.transform_geometry)
            tr_btn.setObjectName("ToolButton")
            trow.addWidget(tr_btn)
            trow.addStretch(1)

            # Ground quick-bar row
            grow = QHBoxLayout()
            grow.setSpacing(6)
            grow.addWidget(self._lbl("lbl_ground"))
            self.gnd_kind_combo = CleanComboBox()
            self._reg_ground_items()
            self.gnd_kind_combo.currentIndexChanged.connect(
                self._sync_ground_field_states)
            grow.addWidget(self.gnd_kind_combo)
            self.gnd_z_edit = QLineEdit("0")
            self.gnd_eps_edit = QLineEdit("13")
            self.gnd_sigma_edit = QLineEdit("5")
            for key, w in (("lbl_gnd_z", self.gnd_z_edit),
                           ("lbl_gnd_eps", self.gnd_eps_edit),
                           ("lbl_gnd_sigma", self.gnd_sigma_edit)):
                w.setMaximumWidth(62)
                grow.addWidget(self._lbl(key))
                grow.addWidget(w)
            gnd_btn = self._btn("btn_apply_ground", self.apply_ground)
            gnd_btn.setObjectName("ToolButton")
            grow.addWidget(gnd_btn)
            grow.addStretch(1)

            box = QWidget()
            box.setObjectName("TabPage")
            lay = QVBoxLayout(box)
            lay.setContentsMargins(8, 8, 8, 8)
            lay.setSpacing(6)
            lay.addWidget(sum_card)
            lay.addLayout(brow)
            lay.addLayout(trow)
            lay.addLayout(grow)
            lay.addWidget(self.wire_table, 1)
            self._add_tab(box, "tab_geometry")
            self._sync_ground_field_states()
            self._refresh_geom_summary()

        def open_add_element(self, *, initial_kind: str = "simple"):
            """Open the unified context-aware Add Element dialog."""
            from .element_dialog import AddElementDialog

            if self.doc is None:
                self.log("error: no project loaded")
                return None
            dlg = AddElementDialog(
                self, lang=self.lang, palette=self._pal,
                initial_kind=initial_kind)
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

        def _on_wire_table_row_changed(
            self, row: int, _col: int, _prev_row: int, _prev_col: int
        ) -> None:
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

        def _reg_ground_items(self) -> None:
            def fill() -> None:
                idx = self.gnd_kind_combo.currentIndex()
                self.gnd_kind_combo.blockSignals(True)
                self.gnd_kind_combo.clear()
                for code, key in (("free", "gnd_free"),
                                  ("perfect", "gnd_perfect"),
                                  ("real", "gnd_real")):
                    self.gnd_kind_combo.addItem(self.T(key), code)
                self.gnd_kind_combo.setCurrentIndex(idx if idx >= 0 else 0)
                self.gnd_kind_combo.blockSignals(False)

            self._retranslators.append(fill)
            fill()

        def _sync_ground_field_states(self) -> None:
            kind = self.gnd_kind_combo.currentData() or "free"
            self.gnd_z_edit.setEnabled(kind != "free")
            self.gnd_eps_edit.setEnabled(kind == "real")
            self.gnd_sigma_edit.setEnabled(kind == "real")

        def _refresh_ground_bar(self) -> None:
            if self.doc is None:
                return
            g = self.doc.ground
            idx = self.gnd_kind_combo.findData(g.mode)
            self.gnd_kind_combo.blockSignals(True)
            if idx >= 0:
                self.gnd_kind_combo.setCurrentIndex(idx)
            self.gnd_kind_combo.blockSignals(False)
            self.gnd_z_edit.setText(f"{g.add_height_m:g}")
            if g.layers:
                self.gnd_eps_edit.setText(f"{g.layers[0]['eps']:g}")
                self.gnd_sigma_edit.setText(
                    f"{g.layers[0]['sigma_ms_per_m']:g}")
            self._sync_ground_field_states()

        def apply_ground(self) -> bool:
            """Apply ground mode/parameters through the shared guard chain."""
            if self.doc is None:
                self.log("error: no project loaded")
                return False
            mode = self.gnd_kind_combo.currentData() or "free"
            dd = self.doc.to_dict()
            if mode == "free":
                dd["ground"] = {
                    "mode": "free",
                    "layers": [],
                    "add_height_m": 0.0,
                    "virtual_ground": False,
                }
            elif mode == "perfect":
                h_add = self._read_float(self.gnd_z_edit, "add h [m]")
                if h_add is None:
                    return False
                dd["ground"] = {
                    "mode": "perfect",
                    "layers": [],
                    "add_height_m": h_add,
                    "virtual_ground": False,
                }
            else:
                h_add = self._read_float(self.gnd_z_edit, "add h [m]")
                eps = self._read_float(self.gnd_eps_edit, "eps_r")
                sig = self._read_float(self.gnd_sigma_edit, "sigma [mS/m]")
                if h_add is None or eps is None or sig is None:
                    return False
                dd["ground"] = {
                    "mode": "real",
                    "layers": [{"eps": eps, "sigma_ms_per_m": sig}],
                    "add_height_m": h_add,
                    "virtual_ground": False,
                }
            return self.apply_candidate(dd, f"ground set to {mode}")

        def _build_solve_tab(self) -> None:
            box = QWidget()
            box.setObjectName("TabPage")
            lay = QVBoxLayout(box)
            lay.setContentsMargins(8, 8, 8, 8)
            lay.setSpacing(8)

            row = QHBoxLayout()
            row.setSpacing(6)
            self.freq_edit = QLineEdit()
            self.freq_edit.setMaximumWidth(88)
            self.zref_edit = QLineEdit()
            self.zref_edit.setMaximumWidth(72)
            self.backend_combo = CleanComboBox()
            self.backend_combo.addItems(BACKENDS)
            self.solve_btn = self._btn("btn_solve", self._on_solve)
            self.solve_btn.setObjectName("PrimaryButton")
            row.addWidget(self._lbl("lbl_freq"))
            row.addWidget(self.freq_edit)
            row.addWidget(self._lbl("lbl_zref"))
            row.addWidget(self.zref_edit)
            row.addWidget(self._lbl("lbl_backend"))
            row.addWidget(self.backend_combo, 1)
            row.addWidget(self.solve_btn)
            lay.addLayout(row)

            form = QFormLayout()
            form.setSpacing(6)
            self.zin_lbl = QLabel("—")
            self.zin_lbl.setObjectName("KpiValue")
            self.swr_lbl = QLabel("—")
            self.swr_lbl.setObjectName("KpiValue")
            self.gain_lbl = QLabel("—")
            self.gain_lbl.setObjectName("KpiValue")
            self.auto_lbl = QLabel("")
            self.auto_lbl.setWordWrap(True)
            self.auto_lbl.setObjectName("MutedLabel")
            form.addRow(self._lbl("lbl_zin"), self.zin_lbl)
            form.addRow(self._lbl("lbl_swr"), self.swr_lbl)
            form.addRow(self._lbl("lbl_gain_fb"), self.gain_lbl)
            form.addRow(self._lbl("lbl_auto"), self.auto_lbl)
            group = QGroupBox()
            self._reg(lambda g=group: g.setTitle(self.T("grp_results")))
            group.setLayout(form)
            lay.addWidget(group)

            srow = QHBoxLayout()
            srow.setSpacing(6)
            self.sw_start = QLineEdit()
            self.sw_start.setMaximumWidth(78)
            self.sw_stop = QLineEdit()
            self.sw_stop.setMaximumWidth(78)
            self.sw_points = QLineEdit("11")
            self.sw_points.setMaximumWidth(54)
            self.sweep_btn = self._btn("btn_sweep", self._on_sweep)
            self.sweep_btn.setObjectName("PrimaryButton")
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
            lay.addWidget(self.sweep_table, 1)

            self.smith_btn = self._btn("smith_btn", self._on_smith)
            self.smith_btn.setObjectName("ToolButton")
            lay.addWidget(self.smith_btn)
            self._add_tab(box, "tab_solve")

        # -- Right Tabs: Pattern, 3D View, Smith, Sweep Chart -----------
        def _doc_is_heavy_quick(self) -> bool:
            """Fast non-solving check for whether the current doc is heavy."""
            if self.doc is None:
                return False
            est_segs = sum(
                (int(w.seg) if int(w.seg) > 0 else 15)
                for a in self.doc.antennas for w in a.wires
            )
            return _is_heavy_model(self.doc, est_segs)

        def _on_result_tab_changed(self, _idx: int) -> None:
            """Auto-compute results on tab switch when edits are pending
            and the model is not heavy (zero button hunting)."""
            if (not self._auto_compute or self.doc is None
                    or self._banner_state != "pending"):
                return
            if self._worker is not None and self._worker.isRunning():
                return
            if self._doc_is_heavy_quick():
                self.analyze_all(include_sweep=False, step_3d_deg=10.0)
            else:
                self.analyze_all()

        def _build_pattern_tab(self) -> None:
            box = QWidget()
            box.setObjectName("TabPage")
            lay = QVBoxLayout(box)
            lay.setContentsMargins(8, 8, 8, 8)
            lay.setSpacing(6)
            row = QHBoxLayout()
            self.cut_combo = CleanComboBox()
            self._reg_cut_items()
            self.cut_combo.activated.connect(self._on_cut_switched)
            self.pattern_btn = self._btn("btn_recompute", self._on_pattern)
            self.pattern_btn.setObjectName("ToolButton")
            row.addWidget(self.cut_combo, 1)
            row.addWidget(self.pattern_btn)
            lay.addLayout(row)
            self.pattern_plot = PatternPlot(palette=self._pal)
            self._reg(lambda: self.pattern_plot.set_texts(
                self.T("pat_none"), self.T("pat_foot")))
            lay.addWidget(self.pattern_plot, 1)
            self._add_tab(box, "tab_pattern", out=True)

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
            self.wires3d_btn = self._btn(
                "v3d_btn_wires", lambda: self._switch_3d_mode("wires"))
            self.wires3d_btn.setObjectName("SegButton")
            self.wires3d_btn.setCheckable(True)
            for b in (self.pat3d_btn, self.cur_btn, self.wires3d_btn):
                mlay.addWidget(b)
            row1.addWidget(mode_track)

            self.v3d_refresh_btn = self._btn(
                "btn_recompute", self._refresh_active_3d_mode)
            self.v3d_refresh_btn.setObjectName("ToolButton")
            self.v3d_refresh_btn.setFixedHeight(26)
            row1.addWidget(self.v3d_refresh_btn)

            row1.addStretch(1)
            for label, code in (("Iso", "iso"), ("XY", "xy"),
                                ("XZ", "xz"), ("YZ", "yz")):
                cb = QPushButton(label, box)
                cb.setObjectName("ToolButton")
                cb.setFixedHeight(24)
                cb.setMinimumWidth(34)
                cb.clicked.connect(
                    lambda _=False, v=code: self._set_3d_camera(v))
                row1.addWidget(cb)
            lay.addLayout(row1)

            # Contextual Panel A: Pattern / Currents display options
            self._v3d_pat_opts_box = QWidget(box)
            self._v3d_pat_opts_box.setObjectName("RowWrap")
            polay = QVBoxLayout(self._v3d_pat_opts_box)
            polay.setContentsMargins(0, 0, 0, 0)
            polay.setSpacing(5)

            row2 = QHBoxLayout()
            row2.setSpacing(5)
            row2.addWidget(self._lbl("v3d_lbl_style"))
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
            for cm in ("inferno", "plasma", "viridis", "turbo", "coolwarm"):
                self.v3d_cmap_combo.addItem(cm, cm)
            self.v3d_cmap_combo.currentIndexChanged.connect(
                self._sync_3d_display_options)
            row2.addWidget(self.v3d_cmap_combo)

            row2.addWidget(self._lbl("v3d_lbl_floor"))
            self.v3d_floor_combo = CleanComboBox()
            self.v3d_floor_combo.setObjectName("CompactCombo")
            for fl in (20.0, 30.0, 40.0):
                self.v3d_floor_combo.addItem(f"{fl:.0f} dB", fl)
            self.v3d_floor_combo.setCurrentIndex(1)  # default: 30 dB
            self.v3d_floor_combo.currentIndexChanged.connect(
                self._on_v3d_floor_changed)
            row2.addWidget(self.v3d_floor_combo)

            row2.addWidget(self._lbl("v3d_lbl_step"))
            self.v3d_step_combo = CleanComboBox()
            self.v3d_step_combo.setObjectName("CompactCombo")
            for st in (5.0, 10.0):
                self.v3d_step_combo.addItem(f"{st:.0f}°", st)
            self.v3d_step_combo.setCurrentIndex(0)  # default: 5°
            self.v3d_step_combo.activated.connect(
                lambda _i: self._on_view_pattern() if self.doc else None)
            row2.addWidget(self.v3d_step_combo)
            row2.addStretch(1)
            polay.addLayout(row2)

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
            self.v3d_chk_trans = QCheckBox("")
            self.v3d_chk_trans.setChecked(False)
            self._reg(lambda: self.v3d_chk_trans.setText(
                self.T("v3d_chk_trans")))
            for chk in (self.v3d_chk_axes, self.v3d_chk_peaks,
                        self.v3d_chk_antenna, self.v3d_chk_trans):
                chk.toggled.connect(self._sync_3d_display_options)
                row3.addWidget(chk)
            row3.addStretch(1)
            polay.addLayout(row3)
            lay.addWidget(self._v3d_pat_opts_box)

            # Contextual Panel B: Lean Wires bar — single Edit Wire button
            # + click-to-select / double-click-to-edit hint
            self._v3d_wire_opts_box = QWidget(box)
            self._v3d_wire_opts_box.setObjectName("RowWrap")
            wlay = QHBoxLayout(self._v3d_wire_opts_box)
            wlay.setContentsMargins(0, 0, 0, 0)
            wlay.setSpacing(8)
            self.v3d_edit_wire_btn = self._btn(
                "btn_edit_wire", self.edit_selected_wire)
            self.v3d_edit_wire_btn.setObjectName("PrimaryButton")
            wlay.addWidget(self.v3d_edit_wire_btn)
            self.v3d_wire_hint_lbl = self._lbl("v3d_wire_hint")
            self.v3d_wire_hint_lbl.setObjectName("MutedLabel")
            wlay.addWidget(self.v3d_wire_hint_lbl, 1)
            self._v3d_wire_opts_box.setVisible(False)
            lay.addWidget(self._v3d_wire_opts_box)

            try:
                from .viewport_qt import Viewport3D

                self.viewport = Viewport3D(palette=self._pal)
            except ImportError:
                self.viewport = None
                lay.addWidget(self._lbl("viewport_unavailable"))
            else:
                lay.addWidget(self.viewport, 1)
                self.viewport.set_edit_target(self)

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
            self._add_tab(box, "tab_view3d", out=True)

        def _set_3d_mode_ui(self, mode: str) -> None:
            self._v3d_mode = mode
            self.pat3d_btn.setChecked(mode == "pattern")
            self.cur_btn.setChecked(mode == "currents")
            self.wires3d_btn.setChecked(mode == "wires")
            is_wire = (mode == "wires")
            self._v3d_pat_opts_box.setVisible(not is_wire)
            self._v3d_wire_opts_box.setVisible(is_wire)

        def _switch_3d_mode(self, mode: str) -> None:
            self._set_3d_mode_ui(mode)
            if self.doc is None:
                return
            if mode == "wires":
                self.update_view_wires()
            elif mode == "currents":
                self._on_view_currents()
            else:
                self._on_view_pattern()

        def _refresh_active_3d_mode(self) -> None:
            self._switch_3d_mode(self._v3d_mode)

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
                translucent=bool(self.v3d_chk_trans.isChecked()),
            )

        def _on_v3d_floor_changed(self) -> None:
            if (getattr(self, "viewport", None) is None
                    or self._last_3d_raw is None):
                return
            from .view3d import pattern_scene

            ds3d, gain3d, model = self._last_3d_raw
            sc = pattern_scene(
                ds3d, gain3d,
                db_floor=self._current_3d_floor_db(),
                wires_model=model,
            )
            self.viewport.show_scene(sc, reset_camera=False)
            self._refresh_v3d_hud()

        def _set_3d_camera(self, view: str) -> None:
            if getattr(self, "viewport", None) is not None:
                self.viewport.set_camera_view(view)

        def _refresh_v3d_hud(self) -> None:
            if not hasattr(self, "v3d_hud_lbl"):
                return
            if getattr(self, "viewport", None) is None:
                self.v3d_hud_lbl.setText(self.T("viewport_unavailable"))
                return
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
                "smith_act_ladder", lambda: self.open_ladder_dialog().show())
            self.smith_ladder_btn.setObjectName("ToolButton")
            self.smith_apply_btn = self._btn(
                "smith_act_apply", self._on_embedded_smith_apply)
            self.smith_apply_btn.setObjectName("PrimaryButton")
            self.smith_apply_btn.setEnabled(False)
            self.smith_clear_btn = self._btn(
                "smith_act_clear", self._on_embedded_smith_clear)
            self.smith_clear_btn.setObjectName("ToolButton")
            self.smith_refresh_btn = self._btn(
                "btn_recompute", self._on_sweep)
            self.smith_refresh_btn.setObjectName("ToolButton")
            for b in (self.smith_resonate_btn, self.smith_pad_btn,
                      self.smith_ladder_btn, self.smith_apply_btn,
                      self.smith_clear_btn):
                row.addWidget(b)
            row.addStretch(1)
            row.addWidget(self.smith_refresh_btn)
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
                sol = get_backend("reference_dense").solve(
                    SolveProblem(document=self.doc,
                                 freq_hz=self._active_freq_hz()),
                    SolverOptions())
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
                    self.doc, self._active_freq_hz(), z_t)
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
            self.smith_hud_lbl.setText(
                f"{tr['smith_lbl_target']} {t['r_ohm']:.4g}"
                f"{t['x_ohm']:+.4g}j Ω  ·  "
                f"{tr['match_lbl_element']} r={el['r_ohm']:.4g}, "
                f"x={el['x_ohm']:+.4g} Ω  ·  "
                f"{tr['smith_lbl_verified']} {v['r_ohm']:.4g}"
                f"{v['x_ohm']:+.4g}j Ω")
            self.smith_apply_btn.setEnabled(True)

        def _on_embedded_smith_resonate(self) -> None:
            """1-click series reactance resonance match directly on chart."""
            from ..analysis.sweep import sweep_frequencies
            from ..model.hashing import document_model_hash

            tr = CATALOG[self.lang]
            if not self.match_advisor():
                self.smith_hud_lbl.setText(
                    tr["we_err_refused"].format(reason="see log"))
                return
            rep = self._match_report
            b, a, el = rep["zin_before"], rep["zin_after"], rep["element"]
            if el["kind"] == "series L":
                el_s = f"L = {el['value_H'] * 1e6:.4g} µH ({el['ohms']:+.4g} Ω)"
            elif el["kind"] == "series C":
                el_s = f"C = {el['value_F'] * 1e12:.4g} pF ({el['ohms']:+.4g} Ω)"
            else:
                el_s = tr["match_noop"]
            st = self._emb_smith_state
            st["dd"] = self._match_new_dd
            st["h"] = document_model_hash(self.doc)
            st["action"] = "matched rjx load applied (Smith)"
            ax_after = 0.0 if abs(a["x_ohm"]) < 1e-6 else a["x_ohm"]
            self.smith_hud_lbl.setText(
                f"{el_s}  ·  {b['r_ohm']:.3g}{b['x_ohm']:+.3g}j → "
                f"{a['r_ohm']:.3g}{ax_after:+.3g}j Ω  ·  "
                f"SWR {rep['swr_before']:.2f} → {rep['swr_after']:.2f}")
            self.smith_apply_btn.setEnabled(el["kind"] != "none")
            # Overlay candidate trace on the embedded Smith chart if swept
            ds = self._last_sweep
            if ds is not None and self._match_new_dd is not None:
                zref = float(self.doc.setup.zref_ohm)
                try:
                    mds = sweep_frequencies(
                        AntennaDocument.from_dict(self._match_new_dd),
                        ds.freqs_hz,
                        backend_name=ds.backend)
                    mg = [smith_gamma(p.zin_ohm, zref) for p in mds.points]
                    fdes = self._active_freq_hz()
                    idx = min(
                        range(len(ds.points)),
                        key=lambda i: abs(ds.points[i].freq_hz - fdes))
                    self.smith_plot.set_match_trace(mg, idx)
                except (ValueError, NotImplementedError):
                    pass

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
                    self.doc, self._active_freq_hz(), zref_ohm=zref)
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
            self.smith_hud_lbl.setText(
                f"{tr['pad_lbl_pad']} r={p['r_ohm']:.4g}, "
                f"x={p['x_ohm']:+.4g} Ω  ·  "
                f"{tr['pad_lbl_eff']} {rep['efficiency'] * 100:.3g}%  ·  "
                f"{tr['smith_lbl_verified']} {a['r_ohm']:.3g}"
                f"{a['x_ohm']:+.3g}j Ω")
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
            if self.apply_candidate(st["dd"], st["action"] or "match applied"):
                st["dd"] = st["h"] = None
                self.smith_apply_btn.setEnabled(False)
                self.smith_hud_lbl.setText(tr["smith_applied_target"])
                if self._auto_compute and not self._doc_is_heavy_quick():
                    self.analyze_all()

        def _on_embedded_smith_clear(self) -> None:
            self._emb_smith_state["dd"] = None
            self._emb_smith_state["h"] = None
            self.smith_apply_btn.setEnabled(False)
            self.smith_plot.set_target(None)
            self.smith_plot.set_match_trace([], -1)
            self.smith_plot.reset_view()
            self.smith_hud_lbl.setText(self.T("smith_ready_hint"))

        def _build_sweep_chart_tab(self) -> None:
            box = QWidget()
            box.setObjectName("TabPage")
            lay = QVBoxLayout(box)
            lay.setContentsMargins(8, 8, 8, 8)
            lay.setSpacing(6)
            row = QHBoxLayout()
            row.addStretch(1)
            self.sweep_chart_refresh_btn = self._btn(
                "btn_recompute", self._on_sweep)
            self.sweep_chart_refresh_btn.setObjectName("ToolButton")
            row.addWidget(self.sweep_chart_refresh_btn)
            lay.addLayout(row)
            self.sweep_plot = SweepPlotCanvas(
                palette=self._pal, lang=self.lang)
            lay.addWidget(self.sweep_plot, 1)
            self._add_tab(box, "tab_sweep_chart", out=True)

        def _refresh_embedded_smith(self) -> None:
            tr = CATALOG[self.lang]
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
            f0 = ds.points[0].freq_hz / 1e6
            f1 = ds.points[-1].freq_hz / 1e6
            foot = tr["smith_foot"].format(n=len(gammas), f0=f0, f1=f1)
            self.smith_plot.set_points(gammas, zref, title,
                                       tr["smith_none"], foot)

        def log(self, text: str) -> None:
            self.log_view.appendPlainText(text)
            if text.startswith("error:"):
                self._set_banner("error")

        def _log_action(self, cli: str) -> None:
            """Every GUI action records its exact CLI equivalent (parity)."""
            self.log(f"$ {cli}")

        # -- project I/O ------------------------------------------------
        def new_project(self) -> bool:
            doc = new_default_project(
                name="Untitled dipole",
                freq_hz=14.05e6,
            )
            doc.setup.zref_ohm = float(self._settings.default_zref_ohm)
            doc.meta.antfieldbench_version = __version__
            self._adopt(doc, None, "antfieldbench build dipole <new> "
                        "--freq 14.05e6")
            return True

        def open_project(self, path: str) -> bool:
            try:
                doc = load_project(path)
            except Exception as exc:  # noqa: BLE001 — surfaced in the log
                self.log(f"error: {exc}")
                return False
            self._adopt(doc, str(path), f"antfieldbench info {path}")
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
            self._adopt(doc, None, cli=None)  # CLI already logged
            return True

        def export_maa(self, path: str) -> bool:
            from ..io.maa import document_to_maa

            if self.doc is None:
                self.log("error: no project loaded")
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
            if not target.endswith(PROJECT_EXTENSION):
                target += PROJECT_EXTENSION
            try:
                save_project(self.doc, target)
            except Exception as exc:  # noqa: BLE001
                self.log(f"error: {exc}")
                return False
            self.project_path = target
            self._log_action(f"antfieldbench export/save -> {target}")
            self._update_status()
            self._sync_activity_pill()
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
            self._heavy_segs = 0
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
                   cli: str | None) -> None:
            if cli:
                self._log_action(cli)
            self.doc = doc
            self.project_path = path
            self._invalidate_cached_dialogs()
            self._clear_results_ui()
            self._reset_history()  # loading a file is not a user edit
            self.freq_edit.setText(f"{doc.meta.freq_hz / 1e6:g}")
            self.zref_edit.setText(f"{doc.setup.zref_ohm:g}")
            self.sw_start.setText(f"{doc.meta.freq_hz / 1e6 * 0.98:g}")
            self.sw_stop.setText(f"{doc.meta.freq_hz / 1e6 * 1.02:g}")
            self._refresh_geometry_table()
            self._refresh_elements_tables()
            self._refresh_ground_bar()
            self._update_status()
            self._update_undo_redo_ui()
            self._set_banner("pending")
            self._sync_activity_pill()
            self.update_view_wires()

        def _refresh_geometry_table(self) -> None:
            from ..model.elements import wire_real_dimensions

            wires = [w for a in (self.doc.antennas if self.doc else [])
                     for w in a.wires]
            umode = str(self.doc.meta.unit_mode) if self.doc else "m"
            freq_hz = float(self.doc.meta.freq_hz) if self.doc else 14.05e6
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
            self._refresh_geom_summary()

        # -- elements (M9h): sources & loads tables, same guard chain --
        def _build_elements_tab(self) -> None:
            box = QWidget()
            box.setObjectName("TabPage")
            lay = QVBoxLayout(box)
            lay.setContentsMargins(8, 8, 8, 8)
            lay.setSpacing(7)
            self.el_note_lbl = self._lbl("el_note")
            self.el_note_lbl.setWordWrap(True)
            self.el_note_lbl.setObjectName("MutedLabel")
            lay.addWidget(self.el_note_lbl)

            srcrow = QHBoxLayout()
            self.src_add_btn = self._btn("el_btn_add_src",
                                         self.add_source_row)
            self.src_add_btn.setObjectName("ToolButton")
            self.src_del_btn = self._btn("el_btn_del_src",
                                         self.remove_source_row)
            self.src_del_btn.setObjectName("ToolButton")
            srcrow.addWidget(self.src_add_btn)
            srcrow.addWidget(self.src_del_btn)
            srcrow.addStretch(1)
            lay.addLayout(srcrow)
            self.src_table = QTableWidget(0, 4)
            self._table_headers(self.src_table, ["el_hdr_wire",
                                                 "el_hdr_pulse",
                                                 "el_hdr_v",
                                                 "el_hdr_phase"])
            self.src_table.horizontalHeader().setSectionResizeMode(
                QHeaderView.Stretch)
            lay.addWidget(self.src_table, 1)

            ldrow = QHBoxLayout()
            self.ld_add_btn = self._btn("el_btn_add_load",
                                        self.add_load_row)
            self.ld_add_btn.setObjectName("ToolButton")
            self.ld_del_btn = self._btn("el_btn_del_load",
                                        self.remove_load_row)
            self.ld_del_btn.setObjectName("ToolButton")
            ldrow.addWidget(self.ld_add_btn)
            ldrow.addWidget(self.ld_del_btn)
            ldrow.addStretch(1)
            lay.addLayout(ldrow)
            self.ld_table = QTableWidget(0, 4)
            self._table_headers(self.ld_table, ["el_hdr_kind",
                                                "el_hdr_wire",
                                                "el_hdr_pulse",
                                                "el_hdr_params"])
            self.ld_table.horizontalHeader().setSectionResizeMode(
                QHeaderView.Stretch)
            lay.addWidget(self.ld_table, 1)

            apply_el = self._btn("el_btn_apply", self.apply_elements)
            apply_el.setObjectName("PrimaryButton")
            lay.addWidget(apply_el)
            self._add_tab(box, "tab_elements")

        def _refresh_elements_tables(self) -> None:
            import json as _json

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
            self.ld_table.setRowCount(len(loads))
            for i, ld in enumerate(loads):
                vals = [ld["kind"], ld["wire"], ld["pulse"],
                        _json.dumps(ld["params"], sort_keys=True)]
                for c, v in enumerate(vals):
                    self.ld_table.setItem(i, c, QTableWidgetItem(str(v)))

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
            import json as _json

            r = self.ld_table.rowCount()
            self.ld_table.insertRow(r)
            vals = ["rjx", "1", "C0",
                    _json.dumps({"r_ohm": 50.0, "x_ohm": 0.0},
                                sort_keys=True)]
            for c, v in enumerate(vals):
                self.ld_table.setItem(r, c, QTableWidgetItem(v))

        def remove_load_row(self) -> None:
            r = self.ld_table.currentRow()
            if r >= 0:
                self.ld_table.removeRow(r)

        def apply_elements(self) -> bool:
            import json as _json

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
                loads = []
                for i in range(self.ld_table.rowCount()):
                    params = _json.loads(
                        self._cell(self.ld_table, i, 3, "{}"))
                    if not isinstance(params, dict):
                        raise ValueError(
                            "load params must be a JSON object")
                    loads.append({
                        "kind": self._cell(self.ld_table, i, 0),
                        "wire": int(self._cell(self.ld_table, i, 1)),
                        "pulse": self._cell(self.ld_table, i, 2),
                        "params": params,
                    })
            except (ValueError, TypeError) as exc:
                self.log(f"error: elements: {exc} — document NOT "
                         "modified")
                self._refresh_elements_tables()
                return False
            ant["sources"] = sources
            ant["loads"] = loads
            return self.apply_candidate(dd, "elements applied")

        # -- document mutations (M9d) -----------------------------------
        def _guard_candidate(self, dd: dict) -> AntennaDocument:
            new_doc = AntennaDocument.from_dict(dd)
            errors, _warnings = new_doc.audit()
            if errors:
                raise ValueError("check FAILED: " + "; ".join(errors))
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

        def _commit_doc(self, new_doc: AntennaDocument, action: str) -> None:
            from ..model.hashing import document_model_hash

            self.doc = new_doc
            self._last_sweep = None
            self._last_solve_payload = None
            self._last_3d_raw = None
            self._heavy_segs = 0
            if hasattr(self, "_emb_smith_state"):
                self._emb_smith_state["dd"] = None
                self._emb_smith_state["h"] = None
                self.smith_apply_btn.setEnabled(False)
                self.smith_plot.set_target(None)
            self.sweep_table.setRowCount(0)
            self._refresh_embedded_smith()
            self.sweep_plot.clear()
            self._refresh_geometry_table()
            self._refresh_elements_tables()
            self._refresh_ground_bar()
            self._update_status()
            self._update_undo_redo_ui()
            self._set_banner("pending")
            self._sync_activity_pill()
            self.update_view_wires()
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
            return self.apply_candidate(dd, f"wire {new_id} added")

        def delete_selected_wire(self) -> bool:
            row = self.wire_table.currentRow()
            if row < 0:
                self.log("error: select a wire row first")
                return False
            return self.delete_wire_row(row)

        def delete_wire_row(self, row: int) -> bool:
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
            return self.apply_candidate(dd, f"wire {wire_id} deleted")

        def transform_geometry(self) -> bool:
            if self.doc is None:
                self.log("error: no project loaded")
                return False
            vals = {}
            for edit, key in ((self.tr_dx, "dx"), (self.tr_dy, "dy"),
                              (self.tr_dz, "dz"), (self.tr_rz, "rz")):
                try:
                    vals[key] = float(edit.text() or 0.0)
                except ValueError:
                    self.log(f"error: {key} is not a number: "
                             f"{edit.text()!r}")
                    return False
                if not np.isfinite(vals[key]):
                    self.log(f"error: {key} must be finite")
                    return False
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
            return self.apply_candidate(
                dd,
                f"transform rz={vals['rz']:g}° "
                f"d=({vals['dx']:g},{vals['dy']:g},{vals['dz']:g})")

        def _apply_geometry(self) -> bool:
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
                        if item is not None and item.text().strip():
                            w[pt][ax] = float(item.text())
                    r = self.wire_table.item(i, 7)
                    if r is not None and r.text().strip():
                        w["radius_mm"] = float(r.text())
                    s = self.wire_table.item(i, 8)
                    if s is not None and s.text().strip():
                        try:
                            w["seg"] = int(s.text())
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
            return True

        def _update_status(self) -> None:
            from ..model.hashing import document_model_hash

            if self.doc is None:
                self.statusBar().showMessage(
                    f"schema {SCHEMA_ID} · {self.T('status_none')}")
                return
            self.statusBar().showMessage(
                f"schema {SCHEMA_ID} · {self.project_path or 'unsaved'} · "
                f"model {document_model_hash(self.doc)[:18]}…")

        # -- computation (worker threads) -------------------------------
        def _start(self, fn, on_ok, on_fail=None) -> bool:
            if self._worker is not None and self._worker.isRunning():
                self.log("error: a computation is already running")
                return False
            self._set_banner("solving")
            self._worker = ComputeWorker(fn, parent=self)
            self._worker.finished_ok.connect(on_ok)
            self._worker.failed.connect(on_fail or self._on_failed)
            self._worker.finished.connect(self._drain_pending_analyze)
            self._worker.start()
            return True

        def _drain_pending_analyze(self) -> None:
            kw = self._pending_analyze_kw
            if kw is not None and self.doc is not None:
                self._pending_analyze_kw = None
                self.analyze_all(**kw)

        def _on_failed(self, msg: str) -> None:
            if self.zin_lbl.text() in (
                    CATALOG["en"]["status_solving"],
                    CATALOG["ru"]["status_solving"]):
                self.zin_lbl.setText("—")
            self._set_banner("error")
            self.log(msg)

        def wait_for_work(self, timeout_ms: int = 120_000) -> bool:
            if self._worker is None:
                return True
            ok = self._worker.wait(timeout_ms)
            QApplication.processEvents()
            return ok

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
            return freq_mhz * 1e6, zref, self.backend_combo.currentText()

        def _active_freq_hz(self) -> float:
            assert self.doc is not None
            try:
                val = float(self.freq_edit.text())
                if np.isfinite(val) and val > 0:
                    return val * 1e6
            except ValueError:
                pass
            return float(self.doc.meta.freq_hz)

        def _on_run_heavy(self) -> None:
            """Triggered from the heavy-model notification banner button."""
            self.analyze_all(include_sweep=True, step_3d_deg=5.0)

        def analyze_all(
            self,
            *,
            include_sweep: bool | None = None,
            step_3d_deg: float | None = None,
        ) -> bool:
            """Compute solve, 2D pattern cut, 3D radiation surface, and
            (for fast models or when explicitly requested) frequency sweep +
            Smith + Sweep charts in a single background pass."""
            from ..model.hashing import document_model_hash

            if self._worker is not None and self._worker.isRunning():
                self._pending_analyze_kw = {
                    "include_sweep": include_sweep,
                    "step_3d_deg": step_3d_deg,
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

            def run():
                from ..analysis.derived import gain_dbi, swr_from_zin
                from ..analysis.sweep import sweep_frequencies
                from ..discretization.segment import discretize_document
                from ..fields.farfield import compute_far_field
                from ..solver import get_backend
                from ..solver.protocol import SolveProblem, SolverOptions
                from .view3d import pattern_scene

                model = discretize_document(doc, freq_hz)
                n_seg = int(model.n_segments)
                is_heavy = _is_heavy_model(doc, n_seg)
                do_sweep = (not is_heavy) if include_sweep is None else bool(
                    include_sweep)
                eff_step = (float(step_3d_deg) if step_3d_deg is not None
                            else (10.0 if (is_heavy and not do_sweep)
                                  else ui_step))
                heavy_skipped = is_heavy and not do_sweep

                sol = get_backend(backend).solve(
                    SolveProblem(document=doc, freq_hz=freq_hz),
                    SolverOptions(backend=backend, precision="fp64"))
                prov = sol.provenance
                solve_payload = {
                    "zin": complex(sol.zin),
                    "swr": swr_from_zin(sol.zin, zref),
                    "backend_used": prov.backend if prov else backend,
                    "formulation": prov.formulation if prov else "?",
                    "model_hash": prov.model_hash if prov else doc_hash,
                    "auto_selection": dict(
                        sol.diagnostics.get("auto_selection", {})),
                }

                # 2D pattern cut using the same solved currents
                if azimuth_cut:
                    zen2 = np.full(72, 90.0)
                    az2 = np.linspace(0.0, 355.0, 72)
                else:
                    zen2 = np.linspace(0.0, 180.0, 73)
                    az2 = np.zeros(73)
                ds2 = compute_far_field(
                    model, sol.currents, sol.provenance, zin=sol.zin,
                    feed_segment=int(model.feeds[0].segment),
                    zenith_deg=zen2, azimuth_deg=az2,
                    rear_sector_deg=float(doc.setup.fb_rear_sector_deg))
                gain2 = gain_dbi(ds2.e_theta, ds2.e_phi,
                                 float(ds2.extras["p_acc_w"]))
                gain2 = np.where(np.asarray(ds2.valid), gain2, np.nan)
                ang2 = ds2.azimuth_deg if azimuth_cut else ds2.zenith_deg
                pat2_payload = {
                    "angles": [float(a) for a in ang2],
                    "gain": [float(g) for g in gain2],
                    "max_gain": ds2.extras["max_gain_dbi"],
                    "fb_db": ds2.extras["fb_db"],
                }

                # 3D radiation surface using the same solved currents
                n_zen3 = max(7, int(round(180.0 / eff_step)) + 1)
                n_az3 = max(12, int(round(360.0 / eff_step)))
                zen3 = np.repeat(np.linspace(0.0, 180.0, n_zen3), n_az3)
                az3 = np.tile(
                    np.linspace(0.0, 360.0 - 360.0 / n_az3, n_az3), n_zen3)
                ds3 = compute_far_field(
                    model, sol.currents, sol.provenance, zin=sol.zin,
                    feed_segment=int(model.feeds[0].segment),
                    zenith_deg=zen3, azimuth_deg=az3,
                    rear_sector_deg=float(doc.setup.fb_rear_sector_deg))
                gain3 = gain_dbi(ds3.e_theta, ds3.e_phi,
                                 float(ds3.extras["p_acc_w"]))
                scene3d = pattern_scene(
                    ds3, gain3, db_floor=db_floor, wires_model=model)

                sweep_ds = None
                if do_sweep:
                    freqs = np.linspace(sw_start * 1e6, sw_stop * 1e6, sw_n)
                    sweep_ds = sweep_frequencies(
                        doc, freqs, backend_name=backend)

                return {
                    "doc_hash": doc_hash,
                    "freq_mhz": freq_hz / 1e6,
                    "azimuth_cut": azimuth_cut,
                    "n_segments": n_seg,
                    "heavy_skipped": heavy_skipped,
                    "eff_step": eff_step,
                    "solve": solve_payload,
                    "pat2": pat2_payload,
                    "ds3": ds3,
                    "gain3": gain3,
                    "model": model,
                    "scene3d": scene3d,
                    "sweep": sweep_ds,
                }

            def show(bundle: dict) -> None:
                if (self.doc is None
                        or document_model_hash(self.doc)
                        != bundle["doc_hash"]):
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

                # 2D Pattern
                p2 = bundle["pat2"]
                cut_key = "cut_az" if bundle["azimuth_cut"] else "cut_el"
                sc3 = bundle["scene3d"]
                mg3 = sc3.get("gmax_dbi")
                fb3 = sc3.get("fb_db")
                mg2 = p2["max_gain"]
                if mg2 is not None and np.isfinite(mg2):
                    fmt = dict(freq=bundle["freq_mhz"], gmax=float(mg2))
                    self.pattern_plot.set_cut(
                        p2["angles"], p2["gain"],
                        self.T("pat_title").format(
                            cut=self.T(cut_key), **fmt))
                else:
                    self.pattern_plot.set_cut(
                        p2["angles"], p2["gain"],
                        f"{self.T(cut_key)} @ {bundle['freq_mhz']:g} MHz")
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

                # 3D Scene + HUD
                self._last_3d_raw = (
                    bundle["ds3"], bundle["gain3"], bundle["model"])
                self._set_3d_mode_ui("pattern")
                if self.viewport is not None:
                    self.viewport.show_scene(sc3)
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
                       if sw is not None else ", sweep deferred (heavy)"))

                if bundle["heavy_skipped"]:
                    self._heavy_segs = bundle["n_segments"]
                    self._set_banner("heavy")
                    self.log(
                        f"note: heavy model ({bundle['n_segments']} segs) — "
                        "fast solve + 2D/3D preview computed; use banner "
                        "button or Sweep for full sweep & 5 deg 3D")
                else:
                    self._heavy_segs = 0
                    self._set_banner("synced_all")
                self._sync_activity_pill()

            if self._start(run, show):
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
            backend = self.backend_combo.currentText()
            doc = self.doc
            self._log_action(
                f"antfieldbench sweep {self.project_path or '<project>'} "
                f"--range {start * 1e6:g} {stop * 1e6:g} {n} "
                f"--backend {backend}")

            def run():
                from ..analysis.sweep import sweep_frequencies

                freqs = np.linspace(start * 1e6, stop * 1e6, n)
                return sweep_frequencies(doc, freqs, backend_name=backend)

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

            self._start(run, show)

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
                f0 = ds.points[0].freq_hz / 1e6
                f1 = ds.points[-1].freq_hz / 1e6
                foot = tr["smith_foot"].format(n=len(gammas), f0=f0, f1=f1)
                plot.set_points(gammas, zref, title, tr["smith_none"], foot)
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
                                x=self._match_report["x_ohm"]))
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
                    sol = get_backend("reference_dense").solve(
                        SolveProblem(document=self.doc,
                                     freq_hz=self.doc.meta.freq_hz),
                        SolverOptions())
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
            backend = self.backend_combo.currentText()
            self._log_action(
                f"antfieldbench farfield {self.project_path or '<project>'} "
                f"--freq {freq_mhz * 1e6:g} --backend {backend}")

            def run():
                from ..analysis.derived import gain_dbi
                from ..discretization.segment import discretize_document
                from ..fields.farfield import compute_far_field
                from ..solver import get_backend
                from ..solver.protocol import SolveProblem, SolverOptions

                sol = get_backend(backend).solve(
                    SolveProblem(document=doc, freq_hz=freq_mhz * 1e6),
                    SolverOptions(backend=backend, precision="fp64"))
                model = discretize_document(doc, freq_mhz * 1e6)
                if azimuth_cut:
                    zen = np.full(72, 90.0)
                    az = np.linspace(0.0, 355.0, 72)
                else:
                    zen = np.linspace(0.0, 180.0, 73)
                    az = np.zeros(73)
                ds = compute_far_field(
                    model, sol.currents, sol.provenance, zin=sol.zin,
                    feed_segment=int(model.feeds[0].segment),
                    zenith_deg=zen, azimuth_deg=az,
                    rear_sector_deg=doc.setup.fb_rear_sector_deg)
                gain = gain_dbi(ds.e_theta, ds.e_phi,
                                float(ds.extras["p_acc_w"]))
                gain = np.where(np.asarray(ds.valid), gain, np.nan)
                angles = (ds.azimuth_deg if azimuth_cut else ds.zenith_deg)
                return {
                    "angles": [float(a) for a in angles],
                    "gain": [float(g) for g in gain],
                    "max_gain": ds.extras["max_gain_dbi"],
                    "fb_db": ds.extras["fb_db"],
                }

            def show(payload) -> None:
                cut_key = "cut_az" if azimuth_cut else "cut_el"
                mg = payload["max_gain"]
                fb = payload["fb_db"]
                if mg is None or not np.isfinite(mg):
                    self.pattern_plot.set_cut(
                        payload["angles"], payload["gain"],
                        f"{self.T(cut_key)} @ {freq_mhz:g} MHz")
                    self.gain_lbl.setText("n/a")
                    self.log(f"pattern: {CATALOG['en'][cut_key]} @ "
                             f"{freq_mhz:g} MHz (no finite gain samples)")
                    self._set_banner("synced")
                    return
                fmt = dict(freq=freq_mhz, gmax=float(mg))
                title = self.T("pat_title").format(
                    cut=self.T(cut_key), **fmt)
                self.pattern_plot.set_cut(
                    payload["angles"], payload["gain"], title)
                fb_txt = (f"{float(fb):.2f} dB"
                          if (fb is not None and np.isfinite(fb)) else "n/a")
                self.gain_lbl.setText(f"{float(mg):.3f} dBi · F/B {fb_txt}")
                en = CATALOG["en"]
                self.log("pattern: " + en["pat_title"].format(
                    cut=en[cut_key], **fmt))
                self._set_banner("synced")

            self._start(run, show)

        # -- 3D view (M8i) ----------------------------------------------
        def update_view_wires(self) -> None:
            if self.viewport is None or self.doc is None:
                return
            try:
                from ..discretization.segment import discretize_document
                from .view3d import wires_scene

                model = discretize_document(self.doc, self.doc.meta.freq_hz)
                self._set_3d_mode_ui("wires")
                sel_wid = self._wire_id_for_row(self.wire_table.currentRow())
                if sel_wid is None and model.wires:
                    sel_wid = int(model.wires[0].wire_id)
                self.viewport._selected_wire_id = sel_wid
                self.viewport.show_scene(wires_scene(model))
                self._refresh_v3d_hud()
            except (ImportError, ValueError, NotImplementedError) as exc:
                self.log(f"3d wires: {exc}")

        def _view_worker(self, compute, kind: str) -> None:
            if self.doc is None:
                self.log("error: no project loaded")
                return

            def run():
                return compute()

            def show(payload) -> None:
                try:
                    if (isinstance(payload, dict)
                            and "_raw_3d" in payload):
                        self._last_3d_raw = payload.pop("_raw_3d")
                    self.viewport.show_scene(payload)
                    self._refresh_v3d_hud()
                    self._set_banner("synced")
                except (ImportError, ValueError) as exc:
                    self.log(f"3d {kind}: {exc}")

            if self._start(run, show):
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
            backend = self.backend_combo.currentText()
            step = self._current_3d_step_deg()
            db_floor = self._current_3d_floor_db()
            self._log_action(
                f"antfieldbench farfield {self.project_path or '<project>'}"
                f" --freq {freq:g} --zenith-step {step:g} "
                f"--azimuth-step {step:g} (3D surface grid)")

            def compute():
                from ..analysis.derived import gain_dbi
                from ..discretization.segment import discretize_document
                from ..fields.farfield import compute_far_field
                from ..solver import get_backend
                from ..solver.protocol import SolveProblem, SolverOptions
                from .view3d import pattern_scene

                sol = get_backend(backend).solve(
                    SolveProblem(document=doc, freq_hz=freq),
                    SolverOptions(backend=backend, precision="fp64"))
                model = discretize_document(doc, freq)
                n_zen = max(7, int(round(180.0 / step)) + 1)
                n_az = max(12, int(round(360.0 / step)))
                zen = np.repeat(np.linspace(0.0, 180.0, n_zen), n_az)
                az = np.tile(
                    np.linspace(0.0, 360.0 - 360.0 / n_az, n_az), n_zen)
                ds = compute_far_field(
                    model, sol.currents, sol.provenance, zin=sol.zin,
                    feed_segment=int(model.feeds[0].segment),
                    zenith_deg=zen, azimuth_deg=az,
                    rear_sector_deg=float(doc.setup.fb_rear_sector_deg))
                gain = gain_dbi(ds.e_theta, ds.e_phi,
                                float(ds.extras["p_acc_w"]))
                sc = pattern_scene(
                    ds, gain, db_floor=db_floor, wires_model=model)
                sc["_raw_3d"] = (ds, gain, model)
                return sc

            self._view_worker(compute, "pattern")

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
            backend = self.backend_combo.currentText()
            self._log_action(
                f"antfieldbench solve {self.project_path or '<project>'}"
                f" --freq {freq:g} --backend {backend} (current magnitudes)")

            def compute():
                from ..discretization.segment import discretize_document
                from ..solver import get_backend
                from ..solver.protocol import SolveProblem, SolverOptions
                from .view3d import wires_scene

                sol = get_backend(backend).solve(
                    SolveProblem(document=doc, freq_hz=freq),
                    SolverOptions(backend=backend, precision="fp64"))
                model = discretize_document(doc, freq)
                return wires_scene(model, sol.currents)

            self._view_worker(compute, "currents")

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
            if getattr(self, "_build_lang", None) != self.lang:
                old = getattr(self, "_build_dlg", None)
                if old is not None:
                    old.close()
                dlg = QDialog(self)
                tr = CATALOG[self.lang]
                dlg.setWindowTitle(tr["build_title"])
                dlg.resize(500, 290)
                lay = QVBoxLayout(dlg)
                lay.setContentsMargins(14, 14, 14, 14)
                lay.setSpacing(10)
                note = QLabel(tr["build_note"])
                note.setWordWrap(True)
                note.setObjectName("MutedLabel")
                lay.addWidget(note)
                form = QFormLayout()
                tpl = QComboBox()
                tpl.addItems(["dipole", "loop", "vertical", "yagi",
                              "vquad", "triangle", "fan", "gp",
                              "inverted_v", "inverted_l", "moxon",
                              "quad", "biquad", "corner_reflector"])
                freq = QLineEdit("14050000")
                params = QLineEdit("{}")
                form.addRow(tr["build_lbl_template"], tpl)
                form.addRow(tr["build_lbl_freq"], freq)
                form.addRow(tr["build_lbl_params"], params)
                lay.addLayout(form)
                status = QLabel("")
                status.setWordWrap(True)
                lay.addWidget(status)
                btn = QPushButton(tr["build_btn"])
                btn.setObjectName("PrimaryButton")
                lay.addWidget(btn)

                def do_build() -> None:
                    ok = self.build_antenna(tpl.currentText(), freq.text(),
                                            params.text())
                    if ok:
                        status.setText(tr["build_done"].format(
                            tpl=tpl.currentText()))
                        dlg.close()
                    else:
                        status.setText(
                            tr["we_err_refused"].format(reason="see log"))

                btn.clicked.connect(do_build)
                self._build_dlg = dlg
                self._build_lang = self.lang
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
            self.log(f"built {template}: model hash now "
                     f"{document_model_hash(doc)[:18]}…")
            return True

        # -- preset library (M9s) ---------------------------------------
        def _build_presets_tab(self) -> None:
            box = QWidget()
            box.setObjectName("TabPage")
            lay = QVBoxLayout(box)
            lay.setContentsMargins(8, 8, 8, 8)
            lay.setSpacing(8)
            note = self._lbl("pre_note")
            note.setWordWrap(True)
            note.setObjectName("MutedLabel")
            lay.addWidget(note)
            self.preset_combo = CleanComboBox()
            self.preset_combo.currentIndexChanged.connect(self._on_preset_pick)
            lay.addWidget(self.preset_combo)
            self.preset_info = QLabel("")
            self.preset_info.setWordWrap(True)
            self.preset_info.setObjectName("preset_info")
            self.preset_info.setTextInteractionFlags(
                Qt.TextSelectableByMouse)
            lay.addWidget(self.preset_info)
            row = QHBoxLayout()
            row.setSpacing(6)
            b_load = self._btn("pre_btn_load", self._on_preset_load)
            b_load.setObjectName("PrimaryButton")
            b_save = self._btn("pre_btn_save", self._on_preset_save)
            b_save.setObjectName("ToolButton")
            b_del = self._btn("pre_btn_delete", self._on_preset_delete)
            b_del.setObjectName("ToolButton")
            row.addWidget(b_load)
            row.addWidget(b_save)
            row.addWidget(b_del)
            lay.addLayout(row)
            lay.addStretch(1)
            self._add_tab(box, "tab_presets")
            self._refresh_presets()

        def _populate_preset_combo(self, combo: QComboBox,
                                   grouped) -> None:
            from PySide6.QtGui import QStandardItem

            combo.blockSignals(True)
            combo.clear()
            for group, items in grouped:
                head = QStandardItem(group)
                head.setEnabled(False)
                combo.model().appendRow(head)
                for e in items:
                    row = QStandardItem(f"  {e['preset_label']}")
                    row.setData(e["key"], Qt.ItemDataRole.UserRole)
                    combo.model().appendRow(row)
            combo.blockSignals(False)

        def _select_combo_key(self, combo: QComboBox,
                              key: str | None) -> None:
            combo.blockSignals(True)
            if key:
                for i in range(combo.count()):
                    if combo.itemData(i) == key:
                        combo.setCurrentIndex(i)
                        break
            else:
                for i in range(combo.count()):
                    if combo.itemData(i):
                        combo.setCurrentIndex(i)
                        break
            combo.blockSignals(False)

        def _refresh_presets(self, keep: str | None = None) -> None:
            from .. import presets as P

            keep = keep or self._preset_key()
            grouped = P.grouped_presets()
            self._populate_preset_combo(self.preset_combo, grouped)
            self._select_combo_key(self.preset_combo, keep)
            if hasattr(self, "top_preset_combo"):
                self._populate_preset_combo(self.top_preset_combo, grouped)
                self._select_combo_key(self.top_preset_combo,
                                       self._preset_key())
            self._on_preset_pick()

        def _preset_key(self) -> str | None:
            i = self.preset_combo.currentIndex()
            return self.preset_combo.itemData(i) if i >= 0 else None

        def _on_preset_pick(self) -> None:
            from .. import presets as P

            key = self._preset_key()
            if hasattr(self, "top_preset_combo"):
                self._select_combo_key(self.top_preset_combo, key)
            entry = P.find_preset(key) if key else None
            if hasattr(self, "hdr_preset_del_btn"):
                self.hdr_preset_del_btn.setEnabled(
                    bool(entry and entry.get("is_user")))
            if entry is None:
                self.preset_info.setText("")
                return
            lines = [entry["title"], f"[{entry['badge']}]"]
            if entry.get("summary"):
                lines.append(entry["summary"])
            if entry.get("specs"):
                lines.append(entry["specs"])
            if entry.get("cli"):
                lines.append("$ " + entry["cli"])
            self.preset_info.setText("\n".join(lines))

        def _on_top_preset_activated(self, idx: int) -> None:
            key = self.top_preset_combo.itemData(idx)
            if not key:
                return
            self._select_combo_key(self.preset_combo, key)
            self._on_preset_pick()
            self._on_preset_load(force_auto=True)

        def _load_preset_by_key(self, key: str, *,
                                force_auto: bool = False) -> None:
            self._select_combo_key(self.preset_combo, key)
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
            self._adopt(doc, None,
                        f"antfieldbench presets build {key} <memory>")
            self.log(f"preset {key} loaded: model hash now "
                     f"{document_model_hash(doc)[:18]}…")
            if force_auto or self._auto_compute:
                self.analyze_all()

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
            try:
                entry = P.save_user_preset(name, self.doc.to_dict())
            except (ValueError, TypeError) as exc:
                self.log(f"error: preset save: {exc}")
                return
            self._refresh_presets(keep=entry["key"])
            self.log(f"preset saved: {entry['key']}")

        def _on_preset_delete(self) -> None:
            from .. import presets as P

            key = self._preset_key()
            if key is None:
                return
            if P.delete_user_preset(key):
                self.log(f"preset deleted: {key}")
                self._refresh_presets()
            else:
                self.log(f"error: preset delete: {key} is a built-in "
                         "(protected) or unknown — nothing removed")

        # -- matching advisor (M9k) -------------------------------------
        def match_advisor(self) -> bool:
            from ..analysis.matching import match_series_reactance
            from ..model.hashing import document_model_hash

            if self.doc is None:
                self.log("error: no project loaded")
                return False
            try:
                new_doc, rep = match_series_reactance(
                    self.doc, self.doc.meta.freq_hz)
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
            self._match_new_dd = new_doc.to_dict()
            self._match_report = rep
            self._match_base_hash = document_model_hash(self.doc)
            return True

        def open_match_dialog(self):
            from ..model.hashing import document_model_hash

            if getattr(self, "_match_lang", None) == self.lang:
                return self._match_dlg
            old = getattr(self, "_match_dlg", None)
            if old is not None:
                old.close()
            dlg = QDialog(self)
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
            q = max(1, (seg if seg > 0 else 16) // 4)
            return f"{wire.id}:B{q},{wire.id}:B{3 * q}"

        def open_ladder_dialog(self):
            if getattr(self, "_lad_lang", None) == self.lang:
                return self._lad_dlg
            old = getattr(self, "_lad_dlg", None)
            if old is not None:
                old.close()
            dlg = QDialog(self)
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
            tgt = QLineEdit("50+0j")
            pos = QLineEdit(self._ladder_default_positions())
            ev = QLineEdit("160")
            for key, wid in (("lad_lbl_target", tgt),
                             ("lad_lbl_positions", pos),
                             ("lad_lbl_evals", ev)):
                lay.addWidget(QLabel(tr[key]))
                lay.addWidget(wid)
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
                        self.doc, self.doc.meta.freq_hz, target,
                        positions, max_evals=budget)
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

            def do_apply() -> None:
                from ..model.hashing import document_model_hash

                if (self.doc is None or self._lad_new_dd is None
                        or self._lad_base_hash
                        != document_model_hash(self.doc)):
                    report.setText(tr["we_err_refused"].format(
                        reason="stale candidate"))
                    return
                if self.apply_candidate(
                        self._lad_new_dd, "ladder rjx loads applied"):
                    report.setText(tr["lad_applied"])
                    apply_btn.setEnabled(False)
                    self._lad_new_dd = self._lad_base_hash = None

            run_btn = QPushButton(tr["match_btn_run"])
            run_btn.setObjectName("PrimaryButton")
            apply_btn = QPushButton(tr["lad_btn_apply"])
            apply_btn.setEnabled(False)
            run_btn.clicked.connect(do_run)
            apply_btn.clicked.connect(do_apply)
            lay.addWidget(run_btn)
            lay.addWidget(apply_btn)
            self._lad_dlg = dlg
            self._lad_lang = self.lang
            return dlg

        # -- lossy pad (M9r) --------------------------------------------
        def open_pad_dialog(self):
            if getattr(self, "_pad_lang", None) == self.lang:
                return self._pad_dlg
            old = getattr(self, "_pad_dlg", None)
            if old is not None:
                old.close()
            dlg = QDialog(self)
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
            zr = QLineEdit(
                f"{self.doc.setup.zref_ohm:g}" if self.doc else "50")
            lay.addWidget(QLabel(tr["pad_lbl_zref"]))
            lay.addWidget(zr)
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

        # -- modal wire editor (M9f) ------------------------------------
        def edit_selected_wire(self):
            from .wire_editor import build_wire_editor_dialog

            row = self.wire_table.currentRow()
            if row < 0 and self.wire_table.rowCount() >= 1:
                row = 0
                self.wire_table.setCurrentCell(0, 0)
                self.wire_table.selectRow(0)
            dlg = build_wire_editor_dialog(self, row, lang=self.lang)
            if dlg is not None:
                self._wire_editor_dlg = dlg
                dlg.show()
            return dlg

        # -- optimizer window (M9e) -------------------------------------
        def open_optimizer(self):
            from .optimizer_dlg import build_optimizer_dialog

            if getattr(self, "_opt_lang", None) != self.lang:
                old = getattr(self, "_opt_dlg", None)
                if old is not None:
                    old.close()
                self._opt_dlg = build_optimizer_dialog(
                    self, self, lang=self.lang)
                self._opt_lang = self.lang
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
            backend = dlg.backend_combo.currentText()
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
                self._set_banner("synced")

            def on_fail(msg: str) -> None:
                dlg.show_failure(msg)
                self._on_failed(msg)

            ok = self._start(run, on_ok, on_fail)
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

        # -- File & Export Dialogs --------------------------------------
        def _start_dir(self) -> str:
            if self._settings.last_export_dir:
                return self._settings.last_export_dir
            if self.project_path:
                return str(Path(self.project_path).parent)
            return ""

        def _remember_dir(self, path: str) -> None:
            self._settings.last_export_dir = str(Path(path).parent)
            self._save_settings_if_enabled()

        def _dialog_open(self) -> None:
            path, _ = QFileDialog.getOpenFileName(
                self, self.T("dlg_open_title"), self._start_dir(),
                "AntFieldBench projects (*.afb.json);;All files (*)")
            if path:
                self._remember_dir(path)
                self.open_project(path)

        def _dialog_open_maa(self) -> None:
            path, _ = QFileDialog.getOpenFileName(
                self, self.T("dlg_import_maa"), self._start_dir(),
                "MMANA models (*.maa *.mma);;All files (*)")
            if path:
                self._remember_dir(path)
                self.import_maa(path)

        def _dialog_save_as(self) -> None:
            default = self.project_path or str(
                Path(self._start_dir() or ".") / f"antenna{PROJECT_EXTENSION}")
            path, _ = QFileDialog.getSaveFileName(
                self, self.T("dlg_save_title"), default,
                "AntFieldBench projects (*.afb.json)")
            if path:
                self._remember_dir(path)
                self.save_project(path)

        def _dialog_export_maa(self) -> None:
            path, _ = QFileDialog.getSaveFileName(
                self, self.T("dlg_export_maa"),
                str(Path(self._start_dir() or ".") / "model.maa"),
                "MMANA models (*.maa)")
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
            backend = self.backend_combo.currentText()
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
            backend = self.backend_combo.currentText()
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
            backend = self.backend_combo.currentText()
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
                    model, sol.currents, sol.provenance, zin=sol.zin,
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
