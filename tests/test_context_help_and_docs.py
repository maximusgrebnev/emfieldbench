"""Tests for the Right Context Help sidebar, context_help catalog, and
refreshed bilingual 6-tab DocsDialog."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

pytest.importorskip("PySide6")


def _ensure_qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _internal_cli_examples() -> dict[str, list[str]]:
    import html
    import re

    from emfieldbench.ui.docs_dialog import _CONTENT

    examples: dict[str, list[str]] = {}
    for lang in ("en", "ru"):
        match = re.search(r"<pre>(.*?)</pre>", _CONTENT[lang]["cli"], re.S)
        assert match is not None
        block = html.unescape(match.group(1))
        block = re.sub(r"\\\n\s*", " ", block)
        examples[lang] = [
            line.strip()
            for line in block.splitlines()
            if line.strip().startswith("emfieldbench ")
        ]
    return examples


def test_context_help_catalog_integrity_and_parity():
    from emfieldbench.ui import context_help as ch
    from emfieldbench.ui.i18n import has_cyrillic

    keys = set(ch.HELP)
    assert len(keys) >= 18
    assert keys == set(ch.HELP_RU)
    assert keys == set(ch.HELP_TITLES)
    assert keys == set(ch.HELP_TITLES_RU)
    assert keys == set(ch.HELP_DOCS_TAB)
    assert len(ch.QUICK_TOPICS) == 12
    for tkey, en_lbl, ru_lbl in ch.QUICK_TOPICS:
        assert tkey in keys
        assert en_lbl not in ("Transform", "Apply ground")
        assert not has_cyrillic(en_lbl)
        assert has_cyrillic(ru_lbl)
    for k in keys:
        assert not has_cyrillic(ch.HELP[k]), f"Cyrillic in EN help[{k}]"
        assert not has_cyrillic(ch.HELP_TITLES[k]), f"Cyrillic in EN title[{k}]"
        assert has_cyrillic(ch.HELP_RU[k]), f"Missing Cyrillic in RU help[{k}]"
        assert has_cyrillic(ch.HELP_TITLES_RU[k]), f"Missing Cyrillic in RU title[{k}]"
        assert ch.HELP_DOCS_TAB[k] in {
            "overview",
            "physics",
            "solvers",
            "matching",
            "presets",
            "cli",
        }
    assert not has_cyrillic(ch.TIPS_HTML_EN)
    assert has_cyrillic(ch.TIPS_HTML_RU)


def test_internal_cli_examples_parse_with_real_parser():
    import shlex

    from emfieldbench.cli import build_parser

    parser = build_parser()
    for lang, lines in _internal_cli_examples().items():
        assert lines
        for line in lines:
            try:
                parser.parse_args(shlex.split(line)[1:])
            except SystemExit as exc:
                pytest.fail(
                    f"{lang} example failed to parse: {line} (rc {exc.code})"
                )


def test_internal_cli_command_coverage_and_parser_help():
    import argparse
    import shlex

    from emfieldbench.cli import build_parser

    root = build_parser()
    sub = next(
        action for action in root._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    expected_commands = set(sub.choices)
    options_by_lang: dict[str, set[str]] = {}
    for lang, lines in _internal_cli_examples().items():
        commands: set[str] = set()
        options: set[str] = set()
        for line in lines:
            args = shlex.split(line)[1:]
            commands.add(args[0])
            options.update(
                token.split("=", 1)[0]
                for token in args
                if token.startswith("--")
            )
        assert commands == expected_commands, lang
        options_by_lang[lang] = options

    assert options_by_lang["en"] == options_by_lang["ru"]
    required_options = {
        "--name", "--unit", "--zref", "--radius-mm", "--force",
        "--backend", "--json", "--fig-format", "--zenith-step",
        "--azimuth-step",
    }
    assert required_options <= options_by_lang["en"]

    missing_help = [
        (command, action.option_strings)
        for command, command_parser in sub.choices.items()
        for action in command_parser._actions
        if action.option_strings and not action.help
    ]
    assert not missing_help


def test_help_optimizer_matches_implementation():
    from emfieldbench.ui import context_help as ch
    from emfieldbench.ui.docs_dialog import _CONTENT

    assert "Nelder-Mead" in _CONTENT["en"]["matching"]
    assert "Powell" not in _CONTENT["en"]["matching"]
    assert "Нелдера" in _CONTENT["ru"]["matching"]
    assert "Nelder-Mead" in ch.HELP["optimizer"]
    assert "SWR" in ch.HELP["optimizer"]
    assert "Нелдера" in ch.HELP_RU["optimizer"]
    assert "КСВ" in ch.HELP_RU["optimizer"]
    assert "differential evolution" not in ch.HELP["optimizer"].lower()
    assert "pattern search" not in ch.HELP["optimizer"].lower()


def test_help_redo_shortcut_matches_bindings():
    from emfieldbench.ui import context_help as ch
    from emfieldbench.ui.docs_dialog import _CONTENT

    for text in (
        ch.HELP["geometry"],
        ch.HELP_RU["geometry"],
        ch.TIPS_HTML_EN,
        ch.TIPS_HTML_RU,
    ):
        assert "Ctrl+Shift+Z" in text
        assert "Ctrl+Y" not in text
    for lang in ("en", "ru"):
        assert "Ctrl / Cmd + Shift + Z" in _CONTENT[lang]["overview"]


def test_context_help_sidebar_wiring_docs_jump_and_fullscreen(tmp_path: Path):
    from emfieldbench.settings import AppSettings, load_settings, save_settings
    from emfieldbench.ui.docs_dialog import _CONTENT
    from emfieldbench.ui.main_window import build_main_window

    # Settings persistence for show_context_help
    cfg = tmp_path / "settings.json"
    assert AppSettings().show_context_help is True
    save_settings(AppSettings(show_context_help=False), cfg)
    assert load_settings(cfg).show_context_help is False

    app = _ensure_qapp()
    win = build_main_window(
        settings=AppSettings(language="en", theme="light_gray"),
        auto_compute=False,
    )
    try:
        win.resize(1340, 860)
        win.show()
        app.processEvents()

        assert win.hdr_left_sidebar_btn.isVisible() is True
        assert win.hdr_left_sidebar_btn.isChecked() is False
        assert win.pane_left_sidebar.isHidden() is True
        win.set_left_sidebar_visible(True, persist=False)
        app.processEvents()
        assert win.pane_left_sidebar.isVisible() is True
        assert win.hdr_left_sidebar_btn.isChecked() is True
        assert win.pane_help.isVisible() is True
        assert win.hdr_help_btn.isChecked() is True
        assert win._context_topic == "geometry"
        assert "CONTEXT HELP" in win.lbl_ctx_title.text()
        assert win.lbl_right_sidebar_title.text() == "AI COPILOT"

        # Left tab switching updates context topic automatically
        for idx, expected in (
            (1, "elements"),
            (2, "ground"),
            (3, "solvers"),
            (4, "presets"),
            (5, "history"),
            (6, "logs"),
            (0, "geometry"),
        ):
            win.tabs.setCurrentIndex(idx)
            app.processEvents()
            assert win._context_topic == expected

        # Right result tab switching updates context topic automatically
        for idx, expected in (
            (1, "view_3d"),
            (2, "smith"),
            (3, "sweep"),
            (0, "pattern_2d"),
        ):
            win.tabs_out.setCurrentIndex(idx)
            app.processEvents()
            assert win._context_topic == expected

        # Quick-topic pills escape '&' so Qt renders a literal ampersand.
        feeds_btn = next(
            b for b, k, _en, _ru in win._quick_topic_btns if k == "elements"
        )
        assert feeds_btn.text() == "Feeds && Loads"

        # Quick-topic pill click -> Open in Documentation jumps to right tab
        arrays_btn = next(
            b for b, k, _en, _ru in win._quick_topic_btns if k == "arrays"
        )
        arrays_btn.click()
        app.processEvents()
        assert win._context_topic == "arrays"
        win.btn_ctx_docs.click()
        app.processEvents()
        ddlg = win._docs_dlg
        assert ddlg is not None
        assert ddlg.tabs.count() == 6
        assert ddlg.tabs.currentIndex() == 1  # physics
        assert "Documentation" in ddlg.windowTitle()

        # Check refreshed docs cover all major modern features in EN & RU
        for lang_k in ("en", "ru"):
            phys = _CONTENT[lang_k]["physics"]
            solv = _CONTENT[lang_k]["solvers"]
            assert "AFB-EFIE-PWS-3.0" in phys
            assert "AFB-EFIE-RWG-3D-1.0" in phys
            assert "ITU-R P.527" in phys
            assert "TCDA" in phys
            assert "reflectarray" in phys
            assert "galerkin_pws" in solv
            assert "rwg_surface" in solv
            assert "gpu_metal" in solv
        ddlg.close()

        # RU live retranslation updates sidebar title, pills, and tips
        win.set_lang("ru")
        app.processEvents()
        assert "КОНТЕКСТНАЯ СПРАВКА" in win.lbl_ctx_title.text()
        assert "Открыть в документации" in win.btn_ctx_docs.text()
        assert win.ctx_topics_box.title() == "БЫСТРЫЕ ТЕМЫ"

        # Toggle via header button, close button, and toggle_context_help
        win.btn_help_hide.click()
        app.processEvents()
        assert win.pane_help.isHidden()
        assert win.hdr_help_btn.isChecked() is False
        win.toggle_context_help()
        app.processEvents()
        assert not win.pane_help.isHidden()
        assert win.hdr_help_btn.isChecked() is True

        # Full-screen chart hides and restores Context Help cleanly
        win.set_chart_fullscreen(True)
        app.processEvents()
        assert win.pane_help.isHidden()
        win.set_chart_fullscreen(False)
        app.processEvents()
        assert not win.pane_help.isHidden()
    finally:
        win.close()


def test_help_flat_single_header_solve_focus_and_unified_tables():
    from PySide6.QtWidgets import QApplication

    from emfieldbench.settings import AppSettings
    from emfieldbench.ui.main_window import build_main_window
    from emfieldbench.ui.theme import THEMES, build_qss

    # All 4 themes define the unified table & tree color tokens and QSS rules
    for name, pal in THEMES.items():
        for tok in (
            "table_bg",
            "table_alt_bg",
            "table_header_bg",
            "table_grid",
            "table_hover_bg",
            "table_sel_bg",
            "table_sel_inactive_bg",
            "table_sel_fg",
        ):
            assert tok in pal, f"Missing {tok} in theme {name}"
        qss = build_qss(pal)
        assert "QTreeWidget, QTreeView" in qss
        assert "QHeaderView::section:vertical" in qss

    app = _ensure_qapp()
    win = build_main_window(
        settings=AppSettings(language="en", theme="light_gray"),
        auto_compute=False,
    )
    try:
        win.resize(1340, 860)
        win.show()
        app.processEvents()

        # Context Help sits in the Left sidebar by default; AI Copilot on the Right
        assert win._help_page.objectName() == "SidebarInner"
        assert not hasattr(win, "context_help_card")
        assert win.lbl_ctx_title is win.lbl_left_sidebar_title
        assert "CONTEXT HELP · Geometry" in win.lbl_ctx_title.text()
        assert win.lbl_right_sidebar_title.text() == "AI COPILOT"

        # Switching to Solve / Sweep must not drop a blinking cursor into freq_edit
        win.wire_table.setFocus()
        app.processEvents()
        win.tabs.setCurrentIndex(3)
        app.processEvents()
        assert not win.freq_edit.hasFocus()
        assert QApplication.focusWidget() not in (
            win.freq_edit,
            win.zref_edit,
            win.sw_start,
            win.sw_stop,
            win.sw_points,
        )

        # Unified table & tree properties across the workbench
        for tbl in (
            win.wire_table,
            win.src_table,
            win.ld_table,
            win.sweep_table,
            win.surf_ports_table,
        ):
            assert tbl.alternatingRowColors() is True
            assert tbl.horizontalHeader().highlightSections() is False
            assert tbl.verticalHeader().highlightSections() is False
        assert win.history_tab.tree.alternatingRowColors() is True
        assert win.history_tab.tree.header().highlightSections() is False
    finally:
        win.close()


def test_global_popup_polish_tooltips_menus_combos_and_popovers():
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtWidgets import QComboBox, QMenu, QToolTip

    from emfieldbench.settings import AppSettings
    from emfieldbench.ui.controls import install_global_popup_polish
    from emfieldbench.ui.main_window import build_main_window
    from emfieldbench.ui.theme import THEMES

    for name, pal in THEMES.items():
        assert "popup_bg" in pal, f"Missing popup_bg in theme {name}"

    app = _ensure_qapp()
    app.setStyle("Fusion")
    flt1 = install_global_popup_polish(app)
    flt2 = install_global_popup_polish(app)
    assert flt1 is not None and flt1 is flt2

    win = build_main_window(
        settings=AppSettings(language="en", theme="light_gray"),
        auto_compute=False,
    )
    try:
        win.resize(1280, 820)
        win.show()
        app.processEvents()

        # 1. QToolTip (1st hover + 2nd reuseTip hover): translucent, compact, zero corner bleed
        QToolTip.showText(
            QPoint(80, 80),
            "RTX 4090 / Muse Glimmer 1.5 256K",
            win.copilot_panel.btn_model_picker,
        )
        app.processEvents()
        QToolTip.showText(
            QPoint(100, 100),
            "RTX 4090 / Muse Glimmer 1.5 256K",
            win.copilot_panel.btn_model_picker,
        )
        app.processEvents()
        tips = [
            w for w in app.topLevelWidgets()
            if w.metaObject().className() == "QTipLabel"
        ]
        assert tips
        tip = tips[0]
        assert tip.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        assert tip.margin() == 0
        assert tip.mask().isEmpty()
        assert tip.height() <= 34
        tip_img = tip.grab().toImage()
        assert tip_img.pixelColor(0, 0).alpha() == 0
        QToolTip.hideText()
        app.processEvents()

        # 2. Raw QMenu auto-polished with transparent rounded corners
        menu = QMenu(win)
        menu.addAction("Action A")
        menu.popup(QPoint(90, 90))
        app.processEvents()
        assert menu.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        assert menu.grab().toImage().pixelColor(0, 0).alpha() == 0
        menu.hide()
        app.processEvents()

        # 3. Plain QComboBox popup container auto-polished
        cb = QComboBox(win)
        cb.addItems(["Alpha", "Beta"])
        cb.show()
        cb.showPopup()
        app.processEvents()
        popup = cb.view().window()
        assert popup.objectName() == "ComboPopupContainer"
        assert popup.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        cb.hidePopup()
        app.processEvents()

        # 4. Copilot floating popover host stays transparent behind rounded card
        win.copilot_panel._open_model_popup()
        app.processEvents()
        pop = win.copilot_panel._active_popup
        assert pop is not None
        assert pop.objectName() == "AgPopoverHost"
        assert pop.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        assert pop.grab().toImage().pixelColor(0, 0).alpha() == 0
        pop.close()
    finally:
        win.close()


def test_v030_help_topics_docs_content_and_widget_hooks() -> None:
    """Verify v0.3.0 help topics, bilingual Docs updates, User Guide, and hooks."""
    from pathlib import Path

    from emfieldbench.settings import AppSettings
    from emfieldbench.ui.context_help import HELP, HELP_RU, QUICK_TOPICS
    from emfieldbench.ui.docs_dialog import _CONTENT
    from emfieldbench.ui.main_window import build_main_window

    # 1. New v0.3.0 topics exist in EN & RU
    for topic in ("substrate", "trust", "multiport", "ai_copilot"):
        assert topic in HELP and topic in HELP_RU
    assert any(k == "presets" and "113" in en and "113" in ru for k, en, ru in QUICK_TOPICS)

    # 2. Docs dialog covers v0.3.0 formulations, workflows, MCP harnesses, and User Guide
    for lang in ("en", "ru"):
        assert "USER_GUIDE.md" in _CONTENT[lang]["overview"]
        assert "USER_GUIDE.md" in _CONTENT[lang]["cli"]
        assert "AFB-MPIE-25D-SUBSTRATE-1.0" in _CONTENT[lang]["physics"]
        assert "AFB-PMCHWT-RWG-3D-1.0" in _CONTENT[lang]["physics"]
        assert "multilayer_25d_mom" in _CONTENT[lang]["solvers"]
        assert "pmchwt_rwg" in _CONTENT[lang]["solvers"]
        assert "deepseek_harness" in _CONTENT[lang]["cli"]
        assert "zcode" in _CONTENT[lang]["cli"]

    # 3. User Guide exists on disk
    root = Path(__file__).resolve().parents[1]
    assert (root / "docs" / "USER_GUIDE.md").is_file()

    # 4. Main-window live context-help hooks & 5th right-pane tab routing
    app = _ensure_qapp()
    win = build_main_window(
        settings=AppSettings(language="en", theme="dark"),
        auto_compute=False,
    )
    try:
        assert win._help_widgets.get(win.btn_compare_solvers) == "compare"
        assert win._help_widgets.get(win.sweep_btn) == "sweep"
        assert win._help_widgets.get(win.substrate_bar) == "substrate"
        assert win._help_widgets.get(win.trust_pill_lbl) == "trust"
        assert win._help_widgets.get(win.copilot_panel) == "ai_copilot"
        win.tabs_out.setCurrentIndex(4)
        app.processEvents()
        assert "Multi-Port" in win.lbl_ctx_title.text()
    finally:
        win.close()
