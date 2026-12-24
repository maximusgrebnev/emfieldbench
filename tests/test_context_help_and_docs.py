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

    from antfieldbench.ui.docs_dialog import _CONTENT

    examples: dict[str, list[str]] = {}
    for lang in ("en", "ru"):
        match = re.search(r"<pre>(.*?)</pre>", _CONTENT[lang]["cli"], re.S)
        assert match is not None
        block = html.unescape(match.group(1))
        block = re.sub(r"\\\n\s*", " ", block)
        examples[lang] = [
            line.strip()
            for line in block.splitlines()
            if line.strip().startswith("antfieldbench ")
        ]
    return examples


def test_context_help_catalog_integrity_and_parity():
    from antfieldbench.ui import context_help as ch
    from antfieldbench.ui.i18n import has_cyrillic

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

    from antfieldbench.cli import build_parser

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

    from antfieldbench.cli import build_parser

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
    from antfieldbench.ui import context_help as ch
    from antfieldbench.ui.docs_dialog import _CONTENT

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
    from antfieldbench.ui import context_help as ch
    from antfieldbench.ui.docs_dialog import _CONTENT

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
    from antfieldbench.settings import AppSettings, load_settings, save_settings
    from antfieldbench.ui.docs_dialog import _CONTENT
    from antfieldbench.ui.main_window import build_main_window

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

        assert win.pane_help.isVisible() is True
        assert win.hdr_help_btn.isChecked() is True
        assert win._context_topic == "geometry"
        assert "CONTEXT HELP" in win.lbl_ctx_title.text()

        # Left tab switching updates context topic automatically
        for idx, expected in (
            (1, "elements"),
            (2, "ground"),
            (3, "solvers"),
            (4, "presets"),
            (5, "logs"),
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
