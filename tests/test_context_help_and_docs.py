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
