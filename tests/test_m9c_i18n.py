"""M9c i18n leak-scan gates (docs/VERIFICATION.md layer 5, now ACTIVE).

Static catalog rules + live offscreen widget scans. The scan collects
CHROME text (tabs, menus, buttons, labels, headers, group titles,
status bar) — the action log and line-edit CONTENTS are excluded by
decision (log == CLI-parity transcript, English in every language;
edits hold user data).
"""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from antfieldbench.ui.i18n import (  # noqa: E402
    CATALOG,
    LANGUAGE_NAMES,
    TECHNICAL_TOKENS,
    has_cyrillic,
)

# -- static catalog rules ---------------------------------------------------

def test_catalog_key_parity():
    assert set(CATALOG["en"]) == set(CATALOG["ru"])
    assert len(CATALOG["en"]) >= 50  # the catalog is real, not a stub


def test_about_body_describes_current_features():
    for lang in ("en", "ru"):
        body = CATALOG[lang]["about_body"]
        assert "{ver}" in body
        assert "Apache-2.0" in body
        assert "2D/3D" in body
        assert "GUI" in body and "CLI" in body
        assert "FilterBench" not in body
        assert "AFB-EFIE-PULSE-1.0" not in body


def test_en_values_have_no_cyrillic():
    leaks = {k: v for k, v in CATALOG["en"].items() if has_cyrillic(v)}
    assert not leaks


def test_ru_values_are_cyrillic_or_tokens():
    """Every RU value must contain Cyrillic, or be a whitelisted token
    identical in both languages."""
    exceptions = []
    for k, v in CATALOG["ru"].items():
        if has_cyrillic(v):
            continue
        if v in TECHNICAL_TOKENS and CATALOG["en"][k] == v:
            continue
        exceptions.append((k, v))
    assert not exceptions


def test_tokens_are_shared_values():
    """Everything on the whitelist must actually appear (identically)
    in both languages — the exemption can never become a hiding place
    for an untranslated string."""
    for tok in TECHNICAL_TOKENS:
        if tok in {"AntFieldBench", "—"}:
            continue  # structural constants, not catalog entries
        shared = [k for k, v in CATALOG["en"].items()
                  if v == tok and CATALOG["ru"][k] == tok]
        assert shared, f"token {tok!r} whitelisted but unused/unshared"


# -- live offscreen scans ----------------------------------------------------

def _collect_chrome(win) -> list[str]:
    """Every user-visible chrome string (log and edit contents excluded)."""
    from PySide6.QtWidgets import (
        QGroupBox,
        QLabel,
        QMenu,
        QPushButton,
        QTableWidget,
        QTabWidget,
    )

    def strip(s: str) -> str:
        return s.replace("&", "").strip()

    out: list[str] = []
    for tw in win.findChildren(QTabWidget):
        for i in range(tw.count()):
            out.append(strip(tw.tabText(i)))
    mb = win.menuBar()
    for act in mb.actions():
        out.append(strip(act.text()))
    for menu in mb.findChildren(QMenu):
        out.append(strip(menu.title()))
        for act in menu.actions():
            out.append(strip(act.text()))
    for w in win.findChildren(QPushButton):
        out.append(w.text())
    from PySide6.QtWidgets import QComboBox

    for cb in win.findChildren(QComboBox):
        for i in range(cb.count()):
            out.append(cb.itemText(i))
    for w in win.findChildren(QLabel):
        if win.log_view.isAncestorOf(w):
            continue
        out.append(w.text())
    for w in win.findChildren(QGroupBox):
        out.append(w.title())
    for t in win.findChildren(QTableWidget):
        for c in range(t.columnCount()):
            item = t.horizontalHeaderItem(c)
            if item is not None:
                out.append(item.text())
    sb = win.statusBar().currentMessage()
    if sb:
        out.append(sb)
    return [s for s in out if s and s not in LANGUAGE_NAMES]


@pytest.fixture()
def _win():
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])  # noqa: F841
    from antfieldbench.ui.main_window import build_main_window

    w = build_main_window()
    yield w
    w.close()


def test_live_ru_chrome_has_no_english_leaks(_win):
    _win.set_lang("ru")
    en_only = (set(CATALOG["en"].values()) - set(CATALOG["ru"].values())
               - TECHNICAL_TOKENS)
    chrome = _collect_chrome(_win)
    leaks = [s for s in chrome if s in en_only]
    assert not leaks, f"English chrome leaked under RU: {leaks}"
    # positive control: the scan really sees RU chrome
    assert any(has_cyrillic(s) for s in chrome)


def test_live_en_chrome_has_no_cyrillic(_win):
    chrome = _collect_chrome(_win)
    leaks = [s for s in chrome if has_cyrillic(s)]
    assert not leaks, f"Cyrillic chrome leaked under EN: {leaks}"


def test_live_switch_roundtrip_and_hf_dialog(_win):
    _win.set_lang("ru")
    assert _win.tabs.tabText(0) == CATALOG["ru"]["tab_geometry"]
    dlg = _win.open_hf_tools()
    assert dlg.windowTitle() == CATALOG["ru"]["hf_title"]
    _win.set_lang("en")
    assert _win.tabs.tabText(0) == CATALOG["en"]["tab_geometry"]
    # hf dialog is rebuilt on language change (stale language is a bug)
    dlg2 = _win.open_hf_tools()
    assert dlg2 is not dlg
    assert dlg2.windowTitle() == CATALOG["en"]["hf_title"]


def test_log_stays_english_under_ru(_win):
    """Documented decision, pinned: CLI-parity log is language-neutral."""
    _win.set_lang("ru")
    text = _win.log_view.toPlainText()
    assert "language -> ru" in text
    assert not has_cyrillic(text)


def test_pattern_canvas_and_log_under_ru():
    """Canvas prose follows the language; the logged pattern line stays
    English (CLI parity) — both pinned through the real solve path."""
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])  # noqa: F841
    from antfieldbench.ui.main_window import build_main_window

    deck = "benchmarks/bakeoffs/decks/free_u41.afb.json"
    win = build_main_window(deck, lang="ru")
    try:
        win._on_pattern()
        assert win.wait_for_work()
        title, none_t, foot = win.pattern_plot.texts()
        assert has_cyrillic(title) and has_cyrillic(none_t) \
            and has_cyrillic(foot)
        assert title.startswith(
            f"усиление дБи — {CATALOG['ru']['cut_az']} @ 14.05 МГц")
        log = win.log_view.toPlainText()
        assert ("pattern: gain dBi — "
                f"{CATALOG['en']['cut_az']} @ 14.05 MHz") in log
        assert not has_cyrillic(log)
    finally:
        win.close()
