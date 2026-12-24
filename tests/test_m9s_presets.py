"""M9s preset + side-panel gates. The honesty spine: every built-in
preset's PRINTED CLI command is replayed through the real CLI and
must hit the same model hash (the specs line is not decoration);
user presets round-trip through the full model guards; the panel
restructure keeps every workbench seam alive."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import shlex  # noqa: E402

import pytest  # noqa: E402

from antfieldbench import presets as P  # noqa: E402
from antfieldbench.io.project import load_project  # noqa: E402
from antfieldbench.model.hashing import document_model_hash  # noqa: E402

DECK = "benchmarks/bakeoffs/decks/free_u41.afb.json"


def test_builtins_guard_clean_and_deterministic():
    keys = [e["key"] for e in P.BUILTIN_PRESETS]
    assert len(keys) == len(set(keys)) >= 10
    for e in P.BUILTIN_PRESETS:
        d1 = P.preset_document(e)
        errs, _ = d1.audit()
        assert errs == [], (e["key"], errs)
        d2 = P.preset_document(e)
        assert document_model_hash(d1) == document_model_hash(d2)


def test_printed_cli_is_real_not_decoration(tmp_path):
    """Replay gate: the exact command string shown in the GUI/CLI
    must rebuild the SAME model through the real CLI parser."""
    from antfieldbench import cli

    for i, e in enumerate(P.BUILTIN_PRESETS):
        out = tmp_path / f"p{i}.afb.json"
        argv = shlex.split(e["cli"])[1:]  # cli.main: no program name
        argv[argv.index("OUT")] = str(out)
        assert cli.main(argv) == 0, e["cli"]
        got = document_model_hash(load_project(str(out)))
        want = document_model_hash(P.preset_document(e))
        assert got == want, e["cli"]


def test_user_store_roundtrip_and_protection(tmp_path):
    store = tmp_path / "presets.json"
    deck = load_project(DECK)
    entry = P.save_user_preset("My deck", deck.to_dict(), path=store)
    assert entry["key"] == "user_my_deck"
    loaded = P.load_user_presets(store)
    assert len(loaded) == 1
    doc = P.preset_document(loaded[0])
    assert document_model_hash(doc) == document_model_hash(deck)
    # name collision gets an honest suffix
    again = P.save_user_preset("My deck", deck.to_dict(), path=store)
    assert again["key"] == "user_my_deck_2"
    # built-ins are protected; unknown keys are not "deleted"
    assert P.delete_user_preset("dipole_20m", store) is False
    assert P.delete_user_preset("nope", store) is False
    assert P.delete_user_preset("user_my_deck", store) is True
    assert len(P.load_user_presets(store)) == 1
    # empty name and invalid documents are refused, store intact
    with pytest.raises(ValueError):
        P.save_user_preset("  ", deck.to_dict(), path=store)
    with pytest.raises(ValueError):
        P.save_user_preset("broken", {"nonsense": 1}, path=store)
    assert len(P.load_user_presets(store)) == 1


def test_cli_presets_surface(tmp_path):
    from antfieldbench import cli

    assert cli.main(["presets", "list"]) == 0
    assert cli.main(["presets", "show", "yagi_3el_20m"]) == 0
    assert cli.main(["presets", "show", "nope"]) == 2
    out = tmp_path / "y.afb.json"
    assert cli.main(["presets", "build", "yagi_3el_20m",
                     "--out", str(out)]) == 0
    assert cli.main(["check", str(out)]) == 0
    saved = tmp_path / "s.json"
    assert cli.main(["presets", "save", "deckone",
                     "--from", DECK, "--store", str(saved)]) == 0
    assert cli.main(["presets", "build", "user_deckone",
                     "--store", str(saved), "--out",
                     str(out), "--force"]) == 0
    assert document_model_hash(load_project(str(out))) == (
        document_model_hash(load_project(DECK)))
    assert cli.main(["presets", "rm", "user_deckone",
                     "--store", str(saved)]) == 0
    assert cli.main(["presets", "rm", "dipole_20m",
                     "--store", str(saved)]) == 2
    assert cli.main(["presets", "save", "x", "--store",
                     str(saved)]) == 2  # missing --from


def _qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_gui_presets_load_save_delete(tmp_path, monkeypatch):
    _qapp()
    monkeypatch.setattr(
        P, "default_user_presets_path",
        lambda: tmp_path / "user_presets.json")
    from PySide6.QtWidgets import QInputDialog

    monkeypatch.setattr(
        QInputDialog, "getText",
        classmethod(lambda cls, *a, **k: ("my deck", True)))
    from antfieldbench.ui.main_window import build_main_window

    win = build_main_window(DECK)
    try:
        # built-in load replaces the model, guards-clean:
        _select(win, "yagi_3el_20m")
        win._on_preset_load()
        want = document_model_hash(P.preset_document(
            P.find_preset("yagi_3el_20m")))
        assert document_model_hash(win.doc) == want
        # user save captures the CURRENT document:
        win._on_preset_save()
        entry = P.find_preset("user_my_deck")
        assert entry is not None and entry["is_user"]
        _select(win, "user_my_deck")
        win._on_preset_load()
        assert document_model_hash(win.doc) == want
        # delete: built-in protected, user deletable:
        _select(win, "dipole_20m")
        win._on_preset_delete()
        assert "protected" in win.log_view.toPlainText()
        _select(win, "user_my_deck")
        win._on_preset_delete()
        assert P.find_preset("user_my_deck") is None
    finally:
        win.close()


def _select(win, key: str) -> None:
    for i in range(win.preset_combo.count()):
        if win.preset_combo.itemData(i) == key:
            win.preset_combo.setCurrentIndex(i)
            return
    raise AssertionError(f"preset {key} not in combo")


def test_top_preset_combo_fits_long_label():
    app = _qapp()
    from antfieldbench.ui.main_window import build_main_window

    win = build_main_window(DECK)
    try:
        win.show()
        win.resize(1600, 900)
        _select(win, "phased_yagi_2x4")
        app.processEvents()
        combo = win.top_preset_combo
        # Include the combo's horizontal padding and drop-down arrow.
        required = combo.fontMetrics().horizontalAdvance(combo.currentText()) + 48
        assert combo.width() >= required, (
            f"Preset label is clipped: {combo.width()} < {required} px "
            f"for {combo.currentText()!r}"
        )
    finally:
        win.close()


def test_side_panel_structure_and_info_seam():
    _qapp()
    from PySide6.QtWidgets import QFrame, QSplitter

    from antfieldbench.ui.i18n import CATALOG
    from antfieldbench.ui.main_window import build_main_window

    win = build_main_window(DECK)
    try:
        panes = [f for f in win.findChildren(QFrame)
                 if f.objectName() == "WorkPane"]
        assert len(panes) == 3  # left | right | Right Context Help
        # Two workspace splitters (outer workspace/help and inner left/right),
        # plus the separate Elements tab schematic/table splitter.
        splitters = [s for s in win.findChildren(QSplitter) if s is not win.el_splitter]
        assert len(splitters) == 2
        assert win.main_splitter in splitters
        assert win.panes in splitters
        # inputs + Logs live LEFT (FilterBench layout), charts RIGHT
        left_keys = [win.tabs.tabText(i) for i in
                     range(win.tabs.count())]
        right_keys = [win.tabs_out.tabText(i) for i in
                      range(win.tabs_out.count())]
        assert left_keys == [CATALOG["en"][k] for k in
                             ("tab_geometry", "tab_elements",
                              "tab_ground", "tab_solve", "tab_presets",
                              "tab_log")]
        assert right_keys == [CATALOG["en"][k] for k in
                              ("tab_pattern", "tab_view3d",
                               "tab_smith", "tab_sweep_chart")]
        assert win.tabs.isAncestorOf(win.log_view)
        assert not win.tabs_out.isAncestorOf(win.log_view)
        assert win.preset_combo is win.top_preset_combo
        # info seam shows the honesty card fields:
        _select(win, "gp_40m")
        txt = win.preset_info.text()
        assert "elevated radials" in txt.lower()
        assert "Ground-plane vertical, 40 m band" in txt.split(
            "\n")[0]
        assert "$ antfieldbench build gp" in txt
    finally:
        win.close()
