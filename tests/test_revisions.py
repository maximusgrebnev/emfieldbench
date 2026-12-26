"""AFB-01 tests: in-file git-like revisions, branches, checkout, diff, CLI & GUI."""
from __future__ import annotations

import copy
import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from antfieldbench import cli
from antfieldbench.core.revisions import (
    checkout_revision,
    commit_revision,
    create_branch,
    diff_revisions,
    is_dirty,
    list_revisions,
)
from antfieldbench.io.project import load_project, save_project
from antfieldbench.model.document import ProjectFileError
from antfieldbench.model.errors import ModelGuardError
from antfieldbench.model.hashing import canonical_json, document_model_hash
from antfieldbench.presets import find_preset, preset_document


def _dipole():
    return preset_document(find_preset("dipole_20m"))


def test_commit_updates_head_branches_and_hash() -> None:
    doc = _dipole()
    assert is_dirty(doc) is True

    rev_id = commit_revision(doc, "initial dipole")
    assert len(rev_id) == 8
    assert doc.head == {"branch": "main", "rev_id": rev_id}
    assert doc.branches["main"] == rev_id
    rec = doc.revisions[rev_id]
    assert rec["parent_id"] is None
    assert rec["branch"] == "main"
    assert rec["message"] == "initial dipole"
    assert rec["model_hash"] == f"sha256:{document_model_hash(doc)}"
    assert set(rec["model_snapshot"]) == {"meta", "ground", "setup", "antennas"}
    assert rec["metrics_summary"] is None
    assert is_dirty(doc) is False

    # Mutate geometry -> dirty flips True
    doc.antennas[0].wires[0].p2.y += 0.1
    assert is_dirty(doc) is True


def test_branch_and_checkout_bit_exact_roundtrip() -> None:
    doc = _dipole()
    h1 = document_model_hash(doc)
    json1 = canonical_json(doc.antennas[0].to_dict())
    r1 = commit_revision(doc, "root")

    # Branch from tip, mutate, commit
    assert create_branch(doc, "exp") == "exp"
    assert doc.head == {"branch": "exp", "rev_id": r1}
    doc.antennas[0].wires[0].p2.y += 0.25
    h2 = document_model_hash(doc)
    assert h2 != h1
    r2 = commit_revision(doc, "lengthened")
    assert doc.revisions[r2]["parent_id"] == r1
    assert doc.branches["exp"] == r2
    assert doc.branches["main"] == r1

    # Branch from explicit rev
    assert create_branch(doc, "from_r1", from_rev_id=r1) == "from_r1"
    assert doc.branches["from_r1"] == r1

    # Checkout main restores bit-exact geometry & hash
    checkout_revision(doc, "main")
    assert doc.head == {"branch": "main", "rev_id": r1}
    assert document_model_hash(doc) == h1
    assert canonical_json(doc.antennas[0].to_dict()) == json1

    # Advance main so r1 is non-tip; checking out r1 enters detached HEAD
    doc.antennas[0].wires[0].p2.y -= 0.1
    r3 = commit_revision(doc, "shortened")
    assert doc.branches["main"] == r3
    branches_before = copy.deepcopy(doc.branches)
    revs_before = set(doc.revisions)

    checkout_revision(doc, r1)
    assert doc.head == {"branch": None, "rev_id": r1}
    assert document_model_hash(doc) == h1
    assert doc.branches == branches_before
    assert set(doc.revisions) == revs_before
    assert len(list_revisions(doc, branch="main")) == 2


def test_diff_wires_loads_surface_and_metrics() -> None:
    doc = _dipole()
    m1 = {
        "freq_hz": 14.05e6,
        "zin_ohm": {"r_ohm": 68.0, "x_ohm": -30.0},
        "swr": 1.80,
        "max_gain_dbi": 2.15,
        "fb_db": 0.0,
    }
    r1 = commit_revision(doc, "baseline", metrics=m1)

    # Lengthen wire 1 by 0.1 m and add an rjx load at (1, "C0")
    w0 = doc.antennas[0].wires[0]
    w0.p2.y += 0.1
    from antfieldbench.model.document import Load

    doc.antennas[0].loads.append(
        Load(kind="rjx", wire=w0.id, pulse="C0", params={"r_ohm": 0.0, "x_ohm": 30.0})
    )
    m2 = {
        "freq_hz": 14.05e6,
        "zin_ohm": {"r_ohm": 68.5, "x_ohm": 0.0},
        "swr": 1.37,
        "max_gain_dbi": 2.20,
        "fb_db": 0.1,
    }
    r2 = commit_revision(doc, "tuned", metrics=m2)

    d = diff_revisions(doc, r1, r2)
    assert len(d["wires"]["modified"]) == 1
    assert d["wires"]["modified"][0]["delta_length"] == pytest.approx(0.1, abs=1e-9)
    assert len(d["loads"]) == 1
    assert d["loads"][0]["change"] == "added"
    assert d["metrics"] is not None
    assert d["metrics"]["delta_zin_ohm"]["r"] == pytest.approx(0.5)
    assert d["metrics"]["delta_zin_ohm"]["x"] == pytest.approx(30.0)
    assert d["metrics"]["delta_swr"] == pytest.approx(-0.43)
    assert d["metrics"]["delta_max_gain_dbi"] == pytest.approx(0.05)
    assert d["metrics"]["delta_fb_db"] == pytest.approx(0.1)

    # Missing metrics on one side -> metrics diff is None
    r3 = commit_revision(doc, "no solve metrics", metrics=None)
    assert diff_revisions(doc, r2, r3)["metrics"] is None

    # 3D surface preset produces non-empty surface diff
    surf = preset_document(find_preset("surface_patch_2450"))
    sr1 = commit_revision(surf, "patch base")
    assert surf.antennas[0].surface is not None
    p_key = next(iter(surf.antennas[0].surface.params))
    surf.antennas[0].surface.params[p_key] += 0.002
    sr2 = commit_revision(surf, "patch longer")
    sd = diff_revisions(surf, sr1, sr2)
    assert sd["surface"] is not None
    assert len(sd["surface"]["modified"]) == 1


def test_same_second_collision_gets_deterministic_suffix() -> None:
    doc = _dipole()
    ts = "2026-12-24T12:00:00Z"
    # Create branches before root commit so all start at parent_id=None
    create_branch(doc, "dup1")
    create_branch(doc, "dup2")
    checkout_revision(doc, "main")
    r1 = commit_revision(doc, "first", created=ts)
    checkout_revision(doc, "dup1")
    r2 = commit_revision(doc, "second", created=ts)
    checkout_revision(doc, "dup2")
    r3 = commit_revision(doc, "third", created=ts)
    assert r2 == f"{r1}-2"
    assert r3 == f"{r1}-3"


def test_legacy_afb_json_loads_solves_and_commits(tmp_path) -> None:
    doc = _dipole()
    raw = doc.to_dict()
    for k in ("head", "branches", "revisions"):
        assert k not in raw
    path = tmp_path / "legacy.afb.json"
    path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    loaded = load_project(path)
    loaded_raw = loaded.to_dict()
    for k in ("head", "branches", "revisions"):
        assert k not in loaded_raw

    r1 = commit_revision(loaded, "first on legacy")
    save_project(loaded, path)
    reloaded = load_project(path)
    assert reloaded.head == {"branch": "main", "rev_id": r1}
    assert r1 in reloaded.revisions


def test_tamper_and_negative_refusals() -> None:
    doc = _dipole()
    with pytest.raises(ModelGuardError):
        commit_revision(doc, "   ")
    with pytest.raises(ModelGuardError):
        create_branch(doc, "   ")
    with pytest.raises(ModelGuardError):
        checkout_revision(doc, "does-not-exist")

    r1 = commit_revision(doc, "root")
    doc.antennas[0].wires[0].p2.y += 0.1
    commit_revision(doc, "second")

    with pytest.raises(ModelGuardError):
        create_branch(doc, "main")

    # Detached HEAD refuses commit
    checkout_revision(doc, r1)
    assert doc.head["branch"] is None
    with pytest.raises(ModelGuardError, match="detached"):
        commit_revision(doc, "should fail")

    # Injected invalid wire in snapshot must fail loudly & leave doc unchanged
    checkout_revision(doc, "main")
    hash_before = document_model_hash(doc)
    doc.revisions[r1]["model_snapshot"]["antennas"][0]["wires"][0]["radius_mm"] = float("nan")
    with pytest.raises(ProjectFileError):
        checkout_revision(doc, r1)
    assert document_model_hash(doc) == hash_before


def test_cli_rev_workflow_and_byte_unchanged_on_refusal(tmp_path, capsys) -> None:
    proj = tmp_path / "dip.afb.json"
    assert cli.main(["new", str(proj)]) == 0
    capsys.readouterr()

    assert cli.main(["rev", "commit", str(proj), "-m", "init"]) == 0
    capsys.readouterr()

    assert cli.main(["rev", "log", str(proj), "--json"]) == 0
    log_data = json.loads(capsys.readouterr().out)
    assert len(log_data) == 1
    assert log_data[0]["message"] == "init"

    assert cli.main(["rev", "branch", str(proj), "alt"]) == 0
    capsys.readouterr()
    assert cli.main(["rev", "checkout", str(proj), "main"]) == 0
    capsys.readouterr()
    assert cli.main(["rev", "diff", str(proj), "main", "alt", "--json"]) == 0
    diff_data = json.loads(capsys.readouterr().out)
    assert diff_data["wires"]["modified"] == []

    # Refused commands leave file byte-unchanged
    before = proj.read_bytes()
    assert cli.main(["rev", "branch", str(proj), "alt"]) == 2
    assert cli.main(["rev", "commit", str(proj), "-m", "   "]) == 2
    assert cli.main(["rev", "checkout", str(proj), "missing"]) == 2
    assert proj.read_bytes() == before


def test_gui_history_tab_offscreen() -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QHeaderView

    from antfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        win._load_preset_by_key("dipole_20m", force_auto=False)
        # Revision history lives inside the left Model & Solve tab bar (next to Logs)
        assert win.tabs.isAncestorOf(win.history_tab)
        assert not hasattr(win, "pane_history")
        assert not hasattr(win, "hdr_history_btn")
        assert win.tabs.tabText(win._history_tab_idx) == "History"

        # Shortcut helper focuses the History tab cleanly
        win.tabs.setCurrentIndex(0)
        win.focus_history_tab()
        app.processEvents()
        assert win.tabs.currentIndex() == win._history_tab_idx

        # Tree header divider is draggable (Interactive + stretchLastSection)
        hdr = win.history_tab.tree.header()
        assert hdr.stretchLastSection()
        assert hdr.sectionResizeMode(0) == QHeaderView.ResizeMode.Interactive
        assert hdr.sectionResizeMode(1) == QHeaderView.ResizeMode.Interactive

        # Opening Right Context Help at 1420x880 must NOT over-expand
        win.resize(1420, 880)
        win.show()
        win.set_context_help_visible(True, persist=False)
        app.processEvents()
        assert win.width() <= 1420
        assert win.minimumSizeHint().width() <= 1420

        rev = win.commit_revision_ui("initial gui commit")
        app.processEvents()
        assert rev is not None
        assert "main" in win.history_tab.branch_badge.text()
        assert win.history_tab.tree.columnCount() == 3
        assert win.history_tab.tree.topLevelItemCount() >= 1
        assert is_dirty(win.doc) is False

        # Selecting the revision shows timestamp, parent, metrics, and diff in bottom pane
        rev_item = win.history_tab.tree.topLevelItem(0).child(0)
        assert "[HEAD]" in rev_item.text(0)
        assert rev_item.text(0).startswith("▶")
        assert len(rev_item.text(1)) == 5 and ":" in rev_item.text(1)  # today -> HH:MM
        assert rev_item.font(0).bold() is True
        assert rev_item.font(2).bold() is True
        assert win.history_tab.tree.topLevelItem(0).text(0).startswith("▶")
        assert win.history_tab.tree.topLevelItem(0).text(2) == "HEAD"

        # Past-day timestamps show YYYY-MM-DD HH:MM while today shows HH:MM only
        from datetime import date as _date

        assert win.history_tab._format_tree_time(
            "2026-12-25T18:45:00", today=_date(2026, 12, 26)
        ) == "2026-12-25 18:45"
        assert win.history_tab._format_tree_time(
            "2026-12-26T09:15:00", today=_date(2026, 12, 26)
        ) == "09:15"
        win.history_tab.tree.setCurrentItem(rev_item)
        app.processEvents()
        bottom_txt = win.history_tab.diff_text.toPlainText()
        assert "initial gui commit" in bottom_txt
        assert "Metrics:" in bottom_txt or "Метрики:" in bottom_txt
        assert "Time:" in bottom_txt or "Время:" in bottom_txt

        # Edit wire -> dirty flips
        win.doc.antennas[0].wires[0].p2.y += 0.05
        win._refresh_history_tab()
        assert is_dirty(win.doc) is True
        assert rev in win.history_tab.dirty_lbl.text()

        # RU localization + all 4 themes
        win.set_lang("ru")
        assert "Коммит" in win.history_tab.btn_commit.text()
        assert win.tabs.tabText(win._history_tab_idx) == "История"
        for theme in ("dark", "dark_gray", "light", "light_gray"):
            win.apply_theme(theme, persist=False)
            app.processEvents()
    finally:
        win.close()


def test_apply_model_on_new_branch_preserves_main_and_auto_snapshots():
    from antfieldbench.core.revisions import (
        apply_model_on_new_branch,
        checkout_revision,
        unique_branch_name,
    )
    from antfieldbench.model.hashing import document_model_hash
    from antfieldbench.presets import find_preset, preset_document

    doc = preset_document(find_preset("dipole_20m"))
    orig_hash = document_model_hash(doc)
    yagi = preset_document(find_preset("yagi_5el_20m"))
    yagi_hash = document_model_hash(yagi)

    b1 = unique_branch_name(doc, "preset/yagi_5el_20m")
    assert b1 == "preset/yagi_5el_20m"
    res = apply_model_on_new_branch(
        doc, yagi, b1, message="Apply preset: yagi_5el_20m"
    )
    assert res["branch"] == b1
    assert res["auto_commit_rev_id"] is not None
    assert doc.head == {"branch": b1, "rev_id": res["rev_id"]}
    assert "main" in doc.branches and doc.branches["main"] == res["auto_commit_rev_id"]
    assert document_model_hash(doc) == yagi_hash
    assert unique_branch_name(doc, "preset/yagi_5el_20m") == "preset/yagi_5el_20m-2"

    # Switching back to main restores exact original dipole
    checkout_revision(doc, "main")
    assert document_model_hash(doc) == orig_hash
    assert doc.head["branch"] == "main"


def test_cli_rev_branch_with_preset(tmp_path, capsys):
    from antfieldbench.cli import main as cli_main
    from antfieldbench.io.project import load_project, save_project
    from antfieldbench.presets import find_preset, preset_document

    proj = tmp_path / "proj.afb.json"
    save_project(preset_document(find_preset("dipole_20m")), proj)

    rc = cli_main([
        "rev", "branch", str(proj), "preset/yagi_5el_20m",
        "--preset", "yagi_5el_20m", "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["branch"] == "preset/yagi_5el_20m"
    assert payload["auto_commit_rev_id"] is not None

    reloaded = load_project(proj)
    assert reloaded.head["branch"] == "preset/yagi_5el_20m"
    assert "main" in reloaded.branches and "preset/yagi_5el_20m" in reloaded.branches
    assert len(reloaded.antennas[0].wires) == 5

    # Unknown preset -> rc 2
    rc_bad = cli_main([
        "rev", "branch", str(proj), "bad_branch",
        "--preset", "does_not_exist_preset",
    ])
    assert rc_bad == 2


def test_gui_apply_preset_on_new_branch_and_prompt_choice(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from antfieldbench.ui.controls import PRESET_ROLE_IS_GROUP, PresetComboBox
    from antfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        win._prompt_on_close = True
        win._load_preset_by_key("dipole_20m", force_auto=False)
        saved_path = tmp_path / "my_ant.afb.json"
        assert win.save_project(str(saved_path))
        assert win.project_path == str(saved_path)
        assert win._project_dirty is False

        # 1. Preset-branch dialog uses the exact same collapsible grouped PresetComboBox
        dlg, combo, branch_edit, _state = win._build_preset_branch_dialog(
            preset_key="yagi_5el_20m", allow_replace=True
        )
        try:
            assert isinstance(combo, PresetComboBox)
            model = combo.model()
            group_rows = [
                r
                for r in range(model.rowCount())
                if bool(model.index(r, 0).data(PRESET_ROLE_IS_GROUP))
            ]
            assert len(group_rows) >= 8
            assert branch_edit.text() == "preset/yagi_5el_20m"
        finally:
            dlg.close()

        # 2. Clean saved project: top preset selection raises preset-branch dialog directly
        seen: list[tuple[str | None, bool]] = []

        def _fake_branch_prompt(preset_key=None, *, allow_replace=False):
            seen.append((preset_key, allow_replace))
            return ("branch", str(preset_key), f"preset/{preset_key}")

        monkeypatch.setattr(win, "_prompt_preset_branch_dialog", _fake_branch_prompt)
        assert win._load_preset_by_key(
            "patch_truncated_cp_915", force_auto=False, confirm_unsaved=True
        )
        app.processEvents()
        assert seen == [("patch_truncated_cp_915", True)]

        # Project path & main branch are preserved; now on new preset branch at 915 MHz
        assert win.project_path == str(saved_path)
        assert win.doc.head["branch"] == "preset/patch_truncated_cp_915"
        assert "main" in win.doc.branches
        assert win.doc.has_surface is True
        assert win.freq_edit.text() == "915"

        # 3. Checkout back to main -> restores wire dipole & 14.05 MHz
        assert win.checkout_revision_ui("main") is True
        app.processEvents()
        assert win.doc.head["branch"] == "main"
        assert win.doc.has_surface is False
        assert win.freq_edit.text() == "14.05"

        # 4. Dirty project -> choosing "new_branch" also opens preset-branch dialog
        win._mark_project_dirty()
        monkeypatch.setattr(win, "_ask_save_before_preset", lambda _t: "new_branch")
        assert win._load_preset_by_key(
            "yagi_5el_20m", force_auto=False, confirm_unsaved=True
        )
        app.processEvents()
        assert seen[-1] == ("yagi_5el_20m", False)
        assert win.doc.head["branch"] == "preset/yagi_5el_20m"
        assert win.project_path == str(saved_path)
    finally:
        win._prompt_on_close = False
        win.close()
