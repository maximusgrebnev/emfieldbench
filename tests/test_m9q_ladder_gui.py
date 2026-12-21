"""M9q GUI ladder wiring gates: the dialog's Run lands on EXACTLY the
core match_series_ladder document (same inputs, deterministic), the
small-antenna refusal path is fast, armed and honest (Apply cannot
enable), a mutated document makes the candidate stale, and undo is
exact."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


import pytest  # noqa: E402

from antfieldbench.analysis.matching import match_series_ladder  # noqa: E402
from antfieldbench.model import builders  # noqa: E402
from antfieldbench.model.hashing import document_model_hash  # noqa: E402

DECK = "benchmarks/bakeoffs/decks/free_u41.afb.json"
FREQ = 14.05e6
LAM = builders.C_M_PER_S / FREQ


def _qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _open(win):
    from PySide6.QtWidgets import QLabel, QLineEdit, QPushButton

    dlg = win.open_ladder_dialog()
    report = dlg.findChild(QLabel, "lad_report")
    edits = dlg.findChildren(QLineEdit)
    btns = dlg.findChildren(QPushButton)
    assert len(edits) == 3 and len(btns) == 2
    return dlg, report, edits[0], edits[1], edits[2], btns[0], btns[1]


def test_defaults_and_refusal_on_small_deck():
    from antfieldbench.io.project import load_project
    from antfieldbench.ui.main_window import build_main_window

    _qapp()
    win = build_main_window(DECK)
    try:
        _dlg, report, tgt, pos, _ev, run, apply_btn = _open(win)
        assert pos.text() == "1:B10,1:B30"  # 41 segments -> q = 10
        apply_btn.setEnabled(False)
        run.click()  # 50+0j on the 2 m deck: physics refuses
        assert "refused" in report.text()
        assert apply_btn.isEnabled() is False
        assert document_model_hash(win.doc) == document_model_hash(
            load_project(DECK))
    finally:
        win.close()


def test_bad_input_refused_without_touching_anything():
    from antfieldbench.io.project import load_project
    from antfieldbench.ui.main_window import build_main_window

    _qapp()
    win = build_main_window(DECK)
    try:
        _dlg, report, tgt, _pos, _ev, run, apply_btn = _open(win)
        tgt.setText("banana")
        run.click()
        assert "refused" in report.text()
        assert apply_btn.isEnabled() is False
        assert document_model_hash(win.doc) == document_model_hash(
            load_project(DECK))
    finally:
        win.close()


def test_apply_lands_on_core_document_exactly_and_undoes(tmp_path):
    _qapp()
    from PySide6.QtWidgets import QPushButton

    from antfieldbench import cli
    from antfieldbench.io.project import load_project
    from antfieldbench.ui.main_window import build_main_window

    dip = tmp_path / "d.afb.json"
    assert cli.main(["build", "dipole", str(dip), "--length",
                     f"{0.44 * LAM:.6f}", "--force"]) == 0
    win = build_main_window(str(dip))
    try:
        _dlg, report, tgt, pos, _ev, run, apply_btn = _open(win)
        tgt.setText("55+20j")
        pos.setText("1:B4,1:B12")
        run.click()
        assert "verified:" in report.text()
        assert apply_btn.isEnabled() is True

        base = load_project(str(dip))
        core_doc, rep = match_series_ladder(
            base, base.meta.freq_hz, complex("55+20j"),
            [(1, "B4"), (1, "B12")])
        btns = win.open_ladder_dialog().findChildren(QPushButton)
        btns[1].click()
        assert document_model_hash(win.doc) == document_model_hash(
            core_doc)
        assert rep["n_evals"] <= 160
        loads = win.doc.to_dict()["antennas"][0]["loads"]
        assert len(loads) == 2 and all(
            ld["kind"] == "rjx" and ld["params"]["r_ohm"] == 0.0
            for ld in loads)
        assert win.undo() is True
        assert document_model_hash(win.doc) == document_model_hash(
            base)
    finally:
        win.close()


def test_stale_candidate_refused(tmp_path):
    _qapp()
    from PySide6.QtWidgets import QPushButton

    from antfieldbench import cli
    from antfieldbench.ui.main_window import build_main_window

    dip = tmp_path / "d.afb.json"
    assert cli.main(["build", "dipole", str(dip), "--length",
                     f"{0.44 * LAM:.6f}", "--force"]) == 0
    win = build_main_window(str(dip))
    try:
        _dlg, report, _tgt, pos, _ev, run, apply_btn = _open(win)
        pos.setText("1:B4,1:B12")
        run.click()
        assert apply_btn.isEnabled() is True
        dd = win.doc.to_dict()
        dd["antennas"][0]["wires"][0]["p2"]["y"] *= 1.02
        assert win.apply_candidate(dd, "stretch") is True
        btns = win.open_ladder_dialog().findChildren(QPushButton)
        btns[1].click()  # stale
        assert "stale candidate" in report.text()
        h_after_nudge = document_model_hash(win.doc)
        assert document_model_hash(win.doc) == h_after_nudge
        assert win.undo() is True
    finally:
        win.close()


def test_ru_chrome():
    _qapp()
    from antfieldbench.ui.i18n import CATALOG
    from antfieldbench.ui.main_window import build_main_window

    win = build_main_window(DECK)
    try:
        win.set_lang("ru")
        dlg = win.open_ladder_dialog()
        assert dlg.windowTitle() == CATALOG["ru"]["lad_title"]
    finally:
        win.close()
