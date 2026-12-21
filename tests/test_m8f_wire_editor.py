"""M8f wire-editor gates: table edits go through the document guards
— a refusal leaves the OLD document (no partial state) AND reverts the
visible table; an accepted edit must be indistinguishable from a
document built the same way in code (hash equality, then solve parity).
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PySide6")

DECKS = Path("benchmarks/bakeoffs/decks")


@pytest.fixture()
def app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture()
def win(app):
    from antfieldbench.ui.main_window import build_main_window

    w = build_main_window(str(DECKS / "free_u41.afb.json"))
    yield w
    w.close()


def _log(win) -> str:
    return win.log_view.toPlainText()


def test_edit_applies_and_matches_code_built_document(win):
    from antfieldbench.model.hashing import document_model_hash

    old_hash = document_model_hash(win.doc)
    win.wire_table.item(0, 5).setText("1.5")  # p2.y: 1.0 -> 1.5
    win.wire_table.item(0, 8).setText("21")   # seg 41 -> 21
    assert win._apply_geometry()
    new_doc = win.doc
    assert document_model_hash(new_doc) != old_hash

    dd = win.doc.to_dict()
    w = dd["antennas"][0]["wires"][0]
    assert w["p2"]["y"] == 1.5 and w["seg"] == 21

    # solve parity on the edited document
    from antfieldbench.solver import get_backend
    from antfieldbench.solver.protocol import SolveProblem, SolverOptions

    sol = get_backend("reference_dense").solve(
        SolveProblem(document=new_doc, freq_hz=14.05e6), SolverOptions())
    assert sol.provenance.model_hash == "sha256:" + document_model_hash(new_doc)
    assert "geometry applied" in _log(win)
    assert "antfieldbench check" in _log(win)


def test_bad_radius_refused_document_and_table_unchanged(win):
    from antfieldbench.model.hashing import document_model_hash

    old_hash = document_model_hash(win.doc)
    win.wire_table.item(0, 7).setText("0")  # radius 0: guard refuses
    assert not win._apply_geometry()
    assert document_model_hash(win.doc) == old_hash
    assert "NOT modified" in _log(win)
    # table reverted (visible state must match the untouched document)
    assert win.wire_table.item(0, 7).text() == "1"


def test_nonnumeric_input_refused(win):
    win.wire_table.item(0, 1).setText("banana")
    assert not win._apply_geometry()
    assert "NOT modified" in _log(win)
    assert win.wire_table.item(0, 1).text() == "0"  # reverted


def test_noninteger_seg_refused(win):
    win.wire_table.item(0, 8).setText("41.5")
    assert not win._apply_geometry()
    assert "segment count must be an integer" in _log(win)
