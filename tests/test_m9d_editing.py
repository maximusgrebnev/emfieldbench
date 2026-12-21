"""M9d deep wire editing gates: undo/redo, add/delete wire, transform.

The scientific invariants under test:
- EVERY mutation path runs the same guard chain a solve runs; a
  refusal leaves document, table and history untouched;
- history snapshots are guarded documents — undo/redo round-trips are
  hash-exact (model hash == "sha256:" + document_model_hash(doc) in
  provenance; compared here via document_model_hash directly);
- free-space physics: translating or rotating the WHOLE structure
  leaves Zin invariant — the transform gate is a physics equality,
  not a string check (the strongest possible proof the feed/solve
  wiring survived the edit);
- deleting a wire a source references is refused BY NAME (schema
  guard), never silently re-pointed.
"""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from antfieldbench.model.hashing import document_model_hash  # noqa: E402

DECK = "benchmarks/bakeoffs/decks/free_u41.afb.json"
LOOP = "benchmarks/bakeoffs/decks/loop_164.afb.json"


@pytest.fixture()
def _win():
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])  # noqa: F841
    from antfieldbench.ui.main_window import build_main_window

    w = build_main_window(DECK)
    yield w
    w.close()


def _hash(win) -> str:
    return document_model_hash(win.doc)


def _edit_cell(win, row, col, text):
    from PySide6.QtWidgets import QTableWidgetItem

    win.wire_table.setItem(row, col, QTableWidgetItem(text))


def test_undo_redo_is_hash_exact(_win):
    h0 = _hash(_win)
    assert _win.undo() is False  # fresh open: history reset, nothing to undo
    x2 = float(_win.wire_table.item(0, 5).text())
    _edit_cell(_win, 0, 5, f"{x2 + 0.1:.6f}")
    assert _win._apply_geometry() is True
    h1 = _hash(_win)
    assert h1 != h0
    assert _win.undo() is True
    assert _hash(_win) == h0
    assert _win.redo() is True
    assert _hash(_win) == h1
    assert _win.undo() is True
    assert _hash(_win) == h0


def test_refusal_leaves_no_history_entry(_win):
    h0 = _hash(_win)
    _edit_cell(_win, 0, 5, "1.2")
    assert _win._apply_geometry() is True
    h1 = _hash(_win)
    # refused edit (non-integer segment count)
    _edit_cell(_win, 0, 8, "abc")
    assert _win._apply_geometry() is False
    assert _hash(_win) == h1  # document untouched
    # the refusal pushed NOTHING: undo goes back to the OPEN state
    assert _win.undo() is True
    assert _hash(_win) == h0


def test_open_project_resets_history(_win):
    _edit_cell(_win, 0, 5, "1.1")
    assert _win._apply_geometry() is True
    _win.open_project(DECK)  # reload: history is not carried across files
    assert _win.undo() is False
    log = _win.log_view.toPlainText()
    assert "nothing to undo" in log


def test_add_wire_and_undo(_win):
    rows0 = _win.wire_table.rowCount()
    h0 = _hash(_win)
    assert _win.add_wire() is True
    assert _win.wire_table.rowCount() == rows0 + 1
    assert _hash(_win) != h0
    # the new wire joins the feed wire's far endpoint (junction rule)
    items = [_win.wire_table.item(rows0, c).text()
             for c in range(9)]
    assert float(items[1]) == float(_win.wire_table.item(0, 4).text())
    assert _win.undo() is True
    assert _win.wire_table.rowCount() == rows0
    assert _hash(_win) == h0


def test_delete_wire_by_id_and_refusals(_win):
    h0 = _hash(_win)
    # delete the ONLY wire: schema guard refuses (non-empty list rule)
    assert _win.delete_wire_row(0) is False
    assert "non-empty list" in _win.log_view.toPlainText()
    assert _win.wire_table.rowCount() == 1
    assert _hash(_win) == h0
    # add a second wire, then delete the FEED wire — refused BY NAME
    assert _win.add_wire() is True
    assert _win.delete_wire_row(0) is False
    log = _win.log_view.toPlainText()
    assert "wire 1 does not exist" in log and "NOT modified" in log
    assert _win.wire_table.rowCount() == 2
    # delete the second (unreferenced) wire — accepted; structure is
    # back to the deck (hash-exact), history still holds the add
    assert _win.delete_wire_row(1) is True
    assert _win.wire_table.rowCount() == 1
    assert _hash(_win) == h0
    assert _win.undo() is True  # restores the deleted wire
    assert _win.wire_table.rowCount() == 2


def test_transform_zin_physics_invariance(_win):
    """Translate + rotate the whole free-space structure: Zin MUST be
    invariant. If feed resolution or wire bookkeeping broke, this
    equality breaks."""
    from antfieldbench.solver import get_backend
    from antfieldbench.solver.protocol import SolveProblem, SolverOptions

    def zin():
        sol = get_backend("reference_dense").solve(
            SolveProblem(document=_win.doc, freq_hz=14.05e6),
            SolverOptions())
        return complex(sol.zin)

    z0 = zin()
    _win.tr_dx.setText("0.7")
    _win.tr_dy.setText("-1.3")
    _win.tr_dz.setText("0.4")
    _win.tr_rz.setText("37")
    h0 = _hash(_win)
    assert _win.transform_geometry() is True
    assert _hash(_win) != h0  # geometry really moved
    z1 = zin()
    rel = abs(z1 - z0) / abs(z0)
    assert rel < 1e-9, f"Zin changed under rigid transform: {rel:.3g}"
    assert _win.undo() is True
    assert _hash(_win) == h0


def test_transform_refusal_on_garbage(_win):
    h0 = _hash(_win)
    _win.tr_rz.setText("nan")
    assert _win.transform_geometry() is False
    assert _hash(_win) == h0
    _win.tr_rz.setText("37")
    _win.tr_dx.setText("oops")
    assert _win.transform_geometry() is False
    assert _hash(_win) == h0
    assert _win.undo() is False  # nothing pushed


def test_loop_deck_delete_mid_wire(_win):
    """Loop: deleting one side breaks the closed loop — still a valid
    structure (open chain), so the guards must ACCEPT it."""
    _win.open_project(LOOP)
    assert _win.wire_table.rowCount() == 4
    assert _win.delete_wire_row(2) is True
    assert _win.wire_table.rowCount() == 3
    assert _win.undo() is True
    assert _win.wire_table.rowCount() == 4


def test_history_limit_bounded(_win):
    for i in range(_win._history_limit + 10):
        _edit_cell(_win, 0, 5, f"{1.0 + i * 0.001:.6f}")
        assert _win._apply_geometry() is True
    assert len(_win._undo_stack) == _win._history_limit
