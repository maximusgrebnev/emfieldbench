"""M9h element (sources & loads) editor gates: the tables are a view
over the schema — the SAME guards decide (pulse regex, wire-reference
integrity, load-param validation, feed presence), and GUI-produced
documents must solve BIT-IDENTICAL to core-built equivalents.
"""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from antfieldbench.io.project import load_project  # noqa: E402
from antfieldbench.model.document import AntennaDocument  # noqa: E402
from antfieldbench.model.hashing import document_model_hash  # noqa: E402

DECK = "benchmarks/bakeoffs/decks/free_u41.afb.json"


@pytest.fixture()
def _win():
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])  # noqa: E402,F841
    from antfieldbench.ui.main_window import build_main_window

    w = build_main_window(DECK)
    yield w
    w.close()


def _set(cell_widget, row, col, text):
    from PySide6.QtWidgets import QTableWidgetItem

    cell_widget.setItem(row, col, QTableWidgetItem(text))


def test_sources_table_mirrors_document(_win):
    assert _win.src_table.rowCount() == 1
    assert _win._cell(_win.src_table, 0, 1) == "C0"


def test_edit_pulse_apply_undo(_win):
    h0 = document_model_hash(_win.doc)
    _set(_win.src_table, 0, 1, "B0")  # integer offsets only (regex)
    assert _win.apply_elements() is True
    src = _win.doc.to_dict()["antennas"][0]["sources"][0]
    assert src["pulse"] == "B0"
    assert document_model_hash(_win.doc) != h0
    assert _win.undo() is True
    assert (_win.doc.to_dict()["antennas"][0]["sources"][0]["pulse"]
            == "C0")
    assert _win._cell(_win.src_table, 0, 1) == "C0"  # table synced


def test_garbage_pulse_refused_and_table_reverts(_win):
    h0 = document_model_hash(_win.doc)
    _set(_win.src_table, 0, 1, "X5")
    assert _win.apply_elements() is False
    assert "does not match C/B/E" in _win.log_view.toPlainText()
    assert _win._cell(_win.src_table, 0, 1) == "C0"  # reverted
    assert document_model_hash(_win.doc) == h0
    assert _win.undo() is False  # nothing pushed


def test_remove_source_is_refused_by_the_guards(_win):
    h0 = document_model_hash(_win.doc)
    _win.src_table.setCurrentCell(0, 0)
    _win.remove_source_row()
    assert _win.src_table.rowCount() == 0  # table allows the edit…
    assert _win.apply_elements() is False  # …the guards decide
    assert document_model_hash(_win.doc) == h0
    assert _win.src_table.rowCount() == 1  # reverted


def test_add_rjx_load_bitwise_equals_core_equivalent(_win):
    """GUI-built and core-built equivalents must solve identically."""
    from antfieldbench.solver import get_backend
    from antfieldbench.solver.protocol import SolveProblem, SolverOptions

    _win.add_load_row()
    assert _win.apply_elements() is True
    assert len(_win.doc.to_dict()["antennas"][0]["loads"]) == 1

    core_dd = load_project(DECK).to_dict()
    core_dd["antennas"][0]["loads"] = [{
        "kind": "rjx", "wire": 1, "pulse": "C0",
        "params": {"r_ohm": 50.0, "x_ohm": 0.0},
    }]
    core_doc = AntennaDocument.from_dict(core_dd)
    assert document_model_hash(_win.doc) == document_model_hash(core_doc)

    def zin(doc):
        sol = get_backend("reference_dense").solve(
            SolveProblem(document=doc, freq_hz=14.05e6), SolverOptions())
        return complex(sol.zin)

    z_gui, z_core = zin(_win.doc), zin(core_doc)
    assert z_gui == z_core  # bit-identical, not approx
    # and the load really moved the operating point
    assert abs(z_gui - zin(load_project(DECK))) > 1.0
    assert _win.undo() is True
    assert document_model_hash(_win.doc) == document_model_hash(
        load_project(DECK))


def test_invalid_trap_params_refused_by_name(_win):
    h0 = document_model_hash(_win.doc)
    _win.add_load_row()
    _set(_win.ld_table, 0, 0, "trap")
    _set(_win.ld_table, 0, 3, '{"l_uh": 0, "c_pf": 100}')
    assert _win.apply_elements() is False
    log = _win.log_view.toPlainText()
    assert "params.l_uh: expected > 0" in log and "NOT modified" in log
    assert len(_win.doc.to_dict()["antennas"][0]["loads"]) == 0
    assert document_model_hash(_win.doc) == h0


def test_elements_ru_chrome(_win):
    _win.set_lang("ru")
    assert _win.tabs.tabText(1) == "Элементы"
    assert "импульс" in [
        _win.ld_table.horizontalHeaderItem(c).text() for c in range(4)]
