"""M9e optimizer-window gates: the GUI shell must not weaken the M8b
engine contract —

- every evaluation is a full gated solve (the history table carries
  exactly `evals` rows),
- a budget overrun is a REFUSAL (visible in the dialog + log), and
  nothing is applied,
- the displayed best SWR comes from the engine's fresh verification
  solve — pinned against the M8b measured resonance anchor: the
  free_u41 dipole tuned on y-extremity resonates at ~10.1254 m
  (0.4745 λ at 14.05 MHz; docs say the CLI measured 10.1254 m),
- Apply best goes through the M9d history (undo restores exactly),
- the logged line is the exact CLI equivalent.
"""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from antfieldbench.io.project import load_project  # noqa: E402
from antfieldbench.model.hashing import document_model_hash  # noqa: E402

DECK = "benchmarks/bakeoffs/decks/free_u41.afb.json"


@pytest.fixture()
def _win():
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])  # noqa: F841
    from antfieldbench.ui.main_window import build_main_window

    w = build_main_window(DECK)
    yield w
    w.close()


def _set_params(dlg, rows):
    from PySide6.QtWidgets import QTableWidgetItem

    dlg.param_table.clearContents()
    dlg.param_table.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for c, v in enumerate(row):
            dlg.param_table.setItem(i, c, QTableWidgetItem(str(v)))


def test_optimize_run_history_and_apply(_win):
    dlg = _win.open_optimizer()
    _set_params(dlg, [(1, "p2", "y", 0.3, 11.0)])
    dlg.evals_edit.setText("120")
    assert dlg.apply_btn.isEnabled() is False  # nothing implicit
    assert dlg._best_doc is None

    assert dlg.run_btn.isEnabled()
    assert _win.optimize_start(dlg) is True
    assert _win.wait_for_work(timeout_ms=180_000)

    # history rows == engine eval count (full gated solve each)
    import re

    status_now = dlg.status_lbl.text()
    m = re.search(r"after (\d+) evals", status_now)
    assert m is not None
    assert dlg.hist_table.rowCount() == int(m.group(1))
    assert dlg.hist_table.item(0, 0).text() == "1"

    # M8b anchor: TOTAL length (p2-p1) resonates near 10.1254 m
    # (0.4745 λ @ 14.05 MHz); p1 stays at y=-1, so p2 ~ 9.125
    assert dlg._best_doc is not None
    w0 = dlg._best_doc.to_dict()["antennas"][0]["wires"][0]
    total = w0["p2"]["y"] - w0["p1"]["y"]
    assert abs(total - 10.1254) < 0.05, total
    status = dlg.status_lbl.text()
    assert "SWR" in status and "verification" in status

    log = _win.log_view.toPlainText()
    assert ("$ antfieldbench optimize " + DECK +
            " --param 1:p2:y:0.3:11 --freq 1.405e+07 --zref 50"
            " --max-evals 120 --backend auto") in log

    # apply goes through M9d history: undo restores exactly
    h_before = document_model_hash(_win.doc)
    assert dlg.apply_btn.isEnabled() is True
    assert _win.optimize_apply_best(dlg) is True
    assert document_model_hash(_win.doc) != h_before
    assert document_model_hash(_win.doc) == document_model_hash(
        dlg._best_doc)
    assert _win.undo() is True
    assert document_model_hash(_win.doc) == h_before


def test_budget_overrun_is_a_visible_refusal(_win):
    dlg = _win.open_optimizer()
    _set_params(dlg, [(1, "p2", "y", 0.3, 11.0)])
    dlg.evals_edit.setText("3")  # cannot converge in 3 full solves
    assert _win.optimize_start(dlg) is True
    assert _win.wait_for_work(timeout_ms=120_000) is not None
    status = dlg.status_lbl.text()
    assert "refused" in status.lower() and "budget" in status.lower()
    assert dlg._best_doc is None
    assert dlg.apply_btn.isEnabled() is False
    assert _win.optimize_apply_best(dlg) is False
    assert document_model_hash(_win.doc) == document_model_hash(
        load_project(DECK))  # untouched: still exactly the opened deck


def test_bad_param_row_refused_before_any_solve(_win):
    dlg = _win.open_optimizer()
    _set_params(dlg, [(1, "p9", "y", 0.3, 11.0)])  # bad endpoint
    assert _win.optimize_start(dlg) is True  # accepted: engine refuses
    assert _win.wait_for_work(timeout_ms=60_000)
    # the engine's spec validation refuses (endpoint must be p1/p2);
    # nothing is applied either way
    assert dlg._best_doc is None
    assert "p9" in (dlg.status_lbl.text() + _win.log_view.toPlainText())
