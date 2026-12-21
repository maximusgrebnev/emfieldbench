"""M9m: the Smith-chart match candidate is a REAL second solver
sweep of the advisor document (hash-pinned to the current model) —
pinned value-by-value against the core; a changed document provably
drops the candidate."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PySide6")

DECK = "benchmarks/bakeoffs/decks/free_u41.afb.json"


@pytest.fixture()
def _win():
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from antfieldbench.ui.main_window import build_main_window

    w = build_main_window(DECK)
    yield w
    w.close()


def _sweep(win):
    import numpy as np

    from antfieldbench.analysis.sweep import sweep_frequencies

    win._last_sweep = sweep_frequencies(
        win.doc, np.linspace(13.9e6, 14.2e6, 5))


def test_candidate_trace_is_the_core_matched_sweep_exactly(_win):
    from antfieldbench.analysis.matching import match_series_reactance
    from antfieldbench.analysis.sweep import sweep_frequencies
    from antfieldbench.io.project import load_project
    from antfieldbench.ui.smith_view import SmithPlot, smith_gamma

    _sweep(_win)
    assert _win.match_advisor() is True
    _win._on_smith()
    plot = _win._smith_dlg.findChild(SmithPlot)
    mg, idx = plot.match_data()
    assert len(mg) == len(_win._last_sweep.points)
    assert 0 <= idx < len(mg)

    core_doc, rep = match_series_reactance(load_project(DECK),
                                           14.05e6)
    core_mds = sweep_frequencies(core_doc,
                                 _win._last_sweep.freqs_hz)
    zref = _win.doc.setup.zref_ohm
    for g, p in zip(mg, core_mds.points, strict=True):
        assert g == pytest.approx(smith_gamma(p.zin_ohm, zref),
                                  rel=1e-12, abs=1e-15)
    # the design-frequency point sits ON the real axis (matched)
    assert abs(mg[idx].imag) < 1e-3, mg[idx]
    assert abs(mg[idx].real) < 1.0
    assert "match candidate" in plot.texts()[2]
    assert f"{rep['x_ohm']:+.4g}" in plot.texts()[2]


def test_mutated_document_drops_the_candidate(_win):
    from antfieldbench.ui.smith_view import SmithPlot

    _sweep(_win)
    assert _win.match_advisor() is True
    dd = _win.doc.to_dict()
    dd["antennas"][0]["wires"][0]["p2"]["y"] = 1.05
    assert _win.apply_candidate(dd, "nudge") is True
    # sweep store was cleared by the mutation; re-sweep the NEW doc
    _sweep(_win)
    _win._on_smith()
    plot = _win._smith_dlg.findChild(SmithPlot)
    assert plot.match_data()[0] == []  # stale candidate refused
    assert "match candidate" not in plot.texts()[2]


def test_ru_footnote(_win):
    _sweep(_win)
    assert _win.match_advisor() is True
    _win.set_lang("ru")
    _win._on_smith()
    from antfieldbench.ui.smith_view import SmithPlot

    plot = _win._smith_dlg.findChild(SmithPlot)
    assert "кандидат" in plot.texts()[2]
