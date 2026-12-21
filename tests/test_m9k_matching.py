"""M9k matching-advisor gates: every matched number must be produced
AND verified by fresh solver passes; refusals change nothing; the
engine's port transparency (rjx on the source pulse) is pinned as an
EXACT algebraic fact, not an approximation claim.
"""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

from antfieldbench import cli  # noqa: E402
from antfieldbench.analysis.matching import (  # noqa: E402
    MatchError,
    match_series_reactance,
)
from antfieldbench.io.project import load_project  # noqa: E402
from antfieldbench.model import builders  # noqa: E402
from antfieldbench.model.document import AntennaDocument  # noqa: E402
from antfieldbench.model.hashing import document_model_hash  # noqa: E402

DECK = "benchmarks/bakeoffs/decks/free_u41.afb.json"
FREQ = 14.05e6
LAM = builders.C_M_PER_S / FREQ


def _zin(doc, freq):
    from antfieldbench.solver import get_backend
    from antfieldbench.solver.protocol import SolveProblem, SolverOptions

    s = get_backend("reference_dense").solve(
        SolveProblem(document=doc, freq_hz=freq), SolverOptions())
    return complex(s.zin)


def test_port_transparency_is_exact():
    """Frozen M2b load semantics: an rjx load ON the source pulse
    adds exactly its impedance at the port — pinned with tight
    rel-tolerance because the WHOLE advisor rests on this."""
    deck = load_project(DECK)
    z0 = _zin(deck, 13.5e6)
    new_doc, rep = match_series_reactance(deck, 13.5e6)
    # provenance: the report's "before" is OUR solve, not a claim
    assert rep["zin_before"]["r_ohm"] == pytest.approx(z0.real, rel=1e-12)
    assert rep["zin_before"]["x_ohm"] == pytest.approx(z0.imag, rel=1e-12)
    assert rep["n_evals"] == 2
    z1 = _zin(new_doc, 13.5e6)
    expect = complex(rep["zin_before"]["r_ohm"],
                     rep["zin_before"]["x_ohm"] + rep["x_ohm"])
    assert abs(z1 - expect) <= 1e-9 * abs(expect), (z1, expect)
    assert abs(z1.imag) < 1e-6


def test_off_resonance_dipole_swr_improves_r_unchanged():
    doc = builders.build_dipole(FREQ, length_m=0.44 * LAM)
    new_doc, rep = match_series_reactance(doc, FREQ)
    b, a = rep["zin_before"], rep["zin_after"]
    assert rep["swr_after"] < rep["swr_before"]
    assert abs(a["x_ohm"]) < 0.25
    # independent expectation: cancelling REACTANCE must not rebuild
    # the antenna — radiation resistance moves < 20 %
    assert abs(a["r_ohm"] - b["r_ohm"]) < 0.2 * b["r_ohm"]
    assert rep["element"]["kind"] == "series L" and rep["x_ohm"] > 0
    loads = new_doc.to_dict()["antennas"][0]["loads"]
    assert loads == [{"kind": "rjx", "wire": 1, "pulse": "C0",
                      "params": {"r_ohm": 0.0,
                                 "x_ohm": rep["x_ohm"]}}]
    assert rep["swr_after"] < 1.5, rep  # anchored physics, not vibes


def test_resonant_input_is_an_honest_noop():
    doc = builders.build_dipole(FREQ, length_m=10.1254, seg=41)
    z0 = _zin(doc, FREQ)
    assert abs(z0.imag) < 0.5  # M8b anchor: precondition for noop
    new_doc, rep = match_series_reactance(doc, FREQ, tol_ohm=0.5)
    assert rep["x_ohm"] == 0.0
    assert rep["element"]["kind"] == "none (already resonant)"
    assert new_doc.to_dict()["antennas"][0]["loads"] == []
    assert document_model_hash(new_doc) == document_model_hash(doc)


def test_refusals_change_nothing():
    doc = builders.build_dipole(FREQ, length_m=0.44 * LAM)
    h0 = document_model_hash(doc)
    dd = doc.to_dict()
    dd["antennas"][0]["sources"].append(
        {"wire": 1, "pulse": "B0", "voltage_v": 1.0, "phase_deg": 0.0})
    with pytest.raises(MatchError, match="exactly one source"):
        match_series_reactance(AntennaDocument.from_dict(dd), FREQ)
    dd2 = doc.to_dict()
    dd2["antennas"][0]["loads"] = [{"kind": "rjx", "wire": 1,
                                    "pulse": "C0",
                                    "params": {"r_ohm": 5.0,
                                               "x_ohm": 0.0}}]
    with pytest.raises(MatchError, match="existing loads"):
        match_series_reactance(AntennaDocument.from_dict(dd2), FREQ)
    with pytest.raises(MatchError, match="budget exhausted"):
        match_series_reactance(doc, FREQ, max_evals=1)
    assert document_model_hash(doc) == h0  # input doc untouched
    # determinism
    r1 = match_series_reactance(doc, FREQ)[1]
    r2 = match_series_reactance(doc, FREQ)[1]
    assert r1 == r2


def test_cli_match_roundtrip(tmp_path, capsys):
    rc = cli.main(["match", DECK, "--freq", "13.5e6"])
    out = capsys.readouterr().out
    assert rc == 0 and "SWR" in out and "analysis only" in out
    tgt = tmp_path / "m.afb.json"
    assert cli.main(["match", DECK, "--freq", "13.5e6",
                     "--apply", str(tgt)]) == 0
    applied = load_project(tgt)
    assert len(applied.to_dict()["antennas"][0]["loads"]) == 1
    assert cli.main(["check", str(tgt)]) == 0
    assert cli.main(["match", DECK, "--freq", "13.5e6",
                     "--apply", str(tgt)]) == 2  # no clobber


def test_gui_flow_undo_exact_and_ru_chrome():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])  # noqa: F841
    from antfieldbench.ui.main_window import build_main_window

    deck = load_project(DECK)
    win = build_main_window(DECK)
    try:
        # window advisor at meta freq (14.05): the RAW 2 m deck is
        # far below resonance -> a real series-L match, applied
        # through the dialog's guarded path and undone exactly
        assert win.match_advisor() is True
        rep = win._match_report
        assert rep["x_ohm"] > 1000.0 and rep["swr_after"] < rep["swr_before"]
        assert win.apply_candidate(win._match_new_dd,
                                   "matched rjx load applied") is True
        assert document_model_hash(win.doc) != document_model_hash(
            load_project(DECK))  # sanity: something changed
        core_doc, _ = match_series_reactance(deck, 14.05e6)
        assert document_model_hash(win.doc) == document_model_hash(
            core_doc)  # GUI commit == core doc EXACTLY
        assert win.undo() is True
        assert document_model_hash(win.doc) == document_model_hash(deck)
        dlg = win.open_match_dialog()
        assert "Match advisor" in dlg.windowTitle()
        win.set_lang("ru")
        dlg = win.open_match_dialog()
        assert "Согласующий" in dlg.windowTitle()
    finally:
        win.close()
