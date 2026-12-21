"""M9p ladder-matching spike gates. Verdict of the spike, encoded
as gates: series-only multi-element loading CAN move Re(Zin) (the
single-element advisor provably cannot), every accepted ladder is
verified by a fresh solve, and unreachability is measured and
reported honestly (an electrically small dipole's dR/dx is ~1e-4
per ohm of series reactance — physics, not optimizer failure)."""
from __future__ import annotations

import pytest

from antfieldbench.analysis.matching import (
    MatchError,
    match_series_ladder,
)
from antfieldbench.io.project import load_project
from antfieldbench.model import builders
from antfieldbench.model.hashing import document_model_hash
from antfieldbench.solver import get_backend
from antfieldbench.solver.protocol import SolveProblem, SolverOptions

FREQ = 14.05e6
LAM = builders.C_M_PER_S / FREQ
DECK = "benchmarks/bakeoffs/decks/free_u41.afb.json"


def _zin(doc, freq=FREQ):
    s = get_backend("reference_dense").solve(
        SolveProblem(document=doc, freq_hz=freq), SolverOptions())
    return complex(s.zin)


def _load_count(doc):
    return len(doc.to_dict()["antennas"][0]["loads"])


def test_ladder_modest_target_converges_fast():
    doc = builders.build_dipole(FREQ, length_m=0.44 * LAM)
    z0 = _zin(doc)
    target = z0 + complex(-6.0, 30.0)
    new_doc, rep = match_series_ladder(doc, FREQ, target,
                                       [(1, "B4"), (1, "B12")])
    assert rep["verify_rel_err"] <= 1e-4
    assert rep["n_evals"] <= 60
    assert _load_count(new_doc) == 2
    # consistent with the documented tol_rel=1e-4, not beyond it
    assert _zin(new_doc) == pytest.approx(target, rel=2e-4)
    assert document_model_hash(doc) == document_model_hash(
        builders.build_dipole(FREQ, length_m=0.44 * LAM))


def test_ladder_moves_real_part_to_50ohm_physics():
    """The physics claim a single series element CANNOT deliver:
    position-dependent series loading moves Re(Zin) 60.8 -> 50."""
    doc = builders.build_dipole(FREQ, length_m=0.44 * LAM)
    z0 = _zin(doc)
    assert z0.real > 55.0  # precondition, measured
    new_doc, rep = match_series_ladder(doc, FREQ, 50 + 0j,
                                       [(1, "B4"), (1, "B12")],
                                       tol_rel=1e-4, max_evals=200)
    z1 = _zin(new_doc)
    assert abs(z1.real - 50.0) < 0.05 and abs(z1.imag) < 0.05
    assert z0.real - z1.real > 5.0  # Re MOVED — series-only, lossless
    assert rep["n_evals"] >= 40  # cost claim is honest both ways


def test_small_dipole_unreachability_is_measured_physics():
    """Independent structural fact: for the 2 m deck, |dRe/dx| per
    unit series reactance at two mid-wire pulses is TINY (~1e-4).
    Lifting Re 1.7 -> 50 ohm with lossless series loading is
    electrically-small-antenna physics territory — documented, not
    hidden behind an optimizer miracle."""
    deck = load_project(DECK)
    z0 = _zin(deck)
    assert z0.real < 3.0 and z0.imag < -2000  # far off, precondition
    from antfieldbench.model.document import AntennaDocument

    def probe(pulse):
        d2 = load_project(DECK).to_dict()
        d2["antennas"][0]["loads"] = [{"kind": "rjx", "wire": 1,
                                       "pulse": pulse,
                                       "params": {"r_ohm": 0.0,
                                                  "x_ohm": 1.0}}]
        return _zin(AntennaDocument.from_dict(d2)) - z0

    for pulse in ("B6", "B14"):
        a = probe(pulse)
        assert abs(a.real) < 1e-3, (pulse, a)
    # and the ladder therefore REFUSES within a sane budget:
    with pytest.raises(MatchError,
                       match="budget exhausted|verification FAILED"):
        match_series_ladder(deck, FREQ, 50 + 0j,
                            [(1, "B6"), (1, "B14")], max_evals=25)


def test_ladder_refusals():
    doc = builders.build_dipole(FREQ, length_m=0.44 * LAM)
    h0 = document_model_hash(doc)
    with pytest.raises(MatchError, match="distinct pulses"):
        match_series_ladder(doc, FREQ, 50 + 0j,
                            [(1, "B4"), (1, "B4")], max_evals=8)
    dd = doc.to_dict()
    dd["antennas"][0]["loads"] = [{"kind": "rjx", "wire": 1,
                                   "pulse": "B0",
                                   "params": {"r_ohm": 2.0,
                                              "x_ohm": 0.0}}]
    from antfieldbench.model.document import AntennaDocument

    with pytest.raises(MatchError, match="existing loads"):
        match_series_ladder(AntennaDocument.from_dict(dd), FREQ,
                            50 + 0j, [(1, "B4"), (1, "B12")],
                            max_evals=8)
    assert document_model_hash(doc) == h0


def test_cli_ladder_roundtrip(tmp_path):
    from antfieldbench import cli

    dip = tmp_path / "d.afb.json"
    assert cli.main(["build", "dipole", str(dip), "--length",
                     f"{0.44 * LAM:.6f}", "--force"]) == 0
    out = tmp_path / "m.afb.json"
    rc = cli.main(["match", str(dip), "--ladder", "1:B4,1:B12",
                   "--target", "55+20j", "--ladder-evals", "60",
                   "--apply", str(out)])
    assert rc == 0
    applied = load_project(out)
    assert _load_count(applied) == 2
    assert cli.main(["check", str(out)]) == 0
