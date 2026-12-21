"""M8b optimizer gates: analytical resonance cross-check, budget refusal,
bounds honesty, provenance of the winning solve.

The resonance numbers below are MEASURED (2026-12-22): Nelder-Mead on
the free u41 dipole (radius 1 mm, 14.05 MHz, zref 72) converges to a
total length of 10.1254 m — cross-verified against the Im(Zin)=0 root
found independently by brentq (10.12544 m): the gate pins the
optimizer-vs-root agreement at < 2 mm (measured ~0.06 mm), and the
resonant length itself at 0.4745 lambda (textbook ~0.474 — external
physics anchor, docs/M1_VALIDATION-style honesty).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from scipy.optimize import brentq

from antfieldbench import cli
from antfieldbench.analysis.optimizer import (
    WireCoordParam,
    apply_params,
    optimize_swr,
)
from antfieldbench.model.document import AntennaDocument
from antfieldbench.model.errors import ModelGuardError
from antfieldbench.solver import get_backend
from antfieldbench.solver.protocol import SolveProblem, SolverOptions

DECKS = Path("benchmarks/bakeoffs/decks")
FREQ = 14.05e6

SPECS = [
    WireCoordParam(1, "p1", "y", (-6.0, -0.3)),
    WireCoordParam(1, "p2", "y", (0.3, 6.0)),
]


def _deck():
    return AntennaDocument.from_dict(json.loads(
        (DECKS / "free_u41.afb.json").read_text()))


def _zin_im(doc, p1y, p2y):
    d = apply_params(doc, SPECS, [p1y, p2y])
    sol = get_backend("reference_dense").solve(
        SolveProblem(document=d, freq_hz=FREQ), SolverOptions())
    return sol.zin.imag


def test_resonance_matches_independent_root_and_physics():
    doc = _deck()
    r = optimize_swr(doc, SPECS, zref_ohm=72.0, max_evals=300)
    L_opt = r.best_params[1] - r.best_params[0]

    # physics anchor: half-wave resonance length ~0.47-0.48 lambda
    lam = 299792458.0 / FREQ
    assert 0.46 < L_opt / lam < 0.49, L_opt / lam

    # independent root of Im(Zin)=0 on the same family
    L_root = brentq(lambda L: _zin_im(doc, -L / 2, L / 2), 8.0, 12.0,
                    xtol=1e-5)
    assert abs(L_opt - L_root) < 2e-3  # measured ~6e-5

    # answer quality: a real resonance
    assert abs(r.zin_ohm.imag) < 0.5
    assert 60.0 < r.zin_ohm.real < 85.0
    assert r.swr < 1.05
    assert r.evals <= 300

    # bounds honored at EVERY evaluation (no silent excursion)
    for h in r.history:
        for spec, v in zip(SPECS, h["params"], strict=True):
            assert spec.bounds[0] <= v <= spec.bounds[1]


def test_best_solution_is_a_fresh_gated_solve():
    doc = _deck()
    r = optimize_swr(doc, SPECS, zref_ohm=72.0, max_evals=300)
    indep = get_backend("reference_dense").solve(
        SolveProblem(document=r.best_document, freq_hz=FREQ), SolverOptions())
    assert indep.zin == r.zin_ohm  # byte-identical: no optimizer fabrication
    assert indep.provenance.backend == "reference_dense"


def test_budget_exhaustion_refuses():
    doc = _deck()
    with pytest.raises(ModelGuardError, match="budget"):
        optimize_swr(doc, SPECS, zref_ohm=72.0, max_evals=3)


def test_spec_validation():
    doc = _deck()
    with pytest.raises(ModelGuardError, match="no parameters"):
        optimize_swr(doc, [])
    with pytest.raises(ModelGuardError, match="duplicate"):
        optimize_swr(doc, [SPECS[1], SPECS[1]])
    with pytest.raises(ModelGuardError, match="bounds"):
        optimize_swr(doc, [WireCoordParam(1, "p1", "y", (5.0, -5.0))])
    with pytest.raises(ModelGuardError, match="outside bounds"):
        optimize_swr(doc, [WireCoordParam(1, "p1", "y", (-6.0, -0.3), 4.0)])
    with pytest.raises(ModelGuardError, match="not in document"):
        optimize_swr(doc, [WireCoordParam(9, "p1", "y", (-6.0, -0.3))])


def test_cli_roundtrip(capsys, tmp_path):
    out = tmp_path / "optimized.afb.json"
    rc = cli.main([
        "optimize", str(DECKS / "free_u41.afb.json"),
        "--param", "1:p1:y:-6.0:-0.3", "--param", "1:p2:y:0.3:6.0",
        "--zref", "72", "--out", str(out),
    ])
    assert rc == 0
    text = capsys.readouterr().out
    assert "SWR" in text and "->" in text

    doc2 = AntennaDocument.from_dict(json.loads(out.read_text()))
    sol = get_backend("reference_dense").solve(
        SolveProblem(document=doc2, freq_hz=FREQ), SolverOptions())
    assert abs(sol.zin.imag) < 0.5  # the written file really is resonant
    doc_orig = AntennaDocument.from_dict(json.loads(
        (DECKS / "free_u41.afb.json").read_text()))
    from antfieldbench.model.hashing import document_model_hash

    assert document_model_hash(doc2) != document_model_hash(doc_orig)


def test_cli_bad_param_rejected(capsys):
    rc = cli.main([
        "optimize", str(DECKS / "free_u41.afb.json"), "--param", "1:p1:y",
    ])
    assert rc == 2
    assert "WIRE:ENDPOINT:AXIS" in capsys.readouterr().err
