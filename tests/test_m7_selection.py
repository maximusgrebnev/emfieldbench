"""M7 solver-selection + bake-off gates.

The policy gates pin the DECISION TABLE (docs/SOLVER_SELECTION.md), not
performance: every branch names the measured envelope it comes from.
The bake-off gates pin STRUCTURE only — statuses, refusal classes,
parity bands, artifact schema — never wall times (machine-dependent;
register #37 lesson: times live in generated artifacts, tests pin the
harness that produces them honestly).
"""
from __future__ import annotations

import json
import pathlib

import pytest
from test_m5_matrix_free import _DECKS, FREQ

from antfieldbench.analysis.bakeoff import SCHEMA, run_bakeoff
from antfieldbench.analysis.sweep import sweep_frequencies
from antfieldbench.discretization.segment import discretize_document
from antfieldbench.model.document import AntennaDocument
from antfieldbench.solver import get_backend
from antfieldbench.solver.protocol import SolveProblem, SolverOptions
from antfieldbench.solver.selection import decide_backend


def _model(name):
    return discretize_document(_DECKS[name], FREQ)


def _solve_auto(doc, precision="fp64"):
    return get_backend("auto").solve(
        SolveProblem(document=doc, freq_hz=FREQ),
        SolverOptions(backend="auto", precision=precision),
    )


# ---------------------------------------------------------------------------
# policy decision table (measured-envelope branches)
# ---------------------------------------------------------------------------

HUGE_CAP = 10**18
TINY_CAP = 10  # forces the out-of-cap branch on every deck


def test_policy_small_fits_goes_to_reference():
    sel = decide_backend(_model("free_u41"), "fp64")
    assert sel.backend == "reference_dense"
    assert "wall-time winner" in sel.reason  # cites HIERARCHICAL §4 + #37


def test_policy_sommerfeld_dense_only():
    # hermetic build (no filesystem dependency): same project the
    # committed bake-off deck file carries
    project = {
        "schema": "antfieldbench/project@0.1",
        "meta": {"name": "m7", "unit_mode": "m", "freq_hz": FREQ},
        "ground": {"mode": "real", "layers": [{"eps": 10.0,
                                               "sigma_ms_per_m": 2.0}]},
        "setup": {"zref_ohm": 50.0, "ground_impedance_mode": "sommerfeld"},
        "antennas": [{
            "name": "A1",
            "wires": [{"id": 1,
                       "p1": {"x": 0.0, "y": -1.0, "z": 0.5},
                       "p2": {"x": 0.0, "y": 1.0, "z": 0.5},
                       "radius_mm": 1.0, "seg": 41}],
            "sources": [{"wire": 1, "pulse": "C0", "voltage_v": 1.0,
                         "phase_deg": 0.0}],
            "loads": [],
        }],
    }
    m_ = discretize_document(AntennaDocument.from_dict(project), FREQ)
    sel = decide_backend(m_, "fp64", cap_bytes=HUGE_CAP)
    assert sel.backend == "reference_dense"
    assert "only supported path" in sel.reason
    # AND out of capacity it still must not pick an iterative path (they
    # refuse sommerfeld by name) -> dense branch stands, its own preflight
    # then refuses honestly
    sel2 = decide_backend(m_, "fp64", cap_bytes=TINY_CAP)
    assert sel2.backend == "reference_dense"


def test_policy_out_of_cap_picks_hmat_or_matrix_free_by_junctions():
    sel = decide_backend(_model("free_u401"), "fp64", cap_bytes=TINY_CAP)
    assert sel.backend == "hmat"
    assert sel.features["junction_rows"] == 0
    sel_j = decide_backend(_model("loop_164"), "fp64", cap_bytes=TINY_CAP)
    assert sel_j.backend == "matrix_free"
    assert sel_j.features["junction_rows"] > 0  # 4 junction rows measured


def test_policy_precision_requests_mixed_dense():
    sel = decide_backend(_model("free_u41"), "fp32", cap_bytes=HUGE_CAP)
    assert sel.backend == "mixed_dense"
    assert "Strategy C" in sel.reason


def test_policy_out_of_cap_reduced_precision_refuses():
    """No backend covers it: reduced precision is dense-class, iterative
    paths are FP64-only (MIXED_PRECISION §4) — refuse by name."""
    with pytest.raises(NotImplementedError, match="dense-class strategy"):
        decide_backend(_model("free_u41"), "fp32", cap_bytes=TINY_CAP)


# ---------------------------------------------------------------------------
# AutoBackend integration: delegate provenance + audit trail
# ---------------------------------------------------------------------------


def test_auto_delegates_and_keeps_delegate_provenance():
    sol = _solve_auto(_DECKS["free_u41"])
    assert sol.provenance.backend == "reference_dense"
    sel = sol.diagnostics["auto_selection"]
    assert sel["chosen"] == "reference_dense"
    assert sel["features"]["fits_dense_memory"] is True
    ref = get_backend("reference_dense").solve(
        SolveProblem(document=_DECKS["free_u41"], freq_hz=FREQ), SolverOptions())
    assert sol.zin == ref.zin  # same code path, byte-identical answer


def test_auto_out_of_cap_routes_to_hmat(monkeypatch):
    import antfieldbench.solver.selection as selection

    monkeypatch.setattr(selection, "DENSE_MEMORY_CAP_BYTES", TINY_CAP)
    sol = _solve_auto(_DECKS["free_u401"])
    assert sol.provenance.backend == "hmat"
    assert sol.diagnostics["auto_selection"]["chosen"] == "hmat"
    ref = get_backend("reference_dense").solve(
        SolveProblem(document=_DECKS["free_u401"], freq_hz=FREQ), SolverOptions())
    assert abs(sol.zin - ref.zin) / abs(ref.zin) < 1e-7


def test_auto_precision_routes_to_mixed_dense():
    sol = _solve_auto(_DECKS["free_u41"], precision="fp32")
    assert sol.provenance.backend == "mixed_dense"
    assert sol.diagnostics["auto_selection"]["chosen"] == "mixed_dense"


def test_auto_works_in_sweeps():
    out = sweep_frequencies(_DECKS["free_u41"], [13.5e6, 14.05e6],
                            backend_name="auto")
    assert len(out.points) == 2


# ---------------------------------------------------------------------------
# bake-off harness: STRUCTURE gates (never wall times)
# ---------------------------------------------------------------------------


def test_bakeoff_structure_and_parity_on_small_deck():
    report = run_bakeoff(_DECKS["free_u41"], [FREQ], repeat=1)
    assert report["schema"] == SCHEMA
    for key in ("env", "deck", "specs", "results", "measured_at"):
        assert key in report
    assert report["deck"]["model_hash"].startswith("sha256:")
    by_backend = {r["backend"]: r for r in report["results"]}
    assert by_backend["reference_dense"]["status"] == "ok"
    assert by_backend["mixed_dense"]["status"] == "ok"
    assert by_backend["matrix_free"]["status"] == "ok"
    assert by_backend["hmat"]["status"] == "ok"
    assert by_backend["gpu_dense"]["status"] == "refused_not_implemented"
    # hermetic CI: nec2c refuses naming the install path; a machine with
    # the engine installed must show a COMPARISON note, never a parity gate
    nec = by_backend["nec2c"]
    assert nec["status"] in ("ok", "refused_not_implemented")
    if nec["status"] == "refused_not_implemented":
        assert "ANTFIELDBENCH_NEC2C" in nec["message"]
    else:
        assert "comparison_note" in nec
    for name in ("mixed_dense", "matrix_free", "hmat"):
        rel = by_backend[name].get("rel_zin_vs_reference")
        assert rel is not None and rel < 1e-6, (name, rel)
    for name in ("reference_dense", "matrix_free", "hmat"):
        assert by_backend[name]["wall_ms_min"] > 0.0
    # artifact is JSON round-trip stable (dashboard diffability)
    assert json.loads(json.dumps(report, sort_keys=True))["schema"] == SCHEMA


def test_bakeoff_records_refusals_as_data():
    """Sommerfeld deck: iterative refusals are recorded BY STATUS, the
    harness never raises and never swallows."""
    project = json.loads(pathlib.Path(
        "benchmarks/bakeoffs/decks/sommerfeld_u41.afb.json").read_text())
    doc = AntennaDocument.from_dict(project)
    report = run_bakeoff(
        doc, [FREQ],
        specs=[("reference_dense", "fp64"), ("matrix_free", "fp64"),
               ("hmat", "fp64")],
        repeat=1,
    )
    by_backend = {r["backend"]: r for r in report["results"]}
    assert by_backend["reference_dense"]["status"] == "ok"
    assert by_backend["matrix_free"]["status"] == "refused_not_implemented"
    assert by_backend["hmat"]["status"] == "refused_not_implemented"


def test_committed_bakeoff_decks_are_valid():
    decks = sorted(pathlib.Path("benchmarks/bakeoffs/decks").glob("*.afb.json"))
    assert len(decks) >= 7
    for p in decks:
        AntennaDocument.from_dict(json.loads(p.read_text()))
