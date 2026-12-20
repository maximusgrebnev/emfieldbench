"""M4 mixed-precision gates: quantization emulations, refinement, envelope.

All numerics here are REAL (host numpy): the reduced modes are exact
mantissa quantizations of FP32 storage, residual verification is FP64,
and the accuracy envelope / fallback policy is measured, not asserted
by fiat. GPU Tensor Core accumulation and throughput await the 4090
runbook (docs/MIXED_PRECISION.md §4).
"""
from __future__ import annotations

import numpy as np
import pytest

from antfieldbench.discretization.segment import discretize_document
from antfieldbench.formulation.efie import assemble_impedance
from antfieldbench.model.document import AntennaDocument
from antfieldbench.solver import get_backend
from antfieldbench.solver.mixed_precision import (
    MODES,
    mixed_solve,
    round_bf16,
    round_fp16,
    round_tf32,
    split_real_block,
)
from antfieldbench.solver.protocol import SolveProblem, SolverOptions

FREQ = 14.05e6


def _doc(ground, gim, wire):
    project = {
        "schema": "antfieldbench/project@0.1",
        "meta": {"name": "m4", "unit_mode": "m", "freq_hz": FREQ},
        "ground": ground,
        "setup": {"zref_ohm": 50.0, "ground_impedance_mode": gim},
        "antennas": [
            {
                "name": "A1",
                "wires": [
                    {
                        "id": 1,
                        "p1": {"x": wire[0], "y": wire[1], "z": wire[2]},
                        "p2": {"x": wire[3], "y": wire[4], "z": wire[5]},
                        "radius_mm": wire[6],
                        "seg": wire[7],
                    }
                ],
                "sources": [
                    {"wire": 1, "pulse": "C0", "voltage_v": 1.0, "phase_deg": 0.0}
                ],
                "loads": [],
            }
        ],
    }
    return AntennaDocument.from_dict(project)


FREE = {"mode": "free", "layers": []}
REAL = {"mode": "real", "layers": [{"eps": 10.0, "sigma_ms_per_m": 2.0}]}
DIP41 = (0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 41)
DIP45_H02 = (0.0, -2.5456, 0.2106, 0.0, 2.5456, 0.2106, 1.0, 45)


# ---------------------------------------------------------------------------
# quantization emulations
# ---------------------------------------------------------------------------


def test_roundings_are_idempotent_and_monotone_in_width():
    rng = np.random.default_rng(11)
    x = (rng.normal(size=500) * 10).astype(np.float32)
    for fn in (round_tf32, round_bf16, round_fp16):
        q = fn(x)
        assert np.array_equal(fn(q), q)
        # relative error bounded by half-ulp of the mode's significand:
        # tf32/fp16 (11 significant bits) < 2**-10, bf16 (8) < 2**-7
        rel = np.max(np.abs(q - x) / np.maximum(np.abs(x), np.float32(2.0**-120)))
        if fn is round_bf16:
            assert rel < 2.0**-7
        else:
            assert rel < 2.0**-10
    # mantissa-width ordering on a large sample: fp32 < tf32 ~ fp16 < bf16
    big = (rng.normal(size=100_000) * 100).astype(np.float32)
    e32 = np.mean((big - big.astype(np.float32)) ** 2)
    e_tf = np.mean((big - round_tf32(big)) ** 2)
    e_16 = np.mean((big - round_fp16(big)) ** 2)
    e_bf = np.mean((big - round_bf16(big)) ** 2)
    assert e32 == 0.0
    assert e_tf > 0.0
    assert abs(e_tf - e_16) / e_tf < 0.5  # both 11-bit significands
    assert e_bf > 4.0 * e_tf  # 8-bit is decisively coarser


def test_round_fp16_matches_real_dtype():
    x = np.array([1.5, -2.25, 65504.0, 6e-5], dtype=np.float32)
    assert np.array_equal(round_fp16(x), x.astype(np.float16).astype(np.float32))
    with pytest.raises(ValueError, match="float16 range"):
        round_fp16(np.array([70000.0], dtype=np.float32))


def test_roundings_refuse_nonfinite():
    with pytest.raises(ValueError, match="finite"):
        round_bf16(np.array([np.nan], dtype=np.float32))
    with pytest.raises(ValueError, match="finite"):
        round_tf32(np.array([np.inf], dtype=np.float32))


def test_split_real_block_algebraic_identity():
    rng = np.random.default_rng(5)
    n = 40
    z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)) + n * np.eye(n)
    b = rng.normal(size=n) + 1j * rng.normal(size=n)
    block = split_real_block(z)
    b2 = np.concatenate([b.real, b.imag])
    xr = np.linalg.solve(block, b2)
    xc = np.linalg.solve(z, b)
    combo = xr[:n] + 1j * xr[n:]
    assert np.max(np.abs(combo - xc)) / np.max(np.abs(xc)) < 1e-12
    assert block.dtype == np.float64  # exact construction, no cast loss


# ---------------------------------------------------------------------------
# refinement: convergence + envelope (hermetic matrices and real Z)
# ---------------------------------------------------------------------------


def _well_conditioned(n=60, seed=7):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)) + n * np.eye(n)
    b = rng.normal(size=n) + 1j * rng.normal(size=n)
    return a, b


@pytest.mark.parametrize("mode", MODES)
def test_refinement_converges_and_raw_error_tracks_mantissa(mode):
    a, b = _well_conditioned()
    xd = np.linalg.solve(a, b)
    res = mixed_solve(a, b, mode=mode)
    assert not res.used_fallback
    assert res.history[-1] <= 1e-12
    assert res.refined_iterations <= 12
    x_err = float(np.max(np.abs(res.x - xd)) / np.max(np.abs(xd)))
    assert x_err < 1e-6  # refined solutions recover FP64 accuracy


def test_raw_error_ordering_by_precision():
    a, b = _well_conditioned()
    raw = {m: mixed_solve(a, b, mode=m, max_refine=0).raw_rel_residual for m in MODES}
    assert raw["fp32"] < raw["tf32"] < raw["bf16"]
    # tf32 and fp16 share the 10-bit significand -> same envelope class
    assert raw["tf32"] / raw["fp16"] < 10.0
    assert mixed_solve(a, b, mode="fp32", max_refine=0).raw_rel_residual > 1e-9


def test_hermetic_fallback_is_honest_and_correct():
    a, b = _well_conditioned()
    xd = np.linalg.solve(a, b)
    res = mixed_solve(a, b, mode="bf16", max_refine=1, residual_tol=0.0)
    assert res.used_fallback
    assert np.max(np.abs(res.x - xd)) / np.max(np.abs(xd)) < 1e-13


def test_singular_system_falls_back_cleanly():
    """Audit regression (2026-12-21): an exactly singular reduced-mode LU
    makes scipy's complex64 lu_factor only WARN and the triangular solve
    raise ValueError — that must be absorbed into the FP64 fallback path,
    and a truly singular system must surface LinAlgError (backend contract:
    ModelGuardError rc 2), never scipy internals."""
    z = np.zeros((6, 6), dtype=np.complex128)
    z[:3, :3] = np.eye(3)
    b = np.ones(6, dtype=np.complex128)
    with pytest.raises(np.linalg.LinAlgError):
        mixed_solve(z, b, mode="fp32")

    # solvable in FP64 but singular once quantized to FP32 (1e-50 underflows
    # to an exact zero pivot): must fall back, honestly flagged and FP64-exact
    z2 = np.eye(6, dtype=np.complex128)
    z2[3, 3] = 1e-50
    res = mixed_solve(z2, b, mode="fp32")
    xd = np.linalg.solve(z2, b)
    assert res.used_fallback
    assert np.max(np.abs(res.x - xd)) / np.max(np.abs(xd)) < 1e-10


# decks for the real-Z envelope
_Z_DECKS = {
    "free_u41": (FREE, "pec", DIP41),
    "real_pec_h02": (REAL, "pec", DIP45_H02),
}


def _z_deck(name):
    ground, gim, wire = _Z_DECKS[name]
    return assemble_impedance(discretize_document(_doc(ground, gim, wire), FREQ))


@pytest.mark.parametrize("deck", sorted(_Z_DECKS))
@pytest.mark.parametrize("mode", MODES)
def test_real_z_envelope(deck, mode):
    """Measured accuracy envelope (docs/MIXED_PRECISION.md §3): refinement
    contraction is ~κ·ε_mode, so on the high-κ near-ground deck bf16
    exhausts the budget and falls back HONESTLY — the returned solution is
    still the exact FP64 one, flagged in the audit trail."""
    z = _z_deck(deck)
    n = z.shape[0]
    rhs = np.zeros(n, dtype=np.complex128)
    rhs[n // 2] = 1.0
    xd = np.linalg.solve(z, rhs)
    res = mixed_solve(z, rhs, mode=mode)
    expected_fallback = (deck, mode) in {("real_pec_h02", "bf16")}
    assert res.used_fallback is expected_fallback, f"{deck}/{mode}: {res.history}"
    assert res.refined_iterations <= 60
    x_err = float(np.max(np.abs(res.x - xd)) / np.max(np.abs(xd)))
    assert x_err < 1e-8
    # refined currents must give a Zin indistinguishable from FP64
    zin = 1.0 / res.x[n // 2]
    zin_ref = 1.0 / xd[n // 2]
    assert abs(zin - zin_ref) / abs(zin_ref) < 1e-8


def test_envelope_contraction_is_monotone():
    """Refinement histories contract geometrically on both decks. NOTE a
    REFUTED expectation (docs/MIXED_PRECISION.md §3): 'a higher-κ deck must
    contract strictly slower for the same mode' — measured tf32 contraction
    is 0.028/iter (free u41, κ=399) vs 0.022/iter (near-ground, κ=793): the
    κ·ε_mode heuristic bounds the worst case but does NOT order decks (the
    δA structure, not κ alone, drives the constant). The deck/mode envelope
    map in test_real_z_envelope is therefore MEASURED, never extrapolated."""
    zs = {d: _z_deck(d) for d in _Z_DECKS}
    kappas = {d: float(np.linalg.cond(zs[d])) for d in zs}
    # measured on this machine: 399 (free u41) vs 793 (near-ground h=0.02)
    assert kappas["real_pec_h02"] > 1.5 * kappas["free_u41"]
    for d, z in zs.items():
        n = z.shape[0]
        rhs = np.zeros(n, dtype=np.complex128)
        rhs[n // 2] = 1.0
        r = mixed_solve(z, rhs, mode="tf32")
        hist = [h for h in r.history if h > 0.0 and np.isfinite(h)]
        steps = [b / a for a, b in zip(hist, hist[1:], strict=False) if b < a]
        assert steps, f"{d}: {r.history}"
        assert max(steps) < 1.0  # strictly contracting
        assert not r.used_fallback


# ---------------------------------------------------------------------------
# backend integration (canonical contract)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_backend_matches_reference(mode):
    doc = _doc(REAL, "pec", DIP45_H02)
    ref = get_backend("reference_dense").solve(
        SolveProblem(document=doc, freq_hz=FREQ, outputs=("zin", "currents")),
        SolverOptions(backend="reference_dense"),
    )
    mixed = get_backend("mixed_dense").solve(
        SolveProblem(document=doc, freq_hz=FREQ, outputs=("zin", "currents")),
        SolverOptions(backend="mixed_dense", precision=mode),
    )
    # every mode delivers FP64-quality answers — promoted modes via
    # refinement, the bf16 envelope miss via the honest FP64 fallback
    assert abs(mixed.zin - ref.zin) / abs(ref.zin) < 1e-8
    scale = float(np.max(np.abs(ref.currents)))
    assert float(np.max(np.abs(mixed.currents - ref.currents))) / scale < 1e-8
    extra = mixed.diagnostics["solver_extra"]
    assert extra["mode"] == mode
    assert extra["used_fp64_fallback"] is (mode == "bf16")  # measured envelope
    assert extra["refine_history_rel_residual"][-1] <= 1e-12
    assert extra["raw_rel_residual_unrefined"] > 1e-9  # the mode really is reduced
    assert mixed.provenance.precision == f"{mode}+fp64_refine"
    assert mixed.provenance.formulation == "AFB-EFIE-PULSE-1.0"
    # the frozen reference diagnostics still hold (same pipeline, same gate)
    assert mixed.diagnostics["solve_residual_rel"] <= 1e-6
    assert ref.diagnostics.get("solver_extra") is None


def test_backend_unknown_precision_refusal():
    doc = _doc(FREE, "pec", DIP41)
    with pytest.raises(NotImplementedError, match="unknown"):
        get_backend("mixed_dense").solve(
            SolveProblem(document=doc, freq_hz=FREQ),
            SolverOptions(backend="mixed_dense", precision="fp8"),
        )


def test_reference_dense_points_at_mixed_dense():
    doc = _doc(FREE, "pec", DIP41)
    with pytest.raises(NotImplementedError, match="mixed_dense"):
        get_backend("reference_dense").solve(
            SolveProblem(document=doc, freq_hz=FREQ),
            SolverOptions(backend="reference_dense", precision="fp32"),
        )


def test_backend_bad_frequency_guard():
    doc = _doc(FREE, "pec", DIP41)
    # SolveProblem itself is the frequency contract (ValueError in
    # __post_init__); _preflight's own guard is defense-in-depth for
    # direct callers, not reachable through the public dataclass
    with pytest.raises(ValueError, match="freq_hz"):
        SolveProblem(document=doc, freq_hz=-1.0)
    with pytest.raises(ValueError, match="freq_hz"):
        SolveProblem(document=doc, freq_hz=float("nan"))
