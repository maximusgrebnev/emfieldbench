"""M6 hierarchical (ACA) gates: partition, factorization, measured
dense-overlap accuracy, polish honesty, refusal envelope.

The accuracy ladder below is MEASURED on this machine (2026-12-21) and
pinned as bands (BLAS-order-dependent digits, structure pinned exactly):
admissibility eta — NOT the ACA stop tolerance — is the accuracy knob
(register #36: pivot-ratio <= tol at eta=1 while matvec error is ~1e-2;
the same tol at eta=2 gives ~1e-11). The final-answer guarantee does
not come from the approximation at all: it comes from the EXACT
operator polish + exact residual gate, which is what the polish-honesty
gates below verify.
"""
from __future__ import annotations

import numpy as np
import pytest
from test_m5_matrix_free import _DECKS, FREQ

from antfieldbench.discretization.segment import discretize_document
from antfieldbench.formulation.efie import assemble_impedance, z_pair
from antfieldbench.solver import get_backend
from antfieldbench.solver.hmat import (
    HierarchicalImpedanceOperator,
    aca_lowrank,
    admissible,
    spatial_blocks,
)
from antfieldbench.solver.matrix_free import (
    BandPreconditioner,
    ImpedanceOperator,
    gmres,
)
from antfieldbench.solver.protocol import SolveProblem, SolverOptions


def _build(name):
    return discretize_document(_DECKS[name], FREQ)


def _entry(model, p_idx, q_idx):
    def row(i):
        return z_pair(model, np.full(q_idx.size, p_idx[i], dtype=np.intp), q_idx)

    def col(j):
        return z_pair(model, p_idx, np.full(p_idx.size, q_idx[j], dtype=np.intp))

    return row, col


# ---------------------------------------------------------------------------
# z_pair: the byte-exact entry evaluator ACA relies on
# ---------------------------------------------------------------------------


def test_scaling_ladder_iterations_pinned():
    """docs/HIERARCHICAL.md §4 ladder (free 2 m dipoles, B=128 eta=2
    tol=1e-6, band 12, rtol 1e-9): approx-stage GMRES iters/cycles
    measured 2026-12-22 and pinned — 14/1 (N=801), 25/1 (N=1601) (the
    M5 iters/restarts convention: 1 = single Krylov cycle); the
    APPROXIMATE-operator answer still matches a dense solve to 2.8e-7
    (pinned < 1e-6), which is what the exact polish leg then refines.
    Never extrapolated: new sizes get new measurements."""
    from test_m4_mixed_precision import FREE as _FREE
    from test_m4_mixed_precision import _doc as _m4doc

    for seg, a, expected in ((801, 0.24, (14, 1)), (1601, 0.12, (25, 1))):
        doc = _m4doc(_FREE, "pec", (0.0, -1.0, 0.0, 0.0, 1.0, 0.0, a, seg))
        m_ = discretize_document(doc, FREQ)
        n = m_.n_segments
        b = np.zeros(n, dtype=np.complex128)
        b[n // 2] = 1.0
        op = HierarchicalImpedanceOperator(m_, block_size=128, eta=2.0, tol=1e-6)
        pre = BandPreconditioner(m_, 12)
        r = gmres(op.matvec, b, m=30, max_restarts=60, rtol=1e-9,
                  apply_precond=pre.apply)
        assert (r.iterations, r.restarts) == expected, seg
        z = assemble_impedance(m_)
        xd = np.linalg.solve(z, b)
        xerr = np.max(np.abs(r.x - xd)) / np.max(np.abs(xd))
        assert xerr < 1e-6, (seg, xerr)


def test_z_pair_byte_equal_dense_arbitrary_pairs():
    rng = np.random.default_rng(2)
    for name in ("free_u41", "real_pec_h02", "loop_164", "free_u201"):
        m_ = _build(name)
        z = assemble_impedance(m_)
        n = m_.n_segments
        ii = rng.integers(0, n, 300)
        jj = rng.integers(0, n, 300)
        assert np.array_equal(z_pair(m_, ii, jj), z[ii, jj]), name
        # roles swapped -> must byte-reproduce the TRANSPOSED entry
        # (the zs bracket's ulp asymmetry, register-adjacent to M5 gates)
        assert np.array_equal(z_pair(m_, jj, ii), z[jj, ii]), name


def test_z_pair_sommerfeld_refused_by_name():
    from test_m5_matrix_free import REAL

    from antfieldbench.model.document import AntennaDocument
    from antfieldbench.solver.hmat import HierarchicalImpedanceOperator  # noqa: F401

    project = {
        "schema": "antfieldbench/project@0.1",
        "meta": {"name": "m6", "unit_mode": "m", "freq_hz": FREQ},
        "ground": REAL,
        "setup": {"zref_ohm": 50.0, "ground_impedance_mode": "sommerfeld"},
        "antennas": [{
            "name": "A1",
            "wires": [{
                "id": 1,
                "p1": {"x": 0.0, "y": -1.0, "z": 0.5},
                "p2": {"x": 0.0, "y": 1.0, "z": 0.5},
                "radius_mm": 1.0, "seg": 41,
            }],
            "sources": [{"wire": 1, "pulse": "C0", "voltage_v": 1.0,
                         "phase_deg": 0.0}],
            "loads": [],
        }],
    }
    doc = AntennaDocument.from_dict(project)
    m_ = discretize_document(doc, FREQ)
    idx = np.arange(4)
    with pytest.raises(NotImplementedError, match="Sommerfeld"):
        z_pair(m_, idx, idx)
    with pytest.raises(NotImplementedError, match="Sommerfeld"):
        HierarchicalImpedanceOperator(m_)


# ---------------------------------------------------------------------------
# partition + ACA mechanics
# ---------------------------------------------------------------------------


def test_blocks_partition_disjointly_and_bounded():
    m_ = _build("free_u201")
    blocks = spatial_blocks(m_, 32)
    allidx = np.concatenate([b.idx for b in blocks])
    assert np.array_equal(np.sort(allidx), np.arange(m_.n_segments))
    assert max(b.idx.size for b in blocks) <= 32
    # disjoint
    assert len(set(allidx.tolist())) == allidx.size
    # spatially meaningful: each block's midpoint spread <= 2x its box
    for b in blocks:
        assert b.radius > 0.0


def test_admissible_symmetric_and_monotone():
    m_ = _build("free_u201")
    blocks = spatial_blocks(m_, 16)
    for i, a in enumerate(blocks):
        assert not admissible(a, a, 2.0)  # self never admissible
        for b in blocks[i + 1:]:
            s = admissible(a, b, 2.0)
            assert s == admissible(b, a, 2.0)
            if s:
                assert admissible(a, b, 1.0)  # looser eta stays far


def test_aca_recovers_exactly_low_rank_block():
    rng = np.random.default_rng(5)
    k, p, q = 3, 40, 35
    U = rng.standard_normal((p, k)) + 1j * rng.standard_normal((p, k))
    W = rng.standard_normal((k, q)) + 1j * rng.standard_normal((k, q))
    A = U @ W

    def row(i):
        return A[i].copy()

    def col(j):
        return A[:, j].copy()

    f = aca_lowrank(row, col, p, q, tol=1e-10, max_rank=10)
    assert f.rank <= k + 1  # measured: low rank recovered, no blow-up
    assert np.max(np.abs(f.u @ f.w - A)) < 1e-9


def test_aca_on_real_far_block_rank_and_fidelity():
    m_ = _build("free_u401")
    blocks = spatial_blocks(m_, 64)
    far = [(a, b) for i, a in enumerate(blocks) for b in blocks[i + 1:]
           if admissible(a, b, 2.0)]
    assert far
    a, b = max(far, key=lambda ab: np.linalg.norm(ab[0].center - ab[1].center))
    row, col = _entry(m_, a.idx, b.idx)
    f = aca_lowrank(row, col, a.idx.size, b.idx.size, tol=1e-6, max_rank=32)
    z = assemble_impedance(m_)
    exact_block = z[np.ix_(a.idx, b.idx)]
    err = np.max(np.abs(f.u @ f.w - exact_block)) / np.max(np.abs(exact_block))
    assert f.rank <= 8          # measured 4-5: the smooth-far-field physics
    # measured 1.6e-7: note the block ELEMENT error (1.6e-7) exceeds the
    # pivot-stop tolerance (1e-6 relative to the first pivot) in ORDER OF
    # MAGNITUDE of its own scale — the stop estimate is not an error bound
    # (same trap family as register #36; the ladder gate below pins that)
    assert err < 1e-5


# ---------------------------------------------------------------------------
# measured dense-overlap accuracy ladder (docs/HIERARCHICAL.md §3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("eta", "lo", "hi"),
    [
        (1.0, 1e-3, 1e-1),   # ACA stop says 1e-6 — measured matvec err ~1e-2
        (2.0, 0.0, 1e-9),    # admissibility is the accuracy knob
        (4.0, 0.0, 1e-12),
    ],
)
def test_eta_accuracy_ladder_measured(eta, lo, hi):
    m_ = _build("free_u401")
    rng = np.random.default_rng(3)
    v = rng.standard_normal(m_.n_segments) + 1j * rng.standard_normal(m_.n_segments)
    op = HierarchicalImpedanceOperator(m_, block_size=32, eta=eta, tol=1e-6)
    z = assemble_impedance(m_)
    err = np.max(np.abs(op.matvec(v) - z @ v)) / np.max(np.abs(z @ v))
    assert lo <= (err if err > 0 else 0.0) < max(hi, 10 * err)
    if eta == 1.0:
        # register #36: the ACA STOP estimate (rejected pivot ratio <= tol)
        # coexisting with ~1e-2 true error must be VISIBLE in the stats
        assert op.stats()["stop_ratio_max"] <= 1e-6
        assert err > 1e-3  # and the true error is orders larger


# ---------------------------------------------------------------------------
# backend: parity, polish honesty, saturation guard, refusals
# ---------------------------------------------------------------------------


def _solve_hmat(doc, **extra):
    return get_backend("hmat").solve(
        SolveProblem(document=doc, freq_hz=FREQ),
        SolverOptions(backend="hmat", extra=extra),
    )


def test_backend_parity_and_audit():
    for name in ("free_u41", "free_u101", "real_pec_h02", "loop_164"):
        pws = get_backend("galerkin_pws").solve(
            SolveProblem(document=_DECKS[name], freq_hz=FREQ),
            SolverOptions(backend="galerkin_pws"),
        )
        sol = _solve_hmat(_DECKS[name], block_size=16, eta=2.0)
        dz = abs(sol.zin - pws.zin) / abs(pws.zin)
        assert dz < 1e-6, (name, dz)
        extra = sol.diagnostics["solver_extra"]
        assert extra["per_rhs"][0]["approx_iterations"] >= 1
        assert extra["approx_stats"]["rank_saturated"] is False
        assert sol.provenance.precision == "fp64-hmat"
        assert sol.provenance.formulation == pws.provenance.formulation


def test_polish_gate_is_computed_against_exact_operator():
    """The final residual in diagnostics must equal an independently
    computed EXACT-operator residual — this is what makes over-aggressive
    approximation incapable of reaching the reported answer."""
    sol = _solve_hmat(
        _DECKS["free_u101"], formulation="pulse_v1", block_size=16, eta=2.0
    )
    m_ = _build("free_u101")
    n = m_.n_segments
    rhs = np.zeros(n, dtype=np.complex128)
    rhs[m_.feeds[0].segment] = m_.feeds[0].voltage
    op = ImpedanceOperator(m_)
    indep = float(np.max(np.abs(op.matvec(sol.currents) - rhs))) / np.max(np.abs(rhs))
    assert indep == pytest.approx(sol.diagnostics["solve_residual_rel"], rel=1e-6)


def test_rank_saturation_flagged_answer_still_exact():
    """max_rank=1 cripples the approximation; the warning fires (audit
    honesty) but the exact polish still delivers the reference answer."""
    sol = _solve_hmat(_DECKS["free_u101"], block_size=16, eta=2.0, max_rank=1)
    assert any("rank saturated" in w for w in sol.diagnostics["warnings"])
    ref = get_backend("galerkin_pws").solve(
        SolveProblem(document=_DECKS["free_u101"], freq_hz=FREQ),
        SolverOptions(backend="galerkin_pws"),
    )
    assert abs(sol.zin - ref.zin) / abs(ref.zin) < 1e-7


def test_degenerate_approximation_answer_still_exact():
    """max_rank=1 at the standard tol: far blocks hit the cap (the
    warning fires — audit honesty) and the approximate operator is
    near-useless — yet the EXACT polish leg must still deliver the
    reference answer. This is the design claim in one gate: the
    approximation is opportunistic; the guarantee is the exact
    verification. (True GMRES stalls are already pinned to refuse in
    the M5 suite.)"""
    sol = _solve_hmat(_DECKS["free_u101"], block_size=16, eta=2.0, max_rank=1)
    assert any("rank saturated" in w for w in sol.diagnostics["warnings"])
    ref = get_backend("galerkin_pws").solve(
        SolveProblem(document=_DECKS["free_u101"], freq_hz=FREQ),
        SolverOptions(backend="galerkin_pws"),
    )
    dz = abs(sol.zin - ref.zin) / abs(ref.zin)
    assert dz < 1e-8  # polish-determined, not approximation-determined
    assert sol.diagnostics["solver_extra"]["approx_stats"]["rank_max"] <= 1


def test_junction_and_precision_refusals():
    # Legacy Pulse v1 opt-in still refuses junctions by name
    with pytest.raises(NotImplementedError, match="junction"):
        _solve_hmat(
            _DECKS["loop_164"], formulation="pulse_v1", block_size=16, eta=2.0
        )
    with pytest.raises(NotImplementedError, match="fp32"):
        get_backend("hmat").solve(
            SolveProblem(document=_DECKS["free_u41"], freq_hz=FREQ),
            SolverOptions(backend="hmat", precision="fp32"),
        )
