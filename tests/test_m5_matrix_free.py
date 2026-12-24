"""M5 matrix-free gates: GMRES core, frozen-kernel band, operator parity,
measured convergence envelope.

The envelope table in docs/MATRIX_FREE.md §3 is MEASURED on this machine
(2026-12-21) and pinned here as exact iteration counts — the same
discipline as the M4 envelope map: measured decks x policy, never
extrapolated. The two GMRES implementation traps (preconditioning
seeding, reorthogonalization) are pinned by explicit regression gates
because both fail SILENTLY (converged-looking residual, wrong answer).
"""
from __future__ import annotations

import numpy as np
import pytest

from antfieldbench.discretization.segment import discretize_document
from antfieldbench.formulation.efie import assemble_impedance, z_band
from antfieldbench.formulation.kernels import psi_mat, psi_pairs
from antfieldbench.model.document import AntennaDocument
from antfieldbench.solver import get_backend
from antfieldbench.solver.matrix_free import BandPreconditioner, ImpedanceOperator, gmres
from antfieldbench.solver.protocol import SolveProblem, SolverOptions

FREQ = 14.05e6

FREE = {"mode": "free", "layers": []}
REAL = {"mode": "real", "layers": [{"eps": 10.0, "sigma_ms_per_m": 2.0}]}


def _doc(ground, gim, wire, loads=None):
    project = {
        "schema": "antfieldbench/project@0.1",
        "meta": {"name": "m5", "unit_mode": "m", "freq_hz": FREQ},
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
                "loads": loads or [],
            }
        ],
    }
    return AntennaDocument.from_dict(project)


def _loop_doc(n: int) -> AntennaDocument:
    """Square loop, C = 0.1 lambda (junction_rows = 4 — junction path)."""
    h = 0.266719
    wires = []
    pts = [(-h, -h), (h, -h), (h, h), (-h, h)]
    for i in range(4):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % 4]
        wires.append({
            "id": i + 1,
            "p1": {"x": x0, "y": y0, "z": 0.0},
            "p2": {"x": x1, "y": y1, "z": 0.0},
            "radius_mm": 1.0,
            "seg": n,
        })
    return AntennaDocument.from_dict({
        "schema": "antfieldbench/project@0.1",
        "meta": {"name": "loop", "unit_mode": "m", "freq_hz": FREQ},
        "ground": FREE,
        "setup": {"zref_ohm": 50.0},
        "antennas": [{
            "name": "loop",
            "wires": wires,
            "sources": [{"wire": 1, "pulse": "C0", "voltage_v": 1.0, "phase_deg": 0.0}],
            "loads": [],
        }],
    })


# deck family for the measured envelope (radius scaled to keep the thin-wire
# guard Δ/a >= 8 satisfied at fine segmentation)
_DECKS = {
    "free_u41": _doc(FREE, "pec", (0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 41)),
    "free_u101": _doc(FREE, "pec", (0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 101)),
    "free_u201": _doc(FREE, "pec", (0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 201)),
    "free_u401": _doc(FREE, "pec", (0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.5, 401)),
    "real_pec_h02": _doc(REAL, "pec", (0.0, -2.5456, 0.2106, 0.0, 2.5456,
                                       0.2106, 1.0, 45)),
    "loop_164": _loop_doc(41),
}


def _solve_mf(doc, **extra):
    return get_backend("matrix_free").solve(
        SolveProblem(document=doc, freq_hz=FREQ),
        SolverOptions(backend="matrix_free", extra=extra),
    )


def _solve_ref(doc):
    return get_backend("reference_dense").solve(
        SolveProblem(document=doc, freq_hz=FREQ), SolverOptions()
    )


# ---------------------------------------------------------------------------
# GMRES core: correctness + the two silent traps
# ---------------------------------------------------------------------------


def test_gmres_matches_lapack_on_random_systems():
    rng = np.random.default_rng(7)
    for _trial in range(12):
        k = int(rng.integers(8, 60))
        A = rng.standard_normal((k, k)) + 1j * rng.standard_normal((k, k))
        A += np.eye(k) * k * 0.5
        b = rng.standard_normal(k) + 1j * rng.standard_normal(k)
        xd = np.linalg.solve(A, b)
        d = np.diag(A)
        for minv in (None, (lambda v, d=d: v / d)):
            r = gmres(lambda v, A=A: A @ v, b, rtol=1e-10, apply_precond=minv)
            assert r.converged
            assert np.max(np.abs(r.x - xd)) / np.max(np.abs(xd)) < 1e-8


def test_gmres_cross_checks_against_scipy():
    from scipy.sparse.linalg import gmres as spgmres

    rng = np.random.default_rng(11)
    A = (rng.standard_normal((60, 60)) + 1j * rng.standard_normal((60, 60))
         + 30 * np.eye(60))
    b = rng.standard_normal(60) + 1j * rng.standard_normal(60)
    x1, info1 = spgmres(A, b, rtol=1e-10, atol=0.0, maxiter=200)
    r2 = gmres(lambda v: A @ v, b, m=60, max_restarts=2, rtol=1e-10)
    assert info1 == 0 and r2.converged
    assert np.max(np.abs(x1 - r2.x)) / np.max(np.abs(x1)) < 1e-8


def test_gmres_zero_rhs_and_stall_flag():
    A = np.eye(5, dtype=np.complex128)
    r0 = gmres(lambda v: A @ v, np.zeros(5, dtype=np.complex128))
    assert r0.converged and r0.iterations == 0
    # impossible tolerance + tiny budget: stall must be a FLAG, never a
    # raise and never a silently-reported iterate
    rng = np.random.default_rng(4)
    M = rng.standard_normal((40, 40)) + 1j * rng.standard_normal((40, 40)) + 40 * np.eye(40)
    b = rng.standard_normal(40) + 1j * rng.standard_normal(40)
    r = gmres(lambda v: M @ v, b, m=6, max_restarts=1, rtol=0.0)
    assert not r.converged
    assert 0.0 <= r.residual_rel < 1.0  # best iterate, honestly reported


def test_right_precond_seeding_pitfall():
    """Register #33 regression. Seeding Arnoldi with M^-1 r0 while running
    the right-preconditioned recursion on A M^-1 produces a DIFFERENT
    (invalid) Krylov problem whose minimized residual converges happily
    while the true error stays ~1. The wrong variant is re-implemented
    here to pin that this failure is silent — which is exactly why the
    production seeding is r0 (Saad Alg. 10.5) and why the envelope table
    below is measured on TRUE residuals."""

    def givens(a, b):
        if b == 0:
            return 1.0, 0.0
        rr = np.hypot(abs(a), abs(b))
        c = abs(a) / rr
        s = (a / abs(a)) * (np.conj(b) / rr) if a != 0 else np.conj(b) / rr
        return c, s

    m_ = discretize_document(_DECKS["free_u201"], FREQ)
    z = assemble_impedance(m_)
    n = z.shape[0]
    b = np.zeros(n, dtype=np.complex128)
    b[n // 2] = 1.0
    xd = np.linalg.solve(z, b)
    pre = BandPreconditioner(m_, 12)

    # the WRONG variant (what an earlier prototype did): v1 = M^-1 r0
    x = np.zeros(n, dtype=np.complex128)
    r = b - z @ x
    r = pre.apply(r)
    beta = np.linalg.norm(r)
    V = np.zeros((n, 15), dtype=np.complex128)
    V[:, 0] = r / beta
    H = np.zeros((15, 14), dtype=np.complex128)
    g = np.zeros(15, dtype=np.complex128)
    g[0] = beta
    for j in range(14):
        w = z @ pre.apply(V[:, j])
        for i in range(j + 1):
            H[i, j] = np.vdot(V[:, i], w)
            w -= H[i, j] * V[:, i]
        H[j + 1, j] = np.linalg.norm(w)
        if H[j + 1, j] < 1e-13 * beta:
            break
        V[:, j + 1] = w / H[j + 1, j]
    y, *_ = np.linalg.lstsq(H[:15, :14], beta * np.eye(15, 1), rcond=None)
    x = x + pre.apply(V[:, :14] @ y.ravel())
    fake_res_ok = np.linalg.norm(b - z @ x) / np.linalg.norm(b)
    true_err = np.max(np.abs(x - xd)) / np.max(np.abs(xd))
    assert fake_res_ok > 0.5 or true_err > 0.5  # never jointly fine

    # the production variant converges truly
    res = gmres(lambda v: z @ v, b, m=30, apply_precond=pre.apply, rtol=1e-9)
    assert res.converged and res.iterations == 7  # measured, pinned
    assert np.max(np.abs(res.x - xd)) / np.max(np.abs(xd)) < 1e-9


def test_reorthogonalization_is_iteration_neutral():
    """Register #34 (negative result about our own debugging claim):
    reorthogonalized Arnoldi is kept as standard insurance (Saad §4.2),
    but the band-preconditioned stalls observed during development were
    NOT caused by loss of orthogonality — a single-pass MGS variant with
    CORRECT seeding converges on the same decks (u201: restart 1).
    The cause was exclusively the seeding pitfall (#33, test above).
    This gate pins both halves: single-pass converges too, and the
    production (reorthogonalized) solver pays nothing for the insurance
    (identical measured iteration count)."""
    m_ = discretize_document(_DECKS["free_u201"], FREQ)
    z = assemble_impedance(m_)
    n = z.shape[0]
    b = np.zeros(n, dtype=np.complex128)
    b[n // 2] = 1.0
    pre = BandPreconditioner(m_, 12)
    nb = float(np.linalg.norm(b))

    # single-pass MGS + CORRECT seeding (r0 raw, x += M^-1 V y): converges
    x = np.zeros(n, dtype=np.complex128)
    converged = False
    for _restart in range(4):
        r = b - z @ x
        if np.linalg.norm(r) / nb < 1e-9:
            converged = True
            break
        beta = float(np.linalg.norm(r))
        V = np.zeros((n, 31), dtype=np.complex128)
        V[:, 0] = r / beta
        H = np.zeros((31, 30), dtype=np.complex128)
        jmax = 30
        for j in range(30):
            w = z @ pre.apply(V[:, j])
            col0 = float(np.linalg.norm(w))
            for i in range(j + 1):
                H[i, j] = np.vdot(V[:, i], w)
                w = w - H[i, j] * V[:, i]
            H[j + 1, j] = float(np.linalg.norm(w))
            if H[j + 1, j] < 1e-11 * col0:
                jmax = j + 1
                break
            V[:, j + 1] = w / H[j + 1, j]
        y = np.linalg.lstsq(H[:jmax + 1, :jmax], beta * np.eye(jmax + 1, 1),
                            rcond=None)[0]
        x = x + pre.apply(V[:, :jmax] @ y.ravel())
    assert converged  # refutes the lost-orthogonality attribution

    prod = gmres(lambda v: z @ v, b, m=30, apply_precond=pre.apply, rtol=1e-9)
    assert prod.converged and prod.iterations == 7  # insurance costs nothing


def test_warm_start_is_measured_noop_on_this_class():
    """M5 warm-start measurement (docs/MATRIX_FREE.md): for this problem family
    band12+GMRES converges in single-digit iterations, so x0 warm-start
    saves at most 1 iteration (measured: 6 -> 5 across a 1% frequency step
    once the inner stop checks ||r||/||b|| < rtol rather than /||r0||).
    Pinned honestly; the gmres(x0=...) hook stays available for harder classes."""
    m_ = discretize_document(_DECKS["free_u101"], FREQ)
    z = assemble_impedance(m_)
    n = z.shape[0]
    b = np.zeros(n, dtype=np.complex128)
    b[n // 2] = 1.0
    pre = BandPreconditioner(m_, 12)
    cold = gmres(lambda v: z @ v, b, m=30, apply_precond=pre.apply, rtol=1e-9)
    assert cold.converged
    m2 = discretize_document(_DECKS["free_u101"], 1.01 * FREQ)
    z2 = assemble_impedance(m2)
    pre2 = BandPreconditioner(m2, 12)
    cold2 = gmres(lambda v: z2 @ v, b, m=30, apply_precond=pre2.apply, rtol=1e-9)
    warm2 = gmres(lambda v: z2 @ v, b, m=30, apply_precond=pre2.apply,
                  rtol=1e-9, x0=cold.x)
    assert cold2.converged and warm2.converged
    assert cold2.iterations == 6 and warm2.iterations == 5  # measured map


# ---------------------------------------------------------------------------
# frozen-kernel band construction: BYTE parity with the dense assembly
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(_DECKS))
def test_z_band_byte_equal_to_dense_diagonals(name):
    doc = _DECKS[name]
    if name == "loop_164":
        pytest.skip("junction deck: band parity is pinned via the reduced path")
    m_ = discretize_document(doc, FREQ)
    z = assemble_impedance(m_)
    n = z.shape[0]
    bw = 12
    ab = z_band(m_, bw)
    for off in range(bw + 1):
        assert np.array_equal(ab[bw - off, off:], np.diagonal(z, offset=off)), (name, off)
    for off in range(1, bw + 1):
        assert np.array_equal(ab[bw + off, : n - off],
                              np.diagonal(z, offset=-off)), (name, -off)


def test_z_band_preserves_ulp_level_asymmetry():
    """The dense Z is only ulp-SYMMETRIC (the zs bracket evaluates
    (a-b-c)+d at (i,j) but (a-c-b)+d at (j,i)) — the band builder
    evaluates BOTH triangles directly and reproduces that bit-for-bit;
    a naive 'mirror the upper triangle' implementation fails this gate."""
    m_ = discretize_document(_DECKS["real_pec_h02"], FREQ)
    z = assemble_impedance(m_)
    assert not np.array_equal(z, z.T)  # ulp-asymmetry is REAL
    ab = z_band(m_, 12)
    n = z.shape[0]
    bad = sum(not np.array_equal(ab[12 + off, : n - off], np.diagonal(z, offset=-off))
              for off in range(1, 13))
    assert bad == 0


def test_z_band_sommerfeld_refused_by_name():
    doc = _doc(REAL, "sommerfeld", (0.0, -1.0, 0.5, 0.0, 1.0, 0.5, 1.0, 41))
    m_ = discretize_document(doc, FREQ)
    with pytest.raises(NotImplementedError, match="Sommerfeld"):
        z_band(m_, 8)


def test_psi_pairs_matches_psi_mat_diagonal():
    rng = np.random.default_rng(5)
    A = rng.standard_normal((30, 3)) * 0.1
    B = A + rng.standard_normal((30, 3)) * 0.05
    B[7] = A[7]  # force a coincidence pair
    La = rng.uniform(0.01, 0.02, 30)
    Lb = rng.uniform(0.01, 0.02, 30)
    aa = rng.uniform(1e-4, 3e-4, 30)
    ab = rng.uniform(1e-4, 3e-4, 30)
    k = 0.412
    full = psi_mat(A, B, La, Lb, aa, ab, k)
    diag = full[np.arange(30), np.arange(30)]
    assert np.array_equal(diag, psi_pairs(A, B, La, Lb, aa, ab, k))


# ---------------------------------------------------------------------------
# operator: matrix-free matvec == dense chain; junction + loads parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tile", (7, 64, None))
def test_operator_matvec_matches_dense_chain(tile):
    loads = [{"kind": "rjx", "wire": 1, "pulse": "C5",
              "params": {"r_ohm": 17.0, "x_ohm": -3.0}}]
    doc = _doc(REAL, "pec", (0.0, -2.5456, 0.2106, 0.0, 2.5456, 0.2106, 1.0, 45),
               loads=loads)
    m_ = discretize_document(doc, FREQ)
    z = assemble_impedance(m_)
    for ld in m_.loads:
        z[ld.segment, ld.segment] += ld.impedance
    op = ImpedanceOperator(m_, tile_rows=tile)
    rng = np.random.default_rng(3)
    v = rng.standard_normal(m_.n_segments) + 1j * rng.standard_normal(m_.n_segments)
    y = op.matvec(v)
    yd = z @ v
    rel = np.max(np.abs(y - yd)) / np.max(np.abs(yd))
    assert rel < 1e-12, (tile, rel)


def test_operator_junction_matvec_matches_reference_reduction():
    doc = _DECKS["loop_164"]
    m_ = discretize_document(doc, FREQ)
    from antfieldbench.operators.junction import constraint_t, junction_constraints

    c = junction_constraints(m_.los, m_.his, m_.wire_of)
    assert c.shape[0] == 4
    t = constraint_t(c)
    z = assemble_impedance(m_)
    z_red = t.conj().T @ z @ t
    op = ImpedanceOperator(m_, tile_rows=32, t_mat=t)
    rng = np.random.default_rng(9)
    v = rng.standard_normal(t.shape[1]) + 1j * rng.standard_normal(t.shape[1])
    rel = np.max(np.abs(op.matvec(v) - z_red @ v)) / np.max(np.abs(z_red @ v))
    assert rel < 1e-12


def test_operator_sommerfeld_refused_by_name():
    doc = _doc(REAL, "sommerfeld", (0.0, -1.0, 0.5, 0.0, 1.0, 0.5, 1.0, 41))
    m_ = discretize_document(doc, FREQ)
    with pytest.raises(NotImplementedError, match="Sommerfeld"):
        ImpedanceOperator(m_)


def test_operator_memory_is_tiled_not_dense():
    """The matrix-free claim made testable: peak workspace is
    O(tile_rows x N), and the operator holds no NxN array."""
    m_ = discretize_document(_DECKS["free_u201"], FREQ)
    op = ImpedanceOperator(m_, tile_rows=32)
    ws = op.peak_workspace_bytes()
    dense = 16 * m_.n_segments * m_.n_segments
    assert ws < dense  # a single 32-row tile must be cheaper than full Z
    assert not any(isinstance(a, np.ndarray) and a.ndim == 2
                   and min(a.shape) > 100 for a in vars(op).values())


# ---------------------------------------------------------------------------
# measured envelope (docs/MATRIX_FREE.md §3): exact iteration maps
# ---------------------------------------------------------------------------

# (deck, precond) -> (iterations, restarts, converged) measured 2026-12-21,
# rtol 1e-9, m=30 — including the two STALLS (unpreconditioned at fine N).
_ENVELOPE = {
    ("free_u41", "band"): (4, 1, True),
    ("free_u101", "band"): (6, 1, True),
    ("free_u201", "band"): (7, 1, True),
    ("free_u401", "band"): (10, 1, True),
    ("real_pec_h02", "band"): (4, 1, True),
    ("loop_164", "band"): (12, 1, True),
    ("free_u41", "none"): (21, 1, True),
    ("free_u201", "none"): (1385, 47, True),
    ("free_u401", "none"): None,  # STALL -> backend refusal (rc 2 class)
}


@pytest.mark.parametrize("key", sorted(_ENVELOPE))
def test_measured_envelope_map(key):
    deck, precond = key
    expected = _ENVELOPE[key]
    doc = _DECKS[deck]
    if expected is None:
        from antfieldbench.model.errors import ModelGuardError

        with pytest.raises(ModelGuardError, match="stalled"):
            _solve_mf(doc, formulation="pulse_v1", precond="none")
        return
    sol = _solve_mf(doc, formulation="pulse_v1", precond=precond)
    per = sol.diagnostics["solver_extra"]["per_rhs"][0]
    assert (per["iterations"], per["restarts"]) == expected[:2], key


def test_backend_parity_with_reference_on_all_decks():
    for name, doc in sorted(_DECKS.items()):
        # Legacy Pulse v1 opt-in path stays exact against reference_dense
        ref = _solve_ref(doc)
        mf_v1 = _solve_mf(doc, formulation="pulse_v1")
        dz = abs(mf_v1.zin - ref.zin) / abs(ref.zin)
        assert dz < 1e-7, (name, dz)
        dc = np.max(np.abs(mf_v1.currents - ref.currents)) / np.max(np.abs(ref.currents))
        assert dc < 1e-6, (name, dc)
        assert mf_v1.diagnostics["formulation"] == ref.diagnostics["formulation"]
        assert mf_v1.provenance.precision == "fp64-iterative"
        assert mf_v1.provenance.model_hash == ref.provenance.model_hash

        # Default PWS v3 path matches galerkin_pws
        pws = get_backend("galerkin_pws").solve(
            SolveProblem(document=doc, freq_hz=FREQ),
            SolverOptions(backend="galerkin_pws"),
        )
        mf_pws = _solve_mf(doc)
        dz_pws = abs(mf_pws.zin - pws.zin) / abs(pws.zin)
        assert dz_pws < 1e-6, (name, dz_pws)
        dc_pws = np.max(np.abs(mf_pws.currents - pws.currents)) / np.max(np.abs(pws.currents))
        assert dc_pws < 1e-5, (name, dc_pws)
        assert mf_pws.diagnostics["formulation"] == pws.diagnostics["formulation"]
        assert mf_pws.provenance.precision == "fp64-iterative"


def test_band_preconditioner_is_strong_jacobi_is_a_noop():
    """Measured conditioning (docs/MATRIX_FREE.md, register #35):
    band12 cuts cond(M^-1 A) ~ 850x on free_u201; Jacobi leaves the
    condition number untouched (cond(Z D^-1) ~ cond(Z)) — that is why
    Jacobi is not offered and 'none' stalls at fine N."""
    m_ = discretize_document(_DECKS["free_u201"], FREQ)
    z = assemble_impedance(m_)
    cond_z = np.linalg.cond(z)
    d = np.diag(z)
    cond_jacobi = np.linalg.cond(z / d[None, :])
    assert 0.5 * cond_z <= cond_jacobi <= 2.0 * cond_z  # measured no-op
    pre = BandPreconditioner(m_, 12)
    eye = np.eye(z.shape[0], dtype=np.complex128)
    cond_band = np.linalg.cond(z @ pre.apply(eye))
    assert cond_band < 10.0  # measured 5.5


def test_precision_and_output_refusals():
    doc = _DECKS["free_u41"]
    with pytest.raises(NotImplementedError, match="fp32"):
        get_backend("matrix_free").solve(
            SolveProblem(document=doc, freq_hz=FREQ),
            SolverOptions(backend="matrix_free", precision="fp32"),
        )
    with pytest.raises(NotImplementedError, match="farfield"):
        get_backend("matrix_free").solve(
            SolveProblem(document=doc, freq_hz=FREQ, outputs=("zin", "farfield")),
            SolverOptions(backend="matrix_free"),
        )
    with pytest.raises(NotImplementedError, match="jacobi"):
        _solve_mf(doc, precond="jacobi")


# ---------------------------------------------------------------------------
# register #37 (self-audit): wall-time honesty
# ---------------------------------------------------------------------------


def test_tiled_matvec_pays_recompute_cost_structurally():
    """Register #37: the M5 docs once claimed matrix_free beat dense LU
    wall time at N=801 — a broken bench artifact, retracted. Pin the
    honest structure with a machine-robust MARGIN (no absolute ms
    thresholds): every tiled matvec RECOMPUTES the O(N^2) kernel entries,
    costing at least 8x a BLAS matvec of the materialized Z (measured
    ~200x at N=401). If a future change caches Z inside the operator to
    win wall time, it breaks the constant-memory contract — and must
    then edit this gate AND register #37 together, which is the point."""
    import time

    m_ = discretize_document(_DECKS["free_u401"], FREQ)
    n = m_.n_segments
    v = np.ones(n, dtype=np.complex128)
    op = ImpedanceOperator(m_, tile_rows=256)
    op.matvec(v)  # warm
    t0 = time.perf_counter()
    for _ in range(3):
        op.matvec(v)
    t_tiled = (time.perf_counter() - t0) / 3
    z = assemble_impedance(m_)
    t0 = time.perf_counter()
    for _ in range(3):
        z @ v
    t_blas = (time.perf_counter() - t0) / 3
    assert t_tiled >= 8.0 * t_blas
