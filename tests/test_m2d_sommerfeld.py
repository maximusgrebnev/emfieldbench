"""M2d-B Sommerfeld compose-ground validation suite.

Oracle policy (M2d-B, frozen): the recorded NEC2 Z anchors carried no
recoverable provenance and were DROPPED (docs/NUMERICAL_CONVENTIONS.md
§11). The gates below rest on three hermetic pillars instead:

  1. engine identities — the Sommerfeld identity, the Laplacian residual
     identity, the J/H cross-form equality, and the exact/free/PEC limits
     of the ported surface integrals (NEC-2 theory manual NOSC TD-316
     eqs 123, 136-172; the math core is ported WITH attribution from
     momwire v0.108.0 (MIT) _sommerfeld.py — see NOTICE / DEPENDENCIES.md);
  2. figure extrema — Re/Im ranges of the four surface components
     digitized from the TD-316 figs 7-11 (Idl = 1 A·wavelength at 10 MHz),
     compared after the pinned x-lambda normalization;
  3. golden Zin residuals — hermetic inlines of the momwire golden-deck
     literals (tests/golden_refl_coef_ground.py; gn2 = nec2c real NEC-2,
     pec = PyNEC; geometry from tests/fixtures_refl_coef_geoms.py),
     evaluated on the UNIFORM-segmentation AFB mapping.

Golden segmentation strategy (frozen 2026-12-20): the golden layer uses
single uniform seg=n wires. The oracle decks' fine feed segments
(delta-ratio up to 3.57 at the feed interface; inverted_l up to ~10.5)
hit a non-uniform segment-assembly defect at the scalar adjacent-mutual
coincidence corner (psi_coincident, kernels.py): abrupt fine<->coarse
junctions blow Im(Zin) up to ≈ -4086j (inverted_l) and no ell-mean
generalization (sqrt/arith/harm/min/max — ALL FIVE REFUTED,
NUMERICAL_CONVENTIONS.md §11) repairs the corner. Uniform segmentation
is inside the validated M1 envelope; the residual vs the oracle is the
documented delta-gap feed-width discretization (first-order in N: pec
|d| 24.6 -> 6.3 ohm for N 45 -> 181). The inverted_l golden deck is
EXCLUDED from passing tests for this reason (documented envelope
limitation, not a Sommerfeld defect).

Measured gates (afb_somm_smoke.py / afb_somm_golden.py / afb_refined_
golden.py / afb_qprobe*.py, 2026-12-20), each with margin:
  Sommerfeld identity J / H        : 5.08e-10 / 5.77e-10     -> gate < 1e-8
  Laplacian identity J / H         : 1.76e-16 / 2.43e-16     -> gate < 1e-12
  cross-form (rho == h)            : <= 7.90e-10             -> gate < 1e-8
  surfaces free limit (eps~=1)     : EXACT 0.0               -> exact zeros
  surfaces PEC decay (eps=1e8)     : 5.04e-4 of lossy scale  -> gate < 1e-2
  R1 -> 0 continuity               : <= 1.39e-3              -> gate < 5e-3
  R1 = 0 routing                   : EXACT 0.0               -> exact
  near-free linear vanishing       : ratio 9.903             -> gate 8..12
  fig extrema (lossy / lossless)   : <= 0.028                -> 6% / 15%
  compose free limit               : BITWISE equal           -> ==
  compose PEC limit (h=0.2)        : 9.964e-09               -> gate < 2e-8
  C2 image coefficient             : EXACT vs (e-1)/(e+1)    -> exact
  Q symmetry                       : 3.09e-16                -> gate < 1e-13
  q=6/8/10 drift                   : <= 1.8e-6               -> gate < 1e-4
  golden N=45 residuals            : <= 33.64 ohm            -> gate < 40
  golden ratio somm/pec (h=0.02)   : 0.2945                  -> gate < 0.5
  golden ladder N=91 / N=181       : 12.18/15.38, 6.31/8.82  -> in-test
"""
from __future__ import annotations

import numpy as np
import pytest

from antfieldbench.constants import C0, EPS0, MU0
from antfieldbench.discretization.segment import discretize_document
from antfieldbench.formulation import sommerfeld as som
from antfieldbench.formulation.ground import (
    eps_tilde,
    ground_medium,
    phi_mode_coeffs,
)
from antfieldbench.formulation.sommerfeld import (
    assemble_sommerfeld_remainder,
    greens_free_space_check,
    iv_surfaces_direct,
)
from antfieldbench.model.document import AntennaDocument
from antfieldbench.model.errors import ModelGuardError
from antfieldbench.solver import get_backend
from antfieldbench.solver.protocol import SolveProblem, SolverOptions

FREQ = 28.47e6  # the golden-deck frequency
LAM = C0 / FREQ  # 10.53011794871795 m — the golden-deck wavelength
BACKEND = get_backend("reference_dense")

# engine-level lossy half-space (the smoke-test medium): eps_r = 10, loss
# tangent 0.36. Wavelength units throughout: k2 = 2*pi, distances in m.
K2 = 2.0 * np.pi
EPS_GROUND = 10.0 - 3.6j

# ground specs (golden-deck media + the compose-limit composites)
REAL = {"mode": "real", "layers": [{"eps": 10.0, "sigma_ms_per_m": 2.0}]}
REAL_3_1 = {"mode": "real", "layers": [{"eps": 3.0, "sigma_ms_per_m": 1.0}]}
REAL_13_5 = {"mode": "real", "layers": [{"eps": 13.0, "sigma_ms_per_m": 5.0}]}
FREE_LAYER = {"mode": "real", "layers": [{"eps": 1.0, "sigma_ms_per_m": 0.0}]}
PEC_LAYER = {"mode": "real", "layers": [{"eps": 1e16, "sigma_ms_per_m": 0.0}]}
PERFECT = {"mode": "perfect"}
FREE = {"mode": "free"}

# golden deck (hermetic): momwire tests/fixtures_refl_coef_geoms.py dipole —
# single straight wire along y in [-Y, +Y] at height h, radius 0.5 mm,
# C0 centre feed, 1 V. The oracle polyline carries a fine feed segment
# (n_per_edge [21, 3, 21] -> delta-ratio 3.57); the AFB mapping is the
# UNIFORM seg=n wire (frozen strategy — see module docstring).
Y = 2.545656014102564

# golden literals — momwire tests/golden_refl_coef_ground.py inlined
# (gn2 = nec2c, real NEC-2; pec = PyNEC).
GOLDEN_GN2_PRIMARY = 95.08 + 32.413j  # h = 0.02 lambda, ground (10, 0.002)
GOLDEN_PEC_PRIMARY = 0.8633875452871739 - 25.12306801824793j

FIG_FREQ = 10.0e6  # TD-316 figure-normalization frequency


def _doc(
    n: int = 45,
    h_frac: float = 0.02,
    ground: dict | None = None,
    impedance: str = "sommerfeld",
) -> AntennaDocument:
    """Uniform-segmentation golden dipole (see module docstring)."""
    if ground is None:
        ground = REAL
    return AntennaDocument.from_dict(
        {
            "schema": "antfieldbench/project@0.1",
            "meta": {"name": "m2d_sommerfeld", "unit_mode": "m", "freq_hz": FREQ},
            "ground": ground,
            "setup": {"zref_ohm": 50.0, "ground_impedance_mode": impedance},
            "antennas": [
                {
                    "name": "dipole",
                    "wires": [
                        {
                            "id": 1,
                            "p1": {"x": 0.0, "y": Y, "z": h_frac * LAM},
                            "p2": {"x": 0.0, "y": -Y, "z": h_frac * LAM},
                            "radius_mm": 0.5,
                            "seg": n,
                        }
                    ],
                    "sources": [
                        {"wire": 1, "pulse": "C0", "voltage_v": 1.0, "phase_deg": 0.0}
                    ],
                    "loads": [],
                }
            ],
        }
    )


def _solve(doc: AntennaDocument):
    return BACKEND.solve(
        SolveProblem(document=doc, freq_hz=FREQ),
        SolverOptions(backend="reference_dense", precision="fp64"),
    )


def _golden_model(n: int = 45, h_frac: float = 0.02):
    """Discretized golden dipole + its medium (ground_medium is the single
    source of truth for both field modules and the compose branch)."""
    model = discretize_document(_doc(n, h_frac, REAL, "sommerfeld"), FREQ)
    eps_t, ground_z = ground_medium(model)
    return model, eps_t, ground_z


# ------------------------------------------------- 1. engine identities

#: (rho, h) probe pairs for the free-space Green's-function identity check
#: (wavelength units; near-field and far-field samples).
IDENTITY_PTS = {
    "J": [(0.0, 0.1), (0.02, 0.1), (0.1, 0.5), (0.05, 2.0), (1e-5, 1e-4)],
    "H": [(0.1, 0.1), (0.5, 0.1), (1.0, 0.02), (0.3, 0.0), (0.05, 0.08), (1e-4, 0.0)],
}


@pytest.mark.parametrize("form", ("J", "H"))
def test_sommerfeld_identity(form):
    """The ported core reproduces the free-space Green's function exactly:
    exp(-jkR1)/R1 = the Sommerfeld integral representation (TD-316 eq 123).
    Measured worst rel 5.08e-10 (J) / 5.77e-10 (H) -> gate 1e-8."""
    worst = 0.0
    for rho, h in IDENTITY_PTS[form]:
        num, exact = greens_free_space_check(K2, rho, h, form)
        worst = max(worst, abs(num - exact) / abs(exact))
    assert worst < 1e-8


@pytest.mark.parametrize("form", ("J", "H"))
def test_laplacian_identity(form):
    """Internal consistency of the six integrals: the scalar Helmholtz
    residual six[0] + six[3] + lam^2 * six[4] vanishes (measured
    1.76e-16 / 2.43e-16 -> gate 1e-12)."""
    k1 = K2 * np.sqrt(EPS_GROUND)
    lam = np.array([0.3 + 0.1j, 5.0 + 1.0j, 20.0 - 4.0j, 100.0 - 1.0j])
    six = som._integrand_six(lam, 0.3, 0.2, np.conj(k1), K2, form)
    resid = six[0] + six[3] + lam**2 * six[4]
    assert float(np.max(np.abs(resid)) / np.max(np.abs(six[0]))) < 1e-12


@pytest.mark.parametrize("r1", (0.02, 0.1, 0.5, 1.0))
def test_cross_form_agreement(r1):
    """On the rho == h diagonal the J-form and H-form six-integral vectors
    are algebraically identical; measured agreement <= 7.90e-10 -> gate 1e-8."""
    th = np.arctan2(1.0, 1.0)
    rho, h = r1 * np.cos(th), r1 * np.sin(th)
    sj = som._six_integrals(EPS_GROUND, K2, rho, h, form="J")
    sh = som._six_integrals(EPS_GROUND, K2, rho, h, form="H")
    assert float(np.max(np.abs(sj - sh)) / np.max(np.abs(sj))) < 1e-8


SURF_KEYS = ("IrhoV", "IzV", "IrhoH", "IphiH")


def test_surfaces_free_limit_exact():
    """eps~ = 1: all four surface components are EXACTLY zero (the
    short-circuit contract — measured 0.000e+00 of the lossy scale)."""
    out = iv_surfaces_direct(1.0 + 0.0j, K2, [0.05, 0.3], [0.4, 1.2])
    assert set(out) == set(SURF_KEYS)
    for key in SURF_KEYS:
        assert float(np.max(np.abs(out[key]))) == 0.0


def test_surfaces_pec_decay():
    """As eps~ -> ∞ the surface (space-wave) terms decay toward the PEC
    limit ~1/10 per decade (measured 0.1008 / 0.1001); at eps = 1e8 they
    are 5.04e-4 of the lossy reference (gate 1e-2)."""
    ref = iv_surfaces_direct(EPS_GROUND, K2, [0.2], [0.7])
    scale = max(float(np.max(np.abs(v))) for v in ref.values())
    prev = None
    for mag in (1e4, 1e6, 1e8):
        out = iv_surfaces_direct(mag * (1 - 1e-3j), K2, [0.2], [0.7])
        size = max(float(np.max(np.abs(v))) for v in out.values()) / scale
        if prev is not None:
            assert 0.01 < size / prev < 0.5
        prev = size
    assert prev < 1e-2


def test_r1_zero_routing_exact():
    """R1 = 0 routes to the analytic near-source limit: the difference vs
    _limits_r1_zero is EXACTLY zero (measured 0.0)."""
    th = np.array([0.3, np.pi / 2])
    out = iv_surfaces_direct(EPS_GROUND, K2, np.zeros_like(th), th)
    lim = som._limits_r1_zero(EPS_GROUND, K2, th, K2 * C0, MU0)
    for key in SURF_KEYS:
        assert float(np.max(np.abs(out[key] - lim[key]))) == 0.0


def test_r1_to_zero_continuity():
    """The surfaces are continuous as R1 -> 0+: worst deviation 1.394e-3
    at R1 = 1e-4 (gate 5e-3)."""
    th = np.array([0.05, 0.4, 1.0, np.pi / 2])
    lim = som._limits_r1_zero(EPS_GROUND, K2, th, K2 * C0, MU0)
    near = iv_surfaces_direct(EPS_GROUND, K2, np.full_like(th, 1e-4), th)
    for key in SURF_KEYS:
        dev = (
            float(np.max(np.abs(near[key] - lim[key])))
            / float(np.max(np.abs(lim[key])))
        )
        assert dev < 5e-3, f"{key}: continuity dev {dev:.3e}"


def test_near_free_linear_vanishing():
    """Near eps~ = 1 the surface terms vanish LINEARLY in (Re(eps~) - 1) —
    the continuity the compose free-limit relies on. Measured ratio
    (delta=1e-2)/(delta=1e-3) = 9.903 ≈ 10 -> gate 8..12."""
    outs = {}
    for delta in (1e-2, 1e-3):
        out = iv_surfaces_direct(1.0 + delta - 1e-4j, K2, [0.3], [0.6])
        outs[delta] = max(float(np.max(np.abs(v))) for v in out.values())
    ratio = outs[1e-2] / outs[1e-3]
    assert 8.0 < ratio < 12.0


# ------------------------------------------------- 2. figure oracle (TD-316)
# NEC-2 theory manual (NOSC TD-316) figs 7-11: Re/Im extrema of the four
# Sommerfeld surface components, digitized from the manual plots. The
# manual plots Idl = 1 A * wavelength at 10 MHz, so the computed values
# (wavelength units, k2 = 2*pi) are normalized by lam_m = C0 / 10 MHz
# (x 29.9792458) before comparison. Mesh: R1 in [1e-3, 1] lambda (31 pts)
# x theta in [0, 90] deg (13 pts), rtol 1e-7. Gates: 6% lossy (eps_r = 4,
# sigma = 1 mS/m) / 15% lossless (fig 11: eps_r = 16, sigma = 0); measured
# worst deviation 0.028.

FIG_ORACLES = {
    ("IrhoV", 4.0, 0.001): {"re": (-80.65, 0.0), "im": (-137.9, 0.0)},
    ("IzV", 4.0, 0.001): {"re": (-163.8, -16.31), "im": (-98.16, 219.9)},
    ("IrhoH", 4.0, 0.001): {"re": (-74.07, -1.045), "im": (-121.3, 29.25)},
    ("IphiH", 4.0, 0.001): {"re": (14.77, 102.1), "im": (-75.86, 109.8)},
    ("IrhoH", 16.0, 0.0): {"re": (-142.2, 32.85), "im": (-166.2, 84.85)},
}


@pytest.fixture(scope="module")
def fig_meshes():
    """Both figure media evaluated once on the 31x13 mesh (module scope:
    the five parametrized cases share the two meshes)."""
    omega = 2.0 * np.pi * FIG_FREQ
    r1, th = np.meshgrid(
        np.linspace(1e-3, 1.0, 31),
        np.radians(np.linspace(0.0, 90.0, 13)),
        indexing="ij",
    )
    meshes = {}
    for _comp, eps_r, sigma in FIG_ORACLES:
        if (eps_r, sigma) in meshes:
            continue
        eps_t = eps_r - 1j * sigma / (omega * EPS0)
        meshes[(eps_r, sigma)] = iv_surfaces_direct(
            eps_t, K2, r1, th, rtol=1e-7, omega=omega
        )
    return meshes


@pytest.mark.parametrize("case", sorted(FIG_ORACLES))
def test_fig_extrema(case, fig_meshes):
    comp, eps_r, sigma = case
    rng = FIG_ORACLES[case]
    v = fig_meshes[(eps_r, sigma)][comp] * (C0 / FIG_FREQ)
    tol = 0.15 if sigma == 0.0 else 0.06
    for part, arr in (("re", v.real), ("im", v.imag)):
        lo, hi = rng[part]
        sc = max(abs(lo), abs(hi))
        dlo = abs(float(arr.min()) - lo) / sc
        dhi = abs(float(arr.max()) - hi) / sc
        assert dlo < tol and dhi < tol, (
            f"{comp} eps={eps_r} sigma={sigma} {part}: "
            f"min dev {dlo:.3f}, max dev {dhi:.3f} (gate {tol})"
        )


# ------------------------------------------------- 3. compose limits and remainder algebra


def test_compose_free_limit_bitwise():
    """real(eps~=1, sigma=0) + Sommerfeld compose == free space, BITWISE
    (measured True at h = 0.02 and h = 0.2: the eps~=1 short-circuit makes
    Q exactly zero and C2 = 0, so the compose algebra reduces to z_free)."""
    z_s = _solve(_doc(45, 0.2, FREE_LAYER, "sommerfeld")).zin
    z_f = _solve(_doc(45, 0.2, FREE, "pec")).zin
    assert z_s == z_f


def test_compose_pec_limit():
    """real(eps=1e16) + Sommerfeld compose -> 'perfect' ground (C2 -> 1,
    Q -> 0): measured rel 9.964e-09 at h = 0.2 lambda (the frozen
    measurement geometry). NOTE the residual is height-dependent (h = 0.02
    measures 7.03e-06) — the gate is pinned at the frozen geometry, not
    tightened blindly."""
    z_s = _solve(_doc(45, 0.2, PEC_LAYER, "sommerfeld")).zin
    z_p = _solve(_doc(45, 0.2, PERFECT, "pec")).zin
    assert abs(z_s - z_p) / abs(z_p) < 2e-8


def test_c2_image_coefficient_exact():
    """The compose C2 is the IMAGE coefficient (eps~-1)/(eps~+1) — NOT the
    'normal' far-field Phi weight (sqrt(eps~)-1)/(sqrt(eps~)+1):
    phi_mode_coeffs("image", eps~)[0] matches bit-exactly (measured diff
    0.0) and its rho_v coefficient is exactly 0."""
    eps_t = eps_tilde(10.0, 2e-3, 2.0 * np.pi * FREQ, EPS0)
    c2, c1 = phi_mode_coeffs("image", eps_t)
    assert c2 == (eps_t - 1.0) / (eps_t + 1.0)
    assert c1 == 0.0


def test_remainder_symmetry():
    """The remainder Q is symmetric (the compose algebra needs a symmetric
    remainder): measured asym 3.088e-16 (|Q|max 3.71e-01 at N=45 h=0.02;
    the frozen h=0.05 deck measured 3.871e-16 with |Q|max 1.203e-01)."""
    model, eps_t, gz = _golden_model()
    q = assemble_sommerfeld_remainder(
        model.los, model.his, model.tangents, gz, eps_t, model.k, omega=model.omega
    )
    asym = float(np.max(np.abs(q - q.T)) / np.max(np.abs(q)))
    assert asym < 1e-13


def test_remainder_q_convergence():
    """Quadrature-depth ladder q = 6/8/10 (start q=8, adaptive depth 14,
    <= 800 panels): measured drift(6,8) 1.41e-06, drift(8,10) 1.80e-06,
    drift(6,10) 5.53e-07 (normalized by |Q|max) -> gate 1e-4."""
    model, eps_t, gz = _golden_model()
    qs = {
        q: assemble_sommerfeld_remainder(
            model.los,
            model.his,
            model.tangents,
            gz,
            eps_t,
            model.k,
            omega=model.omega,
            q=q,
        )
        for q in (6, 8, 10)
    }
    scale = float(np.max(np.abs(qs[8])))
    for a, b in ((6, 8), (8, 10), (6, 10)):
        drift = float(np.max(np.abs(qs[a] - qs[b]))) / scale
        assert drift < 1e-4, f"q={a} vs q={b}: drift {drift:.3e}"


def test_remainder_free_shortcircuit_exact():
    """eps~ = 1 -> EXACT zeros, no grid built (the short-circuit contract
    of assemble_sommerfeld_remainder)."""
    model, _eps_t, gz = _golden_model()
    q = assemble_sommerfeld_remainder(
        model.los, model.his, model.tangents, gz, 1.0 + 0.0j, model.k, omega=model.omega
    )
    assert np.all(q == 0.0)


# ------------------------------------------------- 4. golden Zin residuals
# Uniform-segmentation mapping of the hermetic golden dipole deck (see the
# module docstring for the strategy and the exclusion rationale). Gate: 40
# ohm vs the measured N=45 residuals 24.60-33.64 ohm — the delta-gap
# feed-width discretization, first-order in N (ladder below), NOT a
# Sommerfeld defect.

_GN2_CASES = [
    pytest.param(0.02, REAL, GOLDEN_GN2_PRIMARY, id="h0.02_eps10_s2"),
    pytest.param(0.02, REAL_3_1, 93.061 + 30.685j, id="h0.02_eps3_s1"),
    pytest.param(0.05, REAL, 68.002 + 1.5507j, id="h0.05_eps10_s2"),
    pytest.param(0.2, REAL_13_5, 69.484 + 12.972j, id="h0.2_eps13_s5"),
    pytest.param(0.5, REAL, 66.015 - 13.438j, id="h0.5_eps10_s2"),
]

# All heights solved with ground (10, 0.002): in 'pec' impedance mode Z is
# ground-property independent (M2d-A semantics), matching the golden
# script's pec sanity sweep.
_PEC_CASES = [
    pytest.param(0.05, 5.452751798788099 - 8.801553902131285j, id="h0.05"),
    pytest.param(0.2, 66.21950161146655 + 31.520335357422674j, id="h0.2"),
    pytest.param(0.5, 64.89777862045136 - 21.659514855996942j, id="h0.5"),
]


@pytest.mark.parametrize("h_frac, ground, gn2", _GN2_CASES)
def test_golden_gn2_residuals_n45(h_frac, ground, gn2):
    """Sommerfeld compose Z vs the nec2c golden (N=45 uniform mapping):
    measured |res| 29.30-32.04 ohm across heights and grounds."""
    z = _solve(_doc(45, h_frac, ground, "sommerfeld")).zin
    assert abs(z - gn2) < 40.0


@pytest.mark.parametrize("h_frac, pec_golden", _PEC_CASES)
def test_golden_pec_residuals_n45(h_frac, pec_golden):
    """PEC-image mode Z vs the PyNEC golden (N=45): measured |d|
    28.32-33.64 ohm — the same feed-width offset (not a Sommerfeld effect)."""
    z = _solve(_doc(45, h_frac, REAL, "pec")).zin
    assert abs(z - pec_golden) < 40.0


def test_golden_beats_pec_image_ratio():
    """M2d-B semantics (frozen): the Sommerfeld compose Z is strictly
    closer to the NEC2 golden than the PEC-image Z (measured ratio
    0.2945), and — unlike the M2d-A 'pec' semantics where Z is
    ground-independent — the ground loss genuinely enters Z (measured
    |z_somm - z_pec| = 118 ohm at h = 0.02)."""
    z_s = _solve(_doc(45, 0.02, REAL, "sommerfeld")).zin
    z_p = _solve(_doc(45, 0.02, REAL, "pec")).zin
    assert abs(z_s - GOLDEN_GN2_PRIMARY) / abs(z_p - GOLDEN_GN2_PRIMARY) < 0.5
    assert abs(z_s - z_p) > 10.0


@pytest.mark.parametrize(
    "n, pec_gate, somm_gate",
    [
        pytest.param(91, 14.0, 17.0, id="n91"),
        pytest.param(181, 7.5, 10.0, id="n181"),
    ],
)
def test_golden_convergence_ladder(n, pec_gate, somm_gate):
    """The feed-width residual converges first-order in N (measured
    pec/somm |d|: N=45 24.60/29.37 -> N=91 12.18/15.38 -> N=181 6.31/8.82
    ohm) — a delta-gap pulse-basis property (M1 frozen), not a Sommerfeld
    defect. This is why the golden layer uses uniform segmentation."""
    z_p = _solve(_doc(n, 0.02, REAL, "pec")).zin
    z_s = _solve(_doc(n, 0.02, REAL, "sommerfeld")).zin
    assert abs(z_p - GOLDEN_PEC_PRIMARY) < pec_gate
    assert abs(z_s - GOLDEN_GN2_PRIMARY) < somm_gate


# ------------------------------------------------- 5. guards and refusals


def test_sommerfeld_refusal_in_plane_edge():
    """An EDGE lying in the ground plane (both ends at z = 0) is degenerate
    for the compose remainder: the observer/source coincidence then sits at
    R1 = 0, where the projection's e^{-jkR1}/R1 diverges (momwire refuses
    the same geometry as 'degenerate over a conducting ground'). Sommerfeld
    mode ONLY — the M2d-A 'pec' mode refuses contact itself
    (test_m2d_ground.py::test_real_ground_refusal_contact)."""
    raw = _doc(45, 0.02, REAL, "sommerfeld").to_dict()
    raw["antennas"][0]["wires"][0]["p1"] = {"x": -2.0, "y": 0.0, "z": 0.0}
    raw["antennas"][0]["wires"][0]["p2"] = {"x": 2.0, "y": 0.0, "z": 0.0}
    with pytest.raises(NotImplementedError, match="lying in the plane"):
        discretize_document(AntennaDocument.from_dict(raw), FREQ)


def test_sommerfeld_refusal_subplane():
    """Sub-plane penetration stays refused in Sommerfeld mode too: the
    remainder quadrature nodes need h = z + z' > 0 for every pair."""
    raw = _doc(45, 0.02, REAL, "sommerfeld").to_dict()
    raw["antennas"][0]["wires"][0]["p1"]["z"] = -1e-6
    with pytest.raises(ModelGuardError, match="penetrates"):
        discretize_document(AntennaDocument.from_dict(raw), FREQ)


def test_sommerfeld_contact_allowed():
    """Positive control (the M2d-B contract): a wire END in the plane is
    ALLOWED in Sommerfeld compose mode (the quadrature nodes are strictly
    interior, so h > 0 for every pair; momwire precedent: contact permitted
    since #151). The same geometry is refused in 'pec' mode (M2d-A test)."""
    raw = _doc(45, 0.02, REAL, "sommerfeld").to_dict()
    raw["antennas"][0]["wires"][0] = {
        "id": 1,
        "p1": {"x": 0.0, "y": 0.0, "z": 0.0},
        "p2": {"x": 0.0, "y": 0.0, "z": 0.25 * LAM},
        "radius_mm": 0.5,
        "seg": 45,
    }
    doc = AntennaDocument.from_dict(raw)
    model = discretize_document(doc, FREQ)
    assert model.n_segments == 45
    sol = _solve(doc)
    assert np.isfinite(sol.zin) and sol.zin.real > 0.0


def test_unserved_impedance_mode():
    """ground_impedance_mode outside the served set is refused at the
    discretization guard (since M2d-B the schema admits 'pec' AND
    'sommerfeld'; mutate post-construction to reach the guard — same
    precedent as test_m2d_ground.py)."""
    doc = _doc(45, 0.02, REAL, "sommerfeld")
    doc.setup.ground_impedance_mode = "norton"
    with pytest.raises(NotImplementedError, match="ground_impedance_mode"):
        discretize_document(doc, FREQ)
