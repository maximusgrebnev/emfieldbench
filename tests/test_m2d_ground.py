"""M2d-A real-ground validation suite — reflection-coefficient fields.

Oracle policy (M2d-A, frozen): the moment-level algebra is cross-checked
against momwire v0.108.0 (MIT) with the oracle formulas INLINED here
(hermetic — momwire is not an AFB dependency; every inline block cites its
source file/line). Engine-level comparison against momwire is sanity-only
(no tight gate): the two engines differ ~3% in Zin at N=41 from pre-existing
kernel/basis discretization (docs/M1_VALIDATION.md).

Geometry (the frozen M2d-A validation problem): horizontal center-fed dipole
L = 20 m at z = 10 m, 41 segments, a = 2 mm, 14.05 MHz, average soil
(eps_r = 13, sigma = 5 mS/m) — the same problem as the moment-level oracle
cross-check (docs/M1_VALIDATION.md) and bench-008.

Measured gates (m2d_xcheck_out.txt, 2026-12-20), each with margin:
  eps_tilde vs momwire literal-EPS0 : |diff| 4.482e-10   -> gate < 1e-9
    (oracle-constant floor: momwire hardcodes EPS0 = 8.854_187_817e-12,
     AFB derives EPS0 = 1/(MU0*C0*C0); rel ~7e-11 in eps0 — not an AFB defect)
  rho_v / rho_h vs _image_coeffs    : 7.4e-12 / 5.1e-12  -> gate < 1e-10
  p_hat == phi_hat, v_hat == -theta : 2.2e-16 / 1.1e-16  -> gate < 1e-14
  composition F_theta/F_phi         : rel 2.908e-12      -> gate < 1e-10
    r-hat part of the full-vector diff == rho_v*(n_img.r_hat)*r_hat
    to 1.371e-18; residual after removing the r-hat part 8.023e-14
    (the oracle-constant floor 7.4e-12 in rho_v times the image-moment
     scale — AFB's dyad and momwire's v/h composition see slightly
     different rhos) -> gate < 1e-12
  phi-mode weights == coeffs        : 0.0 all 4 modes    -> exact equality
  free limit (eps~=1) far field     : rel 1.000e-15      -> gate < 1e-14
    (NOT bitwise: 1-sin^2 vs cos^2 rounding leaves rho ~ 1e-17)
  free limit near field             : bitwise 0.0 on common-valid mask
  PEC limit (eps=1e16)              : currents/Zin bitwise; pattern rel
    4.520e-07 / 4.821e-08 (1%-of-peak nulls masked) -> gate < 1e-5;
    p_rad ratio 0.999999986 -> gate > 1 - 1e-6; near E 1.334e-07 /
    H 1.708e-08 -> gate < 1e-5
  real mode                         : Z == perfect BITWISE (M2d-A semantic:
    Z always uses the PEC image); p_rad_combined None; balance honestly
    > 0 (measured 2.593e-01 at N=41: PEC-image Zin excludes ground loss)
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from antfieldbench.constants import EPS0
from antfieldbench.discretization.segment import discretize_document
from antfieldbench.fields.farfield import (
    _directions,
    _segment_pattern,
    _spherical_bases,
    compute_far_field,
    pattern_vector,
)
from antfieldbench.fields.nearfield import compute_near_field
from antfieldbench.fields.pec_image import pec_image_segments
from antfieldbench.formulation.ground import (
    PHI_MODES,
    eps_tilde,
    far_field_specular_weights,
    field_dyad_apply,
    fresnel_rho,
    ground_medium,
    phi_mode_coeffs,
    phi_term_weights,
)
from antfieldbench.model.document import AntennaDocument
from antfieldbench.solver import get_backend
from antfieldbench.solver.protocol import SolveProblem, SolverOptions

FREQ = 14.05e6
BACKEND = get_backend("reference_dense")

# average soil (the PyNEC/momwire golden medium)
EPS_R = 13.0
SIGMA_MS = 5.0
SIGMA_S = SIGMA_MS * 1e-3

REAL = {"mode": "real", "layers": [{"eps": EPS_R, "sigma_ms_per_m": SIGMA_MS}]}
REAL_INF = {"mode": "real", "layers": [{"eps": 1e16, "sigma_ms_per_m": 0.0}]}
REAL_FREE = {"mode": "real", "layers": [{"eps": 1.0, "sigma_ms_per_m": 0.0}]}
PERFECT = {"mode": "perfect"}
FREE = {"mode": "free"}

# near-field probe points (the cross-check set; last one is below ground)
PTS = np.array(
    [
        [0.0, 0.0, 15.0],
        [0.0, 5.0, 2.0],
        [30.0, 0.0, 1.0],
        [0.0, 0.0, 0.5],
        [0.0, 0.0, -1.0],
    ]
)


def _doc(ground: dict, impedance: str = "pec") -> AntennaDocument:
    """Elevated horizontal dipole — clear of the ground plane (the M2d-A
    reflection-coefficient validity window)."""
    return AntennaDocument.from_dict(
        {
            "schema": "antfieldbench/project@0.1",
            "meta": {"name": "m2d_ground", "unit_mode": "m", "freq_hz": FREQ},
            "ground": ground,
            "setup": {"zref_ohm": 50.0, "ground_impedance_mode": impedance},
            "antennas": [
                {
                    "name": "dipole",
                    "wires": [
                        {
                            "id": 1,
                            "p1": {"x": -10.0, "y": 0.0, "z": 10.0},
                            "p2": {"x": 10.0, "y": 0.0, "z": 10.0},
                            "radius_mm": 2.0,
                            "seg": 41,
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


def _grid():
    """The cross-check direction grid: zenith 5..85 deg (strictly above the
    horizon; zenith 90 is 0/0-singular at eps~=1), azimuth 0..345 deg."""
    zen = np.arange(5.0, 86.0, 5.0)
    az = np.arange(0.0, 360.0, 15.0)
    zz, aa = np.meshgrid(zen, az, indexing="ij")
    zen_g, az_g = zz.ravel(), aa.ravel()
    rh = _directions(zen_g, az_g)
    th_hat, ph_hat = _spherical_bases(rh)
    return zen_g, az_g, rh, th_hat, ph_hat


# --------------------------------------------------------------- momwire oracles
# momwire v0.108.0 (MIT), _far_readout.py — inlined verbatim for the hermetic
# cross-check (momwire is NOT an AFB dependency; no import, no runtime link).

#: momwire hardcodes EPS0 as a literal (_far_readout.py line 43) instead of
#: deriving it from MU0/C0 — the ~7e-11 relative offset is the oracle-constant
#: floor documented in NUMERICAL_CONVENTIONS.md §11, not an AFB defect.
MW_EPS0 = 8.854_187_817e-12


def _mw_eps_complex(eps_r: float, sigma: float, freq_hz: float) -> complex:
    """momwire _far_readout._eps_complex (v0.108.0, lines ~120-127)."""
    omega = 2.0 * math.pi * freq_hz
    return eps_r - 1j * sigma / (omega * MW_EPS0)


def _mw_image_coeffs(eps_r, sigma, freq_hz, rx, ry, rz):
    """momwire _far_readout._image_coeffs (v0.108.0) — returns (rho_h, rho_v)
    (swapped vs AFB's fresnel_rho; these multiply the geometric image)."""
    eps_c = _mw_eps_complex(eps_r, sigma, freq_hz)
    q = np.sqrt(eps_c - rx * rx - ry * ry)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rz - q) / (rz + q), (eps_c * rz - q) / (eps_c * rz + q)


def test_eps_tilde_matches_momwire_literal():
    """eps_tilde vs momwire's literal-EPS0 expression: the residual is the
    oracle-constant floor (|diff| 4.482e-10 measured), NOT an AFB defect —
    AFB's EPS0 = 1/(MU0*C0*C0) is the derived SI value."""
    eps_t = eps_tilde(EPS_R, SIGMA_S, 2.0 * math.pi * FREQ, EPS0)
    eps_mw = _mw_eps_complex(EPS_R, SIGMA_S, FREQ)
    assert abs(eps_t - eps_mw) < 1e-9


def test_fresnel_rho_matches_momwire_image_coeffs():
    """rho_v/rho_h vs momwire _image_coeffs on the cross-check grid:
    measured 7.4e-12 / 5.1e-12 (the sqrt argument spelling differs:
    eps~ - sin^2 vs eps~ - rx^2 - ry^2)."""
    _, _, rh, _, _ = _grid()
    eps_t = eps_tilde(EPS_R, SIGMA_S, 2.0 * math.pi * FREQ, EPS0)
    rho_v, rho_h = fresnel_rho(eps_t, rh[:, 2])
    mw_rho_h, mw_rho_v = _mw_image_coeffs(EPS_R, SIGMA_S, FREQ, rh[:, 0], rh[:, 1], rh[:, 2])
    assert float(np.max(np.abs(rho_v - mw_rho_v))) < 1e-10
    assert float(np.max(np.abs(rho_h - mw_rho_h))) < 1e-10
    # PEC-limit behavior of the branch (documented, §4)
    eps_inf = eps_tilde(1e16, 0.0, 2.0 * math.pi * FREQ, EPS0)
    rv_inf, rh_inf = fresnel_rho(eps_inf, np.array([0.5, math.cos(math.radians(85.0))]))
    assert np.all(rv_inf > 0.999) and np.all(rh_inf < -0.999)


def test_basis_identities_p_hat_and_v_hat():
    """The far-field specular bases: p_hat == phi_hat and v_hat == -theta_hat
    (momwire's h_hat/v_hat spelling), measured 2.2e-16 / 1.1e-16."""
    zen_g, az_g, rh, th_hat, ph_hat = _grid()
    cos_t = np.cos(np.radians(zen_g))
    cos_p = np.cos(np.radians(az_g))
    sin_p = np.sin(np.radians(az_g))
    sin_t = np.sin(np.radians(zen_g))
    v_mw = np.stack([-cos_p * cos_t, -sin_p * cos_t, sin_t], axis=-1)
    eps_t = eps_tilde(EPS_R, SIGMA_S, 2.0 * math.pi * FREQ, EPS0)
    _rho_v, _rho_h, p_hat = far_field_specular_weights(rh, eps_t)
    assert float(np.max(np.abs(p_hat - ph_hat))) < 1e-14
    assert float(np.max(np.abs(v_mw + th_hat))) < 1e-14


def test_composition_matches_momwire_far_moments():
    """The frozen composition gate: AFB's field dyad D = rho_v(I - p p^T) -
    rho_h p p^T applied to the PEC image moment must reproduce momwire's
    v/h composition of _far_moments (_far_readout.py v0.108.0, lines
    587-595: m_refl = rho_v (m.v) v - rho_h (m.h) h), because p_hat || phi_hat
    and v_hat = -theta_hat. Measured: F_theta/F_phi rel 2.908e-12, and the
    r-hat part of the full-vector difference is EXACTLY rho_v*(n_img.r_hat)
    *r_hat (1.371e-18); the residual after removing that part (8.023e-14) is
    the oracle-constant floor in rho_v times the image-moment scale."""
    doc = _doc(REAL)
    sol = _solve(doc)
    model = discretize_document(doc, FREQ)
    eps_t, _gz = ground_medium(model)
    currents = sol.currents
    zen_g, az_g, rh, th_hat, ph_hat = _grid()
    k = model.k

    img = pec_image_segments(model, currents)
    n_dir = _segment_pattern(
        model.los, model.his, model.tangents, model.lengths, currents, rh, k
    )
    n_img = _segment_pattern(
        img.los, img.his, img.tangents, img.lengths, img.amplitudes, rh, k
    )

    # AFB path: direction-only specular weights + the field dyad
    rho_v, rho_h, p_hat = far_field_specular_weights(rh, eps_t)
    n_afb = n_dir + field_dyad_apply(n_img, rho_v, rho_h, p_hat)

    # momwire path (inlined, _far_readout.py v0.108.0 lines 587-595)
    cos_t = np.cos(np.radians(zen_g))
    cos_p = np.cos(np.radians(az_g))
    sin_p = np.sin(np.radians(az_g))
    sin_t = np.sin(np.radians(zen_g))
    v_hat = np.stack([-cos_p * cos_t, -sin_p * cos_t, sin_t], axis=-1)
    mw_rho_h, mw_rho_v = _mw_image_coeffs(EPS_R, SIGMA_S, FREQ, rh[:, 0], rh[:, 1], rh[:, 2])
    m_img_h = np.sum(n_img * ph_hat, axis=-1)
    m_img_v = np.sum(n_img * v_hat, axis=-1)
    m_refl = (mw_rho_v * m_img_v)[..., None] * v_hat - (mw_rho_h * m_img_h)[..., None] * ph_hat
    n_mw = n_dir + m_refl

    # physical readout: theta/phi projections (prefactor common, cancels)
    f_afb_t = np.sum(n_afb * th_hat, axis=1)
    f_afb_p = np.sum(n_afb * ph_hat, axis=1)
    f_mw_t = np.sum(n_mw * th_hat, axis=1)
    f_mw_p = np.sum(n_mw * ph_hat, axis=1)
    scale = max(float(np.max(np.abs(f_afb_t))), float(np.max(np.abs(f_afb_p))))
    d_t = float(np.max(np.abs(f_afb_t - f_mw_t)))
    d_p = float(np.max(np.abs(f_afb_p - f_mw_p)))
    assert max(d_t, d_p) / scale < 1e-10  # measured 2.908e-12

    # the full-vector difference must be purely along r_hat:
    # d = rho_v * (n_img . r_hat) * r_hat  (r-hat part measured 1.371e-18)
    delta = n_afb - n_mw
    dr = np.sum(delta * rh, axis=1)
    pred = rho_v * np.sum(n_img * rh, axis=1)
    assert float(np.max(np.abs(dr - pred))) < 1e-15
    # residual after removing the r-hat part: the two compositions see
    # slightly different rhos (oracle-constant floor 7.4e-12/5.1e-12 in the
    # sqrt spelling) times the image-moment scale — measured 8.023e-14
    assert float(np.max(np.abs(delta - dr[:, None] * rh))) < 1e-12


def test_phi_mode_weights_bit_exact():
    """phi_term_weights(mode, ...) == phi_mode_coeffs composition, BIT-EXACT
    for all four frozen modes (measured 0.0 — the tests may assert equality;
    'normal' is the frozen M2d-A default)."""
    eps_t = eps_tilde(EPS_R, SIGMA_S, 2.0 * math.pi * FREQ, EPS0)
    rng = np.random.default_rng(20261220)
    rv = rng.uniform(-1.0, 1.0, size=37) + 1j * rng.uniform(-1.0, 1.0, size=37)
    for mode in PHI_MODES:
        w1 = phi_term_weights(mode, eps_t, rv)
        c0, c1 = phi_mode_coeffs(mode, eps_t)
        w2 = c0 + c1 * rv
        # "image"/"normal" return the scalar weight (rho_v ignored); broadcast
        # to the array shape — the VALUES are bit-identical (measured 0.0)
        w1 = np.broadcast_to(np.asarray(w1), np.shape(w2))
        assert np.array_equal(w1, w2), f"phi mode {mode!r} weights not bit-exact"


# ------------------------------------------------------------- ground semantics


def test_real_ground_z_and_currents_identical_to_perfect():
    """M2d-A semantic (frozen): the impedance matrix ALWAYS uses the perfect-
    ground (PEC) image — real ground enters the FIELDS only, through the
    Fresnel coefficients. Currents and Zin must be bitwise identical to
    'perfect' mode (engine-level confirmation, m2d_engine_out.txt [A])."""
    sol_real = _solve(_doc(REAL))
    sol_perf = _solve(_doc(PERFECT))
    assert np.array_equal(sol_real.currents, sol_perf.currents)
    assert sol_real.zin == sol_perf.zin
    # eps~=1 real ground keeps the PEC image too (NOT free space)
    sol_rfree = _solve(_doc(REAL_FREE))
    assert np.array_equal(sol_rfree.currents, sol_perf.currents)


def test_ground_medium_single_source_of_truth():
    """ground_medium is the single place both field modules read the medium:
    eps~ from the model's ground_eps_r / ground_sigma_s_per_m (S/m, schema
    mS/m converted once in discretization), plane at z = 0."""
    model = discretize_document(_doc(REAL), FREQ)
    eps_t, ground_z = ground_medium(model)
    assert eps_t == eps_tilde(EPS_R, SIGMA_S, model.omega, EPS0)
    assert ground_z == 0.0
    with pytest.raises(ValueError, match="real"):
        ground_medium(discretize_document(_doc(FREE), FREQ))


def test_real_ground_refusal_contact():
    """Ground contact (wire END in the plane) is outside the M2d-A
    reflection-coefficient validity window: honest refusal, never a silent
    approximation (measured contact numbers in NUMERICAL_CONVENTIONS.md §11;
    the Sommerfeld compose mode that handles contact is M2d-B)."""
    raw = _doc(FREE).to_dict()
    raw["ground"] = {"mode": "real", "layers": [{"eps": EPS_R, "sigma_ms_per_m": SIGMA_MS}]}
    raw["antennas"][0]["wires"][0]["p1"] = {"x": 0.0, "y": 0.0, "z": 0.0}
    raw["antennas"][0]["wires"][0]["p2"] = {"x": 0.0, "y": 0.0, "z": 5.334386}
    with pytest.raises(NotImplementedError, match="touches the ground plane"):
        discretize_document(AntennaDocument.from_dict(raw), FREQ)


def test_real_ground_refusal_multilayer():
    """Single homogeneous half-space only at M2d-A (layers[0]); layer
    stacking lands after M2d-B."""
    raw = _doc(FREE).to_dict()
    raw["ground"] = {
        "mode": "real",
        "layers": [
            {"eps": 13.0, "sigma_ms_per_m": 5.0},
            {"eps": 5.0, "sigma_ms_per_m": 1.0},
        ],
    }
    with pytest.raises(NotImplementedError, match="multi-layer"):
        discretize_document(AntennaDocument.from_dict(raw), FREQ)


def test_real_ground_refusal_unserved_impedance():
    """ground_impedance_mode outside the served set is refused at the
    discretization guard (since M2d-B the schema admits 'pec' AND
    'sommerfeld'; mutate post-construction to reach the guard)."""
    doc = _doc(REAL)
    doc.setup.ground_impedance_mode = "norton"
    with pytest.raises(NotImplementedError, match="ground_impedance_mode"):
        discretize_document(doc, FREQ)


# ------------------------------------------------------------------ limit gates


def test_free_limit_far_field():
    """real(eps~=1, sigma=0) vs free space, same currents into both pattern
    builders: relative 1.000e-15 measured — NOT bitwise, because 1-sin^2 vs
    cos^2 rounding leaves rho ~ 1e-17 at eps~=1 (documented; gate rel < 1e-14,
    never array_equal). Zenith 90 excluded: 0/0-singular at eps~=1."""
    _, _, rh, _, _ = _grid()
    sol = _solve(_doc(REAL))  # currents are just the vector input
    currents = sol.currents
    pf = pattern_vector(discretize_document(_doc(FREE), FREQ), currents, rh)
    pr = pattern_vector(discretize_document(_doc(REAL_FREE), FREQ), currents, rh)
    scale = float(np.max(np.abs(pf)))
    assert float(np.max(np.abs(pf - pr))) / scale < 1e-14


def test_free_limit_near_field_bitwise():
    """Near field at eps~=1: BITWISE identical to free space on the common
    valid mask (measured diff exactly 0.0 — the near-field path's rho enters
    only through the charge weight, whose eps~=1 value is exactly 0 here),
    and the below-ground point is zero-filled + masked invalid (shielding
    semantics; free mode keeps it valid)."""
    sol = _solve(_doc(REAL))
    currents = sol.currents
    nf_free = compute_near_field(
        discretize_document(_doc(FREE), FREQ), currents, sol.provenance, points=PTS
    )
    nf_rfree = compute_near_field(
        discretize_document(_doc(REAL_FREE), FREQ), currents, sol.provenance, points=PTS
    )
    common = nf_free.valid & nf_rfree.valid
    assert np.array_equal(nf_free.e_xyz[common], nf_rfree.e_xyz[common])
    assert np.array_equal(nf_free.h_xyz[common], nf_rfree.h_xyz[common])
    # the below-ground point (z = -1): free valid, real-free invalid+zeroed
    assert nf_free.valid.tolist() == [True] * 5
    assert nf_rfree.valid.tolist() == [True, True, True, True, False]
    assert not nf_rfree.e_xyz[4].any() and not nf_rfree.h_xyz[4].any()
    assert nf_rfree.extras["n_samples_below_ground_zeroed"] == 1


def test_pec_limit():
    """real(eps=1e16) reduces to 'perfect': currents/Zin bitwise (same PEC Z
    path); pattern rel 4.5e-07/4.8e-08 with 1%-of-peak nulls masked (gate
    1e-5 — rho_v(1e16) is 1-2e-7 off +1, not 1); p_rad ratio 0.999999986
    (gate > 1-1e-6); near E/H rel 1.3e-07/1.7e-08."""
    sol_i = _solve(_doc(REAL_INF))
    sol_p = _solve(_doc(PERFECT))
    assert np.array_equal(sol_i.currents, sol_p.currents)
    assert sol_i.zin == sol_p.zin

    model_i = discretize_document(_doc(REAL_INF), FREQ)
    model_p = discretize_document(_doc(PERFECT), FREQ)
    _, _, rh, _, _ = _grid()
    fi = pattern_vector(model_i, sol_i.currents, rh)
    fp = pattern_vector(model_p, sol_p.currents, rh)

    def _rel_dev(a, b):
        scale = float(np.max(np.abs(b)))
        keep = np.abs(b) > 0.01 * scale
        assert keep.any()
        return float(np.max(np.abs(a[keep] - b[keep]) / np.abs(b[keep])))

    assert _rel_dev(fi, fp) < 1e-5  # measured 4.520e-07 / 4.821e-08 per component

    ff_i = compute_far_field(
        model_i, sol_i.currents, sol_i.provenance,
        zin=sol_i.zin, feed_segment=int(model_i.feeds[0].segment),
    )
    ff_p = compute_far_field(
        model_p, sol_p.currents, sol_p.provenance,
        zin=sol_p.zin, feed_segment=int(model_p.feeds[0].segment),
    )
    ratio = ff_i.extras["p_rad_w"] / ff_p.extras["p_rad_w"]
    assert ratio > 1.0 - 1e-6  # measured 0.999999986390
    assert ff_i.extras["p_rad_combined_w"] is None  # never fabricated for real
    assert ff_p.extras["p_rad_combined_w"] is not None

    nf_i = compute_near_field(model_i, sol_i.currents, sol_i.provenance, points=PTS)
    nf_p = compute_near_field(model_p, sol_p.currents, sol_p.provenance, points=PTS)
    assert _rel_dev(nf_i.e_xyz, nf_p.e_xyz) < 1e-5  # measured 1.334e-07
    assert _rel_dev(nf_i.h_xyz, nf_p.h_xyz) < 1e-5  # measured 1.708e-08


# ------------------------------------------------------------------ real engine


def test_real_mode_farfield_honesty_and_provenance():
    """Real-ground far field: upper-hemisphere validity only (full-sphere
    grid, lower hemisphere computed-but-invalid: 1368/2664 on the 5-deg
    grid), ground provenance in extras, p_rad_combined None, and
    power_balance_rel HONESTLY > 0 — the PEC-image Zin excludes ground
    absorption (measured 2.593e-01 at N=41; gate > 0.05, never ~0)."""
    doc = _doc(REAL)
    sol = _solve(doc)
    model = discretize_document(doc, FREQ)
    ff = compute_far_field(
        model, sol.currents, sol.provenance,
        zin=sol.zin, feed_segment=int(model.feeds[0].segment),
    )
    ex = ff.extras
    assert ex["ground_mode"] == "real"
    assert ex["ground_eps_r"] == EPS_R
    assert ex["ground_sigma_s_per_m"] == pytest.approx(SIGMA_S)
    assert ex["ground_z"] == 0.0
    assert ex["p_rad_combined_w"] is None
    assert ex["p_rad_w"] > 0.0
    assert 0.05 < ex["power_balance_rel"] < 1.0
    assert ex["max_gain_dbi"] is not None and math.isfinite(ex["max_gain_dbi"])
    # 5-deg grid: zenith 0..180 inclusive step 5 (37) x azimuth 0..355 step 5
    # (72); valid = zenith <= 90 => the 19 zenith rows 0..90 inclusive
    # (both endpoints — not "half": 19 of 37 rows)
    assert ff.n_samples == 37 * 72
    assert ex["gain_valid_samples"] == int(ff.valid.sum()) == 19 * 72


def test_real_mode_nearfield_phi_mode_provenance():
    """The frozen M2d-A Phi-term weight mode is 'normal' (scalar
    (sqrt(eps~)-1)/(sqrt(eps~)+1); PyNEC golden measurements in
    NUMERICAL_CONVENTIONS.md §4) and is reported in the near-field extras."""
    doc = _doc(REAL)
    sol = _solve(doc)
    model = discretize_document(doc, FREQ)
    nf = compute_near_field(model, sol.currents, sol.provenance, points=PTS)
    assert nf.extras["ground_phi_mode"] == "normal"
    # the probe set's last point (z = -1) is below the plane: invalid + zeroed
    assert nf.valid[:4].all() and not nf.valid[4]
    assert nf.extras["n_samples_below_ground_zeroed"] == 1
