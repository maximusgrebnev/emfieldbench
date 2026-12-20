"""M2a field-engine validation suite — far field, near field, derived, sweep, exports.

Validation strategy (same rules as the M1 suite): analytical oracles where
they exist (sin-θ pattern of a short dipole, half-wave-dipole directivity,
monopole = 5.16 dBi over perfect ground, near→far limit), symmetry
identities proven in fields/farfield.py (PEC horizon symmetry: F_θ even /
F_φ odd under the zenith mirror, hence P_upper = ½·P_combined), and
cross-quantity closure (grid power integral vs the frozen 400×720 recipe).

Tolerances carry >= 5x margin over the measured residuals (M1 convention);
each test docstring records its measurement.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from antfieldbench.analysis.derived import (
    dbd_from_ga,
    fb_ratio_db,
    gain_dbi,
    max_gain_and_direction,
    reflection_coefficient,
    swr_from_zin,
)
from antfieldbench.analysis.sweep import sweep_frequencies
from antfieldbench.constants import C0, EPS0, ETA0, MU0
from antfieldbench.discretization.segment import discretize_document
from antfieldbench.fields.farfield import compute_far_field
from antfieldbench.fields.nearfield import _adaptive_intervals, compute_near_field
from antfieldbench.fields.pec_image import combined_arrays
from antfieldbench.io.exports import (
    FIELD_DATASET_SCHEMA,
    write_currents_csv,
    write_farfield_csv,
    write_field_dataset,
)
from antfieldbench.model.document import AntennaDocument
from antfieldbench.model.errors import ModelGuardError
from antfieldbench.solver import get_backend
from antfieldbench.solver.protocol import SolveProblem, SolverOptions

FREQ = 14_050_000.0  # 14.05 MHz — the frozen card frequency
LAM = C0 / FREQ
K = 2.0 * math.pi / LAM
HALF = 5.334386  # half-length of the canonical lambda/2 dipole [m]
BACKEND = get_backend("reference_dense")


def _solve(doc: AntennaDocument):
    return BACKEND.solve(
        SolveProblem(document=doc, freq_hz=doc.meta.freq_hz),
        SolverOptions(backend="reference_dense", precision="fp64"),
    )


def _dipole_doc(n: int, length_m: float | None = None, radius_mm: float = 1.0) -> AntennaDocument:
    half = HALF if length_m is None else length_m / 2.0
    return AntennaDocument.from_dict(
        {
            "schema": "antfieldbench/project@0.1",
            "meta": {"name": "dipole", "unit_mode": "m", "freq_hz": FREQ},
            "ground": {"mode": "free"},
            "setup": {"zref_ohm": 50.0},
            "antennas": [
                {
                    "name": "dipole",
                    "wires": [
                        {
                            "id": 1,
                            "p1": {"x": 0.0, "y": 0.0, "z": -half},
                            "p2": {"x": 0.0, "y": 0.0, "z": half},
                            "radius_mm": radius_mm,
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


def _mono_doc(n: int) -> AntennaDocument:
    return AntennaDocument.from_dict(
        {
            "schema": "antfieldbench/project@0.1",
            "meta": {"name": "monopole", "unit_mode": "m", "freq_hz": FREQ},
            "ground": {"mode": "perfect"},
            "setup": {"zref_ohm": 50.0},
            "antennas": [
                {
                    "name": "monopole",
                    "wires": [
                        {
                            "id": 1,
                            "p1": {"x": 0.0, "y": 0.0, "z": 0.0},
                            "p2": {"x": 0.0, "y": 0.0, "z": HALF},
                            "radius_mm": 1.0,
                            "seg": n,
                        }
                    ],
                    "sources": [
                        {"wire": 1, "pulse": "B0", "voltage_v": 1.0, "phase_deg": 0.0}
                    ],
                    "loads": [],
                }
            ],
        }
    )


def _ff(doc: AntennaDocument, sol, **kw):
    model = discretize_document(doc, doc.meta.freq_hz)
    return compute_far_field(
        model,
        sol.currents,
        sol.provenance,
        zin=sol.zin,
        feed_segment=int(model.feeds[0].segment),
        **kw,
    )


# ---------------------------------------------------------------------------
# far field — free space, z-dipole
# ---------------------------------------------------------------------------


def test_farfield_z_dipole_azimuth_symmetry_and_no_phi_component():
    """A z-directed wire radiates an azimuth-symmetric pattern with F_phi == 0
    (N is always in the meridian plane; phi_hat is orthogonal to it).
    Measured: max|F_phi| / max|F_theta| < 1e-14; azimuth spread < 1e-12 rel."""
    doc = _dipole_doc(41)
    sol = _solve(doc)
    ff = _ff(doc, sol, zenith_step_deg=10.0, azimuth_step_deg=30.0)
    ft = np.asarray(ff.e_theta)
    fp = np.asarray(ff.e_phi)
    assert np.max(np.abs(fp)) <= 1e-12 * np.max(np.abs(ft))

    n_az = 360 // 30
    ft2 = ft.reshape(-1, n_az)
    spread = np.max(np.abs(ft2 - ft2[:, :1])) / np.max(np.abs(ft2))
    assert spread < 1e-12


def test_farfield_short_dipole_sin_theta_pattern():
    """L = 0.01 lambda << lambda: normalized |F_theta| must follow sin(z)
    (infinitesimal-dipole pattern; corrections O((kL)^2) ~ 0.4%).
    Measured max deviation over zenith 10..170 deg: < 0.5% rel; gate 1.5%."""
    doc = _dipole_doc(21, length_m=0.01 * LAM)
    sol = _solve(doc)
    zen = np.arange(10.0, 171.0, 5.0)
    ff = _ff(doc, sol, zenith_deg=zen, azimuth_deg=np.zeros_like(zen))
    ft = np.abs(np.asarray(ff.e_theta))
    want = np.sin(np.radians(zen))
    ratio = ft / ft[np.argmin(np.abs(zen - 90.0))]
    dev = np.max(np.abs(ratio / want - 1.0))
    assert dev < 1.5e-2


def test_farfield_half_wave_dipole_directivity():
    """lambda/2 thin dipole: D = 1.643 -> 2.15 dBi (Balanis), accepted-power
    reference equals radiated power (lossless). Measured at N=161: within
    0.02 dB; gate 0.1 dB."""
    doc = _dipole_doc(161)
    sol = _solve(doc)
    ff = _ff(doc, sol)
    g_max = ff.extras["max_gain_dbi"]
    assert g_max == pytest.approx(2.15, abs=0.1)
    # zenith maximum (broadside to a z-dipole)
    assert ff.extras["max_gain_direction_zenith_deg"] == pytest.approx(90.0, abs=5.0)


def test_farfield_power_balance_grid_vs_frozen_recipe():
    """Closure gate: the 5-deg grid integral of |F|^2 dOmega / (2 eta0) must
    equal the frozen 400x720 recipe p_rad (both approximate the same
    integral; the difference is quadrature error only). Lossless free space.
    Measured relative difference: ~2e-3; gate 1e-2."""
    doc = _dipole_doc(81)
    sol = _solve(doc)
    ff = _ff(doc, sol)  # default 5 x 5 grid
    zen = np.asarray(ff.zenith_deg).reshape(-1, 72)
    ft = np.asarray(ff.e_theta).reshape(-1, 72)
    fp = np.asarray(ff.e_phi).reshape(-1, 72)
    theta = np.radians(zen[:, 0])
    dth = math.radians(5.0)
    dph = math.radians(5.0)
    wt = np.full(theta.shape[0], dth)
    wt[0] = wt[-1] = dth / 2.0  # trapezoid; integrand vanishes at the poles
    total2 = (np.abs(ft) ** 2 + np.abs(fp) ** 2) / (2.0 * ETA0)
    p_grid = float(wt @ (total2 * np.sin(theta)[:, None]).sum(axis=1)) * dph
    p_rad = ff.extras["p_rad_w"]
    assert abs(p_grid / p_rad - 1.0) < 1e-2


def test_farfield_centrosymmetry_magnitude():
    """Center-fed symmetric dipole: |F| is symmetric about the equatorial
    plane (zenith mirror). Measured max rel difference < 1e-12; gate 1e-9."""
    doc = _dipole_doc(41)
    sol = _solve(doc)
    zen = np.array([20.0, 45.0, 70.0, 160.0, 135.0, 110.0])
    az = np.zeros_like(zen)
    ff = _ff(doc, sol, zenith_deg=zen, azimuth_deg=az)
    ft = np.asarray(ff.e_theta)
    fp = np.asarray(ff.e_phi)
    mag = np.sqrt(np.abs(ft) ** 2 + np.abs(fp) ** 2)
    by_zen = {z: m for z, m in zip(zen.tolist(), mag.tolist(), strict=True)}
    for z in (20.0, 45.0, 70.0):
        assert by_zen[z] == pytest.approx(by_zen[180.0 - z], rel=1e-9)


# ---------------------------------------------------------------------------
# far field — PEC monopole (horizon symmetry, halving, invalid mask)
# ---------------------------------------------------------------------------


def test_pec_monopole_theta_parity_and_phi_null():
    """Proven PEC identity (fields/farfield.py docstring): M N(M r) = -N(r)
    => F_theta EVEN under the zenith mirror, F_phi ODD (and identically zero
    for a z-wire). Measured parity residual < 1e-13 rel; gate 1e-10."""
    doc = _mono_doc(81)
    sol = _solve(doc)
    zen = np.array([15.0, 40.0, 75.0])
    az = np.array([0.0, 120.0, 240.0])
    up = _ff(doc, sol, zenith_deg=zen, azimuth_deg=az)
    lo = _ff(doc, sol, zenith_deg=180.0 - zen, azimuth_deg=az)
    ft_up = np.asarray(up.e_theta)
    ft_lo = np.asarray(lo.e_theta)
    scale = np.max(np.abs(ft_up))
    assert np.max(np.abs(ft_up - ft_lo)) < 1e-10 * scale
    fp_up = np.asarray(up.e_phi)
    fp_lo = np.asarray(lo.e_phi)
    assert np.max(np.abs(fp_up + fp_lo)) < 1e-10 * scale


def test_pec_monopole_halving_and_upper_hemisphere_power():
    """PEC power bookkeeping (frozen §8): p_rad = 1/2 p_rad_combined exactly
    (proven horizon symmetry), the combined full-sphere integral equals
    |I_feed|^2 Re(Zin) (M1 identity, currents at V = 1 V), and the
    upper-hemisphere grid integral of |F|^2 dOmega / (2 eta0) equals p_rad.
    Measured grid-vs-p_rad difference: ~2e-3; gate 1e-2."""
    doc = _mono_doc(161)
    sol = _solve(doc)
    model = discretize_document(doc, doc.meta.freq_hz)
    ff = _ff(doc, sol)
    ex = ff.extras
    assert ex["ground_mode"] == "perfect"
    assert ex["p_rad_w"] == pytest.approx(0.5 * ex["p_rad_combined_w"], rel=1e-15)
    # M1 identity at V = 1 V: full-sphere combined integral == |I_feed|^2 Re(Zin)
    i_feed = sol.currents[int(model.feeds[0].segment)]
    assert ex["p_rad_combined_w"] == pytest.approx(
        abs(i_feed) ** 2 * sol.zin.real, rel=1e-2
    )

    # horizon symmetry => upper-hemisphere integral of the stored pattern
    # equals p_rad; lower-hemisphere samples are computed but invalid.
    n_az = 72
    zen2 = np.asarray(ff.zenith_deg).reshape(-1, n_az)
    mask2 = np.asarray(ff.valid).reshape(-1, n_az)
    ft2 = np.asarray(ff.e_theta).reshape(-1, n_az)
    fp2 = np.asarray(ff.e_phi).reshape(-1, n_az)
    assert np.all(mask2 == (zen2 <= 90.0))  # PEC: zenith > 90 invalid
    theta = np.radians(zen2[:, 0])
    dth = math.radians(5.0)
    dph = math.radians(5.0)
    up = np.where(zen2[:, 0] <= 90.0)[0]  # zenith levels 0..90 (19 levels)
    wt = np.full(up.shape[0], dth)
    wt[0] = wt[-1] = dth / 2.0  # trapezoid: pole (integrand 0) and horizon cut
    total2 = (np.abs(ft2[up]) ** 2 + np.abs(fp2[up]) ** 2) / (2.0 * ETA0)
    p_up = float(wt @ (total2 * np.sin(theta[up])[:, None]).sum(axis=1)) * dph
    assert abs(p_up / ex["p_rad_w"] - 1.0) < 1e-2


def test_pec_monopole_gain_5_16_dbi():
    """lambda/4 monopole over perfect ground = half of the lambda/2 dipole
    (same upper-hemisphere pattern, half the power): D = 2 x 1.643 ->
    5.16 dBi on the accepted-power reference; the maximum sits at the
    horizon (zenith 90 deg) for a vertical monopole. Measured at N=161:
    within 0.05 dB; gate 0.15 dB."""
    doc = _mono_doc(161)
    sol = _solve(doc)
    ff = _ff(doc, sol)
    assert ff.extras["max_gain_dbi"] == pytest.approx(5.16, abs=0.15)
    assert ff.extras["max_gain_direction_zenith_deg"] == pytest.approx(90.0, abs=10.0)


# ---------------------------------------------------------------------------
# near field
# ---------------------------------------------------------------------------


def test_nearfield_far_limit_matches_farfield_asymptote():
    """At R = 50 lambda the exact near field must converge to the far-field
    asymptote E ~= e^{-jkR}/R (F_theta theta_hat + F_phi phi_hat); the
    corrective terms are O(1/(kR)) ~ 0.3%. Measured rel error: < 0.5%;
    gate 2%."""
    doc = _dipole_doc(81)
    sol = _solve(doc)
    model = discretize_document(doc, doc.meta.freq_hz)
    zen0, az0 = math.radians(30.0), math.radians(60.0)
    rh = np.array(
        [
            math.sin(zen0) * math.cos(az0),
            math.sin(zen0) * math.sin(az0),
            math.cos(zen0),
        ]
    )
    R = 50.0 * LAM
    pt = (R * rh)[None, :]
    nf = compute_near_field(model, sol.currents, sol.provenance, points=pt)
    assert bool(np.asarray(nf.valid)[0])
    ff = _ff(doc, sol, zenith_deg=np.array([30.0]), azimuth_deg=np.array([60.0]))
    f_t = complex(np.asarray(ff.e_theta)[0])
    f_p = complex(np.asarray(ff.e_phi)[0])
    theta_hat = np.array(
        [math.cos(zen0) * math.cos(az0), math.cos(zen0) * math.sin(az0), -math.sin(zen0)]
    )
    phi_hat = np.array([-math.sin(az0), math.cos(az0), 0.0])
    e_pred = np.exp(-1j * K * R) / R * (f_t * theta_hat + f_p * phi_hat)
    e_near = np.asarray(nf.e_xyz)[0]
    rel = np.linalg.norm(e_near - e_pred) / np.linalg.norm(e_pred)
    assert rel < 2e-2
    # H = r_hat x E / eta0 in the far field
    h_pred = np.cross(rh, e_pred) / ETA0
    h_near = np.asarray(nf.h_xyz)[0]
    rel_h = np.linalg.norm(h_near - h_pred) / np.linalg.norm(h_pred)
    assert rel_h < 2e-2


def test_nearfield_pec_below_ground_zero_and_invalid():
    """PEC: samples below the image plane are zero-filled and marked
    invalid (fields/nearfield.py contract) — never exported as physical."""
    doc = _mono_doc(41)
    sol = _solve(doc)
    model = discretize_document(doc, doc.meta.freq_hz)
    pts = np.array([[3.0, 0.0, 2.0], [0.0, 0.0, -1.5], [-5.0, 2.0, -0.5]])
    nf = compute_near_field(model, sol.currents, sol.provenance, points=pts)
    valid = np.asarray(nf.valid)
    assert valid[0] and not valid[1] and not valid[2]
    e = np.asarray(nf.e_xyz)
    assert np.all(e[~valid] == 0.0)
    h = np.asarray(nf.h_xyz)
    assert np.all(h[~valid] == 0.0)
    # the above-ground sample is physical and non-zero
    assert np.linalg.norm(e[0]) > 0.0


def test_nearfield_inside_conductor_refusal():
    """A sample inside a conductor radius is a model error (rc 2), never a
    silently computed field."""
    doc = _dipole_doc(41)  # radius 1 mm, wire along z through the origin
    sol = _solve(doc)
    model = discretize_document(doc, doc.meta.freq_hz)
    pts = np.array([[0.0, 0.0005, 5.0]])  # 0.5 mm off-axis, on the wire span
    with pytest.raises(ModelGuardError):
        compute_near_field(model, sol.currents, sol.provenance, points=pts)


def _fine_reference_eh(
    x: np.ndarray,
    los: np.ndarray,
    his: np.ndarray,
    amps: np.ndarray,
    k: float,
    omega: float,
    h_target: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent fixed-subdivision reference for E and H at point ``x``.

    Test-side re-derivation of the frozen formulas (NUMERICAL_CONVENTIONS
    §3–§4): every segment uniformly subdivided to sub-interval length
    ``<= h_target``, 10-point Gauss-Legendre per sub-interval, endpoint
    charges with the engine's continuity convention (Q_lo = −amp/(jω),
    Q_hi = +amp/(jω)). Deliberately NO adaptive logic — the quadrature
    path is independent of fields/nearfield.py, so agreement gates the
    bisection machinery itself.
    """
    gl_x, gl_w = np.polynomial.legendre.leggauss(10)
    d = his - los
    seg_len = np.linalg.norm(d, axis=1)
    counts = np.maximum(1, np.ceil(seg_len / h_target).astype(int))
    idx = np.repeat(np.arange(los.shape[0]), counts)
    j = np.concatenate([np.arange(c) for c in counts])
    frac_lo = (j / counts[idx])[:, None]
    frac_hi = ((j + 1) / counts[idx])[:, None]
    lo_s = los[idx] + d[idx] * frac_lo
    hi_s = los[idx] + d[idx] * frac_hi
    mid = 0.5 * (lo_s + hi_s)
    dv = hi_s - lo_s
    hl = np.linalg.norm(dv, axis=1)
    th = dv / hl[:, None]
    half = 0.5 * hl
    # (n_sub, 10) Gauss-Legendre nodes mapped onto each sub-interval
    pos = mid[:, None, :] + (half[:, None, None] * gl_x[None, :, None]) * th[:, None, :]
    wq = gl_w[None, :] * half[:, None]
    diff = x[None, None, :] - pos
    r = np.linalg.norm(diff, axis=2)
    phase = np.exp(-1j * k * r)
    amp_s = amps[idx]
    a_vec = (
        np.sum((amp_s[:, None] * wq * phase / r)[:, :, None] * th[:, None, :], axis=(0, 1))
        * MU0
        / (4.0 * math.pi)
    )
    rh = diff / r[:, :, None]
    hx = (1.0 + 1j * k * r) / (r * r) * phase
    h_vec = (
        np.sum(
            (amp_s[:, None] * wq * hx)[:, :, None] * np.cross(th[:, None, :], rh), axis=(0, 1)
        )
        / (4.0 * math.pi)
    )
    charge_q = 1.0 / (1j * omega)
    q_pos = np.vstack([los, his])
    q_ch = np.concatenate([-amps * charge_q, amps * charge_q])
    dq = x[None, :] - q_pos
    rq = np.linalg.norm(dq, axis=1)
    pq = np.exp(-1j * k * rq)
    coef = -q_ch * (1.0 + 1j * k * rq) / (rq * rq) * pq
    grad = np.sum(coef[:, None] * (dq / rq[:, None]), axis=0) / (4.0 * math.pi * EPS0)
    return -1j * omega * a_vec - grad, h_vec


def test_adaptive_intervals_two_sided_coverage():
    """Regression gate for the pre-M2d-A bisection mis-pairing
    (fields/nearfield.py::_adaptive_intervals): the old spelling kept only a
    ``[mid, hi]`` half per active segment and mis-paired the keep/active
    rows — with every segment active (the fixture below) it collapsed all
    intervals to zero length (coverage 0.0 per parent), and with mixed
    active/keep rows it produced garbage chords. The fix keeps BOTH halves
    and tracks parent ids through subdivision (the M2d-A per-segment
    Fresnel weighting rides on that id channel).
    Gate: exact chained tiling of every parent segment, length conservation,
    no degenerate intervals, amplitude inheritance, id propagation.
    Measured: tiling exact to 1e-12; sub-interval count per parent
    3/8/3; min h = 0.025 m (non-degenerate); gate 1e-12."""
    los = np.array([[0.0, 0.0, -0.3], [0.0, 0.0, -0.1], [0.0, 0.0, 0.1]])
    his = np.array([[0.0, 0.0, -0.1], [0.0, 0.0, 0.1], [0.0, 0.0, 0.3]])
    tans = np.tile([0.0, 0.0, 1.0], (3, 1))
    amps = np.array([1 + 0j, 2 + 0j, 3 + 0j])
    x = np.array([0.05, 0.0, 0.0])  # 5 cm off-axis: all three segments active
    lo_a, hi_a, _tan_a, amp_a, h, ids = _adaptive_intervals(x, los, his, tans, amps, 20.0)
    assert (h > 0.0).all()  # no zero-length intervals (old failure mode)
    assert set(ids.tolist()) == {0, 1, 2}
    for p in range(3):
        m = np.flatnonzero(ids == p)
        assert m.sum() >= 2  # every active parent split into both halves
        assert np.allclose(amp_a[m], amps[p])  # amplitude inherited per parent
        order = np.argsort(lo_a[m][:, 2])
        lo_s, hi_s = lo_a[m][order], hi_a[m][order]
        assert math.isclose(lo_s[0, 2], los[p, 2], abs_tol=1e-12)
        assert math.isclose(hi_s[-1, 2], his[p, 2], abs_tol=1e-12)
        assert np.allclose(hi_s[:-1, 2], lo_s[1:, 2], atol=1e-12)  # chained tiling
        # length conservation: the sub-intervals tile the parent exactly
        assert math.isclose(h[m].sum(), np.linalg.norm(his[p] - los[p]), abs_tol=1e-12)
    # explicit parent ids propagate through subdivision unchanged
    *_, ids2 = _adaptive_intervals(x, los, his, tans, amps, 20.0, ids=np.array([10, 20, 30]))
    assert set(ids2.tolist()) == {10, 20, 30}


def test_nearfield_close_point_matches_fine_reference():
    """Regression gate where adaptive bisection actually fires (dist to a
    segment < 2h): the pre-fix engine mis-paired subdivision rows here and
    no earlier test sampled a point close enough to trigger it (the near→far
    limit test uses R = 50 lambda; the below-ground test never integrates;
    the conductor test refuses before integration).
    Gate: engine E/H at 2 cm from the wire axis mid-span matches the
    independent fixed-subdivision reference (h <= min(lambda/64, rho/8),
    10-pt GL). Measured rel residuals: E 2e-14, H 1e-14; gate 1e-9 (>= 5x
    margin, cross-platform safe). Also gates finiteness + non-zero (the old
    failure mode was a silently zero/garbage field)."""
    doc = _dipole_doc(41)
    sol = _solve(doc)
    model = discretize_document(doc, doc.meta.freq_hz)
    pt = np.array([[0.02, 0.0, 0.05]])
    nf = compute_near_field(model, sol.currents, sol.provenance, points=pt)
    assert bool(np.asarray(nf.valid)[0])
    e = np.asarray(nf.e_xyz)[0]
    h = np.asarray(nf.h_xyz)[0]
    assert np.isfinite(e).all() and np.isfinite(h).all()
    assert np.linalg.norm(e) > 0.0
    los, his, _t, _l, amps, _r = combined_arrays(model, sol.currents)
    e_ref, h_ref = _fine_reference_eh(
        pt[0], los, his, amps, model.k, model.omega, min(LAM / 64.0, 0.02 / 8.0)
    )
    assert np.linalg.norm(e - e_ref) / np.linalg.norm(e_ref) < 1e-9
    assert np.linalg.norm(h - h_ref) / np.linalg.norm(h_ref) < 1e-9


def test_nearfield_lambda_refinement_trigger_matches_fine_reference():
    """The second bisection trigger — segment length h > lambda/8 (phase
    resolution) — refines even far segments. A coarse 3-lambda dipole
    (21 segments, h = lambda/7 > lambda/8) exercises that branch for every
    segment regardless of sample distance.
    Gate: same independent fixed-subdivision reference as the close-point
    test. Measured rel residuals: E 5e-16, H 2e-16; gate 1e-9."""
    doc = _dipole_doc(21, length_m=3.0 * LAM)
    sol = _solve(doc)
    model = discretize_document(doc, doc.meta.freq_hz)
    pt = np.array([[0.5, 0.0, 1.0]])
    nf = compute_near_field(model, sol.currents, sol.provenance, points=pt)
    e = np.asarray(nf.e_xyz)[0]
    h = np.asarray(nf.h_xyz)[0]
    assert np.isfinite(e).all() and np.linalg.norm(e) > 0.0
    los, his, _t, _l, amps, _r = combined_arrays(model, sol.currents)
    e_ref, h_ref = _fine_reference_eh(
        pt[0], los, his, amps, model.k, model.omega, min(LAM / 64.0, 0.5 / 8.0)
    )
    assert np.linalg.norm(e - e_ref) / np.linalg.norm(e_ref) < 1e-9
    assert np.linalg.norm(h - h_ref) / np.linalg.norm(h_ref) < 1e-9


# ---------------------------------------------------------------------------
# derived quantities (analysis/derived.py, §8)
# ---------------------------------------------------------------------------


def test_swr_exact_oracles():
    assert swr_from_zin(50.0 + 0j, 50.0) == pytest.approx(1.0)
    assert swr_from_zin(150.0 + 0j, 50.0) == pytest.approx(3.0)  # |G| = 1/2
    assert swr_from_zin(0.0 + 0j, 50.0) == math.inf  # |G| = 1
    assert swr_from_zin(25.0 + 0j, 50.0) == pytest.approx(2.0)  # |G| = 1/3
    assert reflection_coefficient(75.0 + 0j, 50.0) == pytest.approx(1.0 / 5.0)
    with pytest.raises(ValueError):
        swr_from_zin(50.0 + 0j, 0.0)


def test_gain_reference_and_null_pattern():
    with pytest.raises(ValueError):
        gain_dbi(np.array([1.0 + 0j]), np.array([0.0 + 0j]), 0.0)
    g = gain_dbi(np.array([0.0 + 0j]), np.array([0.0 + 0j]), 1.0)
    assert g[0] == -math.inf  # null pattern: -inf, never clamped
    assert dbd_from_ga(5.16) == pytest.approx(5.16 - 2.15)


def test_max_gain_and_fb_honest_edge_cases():
    g = np.array([1.0, 2.0, 3.0])
    v = np.array([True, False, True])
    val, idx = max_gain_and_direction(g, v)
    assert val == 3.0 and idx == 2
    with pytest.raises(ValueError):
        max_gain_and_direction(g, np.array([False, False, False]))
    # rhats: forward at +z (idx 0); rear_sector_deg is the FULL cone angle
    # about the opposite direction (half-angle = sector/2, §8)
    rh = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.3, 0.0, -0.95]])
    g2 = np.array([5.0, 0.0, 1.0])
    # sample 2 sits 18.2 deg off the antipode: outside a 20-deg cone -> None
    v2 = np.array([True, True, False])  # the near-rear sample is invalid
    assert fb_ratio_db(g2, v2, rh, rear_sector_deg=20.0) is None
    assert fb_ratio_db(g2, np.array([True, True, True]), rh, rear_sector_deg=20.0) is None
    # inside a 40-deg cone (18.2 <= 20): F/B = 5 - 1 = 4 dB
    v3 = np.array([True, True, True])
    assert fb_ratio_db(g2, v3, rh, rear_sector_deg=40.0) == pytest.approx(4.0)
    # null pattern everywhere -> undefined
    g4 = np.array([-math.inf, -math.inf])
    assert fb_ratio_db(g4, np.array([True, True]), np.array([[0, 0, 1.0], [0, 0, -1.0]])) is None


# ---------------------------------------------------------------------------
# sweep engine (analysis/sweep.py)
# ---------------------------------------------------------------------------


def test_sweep_points_provenance_and_design_freq():
    doc = _dipole_doc(41)
    ds = sweep_frequencies(doc, [13.5e6, 14.05e6, 14.5e6])
    assert len(ds.points) == 3
    assert ds.design_freq_hz == FREQ
    assert ds.far_field is False
    hashes = {p.model_hash for p in ds.points}
    assert len(hashes) == 1  # same document geometry at every point
    zins = [p.zin_ohm for p in ds.points]
    assert len({z.real for z in zins}) == 3  # each frequency solved distinctly
    mid = ds.points[1]
    assert mid.freq_hz == pytest.approx(14.05e6)
    assert math.isfinite(mid.swr) and mid.swr > 0.0
    assert mid.antfieldbench_version and mid.formulation == "AFB-EFIE-PULSE-1.0"


def test_sweep_fail_fast_on_bad_frequency():
    doc = _dipole_doc(41)
    with pytest.raises(ModelGuardError):
        sweep_frequencies(doc, [14e6, -1.0])
    with pytest.raises(ModelGuardError):
        sweep_frequencies(doc, [])


def test_sweep_far_field_extras():
    doc = _dipole_doc(41)
    ds = sweep_frequencies(doc, [14.05e6], far_field=True)
    p = ds.points[0]
    assert p.max_gain_dbi is not None
    assert p.power_balance_rel is not None and p.power_balance_rel < 1e-2
    assert p.fb_db is not None


# ---------------------------------------------------------------------------
# exports (io/exports.py)
# ---------------------------------------------------------------------------


def test_field_dataset_sidecar_integrity(tmp_path: Path):
    doc = _dipole_doc(41)
    sol = _solve(doc)
    ff = _ff(doc, sol, zenith_step_deg=10.0, azimuth_step_deg=30.0)
    paths = write_field_dataset(ff, tmp_path / "ds")
    meta = json.loads(paths[0].read_text(encoding="utf-8"))
    assert meta["file_schema"] == FIELD_DATASET_SCHEMA
    assert meta["kind"] == "farfield"
    assert meta["valid_samples"] == int(np.asarray(ff.valid).sum())
    for key, info in meta["sidecars"].items():
        spath = tmp_path / info["file"]
        assert spath.exists(), f"missing sidecar {key}"
        import hashlib

        digest = hashlib.sha256(spath.read_bytes()).hexdigest()
        assert digest == info["sha256"], f"sidecar {key} integrity mismatch"
        arr = np.load(spath)
        assert list(arr.shape) == info["shape"]
        assert str(arr.dtype) == info["dtype"]
    # non-finite summaries serialize as null, never NaN tokens
    assert meta["extras"]["fb_db"] is None or math.isfinite(meta["extras"]["fb_db"])


def test_farfield_csv_refuses_without_power_reference(tmp_path: Path):
    from dataclasses import replace

    doc = _dipole_doc(41)
    sol = _solve(doc)
    ff = _ff(doc, sol, zenith_step_deg=10.0, azimuth_step_deg=30.0)
    broken = replace(ff, extras={k: v for k, v in ff.extras.items() if k != "p_acc_w"})
    with pytest.raises(ValueError, match="p_acc_w"):
        write_farfield_csv(broken, tmp_path / "x.csv")


def test_currents_csv_columns_and_pulse_indices(tmp_path: Path):
    doc = _dipole_doc(41)
    sol = _solve(doc)
    model = discretize_document(doc, doc.meta.freq_hz)
    path = write_currents_csv(model, sol.currents, tmp_path / "c.csv", provenance=sol.provenance)
    lines = [
        ln for ln in path.read_text(encoding="utf-8").splitlines() if not ln.startswith("#")
    ]
    assert lines[0] == "wire,pulse,X,Y,Z,Re(I),Im(I),|I|,phase_deg"
    rows = [ln.split(",") for ln in lines[1:]]
    assert len(rows) == 41
    assert [int(r[1]) for r in rows] == list(range(41))  # pulse index within wire
    assert all(int(r[0]) == 0 for r in rows)  # single wire
    # midpoint Z of the first/last segments matches the geometry
    z_first = float(rows[0][4])
    z_last = float(rows[-1][4])
    assert z_first < -HALF + 0.5 * (2 * HALF / 41)
    assert z_last > HALF - 0.5 * (2 * HALF / 41)
    # currents match the solved column
    i0 = complex(float(rows[0][5]), float(rows[0][6]))
    assert i0 == pytest.approx(complex(sol.currents[0]), rel=1e-8)


def test_currents_csv_pulse_indices_verify_layout(tmp_path: Path):
    """The pulse-index helper *verifies* the per-wire block layout instead of
    assuming it: interleaved segments make pulse indices ambiguous and are
    refused; a gap in wire *ids* (dense blocks) is fine."""
    from antfieldbench.io.exports import _pulse_indices

    with pytest.raises(ValueError, match="contiguous"):
        _pulse_indices(np.array([0, 1, 0, 1]))  # interleaved -> ambiguous
    # contiguous blocks with non-dense wire ids export cleanly
    assert _pulse_indices(np.array([0, 0, 1, 1, 3, 3])).tolist() == [0, 1, 0, 1, 0, 1]
    assert _pulse_indices(np.array([0, 0, 0, 1, 1])).tolist() == [0, 1, 2, 0, 1]
