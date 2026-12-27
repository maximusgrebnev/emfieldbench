"""M1 numeric validation suite — formulation AFB-EFIE-PULSE-1.0.

Covers the M1 gate checklist (PLAN.md line 475): analytical references,
self/near-term tests, convergence-consistent power/reciprocity checks,
junction charge conservation, frozen guards (honest refusals), and the
backend provenance/residual invariants.

Gate values are the documented M1 validation measurements
(docs/M1_VALIDATION.md); each test carries >= 5x margin over its measured
residual so LAPACK/BLAS variation cannot flap the suite.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from emfieldbench.constants import C0, EPS0, ETA0, MU0
from emfieldbench.discretization.segment import discretize_document
from emfieldbench.formulation.efie import (
    FORMULATION_ID,
    assemble_impedance,
    free_z_block,
)
from emfieldbench.formulation.kernels import psi, psi_coincident, psi_mat
from emfieldbench.formulation.radiation import radiation_power
from emfieldbench.model.document import AntennaDocument
from emfieldbench.model.errors import ModelGuardError
from emfieldbench.model.hashing import document_model_hash, hash_json
from emfieldbench.operators.junction import constraint_t, junction_constraints
from emfieldbench.solver import get_backend
from emfieldbench.solver.protocol import SolveProblem, SolverOptions

FREQ = 14_050_000.0  # 14.05 MHz — the frozen card frequency
LAM = C0 / FREQ
K = 2.0 * math.pi / LAM
OMEGA = 2.0 * math.pi * FREQ
HALF = 5.334386  # half-length of the canonical lambda/2 dipole [m]
BACKEND = get_backend("reference_dense")


def _solve(doc: AntennaDocument):
    return BACKEND.solve(
        SolveProblem(document=doc, freq_hz=doc.meta.freq_hz),
        SolverOptions(backend="reference_dense", precision="fp64"),
    )


def _dipole_doc(n: int, pulse: str = "C0", freq: float = FREQ,
                radius_mm: float = 1.0) -> AntennaDocument:
    return AntennaDocument.from_dict(
        {
            "schema": "emfieldbench/project@0.1",
            "meta": {"name": "dipole", "unit_mode": "m", "freq_hz": freq},
            "ground": {"mode": "free"},
            "setup": {"zref_ohm": 50.0},
            "antennas": [
                {
                    "name": "dipole",
                    "wires": [
                        {
                            "id": 1,
                            "p1": {"x": 0.0, "y": 0.0, "z": -HALF},
                            "p2": {"x": 0.0, "y": 0.0, "z": HALF},
                            "radius_mm": radius_mm,
                            "seg": n,
                        }
                    ],
                    "sources": [
                        {"wire": 1, "pulse": pulse, "voltage_v": 1.0,
                         "phase_deg": 0.0}
                    ],
                    "loads": [],
                }
            ],
        }
    )


def _mono_doc(n: int, ground: str = "perfect") -> AntennaDocument:
    return AntennaDocument.from_dict(
        {
            "schema": "emfieldbench/project@0.1",
            "meta": {"name": "monopole", "unit_mode": "m", "freq_hz": FREQ},
            "ground": {"mode": ground},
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
                        {"wire": 1, "pulse": "B0", "voltage_v": 1.0,
                         "phase_deg": 0.0}
                    ],
                    "loads": [],
                }
            ],
        }
    )


def _loop_doc(n: int) -> AntennaDocument:
    h = 0.266719  # side = 0.533438 m = 0.025 lambda... C = 4h*2 = 0.1 lambda
    wires = []
    pts = [(-h, -h), (h, -h), (h, h), (-h, h)]
    for i in range(4):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % 4]
        wires.append(
            {
                "id": i + 1,
                "p1": {"x": x0, "y": y0, "z": 0.0},
                "p2": {"x": x1, "y": y1, "z": 0.0},
                "radius_mm": 1.0,
                "seg": n,
            }
        )
    return AntennaDocument.from_dict(
        {
            "schema": "emfieldbench/project@0.1",
            "meta": {"name": "loop", "unit_mode": "m", "freq_hz": FREQ},
            "ground": {"mode": "free"},
            "setup": {"zref_ohm": 50.0},
            "antennas": [
                {
                    "name": "loop",
                    "wires": wires,
                    "sources": [
                        {"wire": 1, "pulse": "C0", "voltage_v": 1.0,
                         "phase_deg": 0.0}
                    ],
                    "loads": [],
                }
            ],
        }
    )


# ---------------------------------------------------------------------------
# 1. Scalar kernel — analytic Green's function + frozen coincidence constant
# ---------------------------------------------------------------------------


def test_psi_matches_greens_function():
    k = 0.3
    r = np.array([0.5, 2.0, 17.25])
    got = psi(r, k)
    want = np.exp(-1j * k * r) / (4.0 * math.pi * r)
    assert np.allclose(got, want, rtol=0, atol=1e-15)


def test_psi_coincident_closed_form():
    # frozen §4: psi_self = ln(ell/a)/(2 pi ell) - j k / (4 pi)
    ell, a, k = 0.01, 1e-3, 0.294466
    got = psi_coincident(np.array([ell]), np.array([a]), k)[0]
    want = math.log(ell / a) / (2.0 * math.pi * ell) - 1j * k / (4.0 * math.pi)
    assert abs(got - want) <= 1e-15 * max(1.0, abs(want))


def test_psi_mat_coincidence_threshold_and_nonuniform_pair():
    k = K
    L, a = 0.01, 1e-3
    # coincident pair (R = 0 < min(L)*1e-6) -> analytic constant
    A = np.array([[0.0, 0.0, 0.0]])
    B = np.array([[0.0, 0.0, 0.0]])
    got = psi_mat(A, B, np.array([L]), np.array([L]), np.array([a]),
                  np.array([a]), k)[0, 0]
    want = math.log(L / a) / (2.0 * math.pi * L) - 1j * k / (4.0 * math.pi)
    assert abs(got - want) <= 1e-15

    # just below threshold -> coincidence; just above -> plain Green
    thresh = L * 1e-6  # min(La, Lb) * COINCIDENCE_REL_TOL
    below = psi_mat(A, np.array([[0.0, 0.0, thresh * 0.5]]), np.array([L]),
                    np.array([L]), np.array([a]), np.array([a]), k)[0, 0]
    above = psi_mat(A, np.array([[0.0, 0.0, thresh * 2.0]]), np.array([L]),
                    np.array([L]), np.array([a]), np.array([a]), k)[0, 0]
    assert abs(below - want) <= 1e-15
    r_above = thresh * 2.0
    assert abs(above - np.exp(-1j * k * r_above) / (4.0 * math.pi * r_above)) <= 1e-15

    # non-uniform pair: ell = sqrt(La Lb), a_pair = sqrt(aa ab) (frozen)
    La, Lb, aa, ab = 0.01, 0.02, 1e-3, 4e-3
    ell = math.sqrt(La * Lb)
    a_pair = math.sqrt(aa * ab)
    got = psi_mat(A, B, np.array([La]), np.array([Lb]), np.array([aa]),
                  np.array([ab]), k)[0, 0]
    want = math.log(ell / a_pair) / (2.0 * math.pi * ell) - 1j * k / (4.0 * math.pi)
    assert abs(got - want) <= 1e-15


# ---------------------------------------------------------------------------
# 2. EFIE assembly — four-corner scalar self term, reciprocity
# ---------------------------------------------------------------------------


def test_z_self_term_four_corner_formula():
    """Z[0,0] for a single segment = vector midpoint term + [2 psi_c - 2 psi(D)]/(jw e0).

    The scalar self term is NOT zero and NOT a single coincidence constant:
    two corner pairs are coincident (psi_c) and two are at distance Delta
    (plain Green) — the frozen §4 structure. N=1 dipole, B0 feed.
    """
    doc = _dipole_doc(1, pulse="B0")
    model = discretize_document(doc, FREQ)
    z = assemble_impedance(model)
    L = model.lengths[0]
    a = model.radii[0]
    psi_c = psi_coincident(np.array([L]), np.array([a]), K)[0]
    psi_d = np.exp(-1j * K * L) / (4.0 * math.pi * L)  # L >> coincidence thresh
    want = (
        1j * OMEGA * MU0 * L * L * psi_c
        + (2.0 * psi_c - 2.0 * psi_d) / (1j * OMEGA * EPS0)
    )
    assert abs(z[0, 0] - want) <= 1e-12 * max(1.0, abs(want))


@pytest.mark.parametrize("ground", ["free", "perfect"])
def test_z_symmetric_reciprocity(ground):
    """EFIE in a reciprocal medium gives complex-symmetric Z (Z = Z^T, not
    Hermitian). PEC image kernel must preserve this (frozen, <= 1e-16 in the
    prototype; gate 1e-12 with margin)."""
    doc = _dipole_doc(41) if ground == "free" else _mono_doc(41)
    model = discretize_document(doc, FREQ)
    z = assemble_impedance(model)
    rel = float(np.max(np.abs(z - z.T))) / float(np.max(np.abs(z)))
    assert rel <= 1e-12


# ---------------------------------------------------------------------------
# 3. Radiation integral — quadrature, analytic oracle, power balance
# ---------------------------------------------------------------------------


def test_sphere_quadrature_weights_not_halved():
    """Regression for the real prototype bug (§11 #11): the 400-pt Gauss
    cos(theta) weights must NOT be halved. Full-sphere measure:
    int d(cos theta) = 2, int d(phi) = 2*pi  ->  sum(w) = 4 pi."""
    from emfieldbench.formulation import radiation as rad

    rh, w = rad._sphere_grids()
    assert rad._COS_X.size == 400
    assert rad._N_PHI == 720
    assert rh.shape == (400 * 720, 3)
    assert float(np.sum(w)) == pytest.approx(4.0 * math.pi, rel=1e-12)


def test_short_dipole_analytic_oracle():
    """Uniform-current segment, L = 0.01 lambda << lambda:
    P = eta0 k^2 (I L)^2 / (12 pi)  (infinitesimal-dipole limit).
    Measured quadrature error 6.6e-5 rel; gate 1e-3."""
    L = 0.01 * LAM
    seg_a = np.array([[0.0, 0.0, -L / 2]])
    seg_b = np.array([[0.0, 0.0, L / 2]])
    p = radiation_power(seg_a, seg_b, np.array([1.0 + 0j]), K)
    p_exact = ETA0 * K**2 * L**2 / (12.0 * math.pi)
    assert abs(p / p_exact - 1.0) <= 1e-3


def test_radiation_power_scales_as_current_squared():
    L = 0.01 * LAM
    seg_a = np.array([[0.0, 0.0, -L / 2]])
    seg_b = np.array([[0.0, 0.0, L / 2]])
    p1 = radiation_power(seg_a, seg_b, np.array([1.0 + 0j]), K)
    p2 = radiation_power(seg_a, seg_b, np.array([2.0 + 0j]), K)
    assert p2 == pytest.approx(4.0 * p1, rel=1e-12)


def test_power_balance_dipole_free_space():
    """Complex Poynting closure: 2 P_rad (I normalised to I_feed = 1) ==
    Re(Zin). Measured residual 1.05e-3 ohm at N=161 (quadrature-dominated);
    gate 1e-2."""
    doc = _dipole_doc(161)
    sol = _solve(doc)
    model = discretize_document(doc, FREQ)
    i_feed = sol.currents[model.feeds[0].segment]
    p = radiation_power(model.los, model.his, sol.currents / i_feed, K)
    assert abs(2.0 * p - sol.zin.real) <= 1e-2


def test_power_balance_loop_junction_on():
    """Loop, junction KCL on: residual measured 3.6e-9 ohm at N/side=41;
    gate 1e-6."""
    doc = _loop_doc(41)
    sol = _solve(doc)
    model = discretize_document(doc, FREQ)
    i_feed = sol.currents[model.feeds[0].segment]
    p = radiation_power(model.los, model.his, sol.currents / i_feed, K)
    assert abs(2.0 * p - sol.zin.real) <= 1e-6


def test_power_balance_monopole_full_sphere_arm_plus_image():
    """PEC monopole gate (frozen §8): FULL-sphere integral over the combined
    arm + z-mirrored image (image amplitude -I) equals Re(Zin_mono) — no
    factor 2. The upper-hemisphere-only variant is REFUTED (§11 #6).
    Measured residual 1.3e-4 ohm at N=161; gate 1e-3."""
    doc = _mono_doc(161)
    sol = _solve(doc)
    model = discretize_document(doc, FREQ)
    i_feed = sol.currents[model.feeds[0].segment]
    i_arm = sol.currents / i_feed
    flip = np.array([1.0, 1.0, -1.0])
    seg_a = np.vstack([model.los, model.los * flip])
    seg_b = np.vstack([model.his, model.his * flip])
    cur = np.concatenate([i_arm, -i_arm])
    p = radiation_power(seg_a, seg_b, cur, K)
    assert abs(p - sol.zin.real) <= 1e-3


# ---------------------------------------------------------------------------
# 4. Canonical cross-checks — image theory, closed forms, documented
#    non-physical references
# ---------------------------------------------------------------------------


def test_monopole_half_dipole_image_identity():
    """Zin(lambda/4 monopole over PEC) = 1/2 Zin(lambda/2 dipole) for the
    same per-half segmentation (Balanis §4.11/§5). Card-002 (N=641 arm)
    vs card-001 (N=1281 full): measured |delta| = 0.023 ohm (residual is
    the delta-gap width mismatch, pinned into the card, not a bug).
    Gate 0.05 ohm."""
    z_mono = _solve(_mono_doc(641)).zin
    z_dip = _solve(_dipole_doc(1281)).zin
    assert abs(z_mono - 0.5 * z_dip) <= 0.05


def test_loop_rr_closed_form_ratio():
    """Square loop C = 0.1 lambda: Rr_cf = eta0 k^4 A^2 / (6 pi) = 0.012168
    ohm. The pulse-basis delta-gap solution runs +12% above it (genuine,
    momwire pulse anchor shows the same ratio — §11 #5). The v1 card's
    '20 pi^2 (C/lambda)^2 = 1.97 ohm' used the wrong exponent (REFUTED,
    ratio would be ~162). Gate band [1.08, 1.16] catches any exponent or
    kernel regression."""
    sol = _solve(_loop_doc(41))
    side = 2 * 0.266719
    rr_cf = ETA0 * K**4 * side**4 / (6.0 * math.pi)
    ratio = sol.zin.real / rr_cf
    assert 1.08 <= ratio <= 1.16


def test_free_space_monopole_is_divergent_reference():
    """Documented non-physical reference (frozen context): a monopole arm
    in FREE space with a base delta-gap has no return path — Zin diverges
    capacitive. Measured 5.78 - 48528j at N=641. This test pins the
    divergence so nobody 'fixes' it into a finite value; the physical
    monopole is the PEC-ground card-002."""
    sol = _solve(_mono_doc(641, ground="free"))
    assert sol.zin.imag < -1000.0


# ---------------------------------------------------------------------------
# 5. Junctions — KCL rows, elimination basis, corner continuity
# ---------------------------------------------------------------------------


def test_loop_corner_current_continuity():
    """Junction KCL enforced: current in == current out at all four corner
    clusters. Measured jump exactly 0 (structured elimination); gate 1e-12."""
    doc = _loop_doc(41)
    sol = _solve(doc)
    assert sol.diagnostics["junction_rows"] == 4
    assert sol.diagnostics["junction_reduced_dofs"] == 160
    cur = sol.currents
    n0 = 41
    for hi, lo in ((n0 - 1, n0), (2 * n0 - 1, 2 * n0),
                   (3 * n0 - 1, 3 * n0), (4 * n0 - 1, 0)):
        assert abs(cur[hi] - cur[lo]) <= 1e-12


def test_junction_constraint_matrix_structure():
    doc = _loop_doc(41)
    model = discretize_document(doc, FREQ)
    c = junction_constraints(model.los, model.his, model.wire_of)
    assert c.shape == (4, 164)
    # each row: +1 at the hi-end segment of one wire, -1 at the lo-end
    # segment of the next (corner clusters only; single-wire nodes skipped)
    # wire-slot boundaries in flat segment order
    starts, acc = [], 0
    for w in model.wires:
        starts.append(acc)
        acc += w.seg_count
    ends = [s + w.seg_count - 1 for s, w in zip(starts, model.wires, strict=True)]
    found = set()
    for r in range(c.shape[0]):
        cols = np.nonzero(c[r])[0]
        assert len(cols) == 2
        plus, minus = (int(cols[0]), int(cols[1])) if c[r, cols[0]] > 0 \
            else (int(cols[1]), int(cols[0]))
        assert c[r, plus] == 1.0 and c[r, minus] == -1.0
        # +1 column = hi-end of one wire, -1 column = lo-end of another
        plus_wire = next(i for i in range(4) if ends[i] == plus)
        minus_wire = next(i for i in range(4) if starts[i] == minus)
        assert plus_wire != minus_wire
        found.add((plus, minus))
    assert found == {(40, 41), (81, 82), (122, 123), (163, 0)}
    t = constraint_t(c)
    assert float(np.max(np.abs(c @ t))) <= 1e-12


# ---------------------------------------------------------------------------
# 6. Feed resolution — M2b pulse semantics (B/C/E + signed offset), guards
# ---------------------------------------------------------------------------


def test_e_base_is_last_segment_m2b():
    """M2b corrects the M1 pulse record (M1_VALIDATION §8 note 5; register
    NUMERICAL_CONVENTIONS §11 #17).

    E<offset> counts from the wire END (base = N-1), matching the frozen
    prototype (validation/m1_frozen_v3.py: ``E0 -> base + nw - 1``) and
    MMANA's "feed at the end" semantics. M1's "E -> n-1 REFUTED" entry was
    a mis-diagnosis: the divergent capacitive Zin seen when feeding a
    monopole at its open top end is open-end-feed *physics* (confirmed
    here: E0 on the lambda/2 dipole gives ~1.4k - j5.4k ohm), not grounds
    to reject end-count semantics. E0 != B0 now; E-40 == B0 bit-identically.
    """
    model_e = discretize_document(_dipole_doc(41, pulse="E0"), FREQ)
    model_b = discretize_document(_dipole_doc(41, pulse="B0"), FREQ)
    assert model_e.feeds[0].segment == 40  # N-1: last segment
    assert model_b.feeds[0].segment == 0
    ze = _solve(_dipole_doc(41, pulse="E0")).zin
    zc = _solve(_dipole_doc(41)).zin  # C0: centre feed
    zb = _solve(_dipole_doc(41, pulse="B0")).zin  # open bottom end too
    assert ze.imag < 0.0 < zc.imag  # open-end feed: strongly capacitive
    assert abs(ze) > 10.0 * abs(zc)  # tip feed of a lambda/2 dipole: huge Z
    # B0 and E0 are the two OPEN ends of the symmetric wire: mirror-equal
    assert zb == pytest.approx(ze, rel=1e-9)
    # E-40 resolves to segment 0 == B0 -> bit-identical solution
    ze40 = _solve(_dipole_doc(41, pulse="E-40")).zin
    assert ze40 == zb


def test_c0_feed_is_centre_segment():
    model = discretize_document(_dipole_doc(41), FREQ)
    assert model.feeds[0].segment == 20  # 41 // 2


def test_c0_even_segment_count_guard():
    with pytest.raises(ModelGuardError, match="odd"):
        discretize_document(_dipole_doc(40), FREQ)


def test_signed_pulse_offsets_resolve_relative_to_base():
    """M2b: positive offset steps toward the wire end (p2), negative toward
    the beginning (p1); bases B = 0, C = (N-1)/2, E = N-1 (NUMERICAL_-
    CONVENTIONS §5)."""
    cases = {"B0": 0, "B2": 2, "E0": 40, "E-3": 37, "C0": 20, "C5": 25,
             "C-20": 0}
    for pulse, expected in cases.items():
        model = discretize_document(_dipole_doc(41, pulse=pulse), FREQ)
        assert model.feeds[0].segment == expected, pulse


def test_out_of_range_pulse_offset_guard():
    """MMANA clamps out-of-range pulse resolutions; EMFieldBench refuses
    them (honest-refusal principle, §5)."""
    for pulse in ("B41", "B-1", "E-41", "C21", "C-21"):
        with pytest.raises(ModelGuardError, match="outside the wire"):
            discretize_document(_dipole_doc(41, pulse=pulse), FREQ)


# ---------------------------------------------------------------------------
# 7. Frozen guards — honest refusals (rc 3 features) and hard errors (rc 2)
# ---------------------------------------------------------------------------


def test_taper_segexpr_guards_m2c():
    """M2c: SEG -1 tapering is implemented; the surviving refusals are the
    C0-on-even-N consequence of tapering and the seg_expr/manual-count
    contradiction (§7 — both honest rc 2, never approximated)."""
    doc_dict = {
        "schema": "emfieldbench/project@0.1",
        "meta": {"name": "t", "unit_mode": "m", "freq_hz": FREQ},
        "ground": {"mode": "free"},
        "setup": {"zref_ohm": 50.0},
        "antennas": [
            {
                "name": "t",
                "wires": [
                    {
                        "id": 1,
                        "p1": {"x": 0.0, "y": 0.0, "z": -HALF},
                        "p2": {"x": 0.0, "y": 0.0, "z": HALF},
                        "radius_mm": 1.0,
                        "seg": -1,
                    }
                ],
                "sources": [
                    {"wire": 1, "pulse": "C0", "voltage_v": 1.0, "phase_deg": 0.0}
                ],
                "loads": [],
            }
        ],
    }
    # SEG -1 always yields even N → C0 centre feeds are refused (§5)
    with pytest.raises(ModelGuardError, match="odd per-wire"):
        discretize_document(AntennaDocument.from_dict(doc_dict), FREQ)
    # manual uniform count + seg_expr: no parameter space to override
    doc_dict["antennas"][0]["wires"][0]["seg"] = 41
    doc_dict["antennas"][0]["wires"][0]["seg_expr"] = {"dm1": 1.0}
    with pytest.raises(ModelGuardError, match="seg_expr"):
        discretize_document(AntennaDocument.from_dict(doc_dict), FREQ)


def test_radius_zero_refusal_and_negative_marker_m2c():
    """M2c: radius 0 (insulated link) stays an honest named refusal; a
    NEGATIVE radius is the MMANA taper marker — |radius| is used and the
    geometry is bit-identical to the positive marker."""
    with pytest.raises(NotImplementedError, match="insulated"):
        discretize_document(_dipole_doc(41, radius_mm=0.0), FREQ)
    pos = discretize_document(_dipole_doc(41, radius_mm=1.0), FREQ)
    neg = discretize_document(_dipole_doc(41, radius_mm=-1.0), FREQ)
    assert np.array_equal(pos.wires[0].los, neg.wires[0].los)
    assert np.array_equal(pos.wires[0].his, neg.wires[0].his)


def test_real_ground_subplane_penetration_refusal():
    """M2d-A: the reflection-coefficient image needs every source ABOVE the
    plane — a wire penetrating it (z < 0 at an endpoint) is a ModelGuardError
    (rc 2), never a silently PEC-approximated solve. The canonical _dipole_doc
    straddles z = 0, so its lower endpoint triggers the guard. (Ground CONTACT
    — an endpoint exactly in the plane — is the NotImplementedError branch,
    tested in test_m2d_ground.py; the Sommerfeld compose mode that handles
    both is M2d-B.)"""
    doc = _dipole_doc(41)
    raw = doc.to_dict()
    raw["ground"]["mode"] = "real"
    raw["ground"]["layers"] = [{"eps": 13.0, "sigma_ms_per_m": 5.0}]
    with pytest.raises(ModelGuardError, match="penetrates the ground plane"):
        discretize_document(AntennaDocument.from_dict(raw), FREQ)


def test_add_height_refusal_m2():
    raw = _dipole_doc(41).to_dict()
    raw["ground"]["add_height_m"] = 2.0
    with pytest.raises(NotImplementedError, match="M2"):
        discretize_document(AntennaDocument.from_dict(raw), FREQ)


def test_delta_over_a_hard_guard():
    # N=41 dipole, a = 100 mm: Delta/a = 2.6 < 8 (NEC2 guideline, §7).
    # M2c rewording: the guard keys on the SHORTEST segment (taper-aware).
    with pytest.raises(ModelGuardError, match=r"shortest segment / radius"):
        discretize_document(_dipole_doc(41, radius_mm=100.0), FREQ)


def test_pec_ground_penetration_guard():
    raw = _mono_doc(41).to_dict()
    raw["antennas"][0]["wires"][0]["p1"]["z"] = -1e-9  # below the PEC plane
    with pytest.raises(ModelGuardError, match="penetrates"):
        discretize_document(AntennaDocument.from_dict(raw), FREQ)


def test_zero_length_wire_and_no_source_guards():
    raw = _dipole_doc(41).to_dict()
    raw["antennas"][0]["wires"][0]["p2"] = dict(raw["antennas"][0]["wires"][0]["p1"])
    with pytest.raises(ModelGuardError, match="zero-length"):
        discretize_document(AntennaDocument.from_dict(raw), FREQ)
    raw = _dipole_doc(41).to_dict()
    raw["antennas"][0]["sources"] = []
    with pytest.raises(ModelGuardError, match="no source"):
        discretize_document(AntennaDocument.from_dict(raw), FREQ)


def test_fine_segmentation_is_warning_not_refusal():
    """v2 cards deliberately run Delta ~ lambda/2562: warning only (§7,
    the v0 'reject' behaviour is refuted). Solve must succeed."""
    sol = _solve(_dipole_doc(1281))
    assert sol.diagnostics["n_segments"] == 1281
    assert any("fine segmentation" in w for w in sol.diagnostics["warnings"])


def test_coarse_segmentation_warning():
    # N=1 dipole: Delta = lambda/2 > lambda/4 -> coarse warning, still solves
    sol = _solve(_dipole_doc(1, pulse="B0"))
    assert any("coarse segmentation" in w for w in sol.diagnostics["warnings"])


# ---------------------------------------------------------------------------
# 8. Units, multi-source, tamper, provenance, envelope
# ---------------------------------------------------------------------------


def test_lambda_mode_matches_metre_mode():
    """'lambda' mode: every length incl. radius in wavelengths (x lambda0).
    Same physical geometry in both modes must give the same Zin (measured
    bit-identical on the template; gate 1e-10 rel for division rounding)."""
    z_m = _solve(_dipole_doc(41)).zin
    raw = _dipole_doc(41).to_dict()
    raw["meta"]["unit_mode"] = "lambda"
    w = raw["antennas"][0]["wires"][0]
    for end in ("p1", "p2"):
        w[end]["z"] = w[end]["z"] / LAM
    w["radius_mm"] = 1e-3 / LAM  # field holds lambda-units in 'lambda' mode
    z_lam = _solve(AntennaDocument.from_dict(raw)).zin
    assert abs(z_m - z_lam) <= 1e-10 * abs(z_m)


def test_multi_source_columns_independent_single_factorization():
    """Two independent sources: the backend builds one multi-RHS system and
    factorizes Z once. Each RHS column si is the response to source si ALONE
    (Z x_si = e_feed_si V_si), and Solution.currents exposes column 0 —
    consistent with zin = V[feed0]/I[feed0,0]. Invariants (measured: column 0
    is BIT-IDENTICAL to the solo feed-0 solve; per-source Zin exact):
    1. adding a second source must not perturb the first source's solution;
    2. diagnostics['zin_per_source'][si] must equal the solo-solve Zin.
    (Superposed total fields are a linear-algebra triviality, not a backend
    property; per-source currents beyond column 0 land with M2/M8.)"""
    raw = _dipole_doc(41).to_dict()
    raw["antennas"][0]["wires"].append(
        {
            "id": 2,
            "p1": {"x": 2.0, "y": 0.0, "z": 0.0},
            "p2": {"x": 2.0, "y": 0.0, "z": 1.0},
            "radius_mm": 1.0,
            "seg": 21,
        }
    )
    raw["antennas"][0]["sources"].append(
        {"wire": 2, "pulse": "B0", "voltage_v": 1.0, "phase_deg": 90.0}
    )
    doc = AntennaDocument.from_dict(raw)
    sol = _solve(doc)
    assert len(sol.diagnostics["zin_per_source"]) == 2
    assert sol.diagnostics["feed_segments"] == [20, 41]

    solo1 = _solve(AntennaDocument.from_dict(_strip_second_source(raw)))
    solo2 = _solve(AntennaDocument.from_dict(_second_source_only(raw)))

    # 1. column 0 (exposed currents) == solo feed-0 solve, unperturbed
    scale = float(np.max(np.abs(solo1.currents)))
    assert float(np.max(np.abs(sol.currents - solo1.currents))) <= 1e-12 * scale
    # 2. per-source Zin matches the solo solves exactly
    assert sol.diagnostics["zin_per_source"][0] == pytest.approx(
        solo1.zin, rel=1e-12
    )
    assert sol.diagnostics["zin_per_source"][1] == pytest.approx(
        solo2.zin, rel=1e-12
    )
    assert sol.zin == pytest.approx(solo1.zin, rel=1e-12)


def _strip_second_source(raw):
    r = dict(raw)
    a = dict(r["antennas"][0])
    a["sources"] = a["sources"][:1]
    r["antennas"] = [a]
    return r


def _second_source_only(raw):
    r = dict(raw)
    a = dict(r["antennas"][0])
    a["sources"] = [a["sources"][1]]
    r["antennas"] = [a]
    return r


def test_duplicate_coincident_wires_refused():
    """Tamper: two bitwise-identical wires make Z exactly singular — the
    backend must refuse (ModelGuardError), never report a plausible answer."""
    raw = _dipole_doc(41).to_dict()
    dup = dict(raw["antennas"][0]["wires"][0])
    dup["id"] = 2
    raw["antennas"][0]["wires"].append(dup)
    with pytest.raises(ModelGuardError):
        _solve(AntennaDocument.from_dict(raw))


def test_time_convention_tamper_flips_power_sign():
    """Physics-layer negative pair (harvested from an external MININEC
    prototype): proves the power/passivity gates are NOT vacuous.

    Tampered kernel that IS caught: k -> -k with omega kept — the
    Green's-function convention mismatched with the phasor
    coefficients (the classic exp(+jwt)/exp(-jwt) mix-up): Zin flips
    sign, P_accepted goes NEGATIVE.

    REFUTED variant, recorded honestly: the prototype's literal
    tamper (freq -> -freq, i.e. k -> -k AND omega -> -omega =
    conj(Z)) is provably INERT on Re(Zin) for real excitation —
    Re(V/I) = Re(V*conj(I))/|I|^2 is conjugation-invariant. A
    wrong-sign test built on that premise tests nothing; gated here
    as Zin_tampered == conj(Zin_baseline) EXACTLY.
    """
    import scipy.linalg  # local: only this gate needs a direct solve

    model = discretize_document(_dipole_doc(41), FREQ)
    feed = model.feeds[0].segment
    n = model.n_segments

    def zin_power(z):
        rhs = np.zeros(n, dtype=complex)
        rhs[feed] = 1.0
        cur = scipy.linalg.solve(z, rhs)
        return 1.0 / cur[feed], 0.5 * float(np.real(np.conj(cur[feed])))

    z = assemble_impedance(model)
    zin0, p0 = zin_power(z)
    assert zin0.real > 0.0 and p0 > 0.0  # baseline sanity

    args = (np, model.los, model.his, model.mids, model.tangents,
            model.lengths, model.radii)

    # the CAUGHT tamper: kernel conjugated, coefficients not
    z_t = free_z_block(*args, -model.k, model.omega, slice(None))
    zin_t, p_t = zin_power(z_t[0] + z_t[1])
    assert zin_t.real < 0.0 and p_t < 0.0

    # the REFUTED tamper: full conj(Z) — inert on Re(Zin)
    z_c = free_z_block(*args, -model.k, -model.omega, slice(None))
    zin_c, _ = zin_power(z_c[0] + z_c[1])
    assert zin_c == pytest.approx(np.conj(zin0), rel=1e-12)


def test_dense_preflight_cap_refusal():
    """N = 17000 needs ~4.3 GiB for Z alone (> 4 GiB cap): refused before
    assembly, naming the M5/M6 strategies (honest refusal, PLAN.md §7)."""
    with pytest.raises(ModelGuardError, match="preflight"):
        _solve(_dipole_doc(17000, pulse="B0", radius_mm=0.05))


def test_envelope_warning_above_validated_segments():
    """N > 2561 solves (memory allows) but is flagged as outside the
    validated dense envelope — results there are unverified by design."""
    sol = _solve(_dipole_doc(2601, pulse="B0", radius_mm=0.4))
    assert sol.diagnostics["n_segments"] == 2601
    assert any("validated dense envelope" in w for w in sol.diagnostics["warnings"])


def test_provenance_and_diagnostics_complete():
    doc = _dipole_doc(41)
    sol = _solve(doc)
    prov = sol.provenance
    assert prov is not None
    assert prov.solver == "efie_mom"
    assert prov.precision == "fp64"
    assert prov.backend == "reference_dense"
    assert prov.formulation == FORMULATION_ID
    assert prov.emfieldbench_version
    assert prov.model_hash == f"sha256:{document_model_hash(doc)}"
    diag = sol.diagnostics
    assert diag["formulation"] == FORMULATION_ID
    assert diag["z_symmetry_rel"] <= 1e-12
    assert diag["solve_residual_rel"] <= 1e-9  # backend gate is 1e-6
    assert diag["timings_s"]["assemble"] > 0.0


def test_model_hash_canonical_and_sensitive():
    a = {"b": 2, "a": {"y": 1, "x": [1, 2]}}
    b = {"a": {"x": [1, 2], "y": 1}, "b": 2}
    assert hash_json(a) == hash_json(b)  # key order must not matter
    c = dict(a)
    c["b"] = 3
    assert hash_json(a) != hash_json(c)  # value edit must change the hash
    h = hash_json(a)
    assert len(h) == 64 and all(ch in "0123456789abcdef" for ch in h)


def test_card_pinned_values_reproduced():
    """The v2 cards pin reference_dense values; the backend must reproduce
    them within 1e-7 ohm across LAPACK/libm stacks (Accelerate vs OpenBLAS
    at N=1281, cond(Z)~1e6; still 10x tighter than the 1e-6 ohm card gate)."""
    pins = {
        "bench-001-halfwave-dipole-v2": 79.7957168770348 + 46.454192619155485j,
        "bench-002-quarterwave-monopole-pec-v2": 39.877805257142306 + 23.23816309870573j,
        "bench-003-small-square-loop-v2": 0.013631863217900563 + 210.93222925098942j,
    }
    from pathlib import Path

    from emfieldbench.benchmarks.card import load_card

    cards = Path(__file__).resolve().parents[1] / "benchmarks" / "cards"
    for stem, pinned in pins.items():
        card = load_card(cards / f"{stem}.json")
        card.verify_model_hash()
        sol = _solve(card.document())
        assert abs(sol.zin - pinned) <= 1e-7, stem
        assert sol.diagnostics["solve_residual_rel"] <= 1e-9
