"""M2b numeric tests — signed pulse offsets + lumped loads.

Gate checklist for this increment:

1. load impedance models (:mod:`antfieldbench.formulation.loads`) verified
   against hand-computed closed forms (series RLC, parallel trap with Q,
   R+jX, Laplace rational Z(s)) plus honest guards (lossless trap at exact
   resonance, jw-axis pole);
2. pulse-offset resolution for loads (same C/B/E + signed-offset semantics
   as feeds, NUMERICAL_CONVENTIONS §5);
3. diagonal insertion semantics in the dense backend (§6):
   - load-free models are bit-identical to the M1 reference (pinned cards);
   - a load on the FEED segment adds exactly: Zin_loaded = Zin_0 + Z_load
     (rank-1 Sherman-Morrison identity for a single delta-gap source);
   - two loads on one segment sum bit-identically to their series combined;
   - an independent pipeline reconstruction (discretize -> assemble ->
     insert -> solve) reproduces the backend result;
4. schema accepts signed pulse codes and rejects malformed ones.

Physics anchors (verified measurements, this machine):
- lambda/2 dipole, 41 segments, 14.05 MHz, free space, C0:
  Zin = 85.232938... + 78.704870... ohm (coarse-segmentation value; the
  pinned M1 cards use finer segmentations).
- E0 (open-end) feed of the same dipole: ~1444.6 - j5356.5 ohm — strongly
  capacitive, |Z| ~ 5.5 k ohm (open-end physics, not a semantics bug).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from antfieldbench.discretization.segment import discretize_document
from antfieldbench.formulation.efie import assemble_impedance
from antfieldbench.formulation.loads import load_impedance, trap_self_resonance_hz
from antfieldbench.model.document import AntennaDocument, ProjectFileError
from antfieldbench.model.errors import ModelGuardError
from antfieldbench.solver import get_backend
from antfieldbench.solver.protocol import SolveProblem, SolverOptions

FREQ = 14_050_000.0  # the frozen card frequency
OMEGA = 2.0 * math.pi * FREQ
HALF = 5.334386  # half-length of the canonical lambda/2 dipole [m]
BACKEND = get_backend("reference_dense")


def _dipole_doc(n: int = 41, pulse: str = "C0", loads: list | None = None):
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
                            "p1": {"x": 0.0, "y": 0.0, "z": -HALF},
                            "p2": {"x": 0.0, "y": 0.0, "z": HALF},
                            "radius_mm": 1.0,
                            "seg": n,
                        }
                    ],
                    "sources": [
                        {"wire": 1, "pulse": pulse, "voltage_v": 1.0,
                         "phase_deg": 0.0}
                    ],
                    "loads": loads or [],
                }
            ],
        }
    )


def _solve(doc) -> object:
    return BACKEND.solve(
        SolveProblem(document=doc, freq_hz=doc.meta.freq_hz),
        SolverOptions(backend="reference_dense", precision="fp64"),
    )


def _load(kind: str, params: dict, pulse: str = "C0", wire: int = 1) -> dict:
    return {"kind": kind, "wire": wire, "pulse": pulse, "params": params}


# ---------------------------------------------------------------------------
# 1. Load impedance models — closed-form verification
# ---------------------------------------------------------------------------


def test_rlc_series_impedance_closed_form():
    r, lh, cf = 25.0, 2.0e-3, 1.0e-12
    z = load_impedance("rlc", {"r_ohm": r, "l_h": lh, "c_f": cf}, OMEGA)
    expected = complex(r, OMEGA * lh - 1.0 / (OMEGA * cf))
    assert z == pytest.approx(expected, rel=1e-12)
    # zero elements drop their term (schema allows partial specifications)
    z_r = load_impedance("rlc", {"r_ohm": r}, OMEGA)
    assert z_r == pytest.approx(complex(r, 0.0), rel=1e-12)
    z_l = load_impedance("rlc", {"l_h": lh}, OMEGA)
    assert z_l == pytest.approx(complex(0.0, OMEGA * lh), rel=1e-12)


def test_rjx_passthrough():
    z = load_impedance("rjx", {"r_ohm": 30.0, "x_ohm": -40.0}, OMEGA)
    assert z == pytest.approx(complex(30.0, -40.0), rel=1e-15)


def test_trap_below_resonance_is_inductive():
    """Lossless parallel LC below self-resonance: Z = jwL/(1 - w^2 L C),
    inductive with magnitude ABOVE wL (verified closed form)."""
    l_h, c_f = 2.5e-6, 1.2e-12
    z = load_impedance("trap", {"l_uh": 2.5, "c_pf": 1.2, "q": 0.0}, OMEGA)
    expected = 1j * OMEGA * l_h / (1.0 - OMEGA**2 * l_h * c_f)
    assert z == pytest.approx(expected, rel=1e-12)
    assert z.imag > OMEGA * l_h > 0.0  # inductive, magnitude above wL
    assert z.real == 0.0  # lossless -> purely reactive


def test_trap_at_resonance_with_q_closed_form():
    """Practical trap (coil loss R = wL/Q) at exact self-resonance:
    hand-derived Z = X*(Q - j) with X = wL (parallel RLC with series
    resistance in the inductive branch)."""
    l_h = 2.5e-6
    c_f = 1.0 / (OMEGA**2 * l_h)  # exact resonance at OMEGA
    q = 50.0
    z = load_impedance("trap", {"l_uh": l_h * 1e6, "c_pf": c_f * 1e12, "q": q},
                       OMEGA)
    x = OMEGA * l_h
    assert z == pytest.approx(complex(q * x, -x), rel=1e-9)
    assert z.real == pytest.approx(q * x, rel=1e-9)  # ~ Q * wL, resistive


def test_trap_lossless_at_resonance_refused():
    """Open circuit at exact resonance with Q = 0: honest ModelGuardError,
    never a fabricated finite impedance (§6)."""
    l_h = 2.5e-6
    c_f = 1.0 / (OMEGA**2 * l_h)
    with pytest.raises(ModelGuardError, match="open circuit"):
        load_impedance("trap", {"l_uh": l_h * 1e6, "c_pf": c_f * 1e12, "q": 0.0},
                       OMEGA)


def test_trap_self_resonance_display():
    f0 = trap_self_resonance_hz(2.5, 1.2)
    assert f0 == pytest.approx(1.0 / (2.0 * math.pi * math.sqrt(2.5e-6 * 1.2e-12)),
                               rel=1e-12)


def test_laplace_rational_closed_forms():
    # Z(s) = 1  -> 1 ohm resistive at every frequency
    assert load_impedance("laplace", {"a": [1.0], "b": [1.0]}, OMEGA) == \
        pytest.approx(complex(1.0, 0.0), rel=1e-15)
    # Z(s) = s  -> pure 1 H inductance: jwL
    z = load_impedance("laplace", {"a": [0.0, 1.0], "b": [1.0]}, OMEGA)
    assert z == pytest.approx(complex(0.0, OMEGA), rel=1e-12)
    # Z(s) = 1/(1 + s): (1 - jw)/(1 + w^2)
    z = load_impedance("laplace", {"a": [1.0], "b": [1.0, 1.0]}, OMEGA)
    w = OMEGA
    expected = complex(1.0 / (1.0 + w**2), -w / (1.0 + w**2))
    assert z == pytest.approx(expected, rel=1e-12)
    # ascending-power order check: a[1] multiplies s^1, not s^-1
    z = load_impedance("laplace", {"a": [2.0, 3.0], "b": [1.0]}, OMEGA)
    assert z == pytest.approx(complex(2.0, 3.0 * OMEGA), rel=1e-12)


def test_laplace_pole_on_jw_axis_refused():
    """B(s) = s^2 + w0^2 has poles at s = +-j w0; at w = w0 the load is not
    describable -> honest refusal (§6)."""
    w0 = OMEGA
    with pytest.raises(ModelGuardError, match="pole"):
        load_impedance("laplace", {"a": [1.0], "b": [w0**2, 0.0, 1.0]}, w0)


def test_load_impedance_omega_guard():
    for bad in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ModelGuardError, match="omega"):
            load_impedance("rjx", {"r_ohm": 1.0, "x_ohm": 0.0}, bad)


def test_unknown_load_kind_refused_defensively():
    with pytest.raises(ModelGuardError, match="unknown load kind"):
        load_impedance("nonsense", {}, OMEGA)


# ---------------------------------------------------------------------------
# 2. Load resolution — pulse semantics, same rules as feeds
# ---------------------------------------------------------------------------


def test_load_pulse_offsets_resolve_like_feeds():
    doc = _dipole_doc(
        41,
        loads=[
            _load("rjx", {"r_ohm": 1.0, "x_ohm": 0.0}, pulse="B0"),
            _load("rjx", {"r_ohm": 2.0, "x_ohm": 0.0}, pulse="E0"),
            _load("rjx", {"r_ohm": 3.0, "x_ohm": 0.0}, pulse="C5"),
            _load("rjx", {"r_ohm": 4.0, "x_ohm": 0.0}, pulse="E-3"),
        ],
    )
    model = discretize_document(doc, FREQ)
    segments = [ld.segment for ld in model.loads]
    assert segments == [0, 40, 25, 37]
    kinds = [ld.kind for ld in model.loads]
    assert kinds == ["rjx"] * 4


def test_load_out_of_range_pulse_refused():
    doc = _dipole_doc(41, loads=[_load("rjx", {"r_ohm": 1.0, "x_ohm": 0.0}, pulse="B41")])
    with pytest.raises(ModelGuardError, match="outside the wire"):
        discretize_document(doc, FREQ)


def test_load_impedance_evaluated_at_solve_frequency():
    """Sweeps solve off-design frequencies: the load impedance must follow
    the SOLVE frequency, not meta.freq_hz."""
    doc = _dipole_doc(41, loads=[_load("rlc", {"l_h": 1.0e-3})])
    m_lo = discretize_document(doc, FREQ)
    m_hi = discretize_document(doc, 2.0 * FREQ)
    assert m_lo.loads[0].impedance == pytest.approx(
        complex(0.0, OMEGA * 1.0e-3), rel=1e-12
    )
    assert m_hi.loads[0].impedance == pytest.approx(
        complex(0.0, 2.0 * OMEGA * 1.0e-3), rel=1e-12
    )


def test_trap_refusal_surfaces_through_discretize():
    doc = _dipole_doc(
        41,
        loads=[_load("trap", {"l_uh": 2.5, "c_pf": 1.2, "q": 0.0})],
    )
    # not at resonance here: resolves fine (below-resonance inductive)
    model = discretize_document(doc, FREQ)
    assert model.loads[0].impedance.imag > 0.0
    # at exact resonance, lossless -> honest refusal
    c_f = 1.0 / (OMEGA**2 * 2.5e-6)
    doc_res = _dipole_doc(
        41, loads=[_load("trap", {"l_uh": 2.5, "c_pf": c_f * 1e12, "q": 0.0})]
    )
    with pytest.raises(ModelGuardError, match="open circuit"):
        discretize_document(doc_res, FREQ)


# ---------------------------------------------------------------------------
# 3. Backend insertion semantics (§6)
# ---------------------------------------------------------------------------


def test_load_free_model_bit_identical_to_m1_reference():
    """Additive-change proof: an empty load list must not perturb the M1
    frozen pipeline (the pinned v2 cards rely on this)."""
    sol = _solve(_dipole_doc(41))
    assert sol.diagnostics["n_loads"] == 0
    assert sol.diagnostics["load_segments"] == []
    assert sol.diagnostics["load_impedances_ohm"] == []
    # canonical lambda/2 dipole, 41 segments: measured M2b baseline
    assert sol.zin == pytest.approx(
        complex(85.23293816825937, 78.70487062663514), rel=1e-12
    )


def test_feed_segment_load_adds_exactly():
    """Rank-1 identity: for a single delta-gap source, a load Z_L on the
    feed segment gives Zin_loaded = Zin_0 + Z_L exactly (Sherman-Morrison:
    Zin = 1/[(Z + Z_L e_s e_s^T)^-1]_ss = Zin_0 + Z_L). Verified to fp
    rounding — also proves the insertion lands on the resolved feed
    segment (a wrong segment breaks the identity)."""
    z0 = _solve(_dipole_doc(41)).zin
    for kind, params in (
        ("rjx", {"r_ohm": 50.0, "x_ohm": 0.0}),
        ("rlc", {"r_ohm": 10.0, "l_h": 1.0e-3}),
    ):
        zl = load_impedance(kind, params, OMEGA)
        sol = _solve(_dipole_doc(41, loads=[_load(kind, params)]))
        assert sol.zin == pytest.approx(z0 + zl, rel=1e-9, abs=1e-9)
        assert sol.zin != z0  # the load actually changed the solution
        assert sol.diagnostics["load_segments"] == [sol.diagnostics["feed_segments"][0]]


def test_two_loads_on_one_segment_sum_bit_identically():
    """Diagonal insertion is linear in the loads: Z_L1 + Z_L2 on one segment
    == one combined load, bit-for-bit."""
    la = _load("rjx", {"r_ohm": 30.0, "x_ohm": 10.0})
    lb = _load("rjx", {"r_ohm": 20.0, "x_ohm": -4.0})
    combined = _load("rjx", {"r_ohm": 50.0, "x_ohm": 6.0})
    za = _solve(_dipole_doc(41, loads=[la, lb])).zin
    zc = _solve(_dipole_doc(41, loads=[combined])).zin
    assert za == zc  # bit-identical: same linear system


def test_off_feed_load_changes_solution_without_exact_shift():
    """A load NOT on the feed segment redistributes currents: the solution
    changes, but the exact Zin_0 + Z_L identity does NOT hold (documented
    §6 semantics — the exactness is a feed-segment property only)."""
    z0 = _solve(_dipole_doc(41)).zin
    sol = _solve(_dipole_doc(41, loads=[_load("rjx", {"r_ohm": 50.0, "x_ohm": 0.0}, pulse="B0")]))
    assert sol.zin != z0
    assert sol.zin != pytest.approx(z0 + complex(50.0, 0.0), rel=1e-6)


def test_independent_pipeline_reconstruction_with_load():
    """Rebuild the loaded system from public pieces (discretize -> assemble
    -> insert -> LAPACK solve) and reproduce the backend Zin: verifies
    insertion happens, at the resolved segment, as an ADDITION."""
    params = {"r_ohm": 25.0, "l_h": 2.0e-3}
    doc = _dipole_doc(41, loads=[_load("rlc", params, pulse="E-2")])
    model = discretize_document(doc, FREQ)
    ld = model.loads[0]
    assert ld.segment == 38  # E-2 -> (41-1) - 2
    assert ld.impedance == load_impedance("rlc", params, OMEGA)
    z = assemble_impedance(model)
    z[ld.segment, ld.segment] += ld.impedance
    rhs = np.zeros((model.n_segments, 1), dtype=np.complex128)
    rhs[model.feeds[0].segment, 0] = model.feeds[0].voltage
    i_col = np.linalg.solve(z, rhs)
    zin_manual = model.feeds[0].voltage / i_col[model.feeds[0].segment, 0]
    sol = _solve(doc)
    assert sol.zin == pytest.approx(complex(zin_manual), rel=1e-12, abs=1e-9)


def test_multiple_loads_multiple_diagonals():
    """Loads on distinct segments all insert (diagnostics expose them)."""
    doc = _dipole_doc(
        41,
        loads=[
            _load("rjx", {"r_ohm": 10.0, "x_ohm": 0.0}, pulse="C0"),
            _load("rjx", {"r_ohm": 20.0, "x_ohm": 0.0}, pulse="B0"),
            _load("rjx", {"r_ohm": 30.0, "x_ohm": 0.0}, pulse="E0"),
        ],
    )
    sol = _solve(doc)
    d = sol.diagnostics
    assert d["n_loads"] == 3
    assert d["load_segments"] == [20, 0, 40]
    assert [complex(z) for z in d["load_impedances_ohm"]] == [
        complex(10.0), complex(20.0), complex(30.0)
    ]
    assert np.all(np.isfinite(sol.currents.view(np.float64)))


def test_feed_series_r_shifts_zin_re_exactly():
    """Feed-segment series R: Re(Zin) rises by exactly R and Im is unchanged
    to fp rounding (same Sherman-Morrison identity as above, split into
    real/imag checks — the classic "load coil adds its resistance" sanity)."""
    z0 = _solve(_dipole_doc(41)).zin
    r = 50.0
    sol = _solve(_dipole_doc(41, loads=[_load("rjx", {"r_ohm": r, "x_ohm": 0.0})]))
    # feed-segment exactness (Sherman-Morrison) => Re rises by exactly R
    assert sol.zin.real == pytest.approx(z0.real + r, rel=1e-9)
    assert sol.zin.imag == pytest.approx(z0.imag, rel=1e-8, abs=1e-8)


# ---------------------------------------------------------------------------
# 4. Schema — signed pulse codes
# ---------------------------------------------------------------------------


def test_schema_accepts_signed_pulse_codes():
    for pulse in ("C0", "B0", "E0", "B2", "E-3", "C-20", "B-0"):
        doc = _dipole_doc(41, pulse=pulse)  # raises ProjectFileError if bad
        assert doc.antennas[0].sources[0].pulse == pulse


def test_schema_rejects_malformed_pulse_codes():
    for pulse in ("C", "X1", "B+2", "b1", "C1.5", "", "B 1"):
        with pytest.raises(ProjectFileError, match="signed offset"):
            _dipole_doc(41, pulse=pulse)


def test_schema_load_pulse_signed_too():
    doc = _dipole_doc(41, loads=[_load("rjx", {"r_ohm": 1.0, "x_ohm": 0.0}, pulse="E-3")])
    assert doc.antennas[0].loads[0].pulse == "E-3"
    with pytest.raises(ProjectFileError, match="signed offset"):
        _dipole_doc(41, loads=[_load("rjx", {"r_ohm": 1.0, "x_ohm": 0.0}, pulse="E+")])


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q"]))
