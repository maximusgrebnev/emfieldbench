"""M9j builder-form gates: vquad, triangle, fan, gp, inverted_v,
inverted_l. Every expectation is an INDEPENDENT physics statement
(orientation invariance, small-loop class, junction exactness,
coupling presence), never a value tuned to solver output.

Documented refutation (kept in the public record, CHANGELOG): the
textbook shorthand "top-loading makes an inverted-L electrically
longer (less capacitive)" did NOT hold for our geometry at these
dimensions — the VERTICAL section dominates the monopole moment and
the 90-deg top couple weakly. So the inverted-L gates are SIGN-
AGNOSTIC coupling gates ("the top is not decorative"), not sign
claims; we report what the physics base measures.
"""
from __future__ import annotations

import pytest

from antfieldbench.model import builders
from antfieldbench.model.hashing import document_model_hash
from antfieldbench.solver import get_backend
from antfieldbench.solver.protocol import SolveProblem, SolverOptions

FREQ = 14.05e6
LAM = builders.C_M_PER_S / FREQ


def _zin(doc):
    sol = get_backend("reference_dense").solve(
        SolveProblem(document=doc, freq_hz=FREQ), SolverOptions())
    return complex(sol.zin)


def test_vquad_small_loop_class_and_orientation_invariance():
    """Radiation resistance of an electrically small loop is
    orientation-invariant; both orientations must agree, and the
    small-loop input is inductive (Im > 0, textbook)."""
    lo = _zin(builders.build_loop(FREQ))
    vq = _zin(builders.build_vquad(FREQ))
    assert 0.001 < vq.real < 1.0, vq
    assert vq.imag > 0 and lo.imag > 0, (lo, vq)
    rel = abs(vq.real - lo.real) / lo.real
    assert rel < 0.05, (lo.real, vq.real)


def test_triangle_corners_exact_and_loop_class():
    doc = builders.build_triangle(FREQ, perimeter_lambda=0.1)
    w = doc.to_dict()["antennas"][0]["wires"]
    assert len(w) == 3
    assert w[0]["p2"] == w[1]["p1"]
    assert w[1]["p2"] == w[2]["p1"]
    assert w[2]["p2"] == w[0]["p1"]
    z = _zin(doc)
    assert 0.001 < z.real < 1.0, z
    assert z.imag > 0  # small loop: inductive input


def test_fan_junctions_exact_and_arms_are_coupled():
    one = builders.build_fan(FREQ, [{"angle_deg": 0,
                                     "length": 0.4745 * LAM}])
    w1 = one.to_dict()["antennas"][0]["wires"]
    # Wire 1 is the center feed bridge p_minus -> p_plus; arm halves join its ends
    p_minus, p_plus = w1[0]["p1"], w1[0]["p2"]
    assert w1[1]["p1"] == p_plus
    assert w1[2]["p2"] == p_minus
    z0 = _zin(one)
    assert 50.0 < z0.real < 95.0, z0
    assert abs(z0.imag) < 40.0, z0
    two = builders.build_fan(FREQ, [
        {"angle_deg": 0, "length": 0.4745 * LAM},
        {"angle_deg": 60, "length": 0.4745 * LAM}])
    w2 = two.to_dict()["antennas"][0]["wires"]
    p2_minus, p2_plus = w2[0]["p1"], w2[0]["p2"]
    assert all(w["p1"] == p2_plus or w["p2"] == p2_minus for w in w2[1:])
    z1 = _zin(two)
    assert abs(z1 - z0) > 10.0, (z0, z1)  # the second arm matters
    # True parallel dual-band fan: 14.05 MHz + 28.10 MHz both near resonance
    lam2 = builders.C_M_PER_S / (2.0 * FREQ)
    dual = builders.build_fan(FREQ, [
        {"angle_deg": 0, "length": 0.4745 * LAM},
        {"angle_deg": 25, "length": 0.4745 * lam2},
    ])
    z_14 = _zin(dual)
    z_28 = complex(get_backend("reference_dense").solve(
        SolveProblem(document=dual, freq_hz=2.0 * FREQ), SolverOptions()).zin)
    assert 40.0 < z_14.real < 110.0 and abs(z_14.imag) < 50.0, z_14
    assert 40.0 < z_28.real < 130.0 and abs(z_28.imag) < 70.0, z_28


def test_gp_elevated_physics_and_radial_coupling():
    one = builders.build_gp(FREQ, n_radials=1)
    four = builders.build_gp(FREQ, n_radials=4)
    dd = four.to_dict()
    assert dd["ground"]["mode"] == "real"
    w = dd["antennas"][0]["wires"]
    assert len(w) == 5
    feed = {"x": 0.0, "y": 0.0,
            "z": w[0]["p1"]["z"]}  # all wires share the feed EXACTLY
    assert all(wi["p1"] == feed for wi in w)
    a, b = _zin(one), _zin(four)
    assert a.real > 0 and b.real > 0
    assert a.imag < 0 and b.imag < 0  # electrically SHORT elevated
    # system: strongly capacitive (documented, not fitted)
    assert abs(b - a) > 50.0, (a, b)  # radials are not decorative


def test_gp_on_ground_refused_by_name():
    with pytest.raises(ValueError, match="0.1\\*lambda"):
        builders.build_gp(FREQ, feed_height_m=0.0)
    with pytest.raises(ValueError, match="far end would drop"):
        builders.build_gp(FREQ, radial_length_m=0.4 * LAM,
                          radial_tilt_deg=30.0)


def test_inverted_v_feed_resistance_drops():
    """Standard result: bending a resonant dipole into an inverted-V
    lowers the feed-point resistance; both configurations solve."""
    st = _zin(builders.build_dipole(FREQ))
    iv = _zin(builders.build_inverted_v(FREQ))
    assert iv.real > 20.0, iv
    assert iv.real < 0.7 * st.real, (st, iv)


def test_inverted_l_top_is_not_decorative():
    slim = builders.build_inverted_l(FREQ, height_m=0.20 * LAM,
                                     top_m=0.0373 * LAM)
    topy = builders.build_inverted_l(FREQ, height_m=0.0873 * LAM,
                                     top_m=0.15 * LAM)
    w = topy.to_dict()["antennas"][0]["wires"]
    assert w[0]["p2"] == w[1]["p1"]  # riser/top EXACTLY joined
    a, b = _zin(slim), _zin(topy)
    assert a.real > 0 and b.real > 0
    assert abs(b - a) > 20.0, (a, b)


def test_inverted_l_refuses_missing_split():
    with pytest.raises(ValueError, match="H:T split"):
        builders.build_inverted_l(FREQ, height_m=5.0, top_m=0.0)


def test_cli_new_templates_roundtrip(tmp_path):
    from antfieldbench import cli

    fan = tmp_path / "f.afb.json"
    assert cli.main(["build", "fan", str(fan), "--freq", "14.05e6",
                     f"--arm=0:{0.4745 * LAM:.6f}",
                     "--arm=60:8.0"]) == 0
    assert cli.main(["check", str(fan)]) == 0
    gp = tmp_path / "g.afb.json"
    assert cli.main(["build", "gp", str(gp)]) == 0
    assert cli.main(["check", str(gp)]) == 0
    # inverted_l: refuses to guess the H:T split
    il = tmp_path / "i.afb.json"
    assert cli.main(["build", "inverted_l", str(il)]) == 2
    assert not il.exists()
    assert cli.main(["build", "inverted_l", str(il),
                     "--height", f"{0.2 * LAM:.6f}",
                     "--top", f"{0.0373 * LAM:.6f}"]) == 0


def test_gui_build_new_forms_match_core_exactly():
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")

    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])  # noqa: F841
    from antfieldbench.ui.main_window import build_main_window

    win = build_main_window()
    try:
        assert win.build_antenna(
            "inverted_v", "14050000",
            '{"included_angle_deg": 120}') is True
        assert document_model_hash(win.doc) == document_model_hash(
            builders.build_inverted_v(FREQ, included_angle_deg=120.0))
        assert win.build_antenna("gp", "14050000",
                                 '{"feed_height_m": 0.0}') is False
        assert win.doc is not None  # refusal kept the good document
    finally:
        win.close()
