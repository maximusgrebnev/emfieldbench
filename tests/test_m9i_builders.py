"""M9i builder gates (headless core): every template must come out
guard-valid, solve, and hit PHYSICS windows — never tuned-to-output
assertions, always independent expectations (documented defaults are
approximations, so the windows are honest and loose, and the ones
pinned tight are justified)."""
from __future__ import annotations

import json

import pytest

from antfieldbench.analysis.derived import swr_from_zin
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


def test_dipole_default_physics():
    doc = builders.build_dipole(FREQ)
    assert len(doc.to_dict()["antennas"][0]["wires"]) == 1
    z = _zin(doc)
    assert z.real > 0
    # default length = measured resonance 0.4745 lambda (M8b anchor,
    # taper N=41); with the builder's uniform N=21 discretization the
    # anchor drifts slightly — honest window, not a fitted number
    assert 40.0 < z.real < 120.0, z
    assert 1.0 <= swr_from_zin(z, 50.0) < 2.5, z
    assert abs(z.imag) < 45.0, z


def test_dipole_anchor_exact_discretization_ties_to_m8b():
    doc = builders.build_dipole(FREQ, length_m=10.1254, seg=41)
    z = _zin(doc)
    # the M8b measured anchor re-solved through the BUILDER path:
    # same formulation, same discretization -> near-pure real input
    assert abs(z.imag) < 15.0, z
    assert 60.0 < z.real < 100.0, z


def test_dipole_explicit_length_moves_resonance_direction():
    short = builders.build_dipole(FREQ, length_m=0.40 * LAM)
    long = builders.build_dipole(FREQ, length_m=0.52 * LAM)
    zs, zl = _zin(short), _zin(long)
    # classic sign structure: shorter -> more capacitive (Im < 0
    # relative), longer -> more inductive; ordering is the gate
    assert zs.imag < zl.imag, (zs, zl)


def test_loop_junctions_and_radiation_resistance():
    doc = builders.build_loop(FREQ, perimeter_lambda=0.1)
    dd = doc.to_dict()
    assert len(dd["antennas"][0]["wires"]) == 4
    # corners EXACTLY shared (junction clustering inputs)
    w = dd["antennas"][0]["wires"]
    assert w[0]["p2"] == w[1]["p1"]
    assert w[3]["p2"] == w[0]["p1"]
    z = _zin(doc)
    # card bench-003 class: R_rad(0.1λ loop) ~ 0.0136 ohm; total R
    # (wire loss included) must stay sub-ohm
    assert 0.001 < z.real < 1.0, z


def test_vertical_default_is_at_the_measured_resonance():
    doc = builders.build_vertical(FREQ)
    assert doc.to_dict()["ground"]["mode"] == "perfect"
    z = _zin(doc)
    # image theory: monopole Rin ~ half the free dipole's at the
    # SAME (measured) resonance
    assert 20.0 < z.real < 70.0, z
    assert abs(z.imag) < 30.0, z


def test_yagi_parasitics_are_not_decorative():
    driven_only = builders.build_yagi(
        FREQ, [{"x": 0.0, "length": 0.47 * LAM}])
    full = builders.build_yagi(FREQ, [
        {"x": -0.15 * LAM, "length": 0.49 * LAM},   # reflector
        {"x": 0.0, "length": 0.47 * LAM},           # driver
        {"x": 0.15 * LAM, "length": 0.44 * LAM},    # director
    ], source_index=1)
    z0, z1 = _zin(driven_only), _zin(full)
    assert abs(z1 - z0) > 10.0, (z0, z1)  # coupling is real
    src = full.to_dict()["antennas"][0]["sources"][0]
    assert src["wire"] == 2  # source_index honored


def test_builders_refuse_bad_inputs_by_name():
    with pytest.raises(ValueError, match="perimeter_lambda"):
        builders.build_loop(FREQ, perimeter_lambda=1.0)
    with pytest.raises(ValueError, match="source_index"):
        builders.build_yagi(FREQ, [{"x": 0, "length": 1}],
                            source_index=5)
    with pytest.raises(ValueError, match="element 0"):
        builders.build_yagi(FREQ, [{"x": 0}])
    with pytest.raises(ValueError, match="length"):
        builders.build_dipole(FREQ, length_m=-1)


def test_determinism_same_call_same_hash():
    a = builders.build_dipole(FREQ, length_m=9.9)
    b = builders.build_dipole(FREQ, length_m=9.9)
    assert document_model_hash(a) == document_model_hash(b)


def test_gui_build_path_matches_core_exactly():
    """The GUI Build action must produce the SAME document hash as
    the core/CLI path — no GUI-private geometry."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")

    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])  # noqa: F841
    from antfieldbench.ui.main_window import build_main_window

    win = build_main_window()
    try:
        assert win.build_antenna("dipole", "14050000",
                                 '{"length_m": 9.9}') is True
        assert document_model_hash(win.doc) == document_model_hash(
            builders.build_dipole(FREQ, length_m=9.9))
        # bad params: refused, old document (None) untouched
        assert win.build_antenna("dipole", "x", "{}") is False
        assert win.build_antenna("nope", "14050000", "{}") is False
        # RU dialog title
        win.set_lang("ru")
        dlg = win.open_build_dialog()
        assert "Построить" in dlg.windowTitle()
    finally:
        win.close()


def test_cli_build_roundtrip(tmp_path):
    from antfieldbench import cli

    out = tmp_path / "yag.afb.json"
    rc = cli.main([
        "build", "yagi", str(out), "--freq", "14.05e6",
        # NOTE: negative values need the --opt=value form (argparse
        # would read a leading "-" as an option otherwise)
        f"--element={-0.15 * LAM:.6f}:{0.49 * LAM:.6f}",
        f"--element=0:{0.47 * LAM:.6f}",
        f"--element={0.15 * LAM:.6f}:{0.44 * LAM:.6f}",
        "--source-index", "1"])
    assert rc == 0 and out.is_file()
    dd = json.loads(out.read_text())
    assert len(dd["antennas"][0]["wires"]) == 3
    assert cli.main(["check", str(out)]) == 0
    # guard: existing file not clobbered without --force
    assert cli.main(["build", "dipole", str(out)]) == 2
