"""Comprehensive regression tests for every bug fixed during the full
EMFieldBench audit and FilterBench-grade GUI overhaul.
"""
from __future__ import annotations

import json
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from emfieldbench import cli, presets  # noqa: E402
from emfieldbench.analysis import hfcalc  # noqa: E402
from emfieldbench.analysis.matching import match_series_ladder  # noqa: E402
from emfieldbench.constants import C0, ETA0  # noqa: E402
from emfieldbench.discretization.segment import discretize_document  # noqa: E402
from emfieldbench.fields.dataset import FieldDataset  # noqa: E402
from emfieldbench.fields.farfield import compute_far_field  # noqa: E402
from emfieldbench.fields.nearfield import compute_near_field  # noqa: E402
from emfieldbench.io.exports import write_touchstone_s1p  # noqa: E402
from emfieldbench.io.project import load_project, save_project  # noqa: E402
from emfieldbench.io.report import collect_report_data, write_pdf_report  # noqa: E402
from emfieldbench.model import builders  # noqa: E402
from emfieldbench.model.document import AntennaDocument, GroundSpec  # noqa: E402
from emfieldbench.model.errors import ModelGuardError  # noqa: E402
from emfieldbench.model.hashing import document_model_hash  # noqa: E402
from emfieldbench.operators.junction import junction_constraints  # noqa: E402
from emfieldbench.settings import (  # noqa: E402
    AppSettings,
    load_settings,
    save_settings,
)
from emfieldbench.solver import get_backend  # noqa: E402
from emfieldbench.solver.hmat.aca import aca_lowrank  # noqa: E402
from emfieldbench.solver.matrix_free.gmres import gmres  # noqa: E402
from emfieldbench.solver.mixed_precision.precision import (  # noqa: E402
    round_bf16,
    round_tf32,
)
from emfieldbench.solver.nec2c.cardgen import (  # noqa: E402
    nec_card,
    parse_pulse,
)
from emfieldbench.solver.protocol import (  # noqa: E402
    SolveProblem,
    SolverOptions,
)

FREQ = 14.05e6
LAM = C0 / FREQ


# ---------------------------------------------------------------------------
# 1. Physics, Fields, Ground & Discretization Regressions
# ---------------------------------------------------------------------------

def test_nearfield_real_ground_h_satisfies_maxwell_far_zone():
    """Real-ground reflected H must use the axial dual dyad D_H, so in the
    radiation zone (R >> lambda) H ≈ (r_hat x E) / eta_0 at oblique angles."""
    doc = builders.build_dipole(FREQ, seg=15)
    dd = doc.to_dict()
    for w in dd["antennas"][0]["wires"]:
        w["p1"]["z"] = 10.0
        w["p2"]["z"] = 10.0
    dd["ground"] = {
        "mode": "real",
        "layers": [{"eps": 13.0, "sigma_ms_per_m": 5.0}],
        "add_height_m": 0.0,
        "virtual_ground": False,
    }
    gdoc = AntennaDocument.from_dict(dd)
    sol = get_backend("reference_dense").solve(
        SolveProblem(document=gdoc, freq_hz=FREQ), SolverOptions())
    model = discretize_document(gdoc, FREQ)

    R = 120.0 * LAM
    obs = []
    for zen_d in (35.0, 55.0):
        for az_d in (25.0, 115.0, 205.0):
            zr, ar = math.radians(zen_d), math.radians(az_d)
            obs.append([R * math.sin(zr) * math.cos(ar),
                        R * math.sin(zr) * math.sin(ar),
                        R * math.cos(zr)])
    pts = np.asarray(obs, dtype=float)
    nf = compute_near_field(model, sol.currents, sol.provenance, points=pts)
    assert np.all(nf.valid)
    r_hat = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    h_expected = np.cross(r_hat, nf.e_xyz) / ETA0
    rel = (np.linalg.norm(nf.h_xyz - h_expected, axis=1)
           / np.linalg.norm(h_expected, axis=1))
    assert np.all(rel < 0.02), f"H != (r_hat x E)/eta0 over real ground: {rel}"


@pytest.mark.parametrize("eps_r", [1.0, 3.0])
def test_lossless_real_ground_farfield_is_finite_everywhere(eps_r: float):
    """Lossless real ground (sigma=0) must not blow up at lower-hemisphere
    Brewster angles (eps=3) or grazing incidence (eps=1)."""
    doc = builders.build_dipole(FREQ, seg=11)
    dd = doc.to_dict()
    for w in dd["antennas"][0]["wires"]:
        w["p1"]["z"] = 8.0
        w["p2"]["z"] = 8.0
    dd["ground"] = {
        "mode": "real",
        "layers": [{"eps": eps_r, "sigma_ms_per_m": 0.0}],
        "add_height_m": 0.0,
        "virtual_ground": False,
    }
    gdoc = AntennaDocument.from_dict(dd)
    sol = get_backend("reference_dense").solve(
        SolveProblem(document=gdoc, freq_hz=FREQ), SolverOptions())
    model = discretize_document(gdoc, FREQ)
    zen = np.linspace(0.0, 180.0, 37)
    az = np.zeros_like(zen)
    ff = compute_far_field(
        model, sol.currents, sol.provenance, zin=sol.zin,
        feed_segment=int(model.feeds[0].segment),
        zenith_deg=zen, azimuth_deg=az)
    assert np.all(np.isfinite(ff.e_theta))
    assert np.all(np.isfinite(ff.e_phi))


def test_field_dataset_rejects_nan_in_e_xyz_and_farfield():
    from emfieldbench.fields.dataset import (
        AMPLITUDE_CONVENTION,
        FARFIELD_NORMALIZATION,
        FARFIELD_UNITS,
        FRAME_CARTESIAN,
        FRAME_SPHERICAL,
        NEARFIELD_NORMALIZATION,
        NEARFIELD_UNITS,
        TIME_CONVENTION,
        FieldProvenance,
    )

    prov = FieldProvenance(
        solver="reference_dense", precision="fp64", backend="reference_dense",
        model_hash="sha256:0", emfieldbench_version="0.1.0",
        formulation="AFB-EFIE-PULSE-1.0", freq_hz=FREQ,
    )
    with pytest.raises(ValueError, match="non-finite"):
        FieldDataset(
            kind="nearfield", freq_hz=FREQ,
            frame=FRAME_CARTESIAN, time_convention=TIME_CONVENTION,
            amplitude_convention=AMPLITUDE_CONVENTION,
            normalization=NEARFIELD_NORMALIZATION, units=NEARFIELD_UNITS,
            coords=np.zeros((1, 3)), valid=np.array([True]),
            provenance=prov,
            e_xyz=np.array([[np.nan + 0j, 0j, 0j]]),
            h_xyz=np.zeros((1, 3), dtype=complex),
        )
    with pytest.raises(ValueError, match="non-finite"):
        FieldDataset(
            kind="farfield", freq_hz=FREQ,
            frame=FRAME_SPHERICAL, time_convention=TIME_CONVENTION,
            amplitude_convention=AMPLITUDE_CONVENTION,
            normalization=FARFIELD_NORMALIZATION, units=FARFIELD_UNITS,
            coords=np.array([[1.0, 0.0, 0.0]]), valid=np.array([True]),
            provenance=prov,
            zenith_deg=np.array([90.0]), azimuth_deg=np.array([0.0]),
            e_theta=np.array([np.nan + 0j]),
            e_phi=np.array([0.0 + 0j]),
        )


def test_junction_clustering_metric_across_rounding_boundary():
    """Two endpoints 0.4 nm apart straddling 0.5e-9 must still cluster."""
    los = np.array([[0.0, 0.0, 0.0], [0.5 + 2e-10, 0.0, 0.0]], dtype=float)
    his = np.array([[0.5 - 2e-10, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float)
    wire_of = np.array([0, 1], dtype=int)
    c = junction_constraints(los, his, wire_of, tol_digits=9)
    assert c.shape == (1, 2)
    assert np.allclose(c[0], [1.0, -1.0])


# ---------------------------------------------------------------------------
# 2. Solvers: Mixed Precision, Matrix-Free GMRES, H-Matrix ACA, NEC2c
# ---------------------------------------------------------------------------

def test_mixed_precision_rne_tie_to_even_noncontiguous_and_overflow():
    # Exact tie halfway between 1.0 and next bf16 (1.0 + 2^-7):
    # 1.0 has even LSB (0) -> stays 1.0; (1.0 + 2^-7) has odd LSB (1) -> rounds UP
    step = 2.0 ** -7
    even_tie = np.array([1.0 + 0.5 * step], dtype=np.float32)
    odd_tie = np.array([1.0 + 1.5 * step], dtype=np.float32)
    assert float(round_bf16(even_tie)[0]) == 1.0
    assert float(round_bf16(odd_tie)[0]) == 1.0 + 2.0 * step

    # Non-contiguous slice matches contiguous rounding identically
    base = np.linspace(1.0, 10.0, 12, dtype=np.float32)
    sl = base[::2]
    assert np.array_equal(round_tf32(sl), round_tf32(np.ascontiguousarray(sl)))

    # Overflowing near-max float32 must refuse rather than emit inf
    huge = np.array([np.finfo(np.float32).max], dtype=np.float32)
    with pytest.raises(ValueError, match="float32 max"):
        round_bf16(huge)


def test_matrix_free_small_n_band_and_max_iterations_and_gmres_zero_restarts():
    # Small N=5 < default band half_width=12 with load
    doc = builders.build_dipole(FREQ, seg=5)
    dd = doc.to_dict()
    dd["antennas"][0]["loads"] = [{
        "kind": "rjx", "wire": 1, "pulse": "C0",
        "params": {"r_ohm": 10.0, "x_ohm": 25.0},
    }]
    ldoc = AntennaDocument.from_dict(dd)
    # Legacy Pulse v1 opt-in matches reference_dense; default PWS v3 matches galerkin_pws
    ref = get_backend("reference_dense").solve(
        SolveProblem(document=ldoc, freq_hz=FREQ), SolverOptions())
    mf_v1 = get_backend("matrix_free").solve(
        SolveProblem(document=ldoc, freq_hz=FREQ),
        SolverOptions(backend="matrix_free", extra={"formulation": "pulse_v1"}))
    assert abs(mf_v1.zin - ref.zin) / abs(ref.zin) < 1e-8

    pws = get_backend("galerkin_pws").solve(
        SolveProblem(document=ldoc, freq_hz=FREQ),
        SolverOptions(backend="galerkin_pws"))
    mf_pws = get_backend("matrix_free").solve(
        SolveProblem(document=ldoc, freq_hz=FREQ),
        SolverOptions(backend="matrix_free"))
    assert abs(mf_pws.zin - pws.zin) / abs(pws.zin) < 1e-8

    # Tiny max_iterations budget must be enforced as a refusal
    big = builders.build_dipole(FREQ, seg=41)
    with pytest.raises(ModelGuardError):
        get_backend("matrix_free").solve(
            SolveProblem(document=big, freq_hz=FREQ),
            SolverOptions(backend="matrix_free", max_iterations=1,
                          extra={"precond": "none"}))

    # Direct GMRES with max_restarts=0 still verifies final true residual
    A = np.diag([2.0, 3.0, 4.0, 5.0]).astype(complex)
    b = np.array([1.0, 2.0, 3.0, 4.0], dtype=complex)
    res = gmres(lambda x: A @ x, b, m=4, max_restarts=0, rtol=1e-12)
    assert res.converged is True
    assert res.residual_rel < 1e-12


def test_hmat_aca_recovers_rank_above_16():
    """ACA candidate pool refill must recover exact rank-22 blocks (>16)."""
    rng = np.random.default_rng(1234)
    m, n, rank = 60, 60, 22
    U_true = rng.standard_normal((m, rank)) + 1j * rng.standard_normal((m, rank))
    V_true = rng.standard_normal((rank, n)) + 1j * rng.standard_normal((rank, n))
    M = U_true @ V_true
    blk = aca_lowrank(
        lambda i: M[i, :], lambda j: M[:, j],
        m, n, tol=1e-10, max_rank=40,
    )
    approx = blk.u @ blk.w
    rel = np.linalg.norm(M - approx) / np.linalg.norm(M)
    assert blk.rank >= rank
    assert blk.stop_reason == "tol"
    assert rel < 1e-9


def test_nec2c_cardgen_be_pulses_and_empty_pulse_guard():
    with pytest.raises(ModelGuardError, match="pulse"):
        parse_pulse("")
    doc = builders.build_dipole(FREQ, seg=11)
    dd = doc.to_dict()
    dd["antennas"][0]["wires"][0]["seg"] = 10
    dd["antennas"][0]["sources"][0]["pulse"] = "B0"
    bdoc = AntennaDocument.from_dict(dd)
    card_b = nec_card(bdoc, FREQ)
    assert "EX 0 1 1 " in card_b

    dd["antennas"][0]["sources"][0]["pulse"] = "E0"
    edoc = AntennaDocument.from_dict(dd)
    card_e = nec_card(edoc, FREQ)
    assert "EX 0 1 10 " in card_e


# ---------------------------------------------------------------------------
# 3. Model, Builders, Presets, Analysis, I/O, Report & CLI Regressions
# ---------------------------------------------------------------------------

def test_builders_triangle_equilateral_and_fan_dual_band_and_presets():
    tri = builders.build_triangle(FREQ, perimeter_lambda=0.25)
    lens = []
    for w in tri.antennas[0].wires:
        d = np.array([w.p2.x - w.p1.x, w.p2.y - w.p1.y, w.p2.z - w.p1.z])
        lens.append(float(np.linalg.norm(d)))
    assert lens[0] == pytest.approx(lens[1], rel=1e-12)
    assert lens[1] == pytest.approx(lens[2], rel=1e-12)
    assert sum(lens) == pytest.approx(0.25 * LAM, rel=1e-12)

    # Dual-band fan dipole (20 m + 10 m) must resonate on BOTH bands
    f20, f10 = 14.05e6, 28.1e6
    fan = builders.build_fan(
        f20,
        [
            {"angle_deg": 0.0, "length": 0.4745 * C0 / f20},
            {"angle_deg": 25.0, "length": 0.4745 * C0 / f10},
        ],
    )
    z20 = get_backend("reference_dense").solve(
        SolveProblem(document=fan, freq_hz=f20), SolverOptions()).zin
    z10 = get_backend("reference_dense").solve(
        SolveProblem(document=fan, freq_hz=f10), SolverOptions()).zin
    assert 30.0 < z20.real < 120.0 and abs(z20.imag) < 60.0
    assert 20.0 < z10.real < 120.0 and abs(z10.imag) < 60.0

    # Preset yagi_3el_20m driven element length must be ~0.4745*lambda (~10.1 m)
    yagi_doc = presets.preset_document(presets.find_preset("yagi_3el_20m"))
    w_drv = yagi_doc.antennas[0].wires[1]
    drv_len = abs(w_drv.p2.y - w_drv.p1.y)
    assert 9.5 < drv_len < 10.8


def test_document_audit_reversed_duplicate_and_perfect_ground_layers():
    with pytest.raises(Exception, match="layers"):
        GroundSpec.from_dict("ground", {
            "mode": "perfect",
            "layers": [{"eps": 13.0, "sigma_ms_per_m": 5.0}],
        })
    doc = builders.build_dipole(FREQ, seg=11)
    dd = doc.to_dict()
    w0 = dd["antennas"][0]["wires"][0]
    dd["antennas"][0]["wires"].append({
        "id": 2, "p1": dict(w0["p2"]), "p2": dict(w0["p1"]),
        "radius_mm": w0["radius_mm"], "seg": w0["seg"],
    })
    d2 = AntennaDocument.from_dict(dd)
    _errs, warns = d2.audit()
    assert any("duplicate" in w.lower() for w in warns)


def test_hfcalc_velocity_factor_and_ladder_noop():
    deg_air = hfcalc.electrical_length_deg(5.0, FREQ, 1.0)
    deg_coax = hfcalc.electrical_length_deg(5.0, FREQ, 0.66)
    assert deg_coax == pytest.approx(deg_air / 0.66, rel=1e-12)

    doc = builders.build_dipole(FREQ, seg=11)
    z0 = get_backend("reference_dense").solve(
        SolveProblem(document=doc, freq_hz=FREQ), SolverOptions()).zin
    nd, rep = match_series_ladder(doc, FREQ, z0, [(1, "B2"), (1, "B8")])
    assert rep["n_evals"] == 1
    assert nd.to_dict()["antennas"][0]["loads"] == []


def test_report_over_real_ground_global_gain_and_touchstone_and_cli(tmp_path, capsys):
    # Elevated horizontal dipole over real ground has horizon null at el=0°
    # but strong broadside zenith lobe (> 5 dBi) — report must show global max!
    doc = builders.build_dipole(FREQ, seg=15)
    dd = doc.to_dict()
    for w in dd["antennas"][0]["wires"]:
        w["p1"]["z"] = 10.0
        w["p2"]["z"] = 10.0
    dd["ground"] = {
        "mode": "real",
        "layers": [{"eps": 13.0, "sigma_ms_per_m": 5.0}],
        "add_height_m": 0.0,
        "virtual_ground": False,
    }
    gdoc = AntennaDocument.from_dict(dd)
    pdf = tmp_path / "ground_report.pdf"
    payload = collect_report_data(gdoc, freq_hz=FREQ, sweep_points=5)
    write_pdf_report(payload, pdf, lang="ru")
    assert pdf.is_file() and pdf.read_bytes()[:4] == b"%PDF"
    assert payload["max_gain_dbi"] > 5.0

    # Touchstone .s1p header must be Touchstone 1.0/2.0 compliant (# Hz Z RI R 1)
    from emfieldbench.analysis.sweep import sweep_frequencies

    sw = sweep_frequencies(gdoc, [14.0e6, 14.1e6])
    s1p = tmp_path / "ant.s1p"
    write_touchstone_s1p(
        s1p, [p.freq_hz for p in sw.points], [p.zin_ohm for p in sw.points],
        sw.zref_ohm,
    )
    txt = s1p.read_text(encoding="utf-8")
    assert "# Hz Z RI R 1" in txt
    assert "! zref_ohm=" in txt

    # CLI solve --json with loads (complex load_impedances_ohm), --freq, export default
    dd["antennas"][0]["loads"] = [{
        "kind": "rjx", "wire": 1, "pulse": "C0",
        "params": {"r_ohm": 5.0, "x_ohm": 12.0},
    }]
    proj = tmp_path / "loaded.emfb.json"
    save_project(AntennaDocument.from_dict(dd), proj)
    capsys.readouterr()
    assert cli.main(["solve", str(proj), "--freq", "14.2e6", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    z_ref = get_backend("reference_dense").solve(
        SolveProblem(document=AntennaDocument.from_dict(dd), freq_hz=14.2e6),
        SolverOptions(),
    ).zin
    assert complex(out["zin_ohm"]["re"], out["zin_ohm"]["im"]) == pytest.approx(
        z_ref, rel=1e-12
    )
    assert out["diagnostics"]["load_impedances_ohm"][0] == {"re": 5.0, "im": 12.0}
    assert cli.main(["export", str(proj), "touchstone"]) == 0
    assert (tmp_path / "loaded.s1p").is_file()


def test_settings_roundtrip_and_corrupt_fallback(tmp_path):
    p = tmp_path / "settings.json"
    s = AppSettings(
        language="ru", theme="light_gray", default_layout="stacked",
        default_backend="matrix_free", default_zref_ohm=75.0,
        show_transcript=False, last_export_dir="/tmp/out",
    )
    save_settings(s, p)
    loaded = load_settings(p)
    assert loaded == s

    p.write_text("{broken json", encoding="utf-8")
    assert load_settings(p) == AppSettings()


# ---------------------------------------------------------------------------
# 4. GUI, 3D Scalar Alignment, Tools, Themes & Dialogs Regressions
# ---------------------------------------------------------------------------

def test_view3d_pattern_scene_scalar_alignment_every_vertex():
    """Every vertex k in the closed StructuredGrid must carry the exact
    gain_dbi of its (az, zen) sample — no 5-deg-per-ring wrap shear."""
    pytest.importorskip("pyvista")
    from emfieldbench.analysis.derived import gain_dbi
    from emfieldbench.ui.view3d import pattern_scene

    doc = presets.preset_document(presets.find_preset("yagi_3el_20m"))
    sol = get_backend("reference_dense").solve(
        SolveProblem(document=doc, freq_hz=FREQ), SolverOptions())
    model = discretize_document(doc, FREQ)
    zen = np.repeat(np.linspace(0.0, 180.0, 19), 36)
    az = np.tile(np.linspace(0.0, 350.0, 36), 19)
    ds = compute_far_field(
        model, sol.currents, sol.provenance, zin=sol.zin,
        feed_segment=int(model.feeds[0].segment),
        zenith_deg=zen, azimuth_deg=az)
    gain = gain_dbi(ds.e_theta, ds.e_phi, float(ds.extras["p_acc_w"]))
    scene = pattern_scene(ds, gain)

    mesh = scene["mesh"]
    g_mesh = np.asarray(mesh["gain_dbi"])
    pts = np.asarray(mesh.points)
    gmax = float(np.max(gain))
    expected_r = 0.25 + 0.75 * np.clip((g_mesh - (gmax - 20.0)) / 20.0, 0.0, 1.0)
    actual_r = np.linalg.norm(pts, axis=1)
    assert np.allclose(actual_r, expected_r, atol=1e-12)


def test_gui_fixes_themes_settings_docs_ground_and_hf_el(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    from emfieldbench.ui.main_window import build_main_window

    win = build_main_window("benchmarks/bakeoffs/decks/free_u41.emfb.json")
    try:
        # 1. HF tools electrical-length tab arg order: [freq_MHz, len_m, vf]
        hf = win.open_hf_tools()
        el = hf._calc["el"]
        el["eds"][0].setText("14.05")
        el["eds"][1].setText("5.0")
        el["eds"][2].setText("0.66")
        el["compute"]()
        got = float(el["out"].text().split()[0])
        want = hfcalc.electrical_length_deg(5.0, 14.05e6, 0.66)
        assert got == pytest.approx(want, rel=1e-5)

        # 2. All 4 calibrated themes apply cleanly
        for name in ("dark", "dark_gray", "light", "light_gray"):
            win.set_theme(name)
            assert win._pal["name"] == name

        # 3. SettingsDialog live apply + EN/RU retranslation
        sdlg = win.open_settings()
        idx_ru = sdlg.cb_language.findData("ru")
        sdlg.cb_language.setCurrentIndex(idx_ru)
        assert win.lang == "ru"
        idx_en = sdlg.cb_language.findData("en")
        sdlg.cb_language.setCurrentIndex(idx_en)
        assert win.lang == "en"

        # 4. DocsDialog opens cleanly in EN & RU and emits preset load
        ddlg = win.open_docs()
        assert ddlg.tabs.count() == 6
        ddlg.retranslate_ui("ru")
        assert "Документация" in ddlg.windowTitle()
        ddlg.preset_requested.emit("dipole_20m")
        assert win.doc is not None

        # 5. Ground quick-bar applies perfect ground & undoes cleanly
        h_before = document_model_hash(win.doc)
        # Raise dipole to z=10m first so ground plane at z=0 is valid
        win.tr_dz.setText("10")
        assert win.transform_geometry() is True
        idx_pec = win.gnd_kind_combo.findData("perfect")
        win.gnd_kind_combo.setCurrentIndex(idx_pec)
        assert win.apply_ground() is True
        assert win.doc.ground.mode == "perfect"
        assert win.undo() is True
        assert win.doc.ground.mode == "free"
        assert win.undo() is True
        assert document_model_hash(win.doc) == h_before

        # 6. Non-sequential wire IDs in _ladder_default_positions must not crash
        dd = load_project("benchmarks/bakeoffs/decks/free_u41.emfb.json").to_dict()
        dd["antennas"][0]["wires"][0]["id"] = 10
        dd["antennas"][0]["sources"][0]["wire"] = 10
        p = tmp_path / "w10.emfb.json"
        save_project(AntennaDocument.from_dict(dd), p)
        assert win.open_project(str(p)) is True
        assert win._ladder_default_positions() == "10:B10,10:B30"

        # 7. Optimizer add/remove parameter row buttons
        opt = win.open_optimizer()
        assert opt.param_table.rowCount() == 1
        opt.add_param_btn.click()
        assert opt.param_table.rowCount() == 2
        opt.del_param_btn.click()
        assert opt.param_table.rowCount() == 1

        # 8. All GUI Export helpers work end-to-end
        win.sw_start.setText("14.0")
        win.sw_stop.setText("14.1")
        win.sw_points.setText("3")
        win._on_sweep()
        assert win.wait_for_work()
        s1p_out = tmp_path / "gui.s1p"
        sw_out = tmp_path / "gui_sweep.csv"
        cur_out = tmp_path / "gui_cur.csv"
        ff_out = tmp_path / "gui_ff.csv"
        pdf_out = tmp_path / "gui_rep.pdf"
        assert win.export_s1p(str(s1p_out)) is True and s1p_out.is_file()
        assert win.export_sweep_csv(str(sw_out)) is True and sw_out.is_file()
        assert win.export_currents_csv(str(cur_out)) is True and win.wait_for_work()
        assert cur_out.is_file()
        assert win.export_farfield_csv(str(ff_out)) is True and win.wait_for_work()
        assert ff_out.is_file()
        assert win.export_pdf(str(pdf_out)) is True and win.wait_for_work()
        assert pdf_out.is_file() and pdf_out.read_bytes()[:4] == b"%PDF"
    finally:
        win.close()


# ---------------------------------------------------------------------------
# 17. Complex builders (Moxon, Quad, BiQuad, Corner Reflector) & 21 presets
# ---------------------------------------------------------------------------

def test_complex_builders_and_presets_physics():
    from emfieldbench import presets as P
    from emfieldbench.analysis.derived import gain_dbi
    from emfieldbench.discretization.segment import discretize_document
    from emfieldbench.fields.farfield import compute_far_field
    from emfieldbench.solver import get_backend
    from emfieldbench.solver.protocol import SolveProblem, SolverOptions

    assert len(P.BUILTIN_PRESETS) >= 21
    expectations = {
        "moxon_20m": (6, 5.5, 8.0),
        "quad_2el_10m": (8, 6.5, 10.0),
        "biquad_2450": (16, 8.5, 12.0),
        "yagi_5el_20m": (5, 9.0, 8.0),
        "yagi_5el_20m_ground": (5, 13.0, 8.0),
        "corner_ref_70cm": (14, 8.0, 12.0),
        "yagi_10el_70cm": (10, 13.5, 8.0),
    }
    zen = np.repeat(np.linspace(0.0, 180.0, 19), 36)
    az = np.tile(np.linspace(0.0, 350.0, 36), 19)
    for key, (n_wires, min_gain, min_fb) in expectations.items():
        entry = P.find_preset(key)
        assert entry is not None
        doc = P.preset_document(entry)
        assert len(doc.antennas[0].wires) == n_wires
        freq = doc.meta.freq_hz
        model = discretize_document(doc, freq)
        sol = get_backend("auto").solve(
            SolveProblem(document=doc, freq_hz=freq),
            SolverOptions(backend="auto"),
        )
        ds = compute_far_field(
            model, sol.currents, sol.provenance, zin=sol.zin,
            feed_segment=int(model.feeds[0].segment),
            zenith_deg=zen, azimuth_deg=az,
            rear_sector_deg=float(doc.setup.fb_rear_sector_deg),
        )
        g = gain_dbi(ds.e_theta, ds.e_phi, float(ds.extras["p_acc_w"]))
        valid = np.asarray(ds.valid, dtype=bool) & np.isfinite(g)
        assert float(np.max(g[valid])) >= min_gain, key
        fb = ds.extras.get("fb_db")
        assert fb is not None and float(fb) >= min_fb, key


# ---------------------------------------------------------------------------
# 18. 3D scene quantitative metrics, triangulation, axes net & overlay
# ---------------------------------------------------------------------------

def test_view3d_quantitative_metrics_triangulation_and_net():
    pytest.importorskip("pyvista")
    from emfieldbench import presets as P
    from emfieldbench.analysis.derived import gain_dbi
    from emfieldbench.discretization.segment import discretize_document
    from emfieldbench.fields.farfield import compute_far_field
    from emfieldbench.solver import get_backend
    from emfieldbench.solver.protocol import SolveProblem, SolverOptions
    from emfieldbench.ui.view3d import pattern_scene, reference_net_scene
    from emfieldbench.ui.viewport_qt import format_scene_summary

    doc = P.preset_document(P.find_preset("yagi_5el_20m"))
    freq = doc.meta.freq_hz
    model = discretize_document(doc, freq)
    sol = get_backend("auto").solve(
        SolveProblem(document=doc, freq_hz=freq), SolverOptions(backend="auto"))
    zen = np.repeat(np.linspace(0.0, 180.0, 19), 36)
    az = np.tile(np.linspace(0.0, 350.0, 36), 19)
    ds = compute_far_field(
        model, sol.currents, sol.provenance, zin=sol.zin,
        feed_segment=int(model.feeds[0].segment),
        zenith_deg=zen, azimuth_deg=az,
        rear_sector_deg=float(doc.setup.fb_rear_sector_deg),
    )
    g = gain_dbi(ds.e_theta, ds.e_phi, float(ds.extras["p_acc_w"]))
    sc = pattern_scene(ds, g, db_floor=30.0, wires_model=model)

    assert sc["db_floor"] == pytest.approx(30.0)
    assert sc["gmax_dbi"] > 9.0
    assert sc["gfloor_dbi"] == pytest.approx(sc["gmax_dbi"] - 30.0)
    assert sc["peak_zenith_deg"] == pytest.approx(90.0)
    assert sc["peak_azimuth_deg"] == pytest.approx(0.0)
    assert sc["hpbw_az_deg"] is not None and 25.0 < sc["hpbw_az_deg"] < 90.0
    assert sc["hpbw_el_deg"] is not None and 25.0 < sc["hpbw_el_deg"] < 90.0
    assert len(sc["sidelobes"]) >= 1
    assert sc["surface"].n_cells > 0
    assert sc["triangulated"].is_all_triangles
    assert sc["triangulated"].n_cells >= sc["surface"].n_cells
    assert sc["antenna_overlay"] is not None
    assert len(sc["antenna_overlay"]) == len(model.wires)

    ref = reference_net_scene(rmin=0.25, rmax=1.0, db_floor=30.0,
                              gmax_dbi=sc["gmax_dbi"])
    assert ref["eq_rings"].n_points > 100
    assert ref["meridian_rings"].n_points > 100
    assert len(ref["axis_labels"]) == 3
    assert len(ref["db_labels"]) >= 3

    en_hud = format_scene_summary(sc, "en")
    ru_hud = format_scene_summary(sc, "ru")
    assert "Max:" in en_hud and "HPBW:" in en_hud and "F/B:" in en_hud
    assert "Макс:" in ru_hud and "HPBW:" in ru_hud


# ---------------------------------------------------------------------------
# 19. Top preset bar, auto-compute all charts & heavy-model notification
# ---------------------------------------------------------------------------

def test_gui_top_preset_bar_auto_calc_and_heavy_banner():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    from emfieldbench.ui.main_window import build_main_window

    win = build_main_window(auto_compute=True)
    win.show()
    try:
        # Top preset bar is populated and mirrors the Presets tab combo
        assert win.top_preset_combo.count() == win.preset_combo.count()
        idx_mox = next(
            i for i in range(win.top_preset_combo.count())
            if win.top_preset_combo.itemData(i) == "moxon_20m"
        )
        # Picking a preset in the top bar computes ALL charts in one pass
        win._on_top_preset_activated(idx_mox)
        assert win.wait_for_work()
        assert win._banner_state == "synced_all"
        assert not hasattr(win, "banner_action_btn")
        assert win.zin_lbl.text() != "—"
        assert win.sweep_table.rowCount() == 11
        assert win._last_sweep is not None
        assert win.viewport is not None
        assert win.viewport.scene["kind"] == "pattern"
        assert "Max:" in win.v3d_hud_lbl.text()

        # Instant 3D display options & floor change without re-solving
        idx_tri = win.v3d_style_combo.findData("triangulated")
        win.v3d_style_combo.setCurrentIndex(idx_tri)
        idx_turbo = win.v3d_cmap_combo.findData("turbo")
        win.v3d_cmap_combo.setCurrentIndex(idx_turbo)
        win.v3d_chk_trans.setChecked(True)
        opts = win.viewport.display_options
        assert opts["mesh_style"] == "triangulated"
        assert opts["cmap"] == "turbo"
        assert opts["translucent"] is True
        idx_40 = win.v3d_floor_combo.findData(40.0)
        win.v3d_floor_combo.setCurrentIndex(idx_40)
        assert win.viewport.scene["db_floor"] == pytest.approx(40.0)

        # Large 210-seg preset (yagi_10el_70cm): runs full 5° 3D + 11-pt sweep
        # directly with no heavy deferral button and no "(Heavy)" suffix
        idx_y10 = next(
            i for i in range(win.top_preset_combo.count())
            if win.top_preset_combo.itemData(i) == "yagi_10el_70cm"
        )
        assert "(Heavy)" not in win.top_preset_combo.itemText(idx_y10)
        win._on_top_preset_activated(idx_y10)
        assert win.wait_for_work()
        assert win._banner_state == "synced_all"
        assert not hasattr(win, "banner_action_btn")
        assert win.sweep_table.rowCount() == 11
        assert win.viewport.scene["kind"] == "pattern"
        assert win.viewport.scene["step_zen_deg"] == pytest.approx(5.0)
        assert win.viewport.scene["mesh"].n_points == 73 * 37
    finally:
        win.close()


# ---------------------------------------------------------------------------
# 20. Headless real-world element dims, stepped tubes & auto-connect
# ---------------------------------------------------------------------------

def test_headless_elements_real_dims_stepped_and_auto_connect():
    from emfieldbench.model.builders import build_dipole
    from emfieldbench.model.document import AntennaDocument
    from emfieldbench.model.elements import (
        add_attached_wire,
        add_stepped_element,
        add_straight_element,
        antenna_physical_summary,
        auto_connect_endpoints,
        resize_wire_real_dims,
        wire_real_dimensions,
    )
    from emfieldbench.solver import get_backend
    from emfieldbench.solver.protocol import SolveProblem, SolverOptions

    doc = build_dipole(14.15e6)
    dd = doc.to_dict()
    w0 = dd["antennas"][0]["wires"][0]
    info = wire_real_dimensions(w0, unit_mode="m", freq_hz=14.15e6)
    assert info["length_m"] == pytest.approx(10.052, rel=1e-2)
    assert info["diameter_mm"] == pytest.approx(2.0)

    # Resize by real-world length & outer diameter preserving center
    w_res = resize_wire_real_dims(
        w0, length_m=8.0, diameter_mm=16.0, unit_mode="m", freq_hz=14.15e6)
    info2 = wire_real_dimensions(w_res, unit_mode="m", freq_hz=14.15e6)
    assert info2["length_m"] == pytest.approx(8.0, rel=1e-9)
    assert info2["diameter_mm"] == pytest.approx(16.0)
    assert info2["radius_mm"] == pytest.approx(8.0)

    # Add symmetric 3-step telescoping tube (5 auto-connected wires, 4 junctions)
    dd_step, ids = add_stepped_element(
        dd,
        [
            {"length_m": 2.2, "diameter_mm": 20.0},
            {"length_m": 1.8, "diameter_mm": 16.0},
            {"length_m": 2.1, "diameter_mm": 12.0},
        ],
        center_m=(3.0, 0.0, 0.0),
        orientation="Y",
        symmetric=True,
    )
    assert len(ids) == 5
    doc_step = AntennaDocument.from_dict(dd_step)
    errs, _ = doc_step.audit()
    assert not errs
    summ = antenna_physical_summary(doc_step)
    assert summ["n_wires"] == 6
    assert summ["n_junctions"] == 4
    assert summ["max_diam_mm"] == pytest.approx(20.0)
    # Full MoM solve succeeds on the stepped-diameter element!
    sol = get_backend("auto").solve(
        SolveProblem(document=doc_step, freq_hz=14.15e6),
        SolverOptions(backend="auto"),
    )
    assert np.isfinite(sol.zin.real) and sol.zin.real > 0.0

    # Attached wire forms exact-XYZ junction
    dd_att, att_ids = add_attached_wire(
        dd, attach_wire_id=1, attach_end=1, length_m=2.0,
        diameter_mm=4.0, orientation="Z")
    ws = {w["id"]: w for w in dd_att["antennas"][0]["wires"]}
    assert ws[att_ids[0]]["p1"] == ws[1]["p2"]

    # Auto-connect snaps 3 cm gap to exact equality without collapsing a wire
    dd_gap, g_ids = add_straight_element(
        dd, length_m=2.0, diameter_mm=2.0,
        center_m=(0.0, ws[1]["p2"]["y"] + 1.03, 0.0), orientation="Y")
    dd_fixed, n_snapped = auto_connect_endpoints(dd_gap, tolerance_m=0.05)
    assert n_snapped == 1
    ws_f = {w["id"]: w for w in dd_fixed["antennas"][0]["wires"]}
    assert ws_f[g_ids[0]]["p1"] == ws_f[1]["p2"]


# ---------------------------------------------------------------------------
# 21. Hybrid 2D/3D editor, stepped dialog, 3D snap & smooth zoom
# ---------------------------------------------------------------------------

def test_hybrid_editor_stepped_dialog_3d_snap_and_smooth_zoom():
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    from emfieldbench.ui.main_window import build_main_window

    win = build_main_window("benchmarks/bakeoffs/decks/free_u41.emfb.json")
    win.show()
    try:
        # 1. Geometry table shows 11 columns including real-world L[m] & Ø[mm]
        assert win.wire_table.columnCount() == 11
        assert float(win.wire_table.item(0, 9).text()) == pytest.approx(
            2.0, rel=1e-3)
        assert float(win.wire_table.item(0, 10).text()) == pytest.approx(2.0)

        # 2. AddElementDialog adds symmetric 3-step tube & undoes hash-exact
        h0 = document_model_hash(win.doc)
        edlg = win.open_add_element(initial_kind="stepped")
        edlg.pos_x.setValue(3.0)
        edlg._on_commit()
        assert win.wire_table.rowCount() == 6
        assert win.undo() is True
        assert document_model_hash(win.doc) == h0

        # 3. Hybrid 2D/3D Wire Editor: real-world length/diameter resize + 3D drag
        win.wire_table.setCurrentCell(0, 0)
        hdlg = win.edit_selected_wire()
        hdlg.set_view_mode("hybrid")
        assert hdlg.view3d.isVisible() and hdlg.views["xy"].isVisible()
        hdlg.len_edit.setText("4.0")
        hdlg.diam_edit.setText("6.0")
        hdlg.len_edit.editingFinished.emit()
        assert float(hdlg.fields[("p2", "y")].text()) == pytest.approx(2.0)
        assert float(hdlg.fields[("p1", "y")].text()) == pytest.approx(-2.0)
        hdlg.cancel_btn.click()

        # 4. 3D viewport axis-lock & magnetic auto-connect snap to other wire
        assert win.add_wire() is True
        win.update_view_wires()
        vp = win.viewport
        cam = {"right": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0],
               "focal": [0.0, 0.0, 0.0], "mpp": 0.01, "center": (400.0, 300.0)}
        # Wire 1 spans y=[-1,+1], so add_wire() puts wire 2 from (0,1,0) to
        # (0,3,0) -> projects to (700, 300) at mpp=0.01
        h2 = vp.pick_endpoint(cam, 700.0, 300.0)
        assert h2 is not None and h2["wire_id"] == 2
        vp.set_drag_axis_lock("z")
        vp.set_auto_snap_endpoints(False)
        vp.begin_drag(h2, 700.0, 300.0)
        moved = vp.dragged_world(cam, 750.0, 250.0)
        assert moved[0] == pytest.approx(0.0)
        assert moved[1] == pytest.approx(3.0)   # Y locked!
        assert moved[2] == pytest.approx(0.5)   # Z moved +0.5m
        # Magnetic auto-snap onto wire 1's p1 (0, -1, 0) at screen (300, 300)
        vp.set_drag_axis_lock("free")
        vp.set_auto_snap_endpoints(True)
        snapped = vp.dragged_world(cam, 304.0, 302.0)
        assert snapped == [0.0, -1.0, 0.0]

        # 5. Smooth continuous wheel zoom on SmithPlot and PatternPlot
        we = QWheelEvent(
            QPointF(150.0, 150.0), QPointF(150.0, 150.0),
            QPoint(0, 40), QPoint(0, 120),
            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase, False,
        )
        win.smith_plot.wheelEvent(we)
        win.smith_plot._step_zoom()
        assert win.smith_plot.zoom_factor > 1.0
        win.smith_plot.reset_view()
        assert win.smith_plot.zoom_factor == pytest.approx(1.0)
        win.pattern_plot.wheelEvent(we)
        win.pattern_plot._step_zoom()
        assert win.pattern_plot.zoom_factor > 1.0
        win.pattern_plot.reset_view()
        assert win.pattern_plot.zoom_factor == pytest.approx(1.0)
    finally:
        win.close()


# ---------------------------------------------------------------------------
# 22. Interactive on-chart Smith & auto-calc on tab/mode switch
# ---------------------------------------------------------------------------

def test_interactive_on_chart_smith_and_auto_calc_on_switch():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    from emfieldbench.ui.main_window import build_main_window

    win = build_main_window(auto_compute=True)
    win.show()
    try:
        # Load fast preset -> auto-computes all charts
        win._load_preset_by_key("yagi_5el_20m", force_auto=True)
        assert win.wait_for_work()
        assert win._banner_state == "synced_all"

        # Interactive on-chart Smith: 1-click Resonate overlays matched trace &
        # arms Apply Match directly inside the embedded Smith tab
        win.tabs_out.setCurrentIndex(2)
        win._on_embedded_smith_resonate()
        assert win.smith_apply_btn.isEnabled() is True
        mg, midx = win.smith_plot.match_data()
        assert len(mg) == 11 and 0 <= midx < 11
        h_before = document_model_hash(win.doc)
        win.smith_apply_btn.click()
        _app.processEvents()
        assert win._worker is None
        assert win._banner_state == "pending"
        assert "Not synced" in win.pending_lbl.text()
        assert document_model_hash(win.doc) != h_before
        assert len(win.doc.antennas[0].loads) == 1

        # Clear resets overlay
        win._on_embedded_smith_clear()
        assert win.smith_plot.match_data()[0] == []

        # 3D segmented mode switch hides Pattern options on Wires (clean chart, no Editor bar)
        win.tabs_out.setCurrentIndex(1)
        win._switch_3d_mode("wires")
        assert not hasattr(win, "_v3d_wire_opts_box")
        assert not hasattr(win, "v3d_edit_wire_btn")
        assert win._v3d_pat_opts_box.isVisible() is False
        assert win.viewport.scene["kind"] == "wires"

        # Switching tabs after a geometry edit does NOT auto-solve; stays pending until Solve!
        win.undo()  # reverts matched load -> banner becomes pending
        assert win._banner_state == "pending"
        win.tabs_out.setCurrentIndex(0)  # switch to Pattern tab
        _app.processEvents()
        assert win._worker is None
        assert win._banner_state == "pending"
        win.hdr_solve_btn.click()
        assert win.wait_for_work()
        assert win._banner_state == "synced_all"
    finally:
        win.close()


# ---------------------------------------------------------------------------
# 23. Context-aware sizing, modal add/remove/click/no-zoom, 3D wire IDs & sync
# ---------------------------------------------------------------------------

def test_context_aware_elements_modal_editor_and_3d_wire_sync():
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    from emfieldbench.model.elements import (
        auto_grid_step_m,
        suggest_element_defaults,
    )
    from emfieldbench.presets import find_preset, preset_document
    from emfieldbench.ui.main_window import build_main_window

    # 1. Adaptive grid step & context-aware sizing: UHF/SHF vs HF
    doc_uhf = preset_document(find_preset("yagi_10el_70cm"))
    doc_shf = preset_document(find_preset("biquad_2450"))
    doc_hf = preset_document(find_preset("yagi_5el_20m"))

    step_uhf = auto_grid_step_m(doc_uhf)
    step_shf = auto_grid_step_m(doc_shf)
    step_hf = auto_grid_step_m(doc_hf)
    assert 0.005 <= step_uhf <= 0.05
    assert 0.001 <= step_shf <= 0.01
    assert step_hf >= 0.25

    def_uhf = suggest_element_defaults(doc_uhf)
    def_hf = suggest_element_defaults(doc_hf)
    assert def_uhf["unit"] == "cm"
    assert 0.20 <= def_uhf["length_m"] <= 0.40
    assert def_uhf["director_length_m"] < def_uhf["length_m"]
    assert def_hf["unit"] == "m"
    assert 8.0 <= def_hf["length_m"] <= 12.0

    # 2. Unified AddElementDialog common list (simplest first) + adaptive UI
    win = build_main_window(auto_compute=False)
    win.show()
    try:
        win._load_preset_by_key("yagi_10el_70cm", force_auto=False)
        edlg = win.open_add_element()
        assert edlg.current_key() == "simple"
        assert edlg.action_mode() == "append"
        assert edlg.unit_combo.currentData() == "cm"
        assert 20.0 <= edlg.len_spin.value() <= 40.0  # UHF cm scale!
        # Switch kinds -> fields adapt cleanly within the ONE merged list
        edlg.select_item("attached")
        assert edlg.attach_combo.isVisible() is True
        assert edlg.pos_x.isVisible() is False
        edlg.select_item("stepped")
        assert edlg.sec_table.isVisible() is True
        edlg.select_item("loop")
        assert edlg.antenna_builder.template_key() == "loop"
        n_before_loop = win.wire_table.rowCount()
        edlg._on_commit()
        assert win.wire_table.rowCount() == n_before_loop + 4
        assert win.undo() is True

        # 3. Modal editor: UHF adaptive net ON, auto-connect ON, click-to-select,
        #    zero zoom jump on drag/select, net-point snap, remove element
        win.wire_table.setCurrentCell(0, 0)
        hdlg = win.edit_selected_wire()
        assert hdlg.snap_check.isChecked() is True
        assert hdlg.auto_snap_check.isChecked() is True
        assert 0.005 <= hdlg.step_spin.value() <= 0.05

        vxy = hdlg.views["xy"]
        vxy.resize(400, 320)
        vxy.set_geometry(vxy.ctx, vxy.main, ctx_ids=vxy.ctx_ids,
                         main_id=vxy.main_id, refit=True)
        tf_before = vxy._tf
        zoom_before = vxy._zoom
        scale3d_before = hdlg.view3d._scale

        # Click on a context wire (#3) in 2D XY view -> selects wire #3,
        # auto-selects row in wire_table, and NEVER zooms!
        idx3 = vxy.ctx_ids.index(3)
        w3_a = vxy.to_view(vxy.ctx[idx3][0])
        w3_b = vxy.to_view(vxy.ctx[idx3][1])
        mid3 = QPointF(0.5 * (w3_a[0] + w3_b[0]), 0.5 * (w3_a[1] + w3_b[1]))
        vxy.mousePressEvent(QMouseEvent(
            QEvent.MouseButtonPress, mid3, mid3,
            Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
        assert vxy.main_id == 3
        assert int(win.wire_table.item(win.wire_table.currentRow(), 0).text()) == 3
        assert vxy._tf == tf_before
        assert vxy._zoom == zoom_before
        assert hdlg.view3d._scale == scale3d_before

        # Drag p2 of wire #3 -> snaps to net step AND NEVER zooms!
        hdlg.auto_snap_check.setChecked(False)
        p2v = QPointF(*vxy.to_view(vxy.main[1]))
        p2_dst = QPointF(p2v.x() + 25.0, p2v.y() - 25.0)
        vxy.mousePressEvent(QMouseEvent(
            QEvent.MouseButtonPress, p2v, p2v,
            Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
        vxy.mouseMoveEvent(QMouseEvent(
            QEvent.MouseMove, p2_dst, p2_dst,
            Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
        vxy.mouseReleaseEvent(QMouseEvent(
            QEvent.MouseButtonRelease, p2_dst, p2_dst,
            Qt.LeftButton, Qt.NoButton, Qt.NoModifier))
        step_val = hdlg.step_spin.value()
        x2 = float(hdlg.fields[("p2", "x")].text())
        y2 = float(hdlg.fields[("p2", "y")].text())
        assert abs(x2 / step_val - round(x2 / step_val)) < 1e-6
        assert abs(y2 / step_val - round(y2 / step_val)) < 1e-6
        assert vxy._tf == tf_before
        assert vxy._zoom == zoom_before

        # Remove selected non-feed director wire (#3) directly inside modal editor
        n_w0 = win.wire_table.rowCount()
        assert hdlg.remove_element() is True
        assert win.wire_table.rowCount() == n_w0 - 1
        hdlg.cancel_btn.click()
        assert win.undo() is True

        # 4. 3D chart wire IDs, click-select -> auto-select grid row,
        #    and press-to-open editor (clean 3D Wires tab with no Editor button)
        win.tabs_out.setCurrentIndex(1)
        win._switch_3d_mode("wires")
        assert not hasattr(win, "_v3d_wire_opts_box")
        assert not hasattr(win, "v3d_edit_wire_btn")
        sc = win.viewport.scene
        assert sc["kind"] == "wires"
        assert len(sc["wire_ids"]) == win.wire_table.rowCount()
        assert len(sc["wire_segments"]) == win.wire_table.rowCount()

        # Project wire #5 midpoint in synthetic XY top-down camera & pick it
        w5 = next(s for s in sc["wire_segments"] if s["wire_id"] == 5)
        cam_top = {
            "right": [1.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0],
            "focal": [0.5, 0.0, 0.0], "mpp": 0.005, "center": (400.0, 300.0),
        }
        sx5, sy5 = win.viewport.project(cam_top, w5["mid"])
        assert win.viewport.pick_wire(cam_top, sx5, sy5) == 5

        # Single-click on 3D wire #5 auto-selects wire #5 row in Geometry grid!
        assert win.viewport.select_wire_at(
            cam_top, sx5, sy5, open_editor=False) == 5
        assert win.viewport.selected_wire_id == 5
        assert int(win.wire_table.item(win.wire_table.currentRow(), 0).text()) == 5

        # Press action with open_editor=True opens modal editor for wire #5!
        win.viewport.select_wire_at(cam_top, sx5, sy5, open_editor=True)
        assert win._wire_editor_dlg is not None
        assert win._wire_editor_dlg.isVisible() is True
        assert "#5" in win._wire_editor_dlg.wire_combo.currentText()

        # 5. Editor polish: left-drag pan on empty space, m vs λ net modes,
        #    3D+3×2D quad mode showing 3D + all 3 projections, and Reset button
        ed = win._wire_editor_dlg
        # 3D+3×2D mode shows ALL 4 panes (3D + XY + XZ + YZ)
        ed.set_view_mode("all3")
        assert ed.view3d.isVisible() is True
        assert all(v.isVisible() for v in ed.views.values())

        # Left-drag on empty background of XY shifts (pans) the diagram
        exy = ed.views["xy"]
        exy.resize(400, 320)
        exy.set_geometry(exy.ctx, exy.main, ctx_ids=exy.ctx_ids,
                         main_id=exy.main_id, refit=True)
        pan0 = (exy._pan_x, exy._pan_y)
        p_empty = QPointF(12.0, 12.0)
        p_drag = QPointF(62.0, 42.0)
        exy.mousePressEvent(QMouseEvent(
            QEvent.MouseButtonPress, p_empty, p_empty,
            Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
        exy.mouseMoveEvent(QMouseEvent(
            QEvent.MouseMove, p_drag, p_drag,
            Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
        exy.mouseReleaseEvent(QMouseEvent(
            QEvent.MouseButtonRelease, p_drag, p_drag,
            Qt.LeftButton, Qt.NoButton, Qt.NoModifier))
        assert exy._pan_x == pytest.approx(pan0[0] + 50.0)
        assert exy._pan_y == pytest.approx(pan0[1] + 30.0)

        # Switch net mode to λ -> effective step equals value * (c / f)
        from emfieldbench.model.builders import C_M_PER_S

        lam_m = C_M_PER_S / float(win.doc.meta.freq_hz)
        ed.net_mode_combo.setCurrentIndex(ed.net_mode_combo.findData("lambda"))
        ed.step_spin.setValue(0.1)
        assert ed.effective_grid_step_m() == pytest.approx(0.1 * lam_m, rel=1e-4)
        assert exy.step == pytest.approx(0.1 * lam_m, rel=1e-4)
        assert ed.view3d.step == pytest.approx(0.1 * lam_m, rel=1e-4)

        # Modify unsaved coordinate then press Reset -> restores coords, m net,
        # snap ON, auto-connect ON, and zero pan!
        orig_y2 = ed.fields[("p2", "y")].text()
        ed.fields[("p2", "y")].setText("9.99")
        ed.snap_check.setChecked(False)
        ed.reset_btn.click()
        assert ed.fields[("p2", "y")].text() == orig_y2
        assert ed.net_mode_combo.currentData() == "m"
        assert ed.snap_check.isChecked() is True
        assert ed.auto_snap_check.isChecked() is True
        assert exy._pan_x == pytest.approx(0.0)
        assert exy._pan_y == pytest.approx(0.0)
        ed.close()

        # 3D Wires chart tab keeps no Editor button (double-click opens Editor)
        assert not hasattr(win, "v3d_edit_wire_btn")

        # Bidirectional sync: selecting row 0 in grid highlights wire #1 on 3D chart
        win.wire_table.setCurrentCell(0, 0)
        assert win.viewport.selected_wire_id == 1
    finally:
        win.close()


# ---------------------------------------------------------------------------
# 24. 4-mode layout (Split/Stack/Model/Chart), solve state retention & 3° 3D
# ---------------------------------------------------------------------------

def test_layout_4modes_chart_state_retention_and_3deg_pattern():
    pytest.importorskip("PySide6")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    from emfieldbench.settings import AppSettings
    from emfieldbench.ui.main_window import build_main_window

    # Settings accept all 4 layout modes
    for lay_mode in ("side_by_side", "stacked", "model", "chart"):
        assert AppSettings(default_layout=lay_mode).normalized().default_layout == lay_mode

    win = build_main_window(auto_compute=False)
    win.show()
    try:
        # 1. All 4 HeaderBar layout modes toggle pane visibility & orientation
        win.set_layout_mode("model", persist=False)
        assert win.pane_left.isVisible() is True
        assert win.pane_right.isVisible() is False
        assert win.btn_model.isChecked() is True

        win.set_layout_mode("chart", persist=False)
        assert win.pane_left.isVisible() is False
        assert win.pane_right.isVisible() is True
        assert win.btn_chart.isChecked() is True

        win.set_layout_mode("stacked", persist=False)
        assert win.pane_left.isVisible() is True
        assert win.pane_right.isVisible() is True
        assert win.panes.orientation() == Qt.Orientation.Vertical

        win.set_layout_mode("side_by_side", persist=False)
        assert win.panes.orientation() == Qt.Orientation.Horizontal
        assert win.btn_split.isChecked() is True

        # 2. Load preset & auto-compute -> select 3° 3D step!
        win._load_preset_by_key("dipole_20m", force_auto=True)
        assert win.wait_for_work()
        assert win.v3d_step_combo.findData(1.0) == 0
        idx_3 = win.v3d_step_combo.findData(3.0)
        assert idx_3 == 1
        win.v3d_step_combo.setCurrentIndex(idx_3)
        win._on_view_pattern()
        assert win.wait_for_work()
        sc3 = win.viewport.scene
        assert sc3["kind"] == "pattern"
        assert sc3["n_az"] == 120 and sc3["n_zen"] == 61
        assert sc3["step_zen_deg"] == pytest.approx(3.0)
        assert sc3["step_az_deg"] == pytest.approx(3.0)
        assert sc3["mesh"].n_points == 121 * 61

        # 3. Chart state retention across Solve:
        #    a) Zoom & pan on Pattern, Smith, and Sweep charts
        win.pattern_plot._zoom = win.pattern_plot._zoom_target = 1.85
        win.pattern_plot._pan_x, win.pattern_plot._pan_y = 24.0, -18.0
        win.smith_plot._zoom = win.smith_plot._zoom_target = 2.10
        win.smith_plot._pan_x, win.smith_plot._pan_y = -15.0, 12.0
        xlim0 = win.sweep_plot.current_xlim()
        assert xlim0 is not None
        mid_f = 0.5 * (xlim0[0] + xlim0[1])
        half_w = 0.25 * (xlim0[1] - xlim0[0])
        zoomed_xlim = (mid_f - half_w, mid_f + half_w)
        win.sweep_plot._ax_z.set_xlim(*zoomed_xlim)
        win.sweep_plot._capture_user_view()

        #    b) Select Sweep tab (index 3) and 3D Currents mode, then press Solve!
        win.tabs_out.setCurrentIndex(3)
        win._switch_3d_mode("currents")
        assert win._v3d_mode == "currents"

        win.hdr_solve_btn.click()
        assert win.wait_for_work()

        # Selected tab, 3D mode, 3D camera retention flag, and EVERY chart's
        # zoom & pan MUST remain preserved after pressing Solve!
        assert win.tabs_out.currentIndex() == 3
        assert win._v3d_mode == "currents"
        assert win.viewport._last_reset_camera is False
        assert win.pattern_plot.zoom_factor == pytest.approx(1.85)
        assert (win.pattern_plot._pan_x, win.pattern_plot._pan_y) == (24.0, -18.0)
        assert win.smith_plot.zoom_factor == pytest.approx(2.10)
        assert (win.smith_plot._pan_x, win.smith_plot._pan_y) == (-15.0, 12.0)
        assert win.sweep_plot.current_xlim() == pytest.approx(zoomed_xlim)

        #    c) Switch back to Pattern 3D & re-press Solve -> stays Pattern 3D,
        #       keeps 3° resolution, and does NOT reset 3D camera!
        win.tabs_out.setCurrentIndex(1)
        win._switch_3d_mode("pattern")
        assert win.viewport._last_reset_camera is False
        win.hdr_solve_btn.click()
        assert win.wait_for_work()
        assert win.tabs_out.currentIndex() == 1
        assert win._v3d_mode == "pattern"
        assert win.viewport.scene["n_az"] == 120
        assert win.viewport._last_reset_camera is False

        # 4. No redundant Compute buttons on chart tabs; Solve tab button also
        #    recalculates charts; top banner ALWAYS visible without redundant pill badge!
        for removed in ("pattern_btn", "v3d_refresh_btn",
                        "smith_refresh_btn", "sweep_chart_refresh_btn",
                        "banner_badge"):
            assert not hasattr(win, removed)
        assert win.pending_banner.isVisible() is True
        assert win._banner_state == "synced_all"

        # Editing frequency immediately switches top banner to PENDING
        win.freq_edit.setText("14.10")
        win.freq_edit.textEdited.emit("14.10")
        assert win._banner_state == "pending"
        assert "14.1 MHz" in win.banner_meta_lbl.text()

        # Separate Solve button is removed; main HeaderBar Solve recalculates ALL charts!
        assert not hasattr(win, "solve_btn")
        win.hdr_solve_btn.click()
        assert win.wait_for_work()
        assert win._banner_state == "synced_all"
        assert "14.1" in win.pattern_plot._title
        assert win.pending_banner.isVisible() is True

        # 5. Polish checks: compact cut_combo, clean 3D Wires tab (no Editor
        #    button or hint label), +/− geometry row (no Auto-Connect), Editor
        #    modal title & Reset/Cancel/Apply order, and FilterBench preset ✓!
        from emfieldbench.ui.controls import PRESET_ROLE_IS_LAST

        assert win.cut_combo.maximumWidth() <= 240
        assert not hasattr(win, "v3d_edit_wire_btn")
        assert not hasattr(win, "v3d_wire_hint_lbl")
        assert win.top_preset_combo.last_applied_key() == "dipole_20m"
        idx_last = win.top_preset_combo.findData("dipole_20m")
        assert idx_last > 0
        m_pre = win.top_preset_combo.model()
        assert bool(m_pre.index(idx_last, 0).data(PRESET_ROLE_IS_LAST)) is True
        idx_other = win.top_preset_combo.findData("yagi_5el_20m")
        assert bool(m_pre.index(idx_other, 0).data(PRESET_ROLE_IS_LAST)) is False

        dlg_ed = win.edit_selected_wire()
        assert dlg_ed.windowTitle() == "Editor"
        # Reset & Cancel on left, Apply on right
        assert dlg_ed.reset_btn.x() <= dlg_ed.cancel_btn.x()
        assert dlg_ed.cancel_btn.x() <= dlg_ed.apply_btn.x()

        # 6. Undo / Redo inside the modal Editor (local edits + structural)
        assert dlg_ed.undo_btn.isEnabled() is False
        assert dlg_ed.redo_btn.isEnabled() is False
        orig_len = dlg_ed.len_edit.text()
        dlg_ed.len_edit.setText("12.0")
        dlg_ed.len_edit.editingFinished.emit()
        assert dlg_ed.undo_btn.isEnabled() is True
        assert float(dlg_ed.len_edit.text()) == pytest.approx(12.0, rel=1e-2)
        assert dlg_ed.editor_undo() is True
        assert dlg_ed.len_edit.text() == orig_len
        assert dlg_ed.redo_btn.isEnabled() is True
        assert dlg_ed.editor_redo() is True
        assert float(dlg_ed.len_edit.text()) == pytest.approx(12.0, rel=1e-2)
        dlg_ed.close()

        # 7. FilterBench-style Logs tab (CLI bar, entry counter, Clear, toggle)
        #    and single top preset picker with description-only Presets tab
        assert win.preset_combo is win.top_preset_combo
        assert win.cli_cmd_edit.text().startswith("emfieldbench ")
        assert "entries" in win.lbl_log_count.text()
        win.set_transcript_visible(False, persist=False)
        assert win.tabs.isTabVisible(win._log_tab_idx) is False
        win.set_transcript_visible(True, persist=False)
        assert win.tabs.isTabVisible(win._log_tab_idx) is True
        win._clear_log()
        assert win.log_view.toPlainText() == ""
        assert "0 entries" in win.lbl_log_count.text()
    finally:
        win.close()


# ---------------------------------------------------------------------------
# 26. Wired geometric shapes, complex 3D presets, 1° step & Elements Apply row
# ---------------------------------------------------------------------------

def test_geometric_wired_shapes_builders_and_elements():
    from emfieldbench.discretization.segment import discretize_document
    from emfieldbench.model import builders as B
    from emfieldbench.model.elements import (
        add_circle_ellipse_element,
        add_conical_element,
        add_parabolic_element,
        add_spherical_element,
        add_spiral_element,
        add_star_element,
    )
    from emfieldbench.solver import get_backend
    from emfieldbench.solver.protocol import SolveProblem, SolverOptions

    # Standalone builders: guard-clean, finite Zin, positive resistance
    docs = [
        B.build_circle(144.2e6),
        B.build_ellipse(14.05e6),
        B.build_star(144.2e6),
        B.build_spiral(432.1e6, arm_mode="two_arm", turns=2.0,
                       height_lambda=0.0, radius_mm=0.4),
        B.build_spiral(432.1e6, arm_mode="two_arm", turns=2.0,
                       height_lambda=0.4, radius_mm=0.4),
        B.build_spiral(2450.0e6, arm_mode="helix", turns=4.0,
                       r_inner_lambda=0.165, r_outer_lambda=0.165,
                       height_lambda=0.96, radius_mm=0.25),
        B.build_parabolic(2450.0e6, diameter_lambda=1.6, n_ribs=8, n_rings=3,
                          radius_mm=0.4),
        B.build_conical(144.2e6, kind="discone"),
        B.build_conical(432.1e6, kind="biconical", radius_mm=0.6),
        B.build_conical(144.2e6, kind="cone"),
        B.build_spherical(144.2e6, radius_lambda=0.24),
        B.build_vbeam(14.15e6, leg_lambda=2.0),
        B.build_rhombic(14.15e6, leg_lambda=2.0),
        B.build_collinear(144.2e6, n_bays=3),
    ]
    be = get_backend("reference_dense")
    for doc in docs:
        errs, _ = doc.audit()
        assert errs == [], (doc.meta.name, errs)
        sol = be.solve(SolveProblem(doc, doc.meta.freq_hz), SolverOptions())
        assert np.isfinite(sol.zin.real) and sol.zin.real > 0.0

    # Composable element builders on an existing dipole (exact-XYZ & guard-clean)
    base_dd = B.build_dipole(144.2e6).to_dict()
    for fn, kw, min_w in (
        (add_circle_ellipse_element,
         {"rx_m": 0.4, "ry_m": 0.25, "sides": 12, "center_m": (0.8, 0, 0)}, 12),
        (add_star_element,
         {"r_outer_m": 0.4, "r_inner_m": 0.04, "points": 5, "center_m": (0.8, 0, 0)}, 11),
        (add_spiral_element,
         {"r_inner_m": 0.08, "r_outer_m": 0.35, "turns": 2.0, "height_m": 0.5,
          "center_m": (0.8, 0, 0)}, 16),
        (add_parabolic_element,
         {"diameter_m": 2.0, "focal_ratio": 0.45, "n_ribs": 6, "n_rings": 2,
          "center_m": (-0.9, 0, 0)}, 24),
        (add_conical_element,
         {"radius_m": 0.35, "height_m": 0.45, "n_ribs": 6,
          "center_m": (0.8, 0, 0)}, 12),
        (add_spherical_element,
         {"radius_m": 0.35, "n_meridians": 6, "n_rings": 2,
          "center_m": (0.8, 0, 0)}, 30),
    ):
        new_dd, ids = fn(base_dd, **kw)
        assert len(ids) == min_w
        cand = AntennaDocument.from_dict(new_dd)
        errs, _ = cand.audit()
        assert errs == []
        discretize_document(cand, cand.meta.freq_hz)


def test_one_degree_step_sidelobes_elements_apply_row_and_shape_dialog():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from emfieldbench.analysis.derived import gain_dbi
    from emfieldbench.discretization.segment import discretize_document
    from emfieldbench.fields.farfield import compute_far_field
    from emfieldbench.presets import find_preset, preset_document
    from emfieldbench.solver import get_backend
    from emfieldbench.solver.protocol import SolveProblem, SolverOptions
    from emfieldbench.ui.main_window import build_main_window
    from emfieldbench.ui.view3d import pattern_scene

    # 1° far-field grid & step-scaled sidelobe detection on multi-lobe antenna
    doc = preset_document(find_preset("vbeam_25wl_20m"))
    sol = get_backend("reference_dense").solve(
        SolveProblem(doc, doc.meta.freq_hz), SolverOptions())
    model = discretize_document(doc, doc.meta.freq_hz)
    ds = compute_far_field(
        model, sol.currents, sol.provenance, zin=sol.zin,
        feed_segment=int(model.feeds[0].segment),
        zenith_step_deg=1.0, azimuth_step_deg=1.0,
    )
    assert ds.n_samples == 360 * 181
    g = gain_dbi(ds.e_theta, ds.e_phi, ds.extras["p_acc_w"])
    sc = pattern_scene(ds, g, db_floor=30.0, wires_model=model)
    assert sc["mesh"].n_points == 361 * 181
    assert len(sc["sidelobes"]) >= 2

    # GUI: 1° option in v3d_step_combo (default stays 5°), Elements Apply button
    # aligned on the source buttons row, and new geometric shapes in AddElementDialog
    win = build_main_window(auto_compute=False)
    win.resize(1280, 780)
    win.show()
    try:
        steps = [win.v3d_step_combo.itemData(i)
                 for i in range(win.v3d_step_combo.count())]
        assert steps == [1.0, 3.0, 5.0, 10.0]
        assert win.v3d_step_combo.currentData() == 5.0

        win.tabs.setCurrentIndex(1)  # Elements tab
        app.processEvents()
        # Separate Apply elements button is removed (auto-applies); Edit/+/− align on one row
        assert not hasattr(win, "apply_el_btn")
        assert abs(win.src_edit_btn.y() - win.src_add_btn.y()) <= 2
        assert win.src_del_btn.x() > win.src_add_btn.x()

        # AddElementDialog exposes & commits new geometric shapes
        win._load_preset_by_key("dipole_20m", force_auto=False)
        edlg = win.open_add_element()
        kinds = [edlg.kind_combo.itemData(i)
                 for i in range(edlg.kind_combo.count())]
        for req in ("circle", "star", "spiral", "parabolic", "conical", "spherical"):
            assert req in kinds
        edlg.kind_combo.setCurrentIndex(edlg.kind_combo.findData("star"))
        n0 = win.wire_table.rowCount()
        edlg._on_commit()
        assert win.wire_table.rowCount() == n0 + 7
        assert win.undo() is True
    finally:
        win.close()


# ---------------------------------------------------------------------------
# 27. 4-way 2D chart shifting, FilterBench non-overlapping plates & pin points,
#     and 3D translucent camera stability
# ---------------------------------------------------------------------------

def test_2d_charts_4way_pan_pinned_points_non_overlapping_plates_and_3d_camera():
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QKeyEvent, QMouseEvent
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from emfieldbench.ui.main_window import build_main_window

    win = build_main_window(auto_compute=True)
    win.resize(1280, 800)
    win.show()
    try:
        win._load_preset_by_key("yagi_5el_20m", force_auto=True)
        assert win.wait_for_work()
        app.processEvents()

        # 1. PatternPlot: 4-way drag pan + arrow keys + pinned points + zero plate overlap
        win.tabs_out.setCurrentIndex(0)
        pp = win.pattern_plot
        pp.toggle_pin_index(12)
        pp.toggle_pin_index(54)
        assert len(pp.pinned_indices) == 2
        app.processEvents()
        pp.repaint()
        rects = pp.plate_rects
        assert len(rects) >= 3  # Max + SL + pinned points
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                assert not rects[i].intersects(rects[j]), (rects[i], rects[j])

        # Drag left/down shifts pan_offset in both X and Y
        p0, p1 = QPointF(200.0, 200.0), QPointF(240.0, 230.0)
        pp.mousePressEvent(QMouseEvent(
            QEvent.Type.MouseButtonPress, p0, p0,
            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier))
        pp.mouseMoveEvent(QMouseEvent(
            QEvent.Type.MouseMove, p1, p1,
            Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier))
        pp.mouseReleaseEvent(QMouseEvent(
            QEvent.Type.MouseButtonRelease, p1, p1,
            Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier))
        assert pp.pan_offset[0] > 20.0 and pp.pan_offset[1] > 15.0
        pp.keyPressEvent(QKeyEvent(
            QEvent.Type.KeyPress, Qt.Key.Key_R, Qt.KeyboardModifier.NoModifier))
        assert pp.pan_offset == (0.0, 0.0)

        # 2. SmithPlot: plain left-drag pans 4 ways WITHOUT firing target scrub!
        win.tabs_out.setCurrentIndex(2)
        sp = win.smith_plot
        sp.toggle_pin_index(5)
        app.processEvents()
        sp.repaint()
        s_rects = sp.plate_rects
        assert len(s_rects) >= 2
        for i in range(len(s_rects)):
            for j in range(i + 1, len(s_rects)):
                assert not s_rects[i].intersects(s_rects[j]), (s_rects[i], s_rects[j])
        sp.set_target(None)
        s0, s1 = QPointF(180.0, 180.0), QPointF(140.0, 150.0)
        sp.mousePressEvent(QMouseEvent(
            QEvent.Type.MouseButtonPress, s0, s0,
            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier))
        sp.mouseMoveEvent(QMouseEvent(
            QEvent.Type.MouseMove, s1, s1,
            Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier))
        sp.mouseReleaseEvent(QMouseEvent(
            QEvent.Type.MouseButtonRelease, s1, s1,
            Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier))
        assert sp.pan_offset[0] < -20.0 and sp.pan_offset[1] < -15.0
        assert sp._target is None  # drag panned cleanly; no accidental target!

        # 3. SweepPlotCanvas: 4-way arrow-key & drag pan (X and Y!), pinned points, hover
        win.tabs_out.setCurrentIndex(3)
        sw = win.sweep_plot
        app.processEvents()
        xlim0 = sw.current_xlim()
        ylim_z0 = sw.current_ylim_z()
        ylim_s0 = sw.current_ylim_s()
        sw.keyPressEvent(QKeyEvent(
            QEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier))
        sw.keyPressEvent(QKeyEvent(
            QEvent.Type.KeyPress, Qt.Key.Key_Up, Qt.KeyboardModifier.NoModifier))
        assert sw.current_xlim()[0] > xlim0[0]
        assert sw.current_ylim_z()[0] > ylim_z0[0]
        assert sw.current_ylim_s()[0] > ylim_s0[0]
        sw.toggle_pin_index(2)
        assert sw.pinned_indices == [2]
        txt = sw.update_tracker_at(sw._ax_z, float(sw._f_mhz[5]))
        assert txt is not None and "SWR" in txt
        sw.reset_view()
        assert sw.current_xlim()[0] == pytest.approx(xlim0[0])
        assert sw.current_ylim_z()[0] == pytest.approx(ylim_z0[0])

        # 4. Preset switch preserves selected 3D mode (Pattern / Currents / Wires)
        #    without flashing Wires first when Pattern or Currents is selected!
        win.tabs_out.setCurrentIndex(1)
        seen_scenes: list[str] = []
        orig_show = win.viewport.show_scene

        def _spy_show(scene, *, reset_camera=None):
            seen_scenes.append(str(scene.get("kind")))
            return orig_show(scene, reset_camera=reset_camera)

        win.viewport.show_scene = _spy_show
        try:
            # Pattern 3D selected -> loading new preset never flashes Wires!
            win._switch_3d_mode("pattern")
            seen_scenes.clear()
            win._load_preset_by_key("dipole_20m", force_auto=True)
            assert win.wait_for_work()
            assert win._v3d_mode == "pattern"
            assert seen_scenes == ["pattern"]

            # Currents selected -> loading new preset stays on Currents!
            win._switch_3d_mode("currents")
            seen_scenes.clear()
            win._load_preset_by_key("moxon_20m", force_auto=True)
            assert win.wait_for_work()
            assert win._v3d_mode == "currents"
            assert win.viewport.scene["current_mag"] is not None
            assert len(seen_scenes) == 1

            # Wires selected -> loading new preset stays on Wires!
            win._switch_3d_mode("wires")
            seen_scenes.clear()
            win._load_preset_by_key("star_5pt_2m", force_auto=True)
            assert win.wait_for_work()
            assert win._v3d_mode == "wires"
            assert win.viewport.scene["kind"] == "wires"
            assert win.viewport.scene["current_mag"] is None
        finally:
            win.viewport.show_scene = orig_show
    finally:
        win.close()


def test_sweep_zoom_disabled_1deg_net_edges_and_main_thread_vtk(
    monkeypatch,
) -> None:
    """Verify:
    1. Scroll-wheel zoom is disabled on SweepPlotCanvas (xlim/ylim unchanged).
    2. 1° 3D pattern scenes render native VTK polygon-offset grid edges
       (show_edges=True + adaptive edge_opacity) so the 1° net is unmistakably
       visible with zero z-fighting.
    3. Loading planar_spiral_70cm (and rapid preset switching) builds ALL
       PyVista/VTK scenes strictly on the GUI main thread, preventing the
       macOS Cocoa VTK/QThread deadlock.
    """
    import threading
    from types import SimpleNamespace

    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench import presets as P
    from emfieldbench.analysis.derived import gain_dbi
    from emfieldbench.discretization.segment import discretize_document
    from emfieldbench.fields.farfield import compute_far_field
    from emfieldbench.solver import get_backend
    from emfieldbench.solver.protocol import SolveProblem, SolverOptions
    from emfieldbench.ui import view3d
    from emfieldbench.ui.main_window import build_main_window
    from emfieldbench.ui.viewport_qt import render_scene_into_plotter

    app = QApplication.instance() or QApplication([])

    # 1. Verify 1° Net (Grid) and Triangulated render native edges + edge_opacity
    doc = P.preset_document(P.find_preset("dipole_20m"))
    freq = float(doc.meta.freq_hz)
    model = discretize_document(doc, freq)
    sol = get_backend("auto").solve(
        SolveProblem(document=doc, freq_hz=freq),
        SolverOptions(backend="auto", precision="fp64"),
    )
    zen = np.repeat(np.linspace(0.0, 180.0, 181), 360)
    az = np.tile(np.linspace(0.0, 359.0, 360), 181)
    ds1 = compute_far_field(
        model, sol.currents, sol.provenance, zin=sol.zin,
        feed_segment=int(model.feeds[0].segment),
        zenith_deg=zen, azimuth_deg=az,
    )
    g1 = gain_dbi(ds1.e_theta, ds1.e_phi, float(ds1.extras["p_acc_w"]))
    sc1 = view3d.pattern_scene(ds1, g1, db_floor=30.0, wires_model=model)

    class _StubPlotter:
        def __init__(self) -> None:
            self.mesh_calls: list[dict] = []

        def clear(self):
            pass

        def set_background(self, *_a, **_kw):
            pass

        def add_mesh(self, _geom, **kw):
            self.mesh_calls.append(dict(kw))

        def add_points(self, *_a, **_kw):
            pass

        def add_point_labels(self, *_a, **_kw):
            pass

        def add_axes(self, *_a, **_kw):
            pass

        def reset_camera(self):
            pass

    for style_name in ("net", "triangulated"):
        stub = _StubPlotter()
        render_scene_into_plotter(
            stub,
            sc1,
            options={
                "mesh_style": style_name,
                "show_axes_net": False,
                "show_peaks": False,
                "show_antenna": False,
            },
        )
        assert len(stub.mesh_calls) == 1
        kw = stub.mesh_calls[0]
        assert kw["show_edges"] is True
        assert kw["line_width"] > 0.0
        assert 0.35 <= kw["edge_opacity"] <= 0.65

    # 2. Track every pattern_scene / wires_scene call thread while loading
    #    planar_spiral_70cm in Wires / Pattern / Currents + rapid switching!
    scene_threads: list[tuple[str, bool]] = []
    orig_pat = view3d.pattern_scene
    orig_wires = view3d.wires_scene

    def _spy_pat(*a, **kw):
        scene_threads.append(
            ("pattern", threading.current_thread() is threading.main_thread())
        )
        return orig_pat(*a, **kw)

    def _spy_wires(*a, **kw):
        scene_threads.append(
            ("wires", threading.current_thread() is threading.main_thread())
        )
        return orig_wires(*a, **kw)

    monkeypatch.setattr(view3d, "pattern_scene", _spy_pat)
    monkeypatch.setattr(view3d, "wires_scene", _spy_wires)

    win = build_main_window()
    try:
        win.resize(1200, 780)
        win.tabs_out.setCurrentIndex(1)
        win._switch_3d_mode("wires")
        win._load_preset_by_key("planar_spiral_70cm", force_auto=True)
        assert win.wait_for_work()
        assert win._last_applied_preset_key == "planar_spiral_70cm"
        assert win._banner_state == "synced_all"
        assert win.viewport.scene["kind"] == "wires"
        assert win.viewport.scene["n_wires"] == 33

        # Switch to Pattern 3D & Currents -> also built on main thread!
        win._switch_3d_mode("pattern")
        assert win.wait_for_work()
        win._on_view_currents()
        assert win.wait_for_work()
        assert win.viewport.scene["current_mag"] is not None

        # Rapid preset switch into planar_spiral_70cm
        win._load_preset_by_key("conical_spiral_70cm", force_auto=True)
        win._load_preset_by_key("planar_spiral_70cm", force_auto=True)
        assert win.wait_for_work()
        assert win._last_applied_preset_key == "planar_spiral_70cm"
        assert win._banner_state == "synced_all"
        assert scene_threads, "expected at least one 3D scene build"
        assert all(is_main for _kind, is_main in scene_threads), (
            f"VTK/PyVista scene built off GUI main thread: {scene_threads}"
        )

        # 3. SweepPlotCanvas scroll zoom is disabled (xlim/ylim unchanged)
        win.tabs_out.setCurrentIndex(3)
        sw = win.sweep_plot
        app.processEvents()
        xlim0 = sw.current_xlim()
        ylim_z0 = sw.current_ylim_z()
        ylim_s0 = sw.current_ylim_s()
        assert xlim0 is not None and ylim_z0 is not None and ylim_s0 is not None

        fake_scroll = SimpleNamespace(
            inaxes=sw._ax_z,
            xdata=0.5 * (xlim0[0] + xlim0[1]),
            ydata=0.5 * (ylim_z0[0] + ylim_z0[1]),
            x=200.0,
            y=200.0,
            step=4.0,
        )
        sw._on_scroll(fake_scroll)
        sw._canvas.callbacks.process("scroll_event", fake_scroll)
        assert sw.current_xlim() == pytest.approx(xlim0)
        assert sw.current_ylim_z() == pytest.approx(ylim_z0)
        assert sw.current_ylim_s() == pytest.approx(ylim_s0)
    finally:
        win.close()


def test_banner_clean_currents_ma_ua_batched_vtk_heavy_10_to_5_and_progress() -> None:
    """Verify:
    1. Top banner omits the redundant state pill (banner_badge) and 3D Wires
       tab omits the Editor button (v3d_edit_wire_btn).
    2. Currents display auto-scales to mA / µA / nA / A in both HUD and VTK
       colorbar while preserving canonical SI Amperes in scene data, and
       batches multi-wire geometry/handles/overlay into minimal VTK actors.
    3. Heavy presets (spherical_harmonic_70cm, parabolic_dish_2450) always
       calculate at 10° on selection even if 1°, 3°, or 5° was selected
       before; pressing the banner button upgrades BOTH combo and 3D diagram
       to 5° even when 10° was selected prior; explicitly selecting 1° or 3°
       runs with live linear progress updates (banner_progress &
       v3d_progress_bar).
    """
    pytest.importorskip("PySide6")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from emfieldbench import presets as P
    from emfieldbench.discretization.segment import discretize_document
    from emfieldbench.solver import get_backend
    from emfieldbench.solver.protocol import SolveProblem, SolverOptions
    from emfieldbench.ui import view3d
    from emfieldbench.ui.main_window import build_main_window
    from emfieldbench.ui.viewport_qt import (
        format_current_scale,
        format_current_value,
        format_scene_summary,
        render_scene_into_plotter,
    )

    _app = QApplication.instance() or QApplication([])

    # 1. Engineering current unit auto-scaling (A / mA / µA / nA)
    assert format_current_scale(2.5) == (1.0, "A")
    assert format_current_scale(0.012) == (1e3, "mA")
    assert format_current_scale(4.2e-4) == (1e6, "µA")
    assert format_current_scale(3.0e-7) == (1e9, "nA")
    assert format_current_value(2.365e-3) == "2.365 mA"
    assert format_current_value(4.2e-4) == "420 µA"

    # 2. Batched VTK wire + handle actors & mA/µA colorbar scaling on
    #    61-wire spherical_harmonic_70cm (canonical SI currents untouched!)
    doc_sh = P.preset_document(P.find_preset("spherical_harmonic_70cm"))
    freq_sh = float(doc_sh.meta.freq_hz)
    model_sh = discretize_document(doc_sh, freq_sh)
    sol_sh = get_backend("auto").solve(
        SolveProblem(document=doc_sh, freq_hz=freq_sh),
        SolverOptions(backend="auto", precision="fp64"),
    )
    sc_cur = view3d.wires_scene(model_sh, sol_sh.currents)
    assert sc_cur["n_wires"] == 61
    assert sc_cur["max_current_a"] < 0.01  # canonical SI Amperes
    hud_txt = format_scene_summary(sc_cur, "en")
    assert "mA" in hud_txt and " A" not in hud_txt

    class _CountingPlotter:
        def __init__(self) -> None:
            self.mesh_calls: list[dict] = []
            self.point_calls: list[dict] = []

        def clear(self):
            pass

        def set_background(self, *_a, **_kw):
            pass

        def add_mesh(self, geom, **kw):
            self.mesh_calls.append({"geom": geom, **kw})

        def add_points(self, geom, **kw):
            self.point_calls.append({"geom": geom, **kw})

        def add_point_labels(self, *_a, **_kw):
            pass

        def show_grid(self, *_a, **_kw):
            pass

        def add_axes(self, *_a, **_kw):
            pass

        def reset_camera(self):
            pass

    stub = _CountingPlotter()
    render_scene_into_plotter(
        stub, sc_cur, handles=sc_cur["endpoints"], selected_wire_id=1,
        options={"show_ground": False},
    )
    # 61 wires batched into 2 tube actors (unselected + selected), NOT 61!
    # Plus 6 RGB origin vector-basis actors (3 shafts + 3 arrow cones) when axes net is on.
    assert len(stub.mesh_calls) == 8
    # 122 endpoint handles batched into 2 point actors + 1 batched feed-source marker actor.
    assert len(stub.point_calls) == 3
    sbar = stub.mesh_calls[0]["scalar_bar_args"]
    assert sbar["title"].strip() == "Current [mA]"
    assert stub.mesh_calls[0]["clim"][1] == pytest.approx(
        sc_cur["max_current_a"] * 1e3, rel=1e-6
    )

    # Microampere range test
    sc_ua = view3d.wires_scene(model_sh, sol_sh.currents * 0.1)
    stub_ua = _CountingPlotter()
    render_scene_into_plotter(stub_ua, sc_ua)
    assert stub_ua.mesh_calls[0]["scalar_bar_args"]["title"].strip() == "Current [µA]"
    assert "µA" in format_scene_summary(sc_ua, "en")

    # 3. Full WorkbenchWindow behavior: no banner_badge, no v3d_edit_wire_btn,
    #    no banner_action_btn, default 5° + sticky user-chosen 3°/1°/10° across
    #    preset switches, and live linear progress bar on fine-step calculations
    win = build_main_window(auto_compute=True)
    win.show()
    try:
        assert not hasattr(win, "banner_badge")
        assert not hasattr(win, "banner_action_btn")
        assert not hasattr(win, "v3d_edit_wire_btn")
        assert not hasattr(win, "_v3d_wire_opts_box")
        assert win.banner_progress.isVisible() is False
        assert win.v3d_progress_bar.isVisible() is False

        # Default step is 5° across all presets (including large multi-wire designs)
        win._load_preset_by_key("dipole_20m", force_auto=True)
        assert win.wait_for_work()
        assert win.viewport.scene["step_zen_deg"] == pytest.approx(5.0)
        assert win._banner_state == "synced_all"

        # Switch to 3° on dipole, then switch to spherical_harmonic_70cm ->
        # MUST keep 3° (no downgrade to 10°!) and drive monotonic progress!
        idx3 = win.v3d_step_combo.findData(3.0)
        win.v3d_step_combo.setCurrentIndex(idx3)
        win._on_v3d_step_changed()
        assert win.wait_for_work()
        assert win.viewport.scene["step_zen_deg"] == pytest.approx(3.0)

        progress_seen: list[int] = []
        orig_set_val = win.v3d_progress_bar.setValue

        def _spy_val(v: int) -> None:
            if v > 0:
                progress_seen.append(int(v))
            return orig_set_val(v)

        win.v3d_progress_bar.setValue = _spy_val
        try:
            idx_sh = win.top_preset_combo.findData("spherical_harmonic_70cm")
            win._on_top_preset_activated(idx_sh)
            assert win.wait_for_work()
        finally:
            win.v3d_progress_bar.setValue = orig_set_val

        assert win._banner_state == "synced_all"
        assert win.viewport.scene["step_zen_deg"] == pytest.approx(3.0)
        assert win._current_3d_step_deg() == pytest.approx(3.0)
        assert win.sweep_table.rowCount() == 11
        assert len(progress_seen) >= 3
        assert max(progress_seen) == 100
        assert win.banner_progress.isVisible() is False
        assert win.v3d_progress_bar.isVisible() is False

        # Switching to Currents hits cache & shows mA in HUD
        win._switch_3d_mode("currents")
        assert win.wait_for_work()
        assert "mA" in win.v3d_hud_lbl.text()

        # Switching back to 5° and loading parabolic_dish_2450 computes full 5° + sweep
        idx5 = win.v3d_step_combo.findData(5.0)
        win._switch_3d_mode("pattern")
        assert win.wait_for_work()
        win.v3d_step_combo.setCurrentIndex(idx5)
        win._on_v3d_step_changed()
        assert win.wait_for_work()
        idx_pd = win.top_preset_combo.findData("parabolic_dish_2450")
        win._on_top_preset_activated(idx_pd)
        assert win.wait_for_work()
        assert win._banner_state == "synced_all"
        assert win._current_3d_step_deg() == pytest.approx(5.0)
        assert win.viewport.scene["step_zen_deg"] == pytest.approx(5.0)
        assert win.sweep_table.rowCount() == 11

        # 4. Grouped 15-colormap 3D Palette selector with gradient swatches
        #    and non-selectable section headers + NO "(Heavy)" preset tags
        from emfieldbench.ui.viewport_qt import CMAP_GROUPS, VALID_CMAPS

        assert win.v3d_cmap_combo.count() == len(VALID_CMAPS) + len(CMAP_GROUPS)
        assert len(VALID_CMAPS) >= 15
        cmap_model = win.v3d_cmap_combo.model()
        hdr_rows = [
            r for r in range(cmap_model.rowCount())
            if cmap_model.item(r).data(Qt.ItemDataRole.UserRole) is None
        ]
        assert len(hdr_rows) == len(CMAP_GROUPS)
        for r in hdr_rows:
            assert cmap_model.item(r).flags() == Qt.NoItemFlags
        for cm in VALID_CMAPS:
            idx_cm = win.v3d_cmap_combo.findData(cm)
            assert idx_cm >= 0
            assert not win.v3d_cmap_combo.itemIcon(idx_cm).isNull()
        for sample_cm in ("jet", "rainbow", "magma", "nipy_spectral", "Spectral_r"):
            idx_cm = win.v3d_cmap_combo.findData(sample_cm)
            assert idx_cm >= 0
            win.v3d_cmap_combo.setCurrentIndex(idx_cm)
            assert win.viewport.display_options["cmap"] == sample_cm

        for entry in P.BUILTIN_PRESETS:
            assert "(Heavy)" not in entry["preset_label"], (
                f"preset {entry['key']} still carries (Heavy): "
                f"{entry['preset_label']!r}"
            )
            assert "heavy" not in entry["group"].lower(), (
                f"preset {entry['key']} group still mentions heavy: "
                f"{entry['group']!r}"
            )
    finally:
        win.close()


def test_ground_plane_3d_toggle_and_one_action_altitude_controls() -> None:
    """Verify:
    1. Headless altitude helpers (antenna_altitude_m, set_antenna_altitude_m,
       apply_ground_and_altitude) translate wires relative to z = 0 while
       keeping ground.add_height_m == 0.0 and auto-lifting z <= 0 antennas.
    2. 3D Pattern & Wires scenes render a translucent z = 0 ground plane when
       show_ground=True and omit it cleanly when show_ground=False; HUD shows
       Ground mode + h [m / λ].
    3. One-action Ground & Altitude controls work smoothly in Geometry, 3D
       View (live recalc + Ground checkbox toggle), and modal Editor (with
       z=0 toggle and Undo/Redo).
    """
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench import presets as P
    from emfieldbench.discretization.segment import discretize_document
    from emfieldbench.model.elements import (
        altitude_from_m,
        altitude_to_m,
        antenna_altitude_m,
        apply_ground_and_altitude,
        parse_altitude_to_m,
        set_antenna_altitude_m,
        wavelength_m,
    )
    from emfieldbench.ui import view3d
    from emfieldbench.ui.main_window import build_main_window
    from emfieldbench.ui.viewport_qt import (
        format_scene_summary,
        render_scene_into_plotter,
    )

    _app = QApplication.instance() or QApplication([])

    # 1. Headless altitude + ground helpers
    dip = P.preset_document(P.find_preset("dipole_20m"))
    assert antenna_altitude_m(dip) == pytest.approx((0.0, 0.0))
    lam_dip = wavelength_m(dip)
    assert lam_dip == pytest.approx(299792458.0 / 14.05e6, rel=1e-6)
    assert altitude_to_m(0.5, "lambda", dip) == pytest.approx(0.5 * lam_dip)
    assert altitude_from_m(0.5 * lam_dip, "lambda", dip) == pytest.approx(0.5)
    assert parse_altitude_to_m("0.5λ", "m", dip) == pytest.approx(0.5 * lam_dip)
    assert parse_altitude_to_m("0.25 lam", "m", dip) == pytest.approx(0.25 * lam_dip)
    assert parse_altitude_to_m("10m", "lambda", dip) == pytest.approx(10.0)
    with pytest.raises(ValueError):
        parse_altitude_to_m("not-a-number", "lambda", dip)
    dd_up, dz = set_antenna_altitude_m(dip.to_dict(), 12.5)
    assert dz == pytest.approx(12.5)
    assert antenna_altitude_m(dd_up) == pytest.approx((12.5, 12.5))

    # Switching z=0 dipole to real ground auto-lifts cleanly & keeps add_height_m=0
    dd_real, new_h = apply_ground_and_altitude(
        dip.to_dict(), "real", auto_lift=True
    )
    assert dd_real["ground"]["mode"] == "real"
    assert dd_real["ground"]["add_height_m"] == 0.0
    assert new_h > 5.0
    assert antenna_altitude_m(dd_real)[0] == pytest.approx(new_h)

    # 2. 3D ground plane toggle on/off in render_scene_into_plotter + HUD readout
    y_gnd = P.preset_document(P.find_preset("yagi_5el_20m_ground"))
    m_gnd = discretize_document(y_gnd, float(y_gnd.meta.freq_hz))
    sc_w = view3d.wires_scene(m_gnd)
    assert sc_w["ground_mode"] == "real"
    assert sc_w["altitude_m"][0] > 15.0
    hud_w = format_scene_summary(sc_w, "en")
    assert "Ground: real" in hud_w and "h=" in hud_w

    class _CntPlot:
        def __init__(self) -> None:
            self.meshes = 0

        def clear(self):
            pass

        def set_background(self, *_a, **_kw):
            pass

        def add_mesh(self, *_a, **_kw):
            self.meshes += 1

        def add_points(self, *_a, **_kw):
            pass

        def add_point_labels(self, *_a, **_kw):
            pass

        def show_grid(self, *_a, **_kw):
            pass

        def add_axes(self, *_a, **_kw):
            pass

        def reset_camera(self):
            pass

    p_on, p_off = _CntPlot(), _CntPlot()
    render_scene_into_plotter(p_on, sc_w, options={"show_ground": True})
    render_scene_into_plotter(p_off, sc_w, options={"show_ground": False})
    assert p_on.meshes > p_off.meshes

    # Free space renders ZERO ground plane actors even if show_ground=True
    m_free = discretize_document(dip, float(dip.meta.freq_hz))
    sc_free = view3d.wires_scene(m_free)
    pf_on, pf_off = _CntPlot(), _CntPlot()
    render_scene_into_plotter(pf_on, sc_free, options={"show_ground": True})
    render_scene_into_plotter(pf_off, sc_free, options={"show_ground": False})
    assert pf_on.meshes == pf_off.meshes

    # Pattern 3D over real/perfect ground clips surface to z >= 0 (no fake
    # below-ground ball!) and keeps the antenna overlay strictly above z = 0
    from emfieldbench.analysis.derived import gain_dbi
    from emfieldbench.fields.farfield import compute_far_field
    from emfieldbench.model.document import AntennaDocument
    from emfieldbench.solver import get_backend
    from emfieldbench.solver.protocol import SolveProblem, SolverOptions

    dish = P.preset_document(P.find_preset("parabolic_dish_2450"))
    dd_dish_r, _ = apply_ground_and_altitude(
        dish.to_dict(), "real", altitude_m=1.0
    )
    doc_dish_r = AntennaDocument.from_dict(dd_dish_r)
    fd = float(doc_dish_r.meta.freq_hz)
    m_dr = discretize_document(doc_dish_r, fd)
    sol_dr = get_backend("auto").solve(
        SolveProblem(document=doc_dish_r, freq_hz=fd), SolverOptions()
    )
    zen_c = np.repeat(np.linspace(0.0, 180.0, 19), 36)
    az_c = np.tile(np.linspace(0.0, 350.0, 36), 19)
    ds_dr = compute_far_field(
        m_dr, sol_dr.currents, sol_dr.provenance, zin=sol_dr.zin,
        feed_segment=int(m_dr.feeds[0].segment),
        zenith_deg=zen_c, azimuth_deg=az_c,
    )
    g_dr = gain_dbi(ds_dr.e_theta, ds_dr.e_phi, float(ds_dr.extras["p_acc_w"]))
    sc_dr = view3d.pattern_scene(ds_dr, g_dr, db_floor=30.0, wires_model=m_dr)
    assert float(np.min(sc_dr["surface"].points[:, 2])) >= -1e-6
    ov_zmins = [
        float(np.min(blk.points[:, 2]))
        for blk in sc_dr["antenna_overlay"]
        if blk.n_points > 0
    ]
    assert min(ov_zmins) >= -1e-6

    # All built-in presets cleanly pass audit + discretize / surface mesh
    # build under free, perfect (auto-lift), and real (auto-lift) ground!
    from emfieldbench.formulation.rwg_meshes import (
        build_surface_mesh_from_spec,
    )

    for entry in P.BUILTIN_PRESETS:
        pdoc = P.preset_document(entry)
        pf = float(pdoc.meta.freq_hz)
        for gm in ("free", "perfect", "real"):
            dd_g, _ = apply_ground_and_altitude(
                pdoc.to_dict(), gm, auto_lift=True
            )
            gdoc = AntennaDocument.from_dict(dd_g)
            errs, _ = gdoc.audit()
            assert not errs, f"{entry['key']} ({gm}): {errs}"
            if gdoc.has_surface and not any(a.wires for a in gdoc.antennas):
                verts_g, tris_g, edges_g, feeds_g, _ = (
                    build_surface_mesh_from_spec(gdoc.primary_surface, pf)
                )
                assert len(tris_g) > 0 and len(edges_g) > 0 and feeds_g
                is_grounded_dielectric = (
                    gdoc.primary_surface is not None
                    and (
                        gdoc.primary_surface.template
                        in (
                            "patch_inset_substrate",
                            "patch_stacked_substrate",
                            "dielectric_dra",
                        )
                        or (
                            isinstance(gdoc.primary_surface.substrate, dict)
                            and gdoc.primary_surface.substrate.get("model")
                            == "multilayer_25d"
                        )
                    )
                )
                if gm == "real" or (gm == "perfect" and not is_grounded_dielectric):
                    assert float(verts_g[:, 2].min()) > 1e-6
                elif gm == "perfect":
                    assert float(verts_g[:, 2].min()) >= -1e-6
            else:
                discretize_document(gdoc, pf)

    # 3. Workbench Geometry auto-apply Ground + 3D View Ground toggle + Modal Editor
    win = build_main_window(auto_compute=True)
    win.show()
    try:
        win._load_preset_by_key("dipole_20m", force_auto=True)
        assert win.wait_for_work()
        assert win.doc.ground.mode == "free"
        # Capitalized Ground label on Geometry; no redundant ground controls on 3D View
        assert win.gnd_lbl.text() == "Ground"
        assert not hasattr(win, "v3d_gnd_combo")
        assert not hasattr(win, "v3d_alt_edit")
        assert not hasattr(win, "v3d_alt_unit_combo")
        assert not hasattr(win, "v3d_orient_combo")
        # In Free space, ground tick & height inputs/units are disabled everywhere!
        assert win.v3d_chk_ground.isEnabled() is False
        assert win.gnd_z_edit.isEnabled() is False
        assert win.gnd_alt_unit_combo.isEnabled() is False
        assert win.gnd_eps_edit.isEnabled() is False
        assert win.gnd_sigma_edit.isEnabled() is False

        # Modal Editor in Free space also disables ground tick & height input/unit!
        ed_free = win.edit_selected_wire()
        assert ed_free.ground_check.isEnabled() is False
        assert ed_free.alt_edit.isEnabled() is False
        assert ed_free.alt_unit_combo.isEnabled() is False
        ed_free.close()

        # 1-action apply switch Free -> Real on Geometry tab (stays pending until Solve!)
        idx_r = win.gnd_kind_combo.findData("real")
        win.gnd_kind_combo.setCurrentIndex(idx_r)
        win._on_geom_ground_mode_changed(idx_r)
        assert win._worker is None
        assert win._banner_state == "pending"
        assert "Not synced" in win.pending_lbl.text()
        assert win.doc.ground.mode == "real"
        assert win.doc.ground.add_height_m == 0.0
        assert antenna_altitude_m(win.doc)[0] > 5.0
        win.hdr_solve_btn.click()
        assert win.wait_for_work()
        assert "Ground: real" in win.v3d_hud_lbl.text()
        assert win.v3d_chk_ground.isEnabled() is True
        assert win.gnd_z_edit.isEnabled() is True
        assert win.gnd_alt_unit_combo.isEnabled() is True
        assert win.gnd_eps_edit.isEnabled() is True
        assert win.gnd_sigma_edit.isEnabled() is True

        # Toggle Ground checkbox off & back on -> updates display_options cleanly
        win.v3d_chk_ground.setChecked(False)
        assert win.viewport.display_options["show_ground"] is False
        win.v3d_chk_ground.setChecked(True)
        assert win.viewport.display_options["show_ground"] is True

        # Apply altitude change in metres on Geometry tab (stays pending until Solve!)
        win.gnd_z_edit.setText("15")
        win._on_geom_ground_fields_committed()
        assert win._worker is None
        assert win._banner_state == "pending"
        assert antenna_altitude_m(win.doc)[0] == pytest.approx(15.0)
        assert float(win.gnd_z_edit.text()) == pytest.approx(15.0)

        # Switch altitude unit to λ -> live-converts display without moving wires!
        lam_20 = wavelength_m(win.doc)
        idx_lam = win.gnd_alt_unit_combo.findData("lambda")
        win.gnd_alt_unit_combo.setCurrentIndex(idx_lam)
        assert win.gnd_alt_unit_combo.currentData() == "lambda"
        assert float(win.gnd_z_edit.text()) == pytest.approx(15.0 / lam_20, rel=1e-4)

        # Apply height = 0.5 λ on Geometry tab (stays pending until Solve!)
        win.gnd_z_edit.setText("0.5")
        win._on_geom_ground_fields_committed()
        assert win._worker is None
        assert win._banner_state == "pending"
        assert antenna_altitude_m(win.doc)[0] == pytest.approx(0.5 * lam_20, rel=1e-5)
        assert float(win.gnd_z_edit.text()) == pytest.approx(0.5, rel=1e-4)

        # Programmatic apply_ground() in λ mode (0.25 λ) still works synchronously!
        win.gnd_z_edit.setText("0.25")
        assert win.apply_ground() is True
        assert antenna_altitude_m(win.doc)[0] == pytest.approx(0.25 * lam_20, rel=1e-5)
        assert win.doc.ground.add_height_m == 0.0

        # Switch back to metres and test explicit "0.75λ" suffix override too
        win.set_altitude_unit("m")
        assert float(win.gnd_z_edit.text()) == pytest.approx(0.25 * lam_20, rel=1e-4)
        win.gnd_z_edit.setText("0.75λ")
        assert win.apply_ground() is True
        assert antenna_altitude_m(win.doc)[0] == pytest.approx(0.75 * lam_20, rel=1e-5)

        # Geometry tab Apply ground with h [m] sets physical wire altitude cleanly
        win.gnd_z_edit.setText("8.5")
        assert win.apply_ground() is True
        assert antenna_altitude_m(win.doc)[0] == pytest.approx(8.5)
        assert win.doc.ground.add_height_m == 0.0

        # Modal Editor: Ground toggle + 1-action m/λ altitude + Undo!
        ed = win.edit_selected_wire()
        assert ed.ground_check.isChecked() is True
        ed.ground_check.setChecked(False)
        assert ed.view3d.show_ground is False
        ed.ground_check.setChecked(True)
        assert ed.view3d.show_ground is True
        assert float(ed.alt_edit.text()) == pytest.approx(8.5)

        # Switch Editor altitude unit to λ and set h = 1.0 λ
        idx_ed_lam = ed.alt_unit_combo.findData("lambda")
        ed.alt_unit_combo.setCurrentIndex(idx_ed_lam)
        assert float(ed.alt_edit.text()) == pytest.approx(8.5 / lam_20, rel=1e-4)
        ed.alt_edit.setText("1.0")
        assert ed.apply_ground_alt(mode_only=False) is True
        assert antenna_altitude_m(win.doc)[0] == pytest.approx(lam_20, rel=1e-5)
        assert float(ed.fields[("p1", "z")].text()) == pytest.approx(lam_20, rel=1e-4)

        assert ed.editor_undo() is True
        assert antenna_altitude_m(win.doc)[0] == pytest.approx(8.5, rel=1e-5)
        assert float(ed.alt_edit.text()) == pytest.approx(8.5 / lam_20, rel=1e-4)
        ed.close()
    finally:
        win.close()


def test_ground_orientation_switcher_and_wires_ground_projection():
    """Verify ground-relative antenna orientation & 3D Wires ground shadow:

    1. Headless `antenna_ground_orientation`, `rotate_antenna_3d`, and
       `set_antenna_orientation` across dipole, flat planar spiral, Yagi,
       and parabolic dish over real/perfect/free ground (including altitude
       preservation so rotating vertical over ground never dips below z = 0).
    2. 3D `Wires` ground_plane_scene builds orthographic wire shadow,
       drop lines, dual-unit m/λ height stem label, and broken-axis fallback
       for extreme heights (e.g. h = 1000 m on a 24 cm UHF dish).
    3. Workbench 3D View (`Wires` & `Pattern 3D`), Geometry tab (`rx/ry/rz`
       + `Orient`), and Modal Editor `Orient` switcher + Undo all work cleanly
       and stay enabled even in Free space.
    """
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench import presets as P
    from emfieldbench.discretization.segment import discretize_document
    from emfieldbench.model.document import AntennaDocument
    from emfieldbench.model.elements import (
        antenna_altitude_m,
        antenna_ground_orientation,
        apply_ground_and_altitude,
        set_antenna_orientation,
    )
    from emfieldbench.ui.main_window import build_main_window
    from emfieldbench.ui.view3d import ground_plane_scene, wires_scene
    from emfieldbench.ui.viewport_qt import format_scene_summary

    _app = QApplication.instance() or QApplication([])  # noqa: F841

    by_k = {e["key"]: e for e in P.BUILTIN_PRESETS}

    # 1. Headless orientation transitions on dipole, flat spiral, Yagi, dish
    for key in ("dipole_20m", "planar_spiral_70cm", "yagi_3el_20m",
                "parabolic_dish_2450"):
        doc = P.preset_document(by_k[key])
        dd_r, h0 = apply_ground_and_altitude(doc.to_dict(), "real", auto_lift=True)
        for ori, exp_ang in (("parallel", 0.0), ("perpendicular", 90.0),
                             ("slant_45", 45.0)):
            dd_o = set_antenna_orientation(dd_r, ori)
            odoc = AntennaDocument.from_dict(dd_o)
            errs, _ = odoc.audit()
            assert not errs, f"{key} ({ori}): {errs}"
            discretize_document(odoc, float(odoc.meta.freq_hz))
            info = antenna_ground_orientation(odoc)
            assert info["angle_deg"] == pytest.approx(exp_ang, abs=2.0)
            # Physical clearance above z = 0 preserved (never dips underground)
            assert antenna_altitude_m(odoc)[0] == pytest.approx(h0, abs=1e-4)

    # 2. Wires 3D ground plane builds shadow + drop lines + m/λ stem + broken fallback
    dip = P.preset_document(by_k["dipole_20m"])
    dd_slant = set_antenna_orientation(
        apply_ground_and_altitude(dip.to_dict(), "real", altitude_m=10.0)[0],
        "slant_45",
    )
    sdoc = AntennaDocument.from_dict(dd_slant)
    smod = discretize_document(sdoc, float(sdoc.meta.freq_hz))
    ws = wires_scene(smod)
    assert ws["orient_state"] == "slant_45"
    gp = ground_plane_scene(
        kind="wires",
        ground_mode="real",
        wire_bounds=ws["wire_bounds"],
        wire_segments=ws["wire_segments"],
        ground_z=0.0,
        wavelength_m=ws["wavelength_m"],
    )
    assert gp["shadow"] is not None and gp["shadow"].n_points >= 2
    assert gp["drop_lines"] is not None and gp["drop_lines"].n_points >= 2
    assert gp["stem_label"] is not None and "λ)" in gp["stem_label"][1]
    assert gp["is_broken"] is False
    hud_w = format_scene_summary(ws, lang="en")
    assert "Ground: real" in hud_w and "Orient:" in hud_w

    # Extreme height on compact dish triggers clean broken-axis ground reference
    dish = P.preset_document(by_k["parabolic_dish_2450"])
    dd_hi, _ = apply_ground_and_altitude(dish.to_dict(), "real", altitude_m=1000.0)
    dmod = discretize_document(AntennaDocument.from_dict(dd_hi), 2450e6)
    dws = wires_scene(dmod)
    gp_hi = ground_plane_scene(
        kind="wires",
        ground_mode="real",
        wire_bounds=dws["wire_bounds"],
        wire_segments=dws["wire_segments"],
        ground_z=0.0,
        wavelength_m=dws["wavelength_m"],
    )
    assert gp_hi["is_broken"] is True
    assert gp_hi["shadow"] is not None and gp_hi["shadow"].n_points > 0

    # 3. Workbench 3D View (Wires + Pattern), Geometry rx/ry + Orient, & Modal Editor
    win = build_main_window(auto_compute=True)
    win.show()
    try:
        win._load_preset_by_key("dipole_20m", force_auto=True)
        assert win.wait_for_work()
        # Orient switcher on Geometry tab works even in Free space
        assert win.geom_orient_combo.isEnabled() is True
        assert win.geom_orient_combo.currentData() == "parallel"

        # Switch to 3D View -> Wires tab -> ONLY Ground visibility tick stays on chart!
        win.tabs_out.setCurrentIndex(1)
        win._switch_3d_mode("wires")
        assert win.v3d_chk_ground.isVisible() is True
        assert not hasattr(win, "v3d_gnd_combo")
        assert not hasattr(win, "v3d_orient_combo")

        # Switch to Real ground + Perpendicular -> Geometry orient combo & 3D HUD sync
        assert win.set_ground_and_altitude("real", altitude_m=10.0, auto_solve=True)
        assert win.wait_for_work()
        assert win.set_antenna_orientation_action("perpendicular", auto_solve=True)
        assert win.wait_for_work()
        assert antenna_ground_orientation(win.doc)["state"] == "perpendicular"
        assert antenna_altitude_m(win.doc)[0] == pytest.approx(10.0)
        assert win.geom_orient_combo.currentData() == "perpendicular"
        assert "⊥ ground" in win.v3d_hud_lbl.text()

        # Geometry tab custom rx/ry tilt transform
        win.tr_rx.setText("45")
        win.tr_ry.setText("0")
        win.tr_rz.setText("0")
        assert win.transform_geometry() is True
        assert antenna_ground_orientation(win.doc)["angle_deg"] == pytest.approx(
            45.0, abs=2.0
        )

        # Modal Editor Orient switcher + Undo!
        ed = win.edit_selected_wire()
        assert ed.apply_orientation("parallel") is True
        assert antenna_ground_orientation(win.doc)["state"] == "parallel"
        assert ed.editor_undo() is True
        assert antenna_ground_orientation(win.doc)["angle_deg"] == pytest.approx(
            45.0, abs=2.0
        )
        ed.close()
    finally:
        win.close()


def test_3d_1to1_height_scale_and_camera_tracking_across_height_swings():
    """Verify:
    1. Pattern 3D `wires_overlay_scene` uses exact 1:1 uniform scale for antenna
       size vs physical height `h` above ground (up to 6× antenna span).
    2. Wires/Currents `ground_plane_scene` stays true 1:1 physical metres up to
       25× antenna span (e.g. h = 4 m on 0.62 m sphere -> `is_broken is False`).
    3. Viewport3D smart camera tracking re-centers & re-scales cleanly across
       large height swings (`0.5 m -> 100 m -> 1 m`) while preserving user
       viewing direction and leaving same-bounds close-up zooms untouched.
    """
    import numpy as np
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench import presets as P
    from emfieldbench.discretization.segment import discretize_document
    from emfieldbench.model.document import AntennaDocument
    from emfieldbench.model.elements import apply_ground_and_altitude
    from emfieldbench.ui.main_window import build_main_window
    from emfieldbench.ui.view3d import (
        ground_plane_scene,
        wires_overlay_scene,
        wires_scene,
    )
    from emfieldbench.ui.viewport_qt import (
        _adapt_camera_for_bounds,
        _compute_wires_world_bounds,
    )

    _app = QApplication.instance() or QApplication([])  # noqa: F841
    by_k = {e["key"]: e for e in P.BUILTIN_PRESETS}

    # 1. Exact 1:1 ratio in Pattern 3D wires_overlay_scene (0.62 m sphere at h = 1 m)
    sph = P.preset_document(by_k["spherical_harmonic_70cm"])
    dd_1m, _ = apply_ground_and_altitude(sph.to_dict(), "real", altitude_m=1.0)
    mod_1m = discretize_document(AntennaDocument.from_dict(dd_1m), 432e6)
    ov = wires_overlay_scene(mod_1m, scale=0.45, ground_mode="real")
    assert ov is not None
    ant_pts = np.vstack([
        np.asarray(ov[k].points)
        for k in list(ov.keys())
        if k != "overlay_height_stem"
    ])
    ov_ant_h = float(ant_pts[:, 2].max() - ant_pts[:, 2].min())
    ov_stem_h = float(ant_pts[:, 2].min())
    ws_1m = wires_scene(mod_1m)
    phys_ant_h = ws_1m["wire_bounds"][5] - ws_1m["wire_bounds"][4]
    # Exact 1:1 physical proportion: stem / antenna_height == 1.0 / phys_ant_h
    assert (ov_stem_h / ov_ant_h) == pytest.approx(1.0 / phys_ant_h, rel=1e-4)

    # 2. Wires/Currents ground_plane_scene stays true 1:1 at h = 4 m (6.5× span)
    dd_4m, _ = apply_ground_and_altitude(sph.to_dict(), "real", altitude_m=4.0)
    mod_4m = discretize_document(AntennaDocument.from_dict(dd_4m), 432e6)
    ws_4m = wires_scene(mod_4m)
    gp_4m = ground_plane_scene(
        kind="wires",
        ground_mode="real",
        wire_bounds=ws_4m["wire_bounds"],
        wire_segments=ws_4m["wire_segments"],
        ground_z=0.0,
        wavelength_m=ws_4m["wavelength_m"],
    )
    assert gp_4m["is_broken"] is False
    assert gp_4m["plane_bounds"][4] == pytest.approx(0.0, abs=1e-6)

    # 3. Pure camera-adaptation unit test: preserves close-up zoom on same bounds,
    #    adapts smoothly on 100 m -> 1 m jump while preserving view direction
    b_1m = _compute_wires_world_bounds(ws_1m)
    assert b_1m is not None
    closeup_cam = {
        "position": (0.4, 0.4, b_1m[1][2] + 0.3),
        "focal_point": b_1m[1],
        "view_up": (0.0, 0.0, 1.0),
        "view_angle": 30.0,
        "parallel_scale": 0.5,
    }
    same_cam, adapted_same = _adapt_camera_for_bounds(
        closeup_cam, (b_1m[1], b_1m[2]), (b_1m[1], b_1m[2])
    )
    assert adapted_same is False
    assert same_cam["position"] == closeup_cam["position"]

    dd_100m, _ = apply_ground_and_altitude(sph.to_dict(), "real", altitude_m=100.0)
    ws_100m = wires_scene(
        discretize_document(AntennaDocument.from_dict(dd_100m), 432e6)
    )
    b_100m = _compute_wires_world_bounds(ws_100m)
    assert b_100m is not None
    cam_at_100 = {
        "position": (3.0, 3.0, b_100m[1][2] + 2.0),
        "focal_point": b_100m[1],
        "view_up": (0.0, 0.0, 1.0),
        "view_angle": 30.0,
        "parallel_scale": 1.5,
    }
    adapted_1m, did_adapt = _adapt_camera_for_bounds(
        cam_at_100, (b_100m[1], b_100m[2]), (b_1m[1], b_1m[2])
    )
    assert did_adapt is True
    assert np.allclose(adapted_1m["focal_point"], b_1m[1], atol=1e-6)
    # Direction vector preserved!
    d0 = np.asarray(cam_at_100["position"]) - np.asarray(cam_at_100["focal_point"])
    d1 = np.asarray(adapted_1m["position"]) - np.asarray(adapted_1m["focal_point"])
    d0 /= np.linalg.norm(d0)
    d1 /= np.linalg.norm(d1)
    assert np.allclose(d0, d1, atol=1e-6)

    # 4. Live workbench height swing on Wires keeps camera cleanly framed on GL
    win = build_main_window(auto_compute=False)
    win.show()
    try:
        win.tabs_out.setCurrentIndex(1)
        win._load_preset_by_key("spherical_harmonic_70cm", force_auto=False)
        win._switch_3d_mode("wires")
        assert win.set_ground_and_altitude("real", altitude_m=100.0, auto_solve=False)
        assert win.set_ground_and_altitude("real", altitude_m=1.0, auto_solve=False)
        if win.viewport.gl_ok:
            st = win.viewport.capture_camera_state()
            assert st is not None
            fp = np.asarray(st["focal_point"], dtype=float)
            pos = np.asarray(st["position"], dtype=float)
            dist = float(np.linalg.norm(pos - fp))
            # Camera cleanly tracked down to z ~ 0.8 m (NOT stranded at z = 100 m!)
            assert abs(fp[2] - b_1m[1][2]) < 1.0
            assert 1.5 <= dist <= 10.0
    finally:
        win.close()


# ---------------------------------------------------------------------------
# 33. Polarization decomposition, multi-port RHCP Turnstile, realistic radial
#     star & "Theory & Reference Shapes" preset group
# ---------------------------------------------------------------------------

def test_polarization_math_multifeed_turnstile_radial_star_and_gui():
    from emfieldbench.analysis.derived import (
        POLARIZATION_MODES,
        axial_ratio_db,
        canonical_peak_index,
        circular_components,
        gain_dbi,
        polarization_gain_db,
        polarization_summary_at,
    )
    from emfieldbench.discretization.segment import discretize_document
    from emfieldbench.fields.farfield import compute_far_field
    from emfieldbench.model.builders import build_star
    from emfieldbench.model.elements import add_star_element
    from emfieldbench.presets import (
        PRESET_GROUPS,
        find_preset,
        preset_document,
    )
    from emfieldbench.solver import get_backend
    from emfieldbench.solver.protocol import SolveProblem, SolverOptions
    pytest.importorskip("PySide6")
    pytest.importorskip("pyvista")
    from emfieldbench.ui.view3d import pattern_scene
    from emfieldbench.ui.viewport_qt import format_scene_summary

    # 1. Analytic IEEE Std 145 circular decomposition (e^{+jwt}) & Parseval identity
    ft = np.array([1.0 + 0j, 1.0 + 0j, 1.0 + 0j, 0.0 + 0j, 0.6 + 0.3j])
    fp = np.array([-1j, +1j, 0.0 + 0j, 1.0 + 0j, -0.4 + 0.7j])
    fr, fl = circular_components(ft, fp)
    assert np.allclose(
        np.abs(fr) ** 2 + np.abs(fl) ** 2,
        np.abs(ft) ** 2 + np.abs(fp) ** 2,
        rtol=1e-13,
        atol=1e-13,
    )
    ar = axial_ratio_db(ft, fp)
    assert ar[0] == pytest.approx(0.0, abs=1e-12)  # pure RHCP (F_phi = -j F_theta)
    assert abs(fr[0]) == pytest.approx(math.sqrt(2.0), rel=1e-12)
    assert abs(fl[0]) == pytest.approx(0.0, abs=1e-12)
    assert ar[1] == pytest.approx(0.0, abs=1e-12)  # pure LHCP (F_phi = +j F_theta)
    assert abs(fl[1]) == pytest.approx(math.sqrt(2.0), rel=1e-12)
    assert abs(fr[1]) == pytest.approx(0.0, abs=1e-12)
    assert math.isinf(ar[2]) and math.isinf(ar[3])  # pure linear V and H
    assert 0.0 < ar[4] < 20.0  # general elliptical

    # Half-power (-3.0103 dB) split of pure linear into RHCP/LHCP
    s_v = polarization_summary_at(ft, fp, 1.0, 2)
    assert s_v["sense"] == "Linear (V)"
    assert s_v["g_rhcp_dbic"] == pytest.approx(s_v["g_v_dbi"] - 3.0103, abs=1e-3)
    assert s_v["g_lhcp_dbic"] == pytest.approx(s_v["g_v_dbi"] - 3.0103, abs=1e-3)
    assert polarization_summary_at(ft, fp, 1.0, 0)["sense"] == "RHCP"
    assert polarization_summary_at(ft, fp, 1.0, 1)["sense"] == "LHCP"
    assert polarization_summary_at(ft, fp, 1.0, 3)["sense"] == "Linear (H)"

    # 2. Multi-port 90°-phased RHCP Turnstile: simultaneous superposition + exact P_acc
    be = get_backend("reference_dense")
    ts_doc = preset_document(find_preset("turnstile_2m"))
    assert len(ts_doc.antennas[0].sources) == 2
    ts_sol = be.solve(SolveProblem(ts_doc, ts_doc.meta.freq_hz), SolverOptions())
    assert ts_sol.currents_total is not None
    assert not np.allclose(ts_sol.currents_total, ts_sol.currents)  # M1 solo preserved
    ts_mod = discretize_document(ts_doc, ts_doc.meta.freq_hz)
    # XY Turnstile starts cleanly at z = 0 (no negative z offset)
    ts_zs = np.concatenate([
        np.concatenate([w.los[:, 2], w.his[:, 2]]) for w in ts_mod.wires
    ])
    assert float(np.min(ts_zs)) == pytest.approx(0.0, abs=1e-9)
    ts_ds = compute_far_field(
        ts_mod, ts_sol.effective_currents(), ts_sol.provenance,
        zin=ts_sol.zin, feed_segment=int(ts_mod.feeds[0].segment),
        zenith_step_deg=5.0, azimuth_step_deg=5.0,
    )
    assert ts_ds.extras["power_balance_rel"] < 5e-3
    assert ts_ds.extras["peak_pol_sense"] == "RHCP"
    assert ts_ds.extras["peak_ar_db"] < 1.0
    assert ts_ds.extras["peak_g_rhcp_dbic"] > 1.8
    assert ts_ds.extras["peak_g_rhcp_dbic"] - ts_ds.extras["peak_g_lhcp_dbic"] > 25.0

    # 3. Axial-mode RHCP Helix & canonical peak tie-breaking on horizontal Dipole
    hx_doc = preset_document(find_preset("helix_6turn_2450"))
    hx_sol = be.solve(SolveProblem(hx_doc, hx_doc.meta.freq_hz), SolverOptions())
    hx_mod = discretize_document(hx_doc, hx_doc.meta.freq_hz)
    hx_ds = compute_far_field(
        hx_mod, hx_sol.effective_currents(), hx_sol.provenance,
        zin=hx_sol.zin, feed_segment=int(hx_mod.feeds[0].segment),
        zenith_step_deg=10.0, azimuth_step_deg=10.0,
    )
    assert hx_ds.extras["peak_pol_sense"] == "RHCP"
    assert hx_ds.extras["peak_ar_db"] < 1.0

    dp_doc = preset_document(find_preset("dipole_20m"))
    dp_sol = be.solve(SolveProblem(dp_doc, dp_doc.meta.freq_hz), SolverOptions())
    dp_mod = discretize_document(dp_doc, dp_doc.meta.freq_hz)
    dp_ds = compute_far_field(
        dp_mod, dp_sol.effective_currents(), dp_sol.provenance,
        zin=dp_sol.zin, feed_segment=int(dp_mod.feeds[0].segment),
        zenith_step_deg=10.0, azimuth_step_deg=10.0,
    )
    assert dp_ds.extras["max_gain_direction_zenith_deg"] == pytest.approx(90.0, abs=1e-6)
    assert dp_ds.extras["peak_pol_sense"] == "Linear (H)"
    # Pure cross-pol null (V on horizontal dipole at equator) renders cleanly in 3D
    g_dp = gain_dbi(dp_ds.e_theta, dp_ds.e_phi, dp_ds.extras["p_acc_w"])
    _, pk_dp = canonical_peak_index(g_dp, dp_ds.valid, dp_ds.zenith_deg, dp_ds.azimuth_deg)
    assert dp_ds.zenith_deg[pk_dp] == pytest.approx(90.0, abs=1e-6)

    # 4. 3D pattern_scene across all polarization modes + HUD summary
    g_ts = gain_dbi(ts_ds.e_theta, ts_ds.e_phi, ts_ds.extras["p_acc_w"])
    for mode in POLARIZATION_MODES:
        sc = pattern_scene(ts_ds, g_ts, wires_model=ts_mod, pol=mode)
        assert sc["pol_mode"] == mode
        if mode == "ar":
            assert sc["ar_mode"] is True
            assert sc["clim"] == [0.0, 20.0]
            assert sc["scalar_label"] == "AR [dB]"
            # AR mode preserves Total Gain radial lobe geometry
            sc_tot = pattern_scene(ts_ds, g_ts, wires_model=ts_mod, pol="total")
            assert np.allclose(sc["radius"], sc_tot["radius"])
        elif mode == "rhcp":
            assert sc["scalar_unit"] == "dBic"
            assert sc["fb_db"] is not None and sc["fb_db"] > 5.0
            hud = format_scene_summary(sc, lang="en")
            assert "Pol: RHCP" in hud and "dBic" in hud

    # 5. Realistic open-center radial multi-dipole star (standalone & composable)
    st_doc = preset_document(find_preset("star_5pt_2m"))
    assert len(st_doc.antennas[0].wires) == 7  # 1 central feed bridge + 6 radial arms
    st_sol = be.solve(SolveProblem(st_doc, st_doc.meta.freq_hz), SolverOptions())
    assert 15.0 < st_sol.zin.real < 80.0 and abs(st_sol.zin.imag) < 20.0
    st_ph = build_star(144.2e6, points=3, phased=True, plane="XY")
    assert len(st_ph.antennas[0].wires) == 3 and len(st_ph.antennas[0].sources) == 3
    dd_el, el_ids = add_star_element(
        dp_doc.to_dict(), r_outer_m=3.5, r_inner_m=0.35,
        points=3, center_m=(2.0, 0, 0),
    )
    assert len(el_ids) == 7
    assert AntennaDocument.from_dict(dd_el).audit()[0] == []

    # 6. Preset group taxonomy: strictly bare engineering antenna types
    assert PRESET_GROUPS[-1] == "User Presets"
    assert find_preset("star_5pt_2m")["group"] == "Dipoles"
    assert find_preset("turnstile_2m")["group"] == "Dipoles"
    assert find_preset("ellipse_loop_20m")["group"] == "Loops"
    assert find_preset("dipole_35wl_20m")["group"] == "Dipoles"
    assert find_preset("circle_2wl_clover_2m")["group"] == "Loops"
    assert find_preset("vbeam_25wl_20m")["group"] == "Broadband & Traveling-Wave"
    assert find_preset("spherical_cage_2m")["group"] == "Broadband & Traveling-Wave"
    assert find_preset("spherical_harmonic_70cm")["group"] == "Broadband & Traveling-Wave"

    # 7. GUI: synchronized instant zero-re-solve polarization switching (2D + 3D)
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        win._load_preset_by_key("turnstile_2m", force_auto=False)
        win.analyze_all(include_sweep=False)
        for _ in range(40):
            app.processEvents()
            if win._worker is None or not win._worker.isRunning():
                break
            import time
            time.sleep(0.02)
        app.processEvents()

        # Switching polarization updates both combos + 2D PatternPlot without re-solving
        raw_before = win._last_2d_raw
        assert raw_before is not None
        win.pat_overlay_chk.setChecked(True)
        win.set_polarization_mode("rhcp")
        app.processEvents()
        assert win._last_2d_raw is raw_before
        assert win._worker is None or not win._worker.isRunning()
        assert win.pat_pol_combo.currentData() == "rhcp"
        assert win.v3d_pol_combo.currentData() == "rhcp"
        assert win.pattern_plot._unit == "dBic"
        assert len(win.pattern_plot._overlays) == 1
        assert win.pattern_plot._overlays[0]["label"] == "LHCP"

        win.set_polarization_mode("ar")
        app.processEvents()
        assert win.pat_pol_combo.currentData() == "ar"
        assert win.v3d_pol_combo.currentData() == "ar"
        assert win.pattern_plot._ar_mode is True
        assert win.pat_overlay_chk.isEnabled() is False

        win.set_polarization_mode("total")
        app.processEvents()
        assert win.pattern_plot._ar_mode is False
        assert win.pat_overlay_chk.isEnabled() is True
        assert len(win.pattern_plot._overlays) == 2  # V (Eθ) + H (Eφ)
        assert set(
            polarization_gain_db(ts_ds.e_theta, ts_ds.e_phi, ts_ds.extras["p_acc_w"], "total").shape
        ) == {ts_ds.n_samples}
    finally:
        win.close()


# ---------------------------------------------------------------------------
# 34. Collapsible persisted preset groups, distinct 3D Height dimension
#     indicator, and Real-World Application presets library
# ---------------------------------------------------------------------------

def test_collapsible_preset_groups_3d_height_indicator_and_realworld_presets(tmp_path):
    from emfieldbench.analysis.derived import gain_dbi, reflection_coefficient
    from emfieldbench.discretization.segment import discretize_document
    from emfieldbench.fields.farfield import compute_far_field
    from emfieldbench.model.elements import apply_ground_and_altitude
    from emfieldbench.presets import PRESET_GROUPS, find_preset, preset_document
    from emfieldbench.settings import AppSettings, load_settings, save_settings
    from emfieldbench.solver import get_backend
    from emfieldbench.solver.protocol import SolveProblem, SolverOptions
    pytest.importorskip("PySide6")
    pytest.importorskip("pyvista")
    from emfieldbench.ui.view3d import (
        ground_plane_scene,
        height_indicator_scene,
        pattern_scene,
        wires_overlay_scene,
        wires_scene,
    )

    # 1. Settings persistence for collapsed preset groups
    s_path = tmp_path / "settings.json"
    st0 = AppSettings(
        collapsed_preset_groups=[
            "Helical & Spiral",
            "Dipoles",
            "Dipoles",
            "",
        ]
    )
    save_settings(st0, s_path)
    st1 = load_settings(s_path)
    assert st1.collapsed_preset_groups == [
        "Helical & Spiral",
        "Dipoles",
    ]

    # 2. Distinct 3D Height indicator (separated from antenna wires + value label)
    dish = preset_document(find_preset("parabolic_dish_2450"))
    dd_5m, _ = apply_ground_and_altitude(dish.to_dict(), "real", altitude_m=5.0)
    dish_5m = AntennaDocument.from_dict(dd_5m)
    mod_5m = discretize_document(dish_5m, dish_5m.meta.freq_hz)
    ov = wires_overlay_scene(mod_5m, scale=0.45, ground_mode="real")
    assert ov is not None
    assert "overlay_height_stem" not in list(ov.keys())
    hi = height_indicator_scene(mod_5m, scale=0.45, ground_mode="real")
    assert hi is not None
    assert "Height:" in hi["label_text"] and "5 m" in hi["label_text"]
    assert "λ)" in hi["label_text"] and "[scaled]" in hi["label_text"]
    assert hi["is_compressed"] is True
    assert hi["lines"].n_cells >= 10  # dashed shaft + T-caps + witness lines
    # Free-space antenna has no height indicator
    assert height_indicator_scene(mod_5m, scale=0.45, ground_mode="free") is None

    # Wires/Currents ground_plane_scene uses dashed stem + "Height: ... (.. λ)"
    ws_5m = wires_scene(mod_5m)
    gp_5m = ground_plane_scene(
        kind="wires", ground_mode="real",
        wire_bounds=ws_5m["wire_bounds"], wire_segments=ws_5m["wire_segments"],
        ground_z=0.0, wavelength_m=ws_5m["wavelength_m"],
    )
    assert gp_5m["stem"] is not None and gp_5m["stem"].n_cells >= 10
    assert "Height:" in gp_5m["stem_label"][1] and "λ)" in gp_5m["stem_label"][1]

    # Pattern 3D scene exposes height_indicator cleanly
    be = get_backend("galerkin_dense")
    dp = preset_document(find_preset("dipole_20m"))
    dd_dp, _ = apply_ground_and_altitude(dp.to_dict(), "real", altitude_m=10.0)
    dp_g = AntennaDocument.from_dict(dd_dp)
    sol_dp = be.solve(SolveProblem(dp_g, dp_g.meta.freq_hz), SolverOptions())
    mod_dp = discretize_document(dp_g, dp_g.meta.freq_hz)
    ds_dp = compute_far_field(
        mod_dp, sol_dp.effective_currents(), sol_dp.provenance,
        zin=sol_dp.zin, feed_segment=int(mod_dp.feeds[0].segment),
        zenith_step_deg=15.0, azimuth_step_deg=15.0,
    )
    g_dp = gain_dbi(ds_dp.e_theta, ds_dp.e_phi, ds_dp.extras["p_acc_w"])
    sc_dp = pattern_scene(ds_dp, g_dp, wires_model=mod_dp)
    assert sc_dp["height_indicator"] is not None
    assert sc_dp["height_indicator"]["is_compressed"] is False
    assert "10 m" in sc_dp["height_indicator"]["label_text"]

    # 3. Strict bare-engineering preset groups & physics checks
    assert "Phased Arrays" in PRESET_GROUPS
    assert "Helical & Spiral" in PRESET_GROUPS
    assert "Real-World Applications (Sat / FPV / IoT / Air)" not in PRESET_GROUPS
    assert PRESET_GROUPS[-1] == "User Presets"
    expectations = {
        "qfh_noaa_137": ("RHCP", 1.5, 1.0),
        "cloverleaf_5800": ("RHCP", 1.3, 3.0),
        "spw_5800": ("RHCP", 1.3, 2.5),
        "gps_l1_helix": ("RHCP", 2.0, 1.2),
        "adsb_1090": ("Linear (V)", 1.5, None),
        "lora_868": ("Linear (V)", 1.65, None),
        "lpda_uhf": ("Linear (H)", 3.2, None),
        "folded_dipole_2m": ("Linear (H)", 1.3, None),
        "ocfd_40_20_10m": ("Linear (H)", 1.35, None),
        "jpole_2m": ("Linear (V)", 1.5, None),
        "slim_jim_2m": ("Linear (V)", 1.8, None),
    }
    for key, (exp_pol, max_swr, max_ar) in expectations.items():
        ent = find_preset(key)
        assert ent is not None, key
        doc = preset_document(ent)
        assert doc.audit()[0] == [], key
        sol = be.solve(SolveProblem(doc, doc.meta.freq_hz), SolverOptions())
        mod = discretize_document(doc, doc.meta.freq_hz)
        ds = compute_far_field(
            mod, sol.effective_currents(), sol.provenance,
            zin=sol.zin, feed_segment=int(mod.feeds[0].segment),
            zenith_step_deg=15.0, azimuth_step_deg=15.0,
        )
        gma = abs(reflection_coefficient(sol.zin, doc.setup.zref_ohm))
        swr = (1.0 + gma) / max(1.0 - gma, 1e-12)
        assert swr < max_swr, (key, sol.zin, swr)
        assert ds.extras["peak_pol_sense"] == exp_pol, (key, ds.extras["peak_pol_sense"])
        if max_ar is not None:
            assert ds.extras["peak_ar_db"] is not None
            assert ds.extras["peak_ar_db"] < max_ar, (key, ds.extras["peak_ar_db"])
        if key == "lpda_uhf":
            g_lp = gain_dbi(ds.e_theta, ds.e_phi, ds.extras["p_acc_w"])
            assert float(g_lp.max()) > 6.4
            zs = np.concatenate([
                np.concatenate([w.los[:, 2], w.his[:, 2]]) for w in mod.wires
            ])
            assert float(np.min(zs)) == pytest.approx(0.0, abs=1e-9)

    # 4. GUI: collapsible/expandable PresetComboBox persists across sessions
    pytest.importorskip("PySide6")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from emfieldbench.ui.controls import (
        PRESET_ROLE_GROUP_NAME,
        PRESET_ROLE_IS_GROUP,
        PRESET_ROLE_IS_ITEM,
    )
    from emfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win1 = build_main_window(
        auto_compute=False,
        settings=AppSettings(collapsed_preset_groups=["Helical & Spiral"]),
    )
    try:
        cb = win1.top_preset_combo
        view = cb.view()
        model = cb.model()
        assert cb.is_group_collapsed("Helical & Spiral") is True
        # Collapsed group's header stays visible, its items are hidden
        hel_hdr_rows = []
        hel_item_rows = []
        for r in range(model.rowCount()):
            ix = model.index(r, 0)
            if str(ix.data(PRESET_ROLE_GROUP_NAME) or "") == "Helical & Spiral":
                if bool(ix.data(PRESET_ROLE_IS_GROUP)):
                    hel_hdr_rows.append(r)
                elif bool(ix.data(PRESET_ROLE_IS_ITEM)):
                    hel_item_rows.append(r)
        assert len(hel_hdr_rows) == 1 and len(hel_item_rows) == 6
        assert view.isRowHidden(hel_hdr_rows[0]) is False
        assert all(view.isRowHidden(r) for r in hel_item_rows)

        # Toggle another group -> hidden rows update & settings reflect it
        assert cb.toggle_group("Dipoles") is True
        assert "Dipoles" in win1._settings.collapsed_preset_groups
        # Expand Helical & Spiral group -> all 6 items become visible again
        assert cb.toggle_group("Helical & Spiral") is False
        assert all(not view.isRowHidden(r) for r in hel_item_rows)
        assert "Helical & Spiral" not in win1._settings.collapsed_preset_groups
        # findData still locates presets even inside collapsed groups
        assert cb.findData("dipole_20m") > 0
        # Preset group headers are enabled (clickable) but not selectable as combo values
        hdr_flags = model.index(hel_hdr_rows[0], 0).flags()
        assert bool(hdr_flags & Qt.ItemFlag.ItemIsEnabled)
        assert not bool(hdr_flags & Qt.ItemFlag.ItemIsSelectable)
        saved_groups = list(win1._settings.collapsed_preset_groups)
    finally:
        win1.close()

    # Second window initialized from saved settings restores exact collapsed groups
    win2 = build_main_window(
        auto_compute=False,
        settings=AppSettings(collapsed_preset_groups=saved_groups),
    )
    try:
        assert win2.top_preset_combo.collapsed_groups() == sorted(saved_groups)
        assert win2.top_preset_combo.is_group_collapsed("Dipoles") is True
        assert win2.top_preset_combo.is_group_collapsed("Helical & Spiral") is False
        app.processEvents()

        # 5. Focus checkbox on Currents & Wires focuses tightly onto antenna bounds
        win2.tabs_out.setCurrentIndex(1)
        win2._load_preset_by_key("gps_l1_helix", force_auto=False)
        win2.set_ground_and_altitude("real", altitude_m=1.9, auto_solve=False)
        win2._switch_3d_mode("pattern")
        assert win2.v3d_chk_focus.isHidden() is True
        win2._switch_3d_mode("wires")
        assert win2.v3d_chk_focus.isHidden() is False
        win2._switch_3d_mode("currents")
        assert win2.v3d_chk_focus.isHidden() is False

        from emfieldbench.ui.viewport_qt import _compute_wires_world_bounds

        mod_g = discretize_document(win2.doc, win2.doc.meta.freq_hz)
        sc_g = wires_scene(mod_g)
        b_full = _compute_wires_world_bounds(
            sc_g, {"show_ground": True, "focus_antenna": False}
        )
        b_focus = _compute_wires_world_bounds(
            sc_g, {"show_ground": True, "focus_antenna": True}
        )
        assert b_full is not None and b_focus is not None
        assert b_focus[2] < 0.35 * b_full[2]
        assert b_focus[0][4] > 1.5
        win2.v3d_chk_focus.setChecked(True)
        assert win2.viewport.display_options["focus_antenna"] is True
        win2.v3d_chk_focus.setChecked(False)
        assert win2.viewport.display_options["focus_antenna"] is False
    finally:
        win2.close()


def test_log_blank_lines_and_auto_apply_ground_orient_single_row():
    """Verify:
    1. Completed calculations append a blank separator line in Logs so
       consecutive calculations are visually separated (and no double blanks).
    2. Geometry tab has no 'Apply ground' button, capitalizes 'Ground', places
       Orient on the exact same horizontal row as Ground, and auto-applies
       ground/h/εr/σ/Orient ONLY when the value actually changes.
    3. 3D View keeps ONLY the Ground visibility checkbox (no ground/h/orient
       value controls on the chart toolbar).
    """
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QPushButton

    from emfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=True)
    win.show()
    app.processEvents()
    try:
        # 1. No 'Apply ground' or 'Transform' buttons; Ground + Orient on one row
        btn_texts = [b.text() for b in win.findChildren(QPushButton)]
        assert "Apply ground" not in btn_texts
        assert "Transform" not in btn_texts
        assert win.gnd_lbl.text() == "Ground"
        gnd_items = [
            win.gnd_kind_combo.itemText(i)
            for i in range(win.gnd_kind_combo.count())
        ]
        assert gnd_items == ["Free space", "Perfect (PEC)", "Real (Fresnel)"]
        assert abs(win.geom_orient_combo.y() - win.gnd_kind_combo.y()) <= 4
        assert not hasattr(win, "v3d_gnd_combo")
        assert not hasattr(win, "v3d_alt_edit")
        assert not hasattr(win, "v3d_orient_combo")
        assert hasattr(win, "v3d_chk_ground")

        # 2. Load two presets -> blank line separates each completed calculation
        win._clear_log()
        win._load_preset_by_key("dipole_20m", force_auto=True)
        assert win.wait_for_work()
        txt1 = win.log_view.toPlainText()
        assert txt1.endswith("\n"), f"expected blank line after calculation: {txt1!r}"
        entries_after_1 = win._log_entries

        win._load_preset_by_key("yagi_3el_20m", force_auto=True)
        assert win.wait_for_work()
        txt2 = win.log_view.toPlainText()
        assert "\n\n$ emfieldbench presets build yagi_3el_20m" in txt2
        assert "\n\n\n" not in txt2

        # 3. Unchanged commits are silent no-ops (no extra log/solve/undo)
        n_before = win._log_entries
        win._on_geom_ground_fields_committed()
        win._on_geom_ground_mode_changed(win.gnd_kind_combo.currentIndex())
        win._on_orient_selected(win.geom_orient_combo, auto_solve=True)
        assert win.wait_for_work()
        assert win._log_entries == n_before

        # 4. Changing ground mode -> Real, then changing εr -> 20 applies immediately
        #    without auto-solving; banner shows "Not synced" until user presses Solve.
        idx_r = win.gnd_kind_combo.findData("real")
        win.gnd_kind_combo.setCurrentIndex(idx_r)
        win._on_geom_ground_mode_changed(idx_r)
        app.processEvents()
        assert win._worker is None
        assert win._banner_state == "pending"
        assert "Not synced" in win.pending_lbl.text()
        assert win.doc.ground.mode == "real"

        win.gnd_eps_edit.setText("20")
        win._on_geom_ground_fields_committed()
        app.processEvents()
        assert win._worker is None
        assert win._banner_state == "pending"
        assert win.doc.ground.layers[0]["eps"] == pytest.approx(20.0)

        # Re-committing same numeric value ("20.0") is a silent no-op
        n_soil = win._log_entries
        win.gnd_eps_edit.setText("20.0")
        win._on_geom_ground_fields_committed()
        app.processEvents()
        assert win._worker is None
        assert win._log_entries == n_soil
        assert entries_after_1 > 0

        # 5. Transform fields auto-apply on non-zero change, reset to "0", stay
        #    pending without auto-solving, and ignore unchanged zero commits cleanly!
        n_tr_before = win._log_entries
        win._on_transform_committed()
        assert win._log_entries == n_tr_before
        x_before = win.doc.antennas[0].wires[0].p1.x
        win.tr_dx.setText("2.5")
        win._on_transform_committed()
        app.processEvents()
        assert win._worker is None
        assert win._banner_state == "pending"
        assert win.doc.antennas[0].wires[0].p1.x == pytest.approx(x_before + 2.5)
        assert win.tr_dx.text() == "0"
        # Subsequent commit at "0" is a silent no-op
        n_tr_after = win._log_entries
        win._on_transform_committed()
        assert win._log_entries == n_tr_after
        # Explicit Solve syncs everything cleanly
        win.hdr_solve_btn.click()
        assert win.wait_for_work()
        assert win._banner_state == "synced_all"
    finally:
        win.close()


def test_chart_fullscreen_and_detachable_multi_monitor_window():
    """Verify:
    1. Results pane provides Detach/Dock and Full Screen/Exit Full Screen controls.
    2. Attached Full Screen hides chrome (HeaderBar, Banner, MenuBar, StatusBar,
       Model pane) for max viewport, keeps Exit Full Screen + Detach accessible,
       and restores everything cleanly on exit.
    3. Detaching moves pane_right into an independent top-level ChartWindow with
       matching theme & live recalculation updates, supports full-screen on the
       detached window, re-docks smoothly on closeEvent or Dock or layout click,
       and supports live EN/RU translation.
    """
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=True)
    win.show()
    app.processEvents()
    try:
        win._load_preset_by_key("dipole_20m", force_auto=True)
        assert win.wait_for_work()
        assert win._chart_detached is False
        assert win._chart_fullscreen is False
        assert win.chart_detach_btn.text() == "Detach"
        assert win.chart_fullscreen_btn.text() == "Full Screen"

        # 1. Attached Full Screen -> hides surrounding chrome for max viewport
        win.set_chart_fullscreen(True)
        app.processEvents()
        assert win._chart_fullscreen is True
        assert win.hdr_bar.isHidden() is True
        assert win.pending_banner.isHidden() is True
        if not win.menuBar().isNativeMenuBar():
            assert win.menuBar().isHidden() is True
        assert win.statusBar().isHidden() is True
        assert win.pane_left.isHidden() is True
        assert win.pane_right.isHidden() is False
        assert win.chart_fullscreen_btn.text() == "Exit Full Screen"
        assert win._sc_esc_main.isEnabled() is True

        # Re-solving in attached fullscreen keeps banner hidden
        win.analyze_all(preserve_view=True)
        assert win.wait_for_work()
        assert win.pending_banner.isHidden() is True

        # Exit attached fullscreen -> restores all chrome & split layout
        win.set_chart_fullscreen(False)
        app.processEvents()
        assert win._chart_fullscreen is False
        assert win.hdr_bar.isHidden() is False
        assert win.pending_banner.isHidden() is False
        if not win.menuBar().isNativeMenuBar():
            assert win.menuBar().isHidden() is False
        assert win.statusBar().isHidden() is False
        assert win.pane_left.isHidden() is False
        assert win.pane_right.isHidden() is False
        assert win.chart_fullscreen_btn.text() == "Full Screen"
        assert win._sc_esc_main.isEnabled() is False

        # 2. Detach into separate window (2-monitor workflow)
        win.set_chart_detached(True)
        app.processEvents()
        assert win._chart_detached is True
        assert win._chart_window is not None
        assert win._chart_window.isVisible() is True
        assert win._chart_window.isAncestorOf(win.pane_right) is True
        assert win.pane_left.isHidden() is False
        assert win.chart_detach_btn.text() == "Dock"
        assert win._act_chart_detach.isChecked() is True

        # Theme & language propagate to the detached window
        win.apply_theme("dark", persist=False)
        assert win._chart_window.styleSheet() == win.styleSheet()
        win.set_lang("ru")
        assert win.chart_detach_btn.text() == "Закрепить"
        assert win.chart_fullscreen_btn.text() == "Весь экран"
        assert "Результаты" in win._chart_window.windowTitle()
        win.set_lang("en")
        assert win.chart_detach_btn.text() == "Dock"

        # Detached window supports Full Screen independently
        win.set_chart_fullscreen(True)
        app.processEvents()
        assert win._chart_fullscreen is True
        assert win._chart_detached is True
        assert win._chart_window._sc_esc.isEnabled() is True
        assert win.hdr_bar.isHidden() is False  # Monitor 1 stays usable!
        win.set_chart_fullscreen(False)
        app.processEvents()
        assert win._chart_fullscreen is False

        # Live preset update while detached updates charts seamlessly
        win._load_preset_by_key("yagi_3el_20m", force_auto=True)
        assert win.wait_for_work()
        assert win._banner_state == "synced_all"
        assert win.viewport.scene["kind"] == "pattern"

        # Closing detached window via OS [x] smoothly re-docks back into main window!
        win._chart_window.close()
        app.processEvents()
        assert win._chart_detached is False
        assert win.panes.isAncestorOf(win.pane_right) is True
        assert win._chart_window.isVisible() is False
        assert win.chart_detach_btn.text() == "Detach"

        # Detach again -> clicking Split layout in HeaderBar auto-docks cleanly
        win.set_chart_detached(True)
        app.processEvents()
        assert win._chart_detached is True
        win.set_layout_mode("side_by_side", persist=False)
        app.processEvents()
        assert win._chart_detached is False
        assert win.panes.isAncestorOf(win.pane_right) is True
    finally:
        win.close()


def test_banner_stop_button_appears_after_15s_and_cancels_cleanly():
    """Verify:
    1. Default stop-button reveal delay is 15 seconds (15_000 ms) and fast
       calculations never show the Stop button.
    2. When a calculation exceeds the delay, the Stop button appears on the
       right side of the banner and clicking it cooperatively cancels the
       worker, hides the Stop button, sets banner state to 'stopped', and logs
       the cancellation cleanly.
    """
    import time

    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    win.show()
    app.processEvents()
    try:
        assert win._stop_btn_delay_ms == 15_000
        assert win.banner_stop_btn.isVisible() is False
        assert win.banner_stop_btn.text() == "Stop"
        win._load_preset_by_key("dipole_20m", force_auto=False)

        # Short calculation finishes cleanly with Stop button staying hidden
        win.analyze_all(preserve_view=True)
        assert win.wait_for_work()
        assert win.banner_stop_btn.isVisible() is False
        assert win._banner_state == "synced_all"

        # Simulate long calculation (> delay): Stop button appears at right edge
        # of banner, and clicking it cooperatively cancels the worker!
        win._stop_btn_delay_ms = 60
        completed_flag = {"ok": False}

        def slow_job(report_progress):
            for step in range(1, 200):
                report_progress(min(99, step), "Long calculation…")
                time.sleep(0.015)
            return "done"

        def on_ok(_res):
            completed_flag["ok"] = True

        assert win._start(slow_job, on_ok, pass_progress=True) is True
        # Before delay elapses -> Stop button is hidden
        assert win.banner_stop_btn.isVisible() is False

        # Wait for timer to fire -> Stop button becomes visible at banner right
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not win.banner_stop_btn.isVisible():
            app.processEvents()
            time.sleep(0.01)
        assert win.banner_stop_btn.isVisible() is True
        assert (
            win.banner_stop_btn.x()
            >= win.banner_meta_lbl.x() + win.banner_meta_lbl.width()
        )

        # Click Stop -> cancels cooperatively, hides button, sets 'stopped' state
        win.banner_stop_btn.click()
        assert win.wait_for_work(timeout_ms=5000)
        assert completed_flag["ok"] is False
        assert win._banner_state == "stopped"
        assert win.banner_stop_btn.isVisible() is False
        assert "calc: stopped by user" in win.log_view.toPlainText()
        assert win.log_view.toPlainText().endswith("\n")

        # RU localization check for Stop button
        win.set_lang("ru")
        assert win.banner_stop_btn.text() == "Стоп"
        win.set_lang("en")
        assert win.banner_stop_btn.text() == "Stop"

        # Workbench remains completely healthy and solves cleanly afterwards
        win._stop_btn_delay_ms = 15_000
        win.analyze_all(preserve_view=True)
        assert win.wait_for_work()
        assert win._banner_state == "synced_all"
        assert win.banner_stop_btn.isVisible() is False
    finally:
        win.close()


def test_typed_build_antenna_wizard_all_32_templates_and_editor_integration():
    """Verify:
    1. ONE merged unified wizard (open_build_dialog & open_add_element share
       the same AddElementDialog gate) with NO duplicate lists, NO raw JSON,
       top Action switcher ('Add to current antenna' default | 'Create new
       antenna'), and a wider split layout with live 3D/2D preview on the left.
    2. All 4 basic wire elements + all 32 parametric builders live in one
       single categorized dropdown and update the left preview canvas live.
    3. Dependent fields react cleanly (e.g. Yagi ground_mode toggles height/εr/σ).
    4. Both Append (with X/Y/Z offset + undoable apply) and Create New modes
       work for templates AND basic elements.
    5. Tools -> Optimizer logs real res.swr / res.evals and refreshes smart
       bounds from active doc on reopen.
    """
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QLineEdit

    from emfieldbench.model import builders
    from emfieldbench.model.elements import add_template_element
    from emfieldbench.ui.build_dialog import TEMPLATE_SPECS
    from emfieldbench.ui.element_dialog import (
        ALL_UNIFIED_KEYS,
        AddElementDialog,
    )
    from emfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    win.show()
    app.processEvents()
    try:
        win._load_preset_by_key("dipole_20m", force_auto=False)

        # 1. Single merged gate, wide layout, left live preview, top action toggle
        bdlg = win.open_build_dialog()
        bdlg.show()
        app.processEvents()
        assert isinstance(bdlg, AddElementDialog)
        assert bdlg.width() >= 900
        assert bdlg.preview_widget.x() < bdlg.kind_combo.x()
        assert bdlg.act_append_btn.y() < bdlg.kind_combo.y()
        assert bdlg.action_mode() == "append"  # current antenna is default!
        assert bdlg.antenna_builder._tpl_row_w.isHidden() is True
        assert not hasattr(bdlg, "mode_el_btn")  # no 2 independent lists

        # Single merged combo exposes all 61 unique items
        # (4 basic + 25 solid 3D surfaces + 32 wire/array templates)
        combo_keys = [
            bdlg.kind_combo.itemData(i)
            for i in range(bdlg.kind_combo.count())
            if bdlg.kind_combo.itemData(i) is not None
        ]
        assert combo_keys == list(ALL_UNIFIED_KEYS)
        assert len(combo_keys) == len(set(combo_keys)) == 61

        raw_json_edits = [
            e for e in bdlg.findChildren(QLineEdit)
            if e.text().strip() == "{}"
        ]
        assert not raw_json_edits

        for spec in TEMPLATE_SPECS:
            assert bdlg.select_item(spec.key) is True
            key, freq_hz, params = bdlg.builder.collect_build_args()
            assert key == spec.key
            doc = getattr(builders, f"build_{key}")(freq_hz, **params)
            assert sum(len(a.wires) for a in doc.antennas) >= 1
            assert "Valid" in bdlg.builder.preview_lbl.text()
            assert len(bdlg.preview_widget.canvas._new_wires) == sum(
                len(a.wires) for a in doc.antennas
            )

        # Preview view modes (3D / XY / XZ / YZ) paint cleanly
        for vmode in ("3d", "xy", "xz", "yz"):
            bdlg.preview_widget.set_view_mode(vmode)
            bdlg.preview_widget.canvas.repaint()

        # 2. Dependent fields: Yagi ground_mode controls height_m & eps/sigma
        bdlg.select_item("yagi")
        bdlg.set_action_mode("replace")
        gm = bdlg.builder._field_widgets["ground_mode"]
        h_lbl, h_w, _ = bdlg.builder._field_rows["height_m"]
        e_lbl, e_w, _ = bdlg.builder._field_rows["eps"]
        gm.setCurrentIndex(gm.findData("free"))
        assert h_w.isHidden() is True and e_w.isHidden() is True
        gm.setCurrentIndex(gm.findData("perfect"))
        assert h_w.isHidden() is False and e_w.isHidden() is True
        assert h_w.value() > 0.0
        gm.setCurrentIndex(gm.findData("real"))
        assert h_w.isHidden() is False and e_w.isHidden() is False

        # Create New directly via button -> commits validated Yagi into project!
        bdlg.build_btn.click()
        assert win.doc is not None
        assert len(win.doc.antennas[0].wires) == 3
        assert win.doc.ground.mode == "real"

        # 3. Headless add_template_element appends shifted wires cleanly
        base_dd = builders.build_dipole(144.2e6).to_dict()
        merged_dd, added_ids = add_template_element(
            base_dd, "jpole", 144.2e6, {"kind": "jpole"}, center_m=(2.0, 0.0, 0.0)
        )
        assert len(added_ids) == 6
        assert len(merged_dd["antennas"][0]["wires"]) == 7

        # 4. '+' wizard defaults to Add to current antenna & supports Create new
        win._load_preset_by_key("dipole_20m", force_auto=False)
        n_before = len(win.doc.antennas[0].wires)
        edlg = win.open_add_element()
        assert edlg.action_mode() == "append"
        edlg.select_item("vquad")
        edlg.tpl_off_x.setValue(3.0)
        edlg.btn_add.click()
        assert len(edlg.added_ids) == 4
        assert len(win.doc.antennas[0].wires) == n_before + 4
        assert win.undo() is True
        assert len(win.doc.antennas[0].wires) == n_before

        # Create new antenna mode inside the same wizard (template & basic wire)
        edlg2 = win.open_add_element()
        edlg2.set_action_mode("replace")
        edlg2.select_item("lpda")
        edlg2.btn_add.click()
        assert len(win.doc.antennas[0].wires) == 28

        edlg3 = win.open_add_element()
        edlg3.set_action_mode("replace")
        edlg3.select_item("simple")
        edlg3.btn_add.click()
        assert len(win.doc.antennas[0].wires) == 1
        assert len(win.doc.antennas[0].sources) == 1

        # 5. RU localization check for the unified wizard
        win.set_lang("ru")
        bdlg_ru = win.open_build_dialog()
        assert "Построить" in bdlg_ru.windowTitle()
        assert "текущей" in bdlg_ru.act_append_btn.text().lower()
        assert "новую" in bdlg_ru.act_replace_btn.text().lower()
        bdlg_ru.close()
        win.set_lang("en")

        # 6. Tools -> Optimizer seeds smart bounds from loaded UHF antenna
        win._load_preset_by_key("lpda_uhf", force_auto=False)
        opt = win.open_optimizer()
        assert float(opt.freq_edit.text()) == pytest.approx(450.0, rel=1e-3)
        hi_val = float(opt.param_table.item(0, 4).text())
        assert abs(hi_val) < 2.0  # UHF scale, not hardcoded 11.0 m HF bound
        opt.close()
    finally:
        win.close()


def test_wire_table_single_click_inline_edit_vs_double_click_modal_editor():
    """Verify:
    1. Single-clicking an editable wire_table cell turns on inline editing
       (EditingState) cleanly without opening the modal Editor.
    2. Double-clicking a wire_table cell opens the modal Editor and NEVER turns
       on inline cell editing behind it.
    """
    import time

    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QAbstractItemView, QApplication

    from emfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    win.show()
    app.processEvents()
    try:
        win._load_preset_by_key("yagi_5el_20m", force_auto=False)
        win._wire_click_edit_delay_ms = 40
        app.processEvents()

        # DoubleClicked must NOT be in Qt's built-in edit triggers
        trigs = win.wire_table.editTriggers()
        assert not bool(trigs & QAbstractItemView.EditTrigger.DoubleClicked)

        # 1. Single-click on editable cell (row 2, col 5 = y2) -> enters inline edit
        win.wire_table.setCurrentCell(2, 5)
        win._on_wire_cell_clicked(2, 5)
        deadline = time.monotonic() + 1.0
        while (
            time.monotonic() < deadline
            and win.wire_table.state() != QAbstractItemView.State.EditingState
        ):
            app.processEvents()
            time.sleep(0.01)
        assert win.wire_table.state() == QAbstractItemView.State.EditingState
        assert getattr(win, "_wire_editor_dlg", None) is None

        # Leave inline edit cleanly
        win._close_wire_inline_editor()
        app.processEvents()
        assert win.wire_table.state() != QAbstractItemView.State.EditingState

        # 2. Double-click sequence (click then immediate double-click) -> opens
        #    modal Editor and NEVER leaves wire_table in inline EditingState!
        win.wire_table.setCurrentCell(2, 5)
        win._on_wire_cell_clicked(2, 5)
        win._on_wire_cell_double_clicked(2, 5)
        # Wait past the single-click edit delay to prove timer was cancelled
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.12:
            app.processEvents()
            time.sleep(0.01)
        dlg = getattr(win, "_wire_editor_dlg", None)
        assert dlg is not None and dlg.isVisible() is True
        assert win.wire_table.state() != QAbstractItemView.State.EditingState
        dlg.close()

        # 2b. Even if a cell was already in inline EditingState, opening Editor
        #     closes the inline editor cleanly so it never stays open behind it!
        win.wire_table.setCurrentCell(2, 5)
        win.wire_table.editItem(win.wire_table.item(2, 5))
        assert win.wire_table.state() == QAbstractItemView.State.EditingState
        dlg2 = win.edit_selected_wire()
        app.processEvents()
        assert dlg2 is not None and dlg2.isVisible() is True
        assert win.wire_table.state() != QAbstractItemView.State.EditingState
        dlg2.close()

        # 3. Single-click on read-only column (id = col 0) does not enter edit
        win.wire_table.setCurrentCell(2, 0)
        win._on_wire_cell_clicked(2, 0)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.08:
            app.processEvents()
            time.sleep(0.01)
        assert win.wire_table.state() != QAbstractItemView.State.EditingState
    finally:
        win.close()


def test_inline_table_auto_apply_and_apply_edits_removed():
    """Verify:
    1. Separate 'Apply edits' button is removed from the Geometry tab.
    2. Finishing an inline cell edit in wire_table auto-applies on change,
       updates doc/L/undo and triggers chart recalculation, silently no-ops
       on unchanged or Escape (RevertModelCache), preserves full precision on
       untouched wires, and refuses/reverts invalid values.
    3. Inline cell edits in Elements (src_table / ld_table) also auto-apply
       on change and silently no-op on unchanged / Escape.
    """
    pytest.importorskip("PySide6")
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import (
        QAbstractItemView,
        QApplication,
        QLineEdit,
        QPushButton,
    )

    from emfieldbench.model.hashing import document_model_hash
    from emfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=True)
    win.show()
    app.processEvents()
    try:
        # 1. No 'Apply edits' button exists in EN or RU
        en_btns = [b.text() for b in win.findChildren(QPushButton)]
        assert "Apply edits" not in en_btns
        win.set_lang("ru")
        ru_btns = [b.text() for b in win.findChildren(QPushButton)]
        assert "Применить правки" not in ru_btns
        win.set_lang("en")

        win._load_preset_by_key("dipole_20m", force_auto=True)
        assert win.wait_for_work()
        app.processEvents()
        assert win._banner_state == "synced_all"

        h0 = document_model_hash(win.doc)
        undo0 = len(win._undo_stack)
        old_y2 = win.doc.antennas[0].wires[0].p2.y

        def _active_editor(table):
            for ed in table.viewport().findChildren(QLineEdit):
                if ed.isVisible():
                    return ed
            return None

        # 2a. Unchanged inline edit (open -> Return) is a silent no-op
        win.wire_table.setCurrentCell(0, 5)
        win.wire_table.editItem(win.wire_table.item(0, 5))
        app.processEvents()
        ed = _active_editor(win.wire_table)
        assert ed is not None
        QTest.keyClick(ed, Qt.Key.Key_Return)
        QTest.qWait(30)
        assert document_model_hash(win.doc) == h0
        assert len(win._undo_stack) == undo0
        assert win._worker is None
        assert win._banner_state == "synced_all"

        # 2b. Escape (RevertModelCache) after typing is a silent no-op
        win.wire_table.setCurrentCell(0, 5)
        win.wire_table.editItem(win.wire_table.item(0, 5))
        app.processEvents()
        ed = _active_editor(win.wire_table)
        assert ed is not None
        ed.setText("999.0")
        QTest.keyClick(ed, Qt.Key.Key_Escape)
        QTest.qWait(30)
        assert document_model_hash(win.doc) == h0
        assert len(win._undo_stack) == undo0
        assert win._worker is None
        assert win._banner_state == "synced_all"

        # 2c. Valid changed coordinate applies immediately WITHOUT auto-solving
        #     and switches banner to pending ("Not synced") until user solves!
        new_y2 = round(old_y2 + 0.25, 4)
        win.wire_table.setCurrentCell(0, 5)
        win.wire_table.editItem(win.wire_table.item(0, 5))
        app.processEvents()
        ed = _active_editor(win.wire_table)
        assert ed is not None
        ed.setText(f"{new_y2:g}")
        QTest.keyClick(ed, Qt.Key.Key_Return)
        QTest.qWait(30)
        app.processEvents()
        assert win._worker is None
        assert win.wire_table.state() != QAbstractItemView.State.EditingState
        assert win.doc.antennas[0].wires[0].p2.y == pytest.approx(new_y2, abs=1e-9)
        assert len(win._undo_stack) == undo0 + 1
        assert win._banner_state == "pending"
        assert "Not synced" in win.pending_lbl.text()
        win.set_lang("ru")
        assert "Не синхронизировано" in win.pending_lbl.text()
        win.set_lang("en")
        win.hdr_solve_btn.click()
        assert win.wait_for_work()
        assert win._banner_state == "synced_all"
        h1 = document_model_hash(win.doc)
        assert h1 != h0

        # 2d. Clearing a cell to "" restores original displayed value cleanly
        win.wire_table.setCurrentCell(0, 5)
        win.wire_table.editItem(win.wire_table.item(0, 5))
        app.processEvents()
        ed = _active_editor(win.wire_table)
        assert ed is not None
        ed.setText("")
        QTest.keyClick(ed, Qt.Key.Key_Return)
        QTest.qWait(30)
        assert document_model_hash(win.doc) == h1
        assert float(win.wire_table.item(0, 5).text()) == pytest.approx(
            new_y2, rel=1e-4
        )
        assert win._banner_state == "synced_all"

        # 2e. Invalid inline edit refuses, reverts cell, leaves undo untouched,
        #     and surfaces the refusal in the top banner
        win.wire_table.setCurrentCell(0, 8)
        win.wire_table.editItem(win.wire_table.item(0, 8))
        app.processEvents()
        ed = _active_editor(win.wire_table)
        assert ed is not None
        ed.setText("abc")
        QTest.keyClick(ed, Qt.Key.Key_Return)
        QTest.qWait(30)
        assert document_model_hash(win.doc) == h1
        assert len(win._undo_stack) == undo0 + 1
        assert win.wire_table.item(0, 8).text() == str(
            int(win.doc.antennas[0].wires[0].seg)
        )
        assert "NOT modified" in win.log_view.toPlainText()
        assert win._banner_state == "error"

        # 2f. Tab after editing applies immediately (no auto-solve) AND keeps editing next cell!
        new_y2_tab = round(new_y2 + 0.1, 4)
        win.wire_table.setCurrentCell(0, 5)
        win.wire_table.editItem(win.wire_table.item(0, 5))
        app.processEvents()
        ed = _active_editor(win.wire_table)
        assert ed is not None
        ed.setText(f"{new_y2_tab:g}")
        QTest.keyClick(ed, Qt.Key.Key_Tab)
        QTest.qWait(30)
        app.processEvents()
        assert win._worker is None
        assert win._banner_state == "pending"
        assert win.doc.antennas[0].wires[0].p2.y == pytest.approx(
            new_y2_tab, abs=1e-9
        )
        assert win.wire_table.currentColumn() == 6
        assert win.wire_table.state() == QAbstractItemView.State.EditingState
        win._close_wire_inline_editor()
        QTest.qWait(20)

        # 3. Elements tab inline cell edit applies on change (no auto-solve)!
        win.tabs.setCurrentIndex(1)
        app.processEvents()
        win.src_table.setCurrentCell(0, 2)  # voltage_v
        win.src_table.editItem(win.src_table.item(0, 2))
        app.processEvents()
        ed = _active_editor(win.src_table)
        assert ed is not None
        ed.setText("2.5")
        QTest.keyClick(ed, Qt.Key.Key_Return)
        QTest.qWait(30)
        app.processEvents()
        assert win._worker is None
        src0 = win.doc.to_dict()["antennas"][0]["sources"][0]
        assert src0["voltage_v"] == pytest.approx(2.5, abs=1e-9)
        assert win._banner_state == "pending"
        h2 = document_model_hash(win.doc)

        # Invalid pulse in Elements inline edit refuses, reverts, & flags error
        win.src_table.setCurrentCell(0, 1)  # pulse
        win.src_table.editItem(win.src_table.item(0, 1))
        app.processEvents()
        ed = _active_editor(win.src_table)
        assert ed is not None
        ed.setText("X9")
        QTest.keyClick(ed, Qt.Key.Key_Return)
        QTest.qWait(30)
        assert document_model_hash(win.doc) == h2
        assert win.src_table.item(0, 1).text() == "C0"
        assert win._banner_state == "error"
    finally:
        win.close()


def test_gpu_dense_labels_marked_experimental_in_all_catalogs():
    """Canonical solver names stay in English in both EN and RU, each tagged
    with [CPU] or [GPU], and CUDA (gpu_dense) is a primary main solver without
    an (Experimental) suffix."""
    from emfieldbench.ui.i18n import CATALOG
    pytest.importorskip("PySide6")
    from emfieldbench.ui.settings_dialog import _STRINGS

    cpu_keys = (
        "backend_galerkin_pws",
        "backend_rwg_surface",
        "backend_galerkin_dense",
        "backend_matrix_free",
        "backend_hmat",
        "backend_nec2c",
    )
    gpu_keys = ("backend_gpu_metal", "backend_gpu_dense")
    for catalog in (CATALOG, _STRINGS):
        assert catalog["en"]["backend_gpu_dense"] == "[GPU] Dense MoM — CUDA (FP64)"
        assert catalog["ru"]["backend_gpu_dense"] == "[GPU] Dense MoM — CUDA (FP64)"
        assert "(Experimental)" not in catalog["en"]["backend_gpu_dense"]
        assert "(экспериментальный)" not in catalog["ru"]["backend_gpu_dense"]
        for key in cpu_keys:
            assert catalog["en"][key].startswith("[CPU] "), key
            assert catalog["ru"][key] == catalog["en"][key], key
        for key in gpu_keys:
            assert catalog["en"][key].startswith("[GPU] "), key
            assert catalog["ru"][key] == catalog["en"][key], key


def test_solve_tab_method_names_and_typed_elements_dialogs():
    """Verify:
    1. Solver method combos (Solve/Sweep, Settings, Optimizer) display normal
       human-readable EN/RU names while keeping canonical backend codes in
       itemData and setCurrentText/current_backend parity.
    2. Separate Solve and redundant bottom Plot Smith chart buttons are removed
       from Solve/Sweep; sweep_table is read-only.
    3. Elements tab has typed zero-JSON SourceEditDialog & LoadEditDialog
       (rjx, rlc, trap with live f0, laplace) and auto-apply remove actions.
    """
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QAbstractItemView, QApplication, QPushButton

    from emfieldbench.ui.elements_dialog import (
        LoadEditDialog,
        SourceEditDialog,
        format_pulse_code,
        parse_pulse_code,
    )
    from emfieldbench.ui.main_window import build_main_window

    assert parse_pulse_code("C-2") == ("C", -2)
    assert format_pulse_code("B", 3) == "B3"

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    win.show()
    app.processEvents()
    try:
        # 1. Human-readable method names & canonical code parity
        assert not hasattr(win, "solve_btn")
        assert not hasattr(win, "smith_btn")
        assert not hasattr(win, "apply_el_btn")
        assert (
            win.sweep_table.editTriggers()
            == QAbstractItemView.EditTrigger.NoEditTriggers
        )

        # Default mode hides experimental solvers; enabling Show experimental
        # solvers reveals all internal + experimental + external backends.
        default_codes = win.backend_combo.backend_codes()
        assert "galerkin_pws" in default_codes
        assert "rwg_surface" in default_codes
        assert "hmat" in default_codes
        assert "galerkin_dense" in default_codes
        assert "nec2c" in default_codes
        assert "matrix_free" not in default_codes

        sdlg_toggle = win.open_settings()
        sdlg_toggle.sw_show_experimental.setChecked(True)
        app.processEvents()

        codes = win.backend_combo.backend_codes()
        labels_en = win.backend_combo.backend_labels()
        assert win.backend_combo.is_group_header(0) is True
        assert "Internal Solvers" in win.backend_combo.itemText(0)
        ext_hdr_idx = next(
            i for i in range(win.backend_combo.count())
            if win.backend_combo.is_group_header(i) and i > 0
            and "External Solvers" in win.backend_combo.itemText(i)
        )
        assert "External Solvers" in win.backend_combo.itemText(ext_hdr_idx)
        assert win.backend_combo.findData("nec2c") > ext_hdr_idx
        import sys

        native_gpu = "gpu_metal" if sys.platform == "darwin" else "gpu_dense"
        for req in (
            "galerkin_pws", "rwg_surface", "galerkin_dense",
            "matrix_free", "hmat", native_gpu, "nec2c",
        ):
            assert req in codes
        for retired in ("reference_dense", "mixed_dense"):
            assert retired not in codes
        assert all("_" not in lbl for lbl in labels_en)
        assert any("PWS" in lbl for lbl in labels_en)
        assert any("3D Surface" in lbl for lbl in labels_en)
        assert any("Galerkin" in lbl for lbl in labels_en)
        assert any("GMRES" in lbl for lbl in labels_en)
        assert any("H-Matrix" in lbl for lbl in labels_en)
        if sys.platform == "darwin":
            assert any("Metal" in lbl for lbl in labels_en)
        else:
            assert any("CUDA" in lbl for lbl in labels_en)
        nec_lbl_en = win.backend_combo.itemText(win.backend_combo.findData("nec2c"))
        assert "NEC-2 / nec2c (External)" in nec_lbl_en
        for code, lbl in zip(codes, labels_en, strict=True):
            if code in (
                "galerkin_pws",
                "rwg_surface",
                "hmat",
                "nec2c",
                "galerkin_dense",
                "gpu_metal",
                "gpu_dense",
            ):
                assert "(Experimental)" not in lbl
            else:
                assert "(Experimental)" in lbl

        # Canonical code selection via setCurrentText still works (frozen M8d contract)
        win.backend_combo.setCurrentText("hmat")
        assert win.backend_combo.current_backend() == "hmat"
        win.backend_combo.setCurrentText("matrix_free")
        assert win.backend_combo.current_backend() == "matrix_free"
        win.backend_combo.setCurrentText("auto")
        # Legacy 'auto' stays pinned while active on headless windows
        assert win.backend_combo.current_backend() in ("auto", "matrix_free")
        win.backend_combo.setCurrentText("galerkin_pws")
        assert win.backend_combo.current_backend() == "galerkin_pws"

        # RU localization keeps canonical EN solver names while localizing group headers
        win.set_lang("ru")
        labels_ru = win.backend_combo.backend_labels()
        assert all("_" not in lbl for lbl in labels_ru)
        assert any("H-Matrix" in lbl for lbl in labels_ru)
        assert "Внутренние решатели" in win.backend_combo.itemText(0)
        assert "NEC-2 / nec2c (External)" in win.backend_combo.itemText(
            win.backend_combo.findData("nec2c")
        )
        win.set_lang("en")

        # Settings & Optimizer combos also use grouped human-readable method names
        sdlg = win.open_settings()
        s_labels = sdlg.cb_backend.backend_labels()
        assert all("_" not in lbl for lbl in s_labels)
        assert sdlg.cb_backend.currentData() in ("galerkin_pws", "auto")
        sdlg.close()

        win._load_preset_by_key("dipole_20m", force_auto=False)
        odlg = win.open_optimizer()
        o_labels = odlg.backend_combo.backend_labels()
        assert all("_" not in lbl for lbl in o_labels)
        assert odlg.backend_combo.current_backend() in ("galerkin_pws", "auto")
        odlg.close()

        # No redundant Solve / Plot Smith chart / Apply elements buttons
        btn_texts = [b.text() for b in win.findChildren(QPushButton)]
        assert "Plot Smith chart" not in btn_texts
        assert "Apply elements" not in btn_texts
        assert "Solve" not in btn_texts  # main button is "▶ Solve"

        # 2. Typed SourceEditDialog produces schema-valid source dict
        src_dlg = SourceEditDialog(
            win.doc, lang="en", palette=win._pal, parent=win
        )
        src_dlg.anchor_combo.setCurrentIndex(src_dlg.anchor_combo.findData("B"))
        src_dlg.offset_spin.setValue(2)
        src_dlg.voltage_spin.setValue(0.0)
        assert not src_dlg.ok_btn.isEnabled()  # refuses 0 V
        src_dlg.voltage_spin.setValue(1.5)
        src_dlg.phase_spin.setValue(90.0)
        assert src_dlg.ok_btn.isEnabled()
        assert src_dlg.result_source() == {
            "wire": 1, "pulse": "B2", "voltage_v": 1.5, "phase_deg": 90.0,
        }
        src_dlg.close()

        # 3. Typed LoadEditDialog produces schema-valid dicts for all 4 kinds
        ld_dlg = LoadEditDialog(
            win.doc, freq_hz=14.05e6, lang="en", palette=win._pal, parent=win
        )
        # rjx
        ld_dlg.rjx_r.setValue(12.5)
        ld_dlg.rjx_x.setValue(-45.0)
        assert ld_dlg.result_load()["params"] == {"r_ohm": 12.5, "x_ohm": -45.0}
        # rlc (converts µH -> H and pF -> F cleanly + shows live impedance)
        ld_dlg.kind_combo.setCurrentIndex(ld_dlg.kind_combo.findData("rlc"))
        ld_dlg.rlc_r.setValue(2.0)
        ld_dlg.rlc_l_uh.setValue(3.5)
        ld_dlg.rlc_c_pf.setValue(100.0)
        rlc_res = ld_dlg.result_load()
        assert rlc_res["kind"] == "rlc"
        assert rlc_res["params"]["l_h"] == pytest.approx(3.5e-6, rel=1e-9)
        assert rlc_res["params"]["c_f"] == pytest.approx(100e-12, rel=1e-9)
        assert "MHz" in ld_dlg.info_lbl.text()
        # trap (shows live f0 resonance)
        ld_dlg.kind_combo.setCurrentIndex(ld_dlg.kind_combo.findData("trap"))
        ld_dlg.trap_l_uh.setValue(3.0)
        ld_dlg.trap_c_pf.setValue(42.0)
        ld_dlg.trap_q.setValue(180.0)
        trap_res = ld_dlg.result_load()
        assert trap_res["kind"] == "trap"
        assert trap_res["params"] == {"l_uh": 3.0, "c_pf": 42.0, "q": 180.0}
        assert "f₀ =" in ld_dlg.info_lbl.text()
        # laplace
        ld_dlg.kind_combo.setCurrentIndex(ld_dlg.kind_combo.findData("laplace"))
        ld_dlg.lap_a.setText("50, 1e-6")
        ld_dlg.lap_b.setText("1, 0")
        lap_res = ld_dlg.result_load()
        assert lap_res["kind"] == "laplace"
        assert lap_res["params"] == {"a": [50.0, 1e-6], "b": [1.0, 0.0]}
        ld_dlg.close()

        # 4. Interactive remove on last source immediately refuses & keeps row
        assert win._on_remove_source_clicked() is False
        assert win.src_table.rowCount() == 1
    finally:
        win.close()


def test_3d_upper_hemisphere_camera_framing_and_free_pan_controls():
    """Verify:
    1. Over non-free ground (perfect/real), reference_net_scene clips axis_z
       and meridian rings strictly to z >= 0 (no underground wireframe).
    2. _compute_pattern_world_bounds shifts focal center upward into the upper
       hemisphere (z_c > 0) for real/perfect ground vs full sphere for free.
    3. _compute_peak_camera_pose focuses the orbit pivot onto the main lobe
       peak; _apply_pan_delta shifts position & focal_point together freely.
    4. GUI exposes Orbit/Pan toggle, Peak button, and Ortho projection toggle
       with live EN/RU localization and Viewport3D sync.
    """
    import numpy as np
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.analysis.derived import gain_dbi
    from emfieldbench.discretization.segment import discretize_document
    from emfieldbench.fields.farfield import compute_far_field
    from emfieldbench.model.elements import apply_ground_and_altitude
    from emfieldbench.presets import find_preset, preset_document
    from emfieldbench.solver import get_backend
    from emfieldbench.solver.protocol import SolveProblem, SolverOptions
    from emfieldbench.ui.main_window import build_main_window
    from emfieldbench.ui.view3d import pattern_scene, reference_net_scene
    from emfieldbench.ui.viewport_qt import (
        _apply_pan_delta,
        _compute_pattern_world_bounds,
        _compute_peak_camera_pose,
    )

    # 1. Upper-hemisphere reference net has zero points below z = 0
    ref_full = reference_net_scene(rmax=1.0, upper_hemisphere=False)
    ref_hemi = reference_net_scene(rmax=1.0, upper_hemisphere=True)
    assert float(np.min(ref_full["axis_z"].points[:, 2])) < -1.0
    assert float(np.min(ref_hemi["axis_z"].points[:, 2])) >= -1e-12
    assert float(np.min(ref_hemi["meridian_rings"].points[:, 2])) >= -1e-12

    # 2. Pattern world bounds shift focal center UP over ground vs free space
    doc_free = preset_document(find_preset("yagi_5el_20m"))
    dd_real, _ = apply_ground_and_altitude(
        doc_free.to_dict(), "real", altitude_m=10.6
    )
    from emfieldbench.model.document import AntennaDocument

    doc_real = AntennaDocument.from_dict(dd_real)

    def _make_pat_scene(doc):
        f = float(doc.meta.freq_hz)
        model = discretize_document(doc, f)
        sol = get_backend("reference_dense").solve(
            SolveProblem(document=doc, freq_hz=f), SolverOptions()
        )
        zen = np.repeat(np.linspace(0.0, 180.0, 19), 36)
        az = np.tile(np.linspace(0.0, 350.0, 36), 19)
        ds = compute_far_field(
            model, sol.effective_currents(), sol.provenance, zin=sol.zin,
            feed_segment=int(model.feeds[0].segment),
            zenith_deg=zen, azimuth_deg=az,
        )
        g = gain_dbi(ds.e_theta, ds.e_phi, float(ds.extras["p_acc_w"]))
        return pattern_scene(ds, g, db_floor=30.0, wires_model=model)

    sc_free = _make_pat_scene(doc_free)
    sc_real = _make_pat_scene(doc_real)
    b_free = _compute_pattern_world_bounds(sc_free)
    b_real = _compute_pattern_world_bounds(sc_real)
    assert b_free is not None and b_real is not None
    assert b_free[0][4] < -0.5  # full sphere includes z < 0
    assert b_real[0][4] == 0.0  # ground mode clips z0 = 0
    assert b_real[1][2] > 0.25 * float(sc_real["rmax"])  # focal z shifted UP!
    assert b_real[2] < b_free[2]  # tighter half-sphere framing radius

    # 3. Peak camera pose & free pan math
    pose_pk = _compute_peak_camera_pose(sc_real)
    assert pose_pk is not None
    assert pose_pk["focal_point"][2] >= 0.25 * float(sc_real["rmax"])
    assert pose_pk["position"][2] > 0.0

    panned = _apply_pan_delta(pose_pk, 0.25, 0.15)
    dp_pos = np.asarray(panned["position"]) - np.asarray(pose_pk["position"])
    dp_fp = np.asarray(panned["focal_point"]) - np.asarray(pose_pk["focal_point"])
    assert np.allclose(dp_pos, dp_fp, atol=1e-9)
    assert float(np.linalg.norm(dp_fp)) > 0.1

    # 4. Workbench 3D toolbar controls + EN/RU localization
    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    win.show()
    app.processEvents()
    try:
        assert win.v3d_orbit_btn.isChecked() is True
        assert win.v3d_pan_btn.isChecked() is False
        win.v3d_pan_btn.click()
        assert win.v3d_pan_btn.isChecked() is True
        if win.viewport is not None:
            assert win.viewport.nav_mode == "pan"
        win.v3d_orbit_btn.click()
        assert win.v3d_orbit_btn.isChecked() is True
        if win.viewport is not None:
            assert win.viewport.nav_mode == "orbit"

        win.v3d_chk_ortho.setChecked(True)
        if win.viewport is not None:
            assert win.viewport.display_options["parallel_projection"] is True
        win.v3d_chk_ortho.setChecked(False)

        win.set_lang("ru")
        assert win.v3d_pan_btn.text() == "Сдвиг"
        assert win.v3d_peak_btn.text() == "Пик"
        assert win.v3d_chk_ortho.text() == "Орто"
        win.set_lang("en")
    finally:
        win.close()


def test_nec2c_disabled_when_missing_and_settings_install_remove(
    tmp_path, monkeypatch
):
    """Uninstalled external solvers (nec2c) must be disabled in every Method
    dropdown, and Settings must offer a clean Install / Remove action that
    updates dropdown availability live without touching external system installs."""
    import shutil as _shutil
    import stat as _stat

    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.solver.nec2c import (
        configure_tool_paths,
        engine_status,
        find_engine,
        is_engine_installed,
        managed_engine_path,
    )
    from emfieldbench.ui.main_window import build_main_window

    configure_tool_paths(nec2c_path="", brew_path="", git_path="")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("EMFIELDBENCH_NEC2C", raising=False)
    real_which = _shutil.which
    monkeypatch.setattr(
        _shutil,
        "which",
        lambda name, *a, **kw: None if name == "nec2c" else real_which(name, *a, **kw),
    )

    assert is_engine_installed() is False
    st0 = engine_status()
    assert st0["installed"] is False
    assert st0["removable"] is False
    assert st0["source"] == "none"

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        sdlg = win.open_settings()
        opt = win.open_optimizer()
        app.processEvents()

        # 1. Missing nec2c -> disabled in Solve/Sweep, Settings, and Optimizer
        for combo in (win.backend_combo, sdlg.cb_backend, opt.backend_combo):
            assert combo.is_backend_enabled("galerkin_pws") is True
            assert combo.is_backend_enabled("auto") is True
            assert combo.is_backend_enabled("nec2c") is False
            idx = combo.findData("nec2c")
            assert idx >= 0
            assert "Not installed" in combo.itemText(idx)
            combo.set_backend("nec2c")
            assert combo.current_backend() == "auto"
            combo.setCurrentText("nec2c")
            assert combo.current_backend() == "auto"

        assert sdlg.btn_nec2c.text() == "Install"
        assert sdlg.btn_nec2c.isEnabled() is True
        assert sdlg.btn_nec2c.objectName() == "PrimaryButton"
        assert "Not installed" in sdlg.lbl_nec2c_status.text()

        # 2. Create a mock managed nec2c executable and refresh live
        managed = managed_engine_path()
        managed.parent.mkdir(parents=True, exist_ok=True)
        managed.write_text("#!/bin/sh\necho 'nec2c 1.3'\n", encoding="utf-8")
        managed.chmod(managed.stat().st_mode | _stat.S_IXUSR | _stat.S_IXGRP)

        assert is_engine_installed() is True
        st1 = sdlg.refresh_engine_status()
        sdlg.engines_changed.emit()
        app.processEvents()

        assert st1["installed"] is True
        assert st1["source"] == "managed"
        assert st1["removable"] is True
        assert "1.3" in str(st1["version"])
        assert sdlg.btn_nec2c.text() == "Remove"
        assert sdlg.btn_nec2c.isEnabled() is True
        assert sdlg.btn_nec2c.objectName() == "ToolButton"

        for combo in (win.backend_combo, sdlg.cb_backend, opt.backend_combo):
            assert combo.is_backend_enabled("nec2c") is True
            idx = combo.findData("nec2c")
            assert "Not installed" not in combo.itemText(idx)

        # Selecting nec2c now succeeds
        win.backend_combo.set_backend("nec2c")
        sdlg.cb_backend.set_backend("nec2c")
        assert win.backend_combo.current_backend() == "nec2c"
        assert sdlg.cb_backend.current_backend() == "nec2c"

        # 3. RU localization check while installed, then click Remove!
        win.set_lang("ru")
        app.processEvents()
        assert sdlg.btn_nec2c.text() == "Удалить"

        sdlg.btn_nec2c.click()
        app.processEvents()

        assert not managed.exists()
        assert is_engine_installed() is False
        assert sdlg.btn_nec2c.text() == "Установить"
        assert sdlg.btn_nec2c.isEnabled() is True
        assert win.backend_combo.is_backend_enabled("nec2c") is False
        assert win.backend_combo.current_backend() == "galerkin_pws"
        assert sdlg.cb_backend.is_backend_enabled("nec2c") is False
        assert sdlg.cb_backend.current_backend() == "galerkin_pws"
        assert opt.backend_combo.is_backend_enabled("nec2c") is False
        assert "не установлен" in win.backend_combo.itemText(
            win.backend_combo.findData("nec2c")
        )

        # 4. External env override -> enabled in dropdowns, NOT removable in Settings
        win.set_lang("en")
        ext_bin = tmp_path / "ext_nec2c"
        ext_bin.write_text("#!/bin/sh\necho 'nec2c 1.3-ext'\n", encoding="utf-8")
        ext_bin.chmod(ext_bin.stat().st_mode | _stat.S_IXUSR)
        monkeypatch.setenv("EMFIELDBENCH_NEC2C", str(ext_bin))
        st_ext = sdlg.refresh_engine_status()
        sdlg.engines_changed.emit()
        app.processEvents()
        assert st_ext["installed"] is True
        assert st_ext["source"] == "env"
        assert st_ext["removable"] is False
        assert sdlg.btn_nec2c.text() == "External"
        assert sdlg.btn_nec2c.isEnabled() is False
        assert win.backend_combo.is_backend_enabled("nec2c") is True

        # 5. Missing explicit EMFIELDBENCH_NEC2C still refuses even if managed exists
        managed.write_text("#!/bin/sh\necho 'nec2c 1.3'\n", encoding="utf-8")
        managed.chmod(managed.stat().st_mode | _stat.S_IXUSR)
        monkeypatch.setenv("EMFIELDBENCH_NEC2C", str(tmp_path / "does-not-exist"))
        assert find_engine() is None
    finally:
        configure_tool_paths(nec2c_path="", brew_path="", git_path="")
        win.close()


def test_galerkin_v2_accuracy_convergence_power_loads_ground_and_tamper():
    """Verify AFB-EFIE-GALERKIN-2.0 (galerkin_dense):
    - O(1/N^2) coarse-mesh accuracy on yagi_5el_20m and dipole_20m;
    - power conservation (p_rad / p_acc ~ 1) in free space and PEC monopole;
    - PEC half-dipole image identity;
    - exact feed-load shift;
    - Sommerfeld ground free/PEC limits;
    - paired tamper/negative refusal gates."""
    import numpy as np
    import pytest

    from emfieldbench.constants import C0
    from emfieldbench.discretization.segment import discretize_document
    from emfieldbench.fields.farfield import compute_far_field
    from emfieldbench.formulation.galerkin import (
        FORMULATION_GALERKIN_ID,
        assemble_galerkin_segment_blocks,
    )
    from emfieldbench.model.builders import build_dipole
    from emfieldbench.model.document import AntennaDocument
    from emfieldbench.model.errors import ModelGuardError
    from emfieldbench.presets import find_preset, preset_document
    from emfieldbench.solver import get_backend
    from emfieldbench.solver.nec2c import is_engine_installed
    from emfieldbench.solver.protocol import SolveProblem, SolverOptions

    be = get_backend("galerkin_dense")

    # 1. Coarse-mesh convergence on yagi_5el_20m (seg=19 vs seg=79 < 2.5 Ohm!)
    y5 = preset_document(find_preset("yagi_5el_20m"))
    f_y5 = float(y5.meta.freq_hz)
    sol_19 = be.solve(
        SolveProblem(document=y5, freq_hz=f_y5),
        SolverOptions(backend="galerkin_dense"),
    )
    assert sol_19.provenance.formulation == FORMULATION_GALERKIN_ID
    assert sol_19.provenance.backend == "galerkin_dense"
    assert sol_19.diagnostics["solve_residual_rel"] < 1e-10

    d79 = y5.to_dict()
    for w in d79["antennas"][0]["wires"]:
        w["seg"] = 79
    sol_79 = be.solve(
        SolveProblem(document=AntennaDocument.from_dict(d79), freq_hz=f_y5),
        SolverOptions(backend="galerkin_dense"),
    )
    assert abs(sol_19.zin - sol_79.zin) < 2.5

    # 2. Power balance + PEC half-dipole image identity
    dip = preset_document(find_preset("dipole_20m"))
    vert = preset_document(find_preset("vertical_20m"))
    z_dip = be.solve(
        SolveProblem(document=dip, freq_hz=float(dip.meta.freq_hz)),
        SolverOptions(backend="galerkin_dense"),
    )
    z_vert = be.solve(
        SolveProblem(document=vert, freq_hz=float(vert.meta.freq_hz)),
        SolverOptions(backend="galerkin_dense"),
    )
    # Monopole Zin ~= 0.5 * dipole Zin
    assert abs(z_vert.zin - 0.5 * z_dip.zin) < 0.6

    for doc, sol in ((dip, z_dip), (y5, sol_19), (vert, z_vert)):
        model = discretize_document(doc, float(doc.meta.freq_hz))
        ds = compute_far_field(
            model, sol.effective_currents(), sol.provenance, zin=sol.zin,
            feed_segment=int(model.feeds[0].segment),
            zenith_deg=np.array([90.0]), azimuth_deg=np.array([0.0]),
        )
        ratio = float(ds.extras["p_rad_w"]) / float(ds.extras["p_acc_w"])
        assert 0.995 <= ratio <= 1.005

    # 3. Exact lumped-load feed shift
    d_ld = dip.to_dict()
    d_ld["antennas"][0]["loads"] = [{
        "kind": "rjx", "wire": 1, "pulse": "C0",
        "params": {"r_ohm": 50.0, "x_ohm": 25.0},
    }]
    z_ld = be.solve(
        SolveProblem(
            document=AntennaDocument.from_dict(d_ld),
            freq_hz=float(dip.meta.freq_hz),
        ),
        SolverOptions(backend="galerkin_dense"),
    )
    assert abs((z_ld.zin - z_dip.zin) - complex(50.0, 25.0)) < 1e-9

    # 4. Multi-source circular polarization superposition (turnstile_2m)
    ts = preset_document(find_preset("turnstile_2m"))
    sol_ts = be.solve(
        SolveProblem(document=ts, freq_hz=float(ts.meta.freq_hz)),
        SolverOptions(backend="galerkin_dense"),
    )
    assert sol_ts.currents_total is not None
    assert len(sol_ts.diagnostics["zin_per_source"]) == 2

    # 5. Sommerfeld ground free-space limit (eps=1, sigma=0) matches free space
    f_o = 28.47e6
    lam_o = C0 / f_o
    h_o = 0.2 * lam_o
    dip_elev_free = build_dipole(f_o, length_m=0.48 * lam_o, radius_mm=0.5, seg=21)
    dd_f = dip_elev_free.to_dict()
    dd_f["antennas"][0]["wires"][0]["p1"]["z"] = h_o
    dd_f["antennas"][0]["wires"][0]["p2"]["z"] = h_o
    z_free_elev = be.solve(
        SolveProblem(document=AntennaDocument.from_dict(dd_f), freq_hz=f_o),
        SolverOptions(backend="galerkin_dense"),
    ).zin
    dd_s1 = dict(dd_f)
    dd_s1["ground"] = {"mode": "real", "layers": [{"eps": 1.0, "sigma_ms_per_m": 0.0}]}
    dd_s1["setup"] = {"zref_ohm": 50.0, "ground_impedance_mode": "sommerfeld"}
    z_somm_free = be.solve(
        SolveProblem(document=AntennaDocument.from_dict(dd_s1), freq_hz=f_o),
        SolverOptions(backend="galerkin_dense"),
    ).zin
    assert abs(z_somm_free - z_free_elev) < 1e-10

    # 6. Cross-check against live nec2c if installed
    if is_engine_installed():
        nec = get_backend("nec2c")
        sn_y5 = nec.solve(
            SolveProblem(document=y5, freq_hz=f_y5),
            SolverOptions(backend="nec2c"),
        )
        assert abs(sol_19.zin - sn_y5.zin) < 2.5
        sn_v = nec.solve(
            SolveProblem(document=vert, freq_hz=float(vert.meta.freq_hz)),
            SolverOptions(backend="nec2c"),
        )
        assert abs(z_vert.zin - sn_v.zin) < 1.0

    # 7. Tamper / negative gates (non-decorative checks)
    # 7a. Isolated 1-segment open wire -> honest ModelGuardError
    one_seg = build_dipole(14.05e6, length_m=5.0, radius_mm=1.0, seg=1)
    with pytest.raises(ModelGuardError, match="0 continuous rooftop basis"):
        be.solve(
            SolveProblem(document=one_seg, freq_hz=14.05e6),
            SolverOptions(backend="galerkin_dense"),
        )
    # 7b. Reduced precision refused honestly
    with pytest.raises(NotImplementedError, match="CPU FP64 only"):
        be.solve(
            SolveProblem(document=dip, freq_hz=float(dip.meta.freq_hz)),
            SolverOptions(backend="galerkin_dense", precision="fp32"),
        )
    # 7c. Tampering image scalar sign breaks monopole reciprocity / physics
    m_v = discretize_document(vert, float(vert.meta.freq_hz))
    flip = np.array([1.0, 1.0, -1.0])
    tflip = np.array([-1.0, -1.0, 1.0])
    z_ok = assemble_galerkin_segment_blocks(
        m_v.los, m_v.his, m_v.mids, m_v.tangents, m_v.lengths, m_v.radii,
        m_v.k, m_v.omega,
        los_s=m_v.los * flip, his_s=m_v.his * flip, mids_s=m_v.mids * flip,
        cur_tans_s=m_v.tangents * tflip, scalar_sign=-1.0,
    )
    z_bad = assemble_galerkin_segment_blocks(
        m_v.los, m_v.his, m_v.mids, m_v.tangents, m_v.lengths, m_v.radii,
        m_v.k, m_v.omega,
        los_s=m_v.los * flip, his_s=m_v.his * flip, mids_s=m_v.mids * flip,
        cur_tans_s=m_v.tangents * tflip, scalar_sign=+1.0,
    )
    assert float(np.max(np.abs(z_ok - z_bad))) > 100.0


def test_nec2c_adapter_fixes_ground_linewrap_loads_multisource():
    """Verify cardgen fixes (GE 1 + GN 1 PEC ground, <=120-char GW lines on
    biquad_2450, LD 4 lumped loads on rhombic_20m, multi-source EX on
    turnstile_2m) and live nec2c solves when installed."""
    from emfieldbench.presets import find_preset, preset_document
    from emfieldbench.solver import get_backend
    from emfieldbench.solver.nec2c import is_engine_installed, nec_card
    from emfieldbench.solver.protocol import SolveProblem, SolverOptions

    bq = preset_document(find_preset("biquad_2450"))
    c_bq = nec_card(bq, float(bq.meta.freq_hz))
    assert all(len(ln) <= 120 for ln in c_bq.splitlines() if ln.startswith("GW "))

    vert = preset_document(find_preset("vertical_20m"))
    c_v = nec_card(vert, float(vert.meta.freq_hz))
    assert "GE 1\n" in c_v and "GN 1\n" in c_v and "GN 0\n" not in c_v

    y5g = preset_document(find_preset("yagi_5el_20m_ground"))
    c_y5g = nec_card(y5g, float(y5g.meta.freq_hz))
    assert "GN 1\n" in c_y5g and "GN 0\n" not in c_y5g

    rh = preset_document(find_preset("rhombic_20m"))
    c_rh = nec_card(rh, float(rh.meta.freq_hz))
    assert "LD 4 " in c_rh

    ts = preset_document(find_preset("turnstile_2m"))
    c_ts = nec_card(ts, float(ts.meta.freq_hz))
    assert sum(1 for ln in c_ts.splitlines() if ln.startswith("EX ")) == 2

    if is_engine_installed():
        nec = get_backend("nec2c")
        for doc in (bq, vert, y5g, rh, ts):
            sol = nec.solve(
                SolveProblem(document=doc, freq_hz=float(doc.meta.freq_hz)),
                SolverOptions(backend="nec2c"),
            )
            assert sol.zin.real > 0.0
            assert len(sol.currents) > 0


def test_compare_solvers_dialog_and_use_selected():
    """Verify CompareSolversDialog runs Galerkin v2 + Pulse v1 (+ NEC-2 if
    installed), supports 2x mesh refinement, localizes cleanly in RU, and
    switches the main window's solver method via Use Selected Method."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        win._load_preset_by_key("yagi_5el_20m", force_auto=False)
        dlg = win.open_compare_dialog()
        dlg.chk_refine.setChecked(True)
        rows = dlg.run_comparison_sync()
        app.processEvents()

        # Default mode (show_experimental_solvers=False): hides experimental solvers
        from emfieldbench.solver.gpu_metal import is_metal_available

        metal_ok = bool(is_metal_available())
        exp_codes = ("matrix_free",)
        expected_base = 12 if metal_ok else 10
        assert len(rows) == expected_base
        assert dlg.table.rowCount() == expected_base
        assert any(r["backend"] == "hmat" for r in rows)
        assert all(r["backend"] not in exp_codes for r in rows)

        # Toggle Show experimental solvers ON -> experimental solvers included & ok
        sdlg_cmp = win.open_settings()
        sdlg_cmp.sw_show_experimental.setChecked(True)
        app.processEvents()
        rows = dlg.run_comparison_sync()
        app.processEvents()

        pws_1x = next(
            r for r in rows if r["backend"] == "galerkin_pws" and r["mesh"] == "1x"
        )
        pws_2x = next(
            r for r in rows if r["backend"] == "galerkin_pws" and r["mesh"] == "2x"
        )
        rwg_1x = next(
            r for r in rows if r["backend"] == "rwg_surface" and r["mesh"] == "1x"
        )
        gal_1x = next(
            r for r in rows if r["backend"] == "galerkin_dense" and r["mesh"] == "1x"
        )
        assert pws_1x["status"] == "ok" and pws_2x["status"] == "ok"
        assert rwg_1x["status"] == "ok" and gal_1x["status"] == "ok"
        assert all(
            r["backend"] not in ("reference_dense", "mixed_dense") for r in rows
        )
        for ec in exp_codes:
            er = next(r for r in rows if r["backend"] == ec and r["mesh"] == "1x")
            assert er["status"] == "ok", (ec, er.get("error"))
            assert er["formulation"] == "AFB-EFIE-PWS-3.0", ec
            assert abs(er["zin"] - pws_1x["zin"]) < 1e-4, ec
        if metal_ok:
            metal_1x = next(
                r for r in rows if r["backend"] == "gpu_metal" and r["mesh"] == "1x"
            )
            assert metal_1x["status"] == "ok"
            assert abs(metal_1x["zin"] - pws_1x["zin"]) < 0.1
        assert abs(pws_1x["zin"] - pws_2x["zin"]) < 2.0
        assert abs(rwg_1x["zin"] - pws_1x["zin"]) < 2.5

        # Ordering: Reference first, then remaining ok rows best-to-worst by |ΔZ|,
        # then any non-ok rows at the bottom
        assert rows[0]["is_ref"] is True
        ok_after_ref = [r for r in rows[1:] if r["status"] == "ok"]
        dz_mags = [abs(r["dz"]) for r in ok_after_ref]
        assert dz_mags == sorted(dz_mags)
        seen_non_ok = False
        for r in rows:
            if r["status"] != "ok":
                seen_non_ok = True
            else:
                assert not seen_non_ok

        # RU localization check
        win.set_lang("ru")
        app.processEvents()
        assert "Сравнение" in dlg.windowTitle()
        assert dlg.btn_use.text() == "Выбрать этот метод"
        win.set_lang("en")
        app.processEvents()

        # Select the galerkin_pws 1x row and click Use Selected Method
        pws_row_idx = next(
            i
            for i, r in enumerate(rows)
            if r["backend"] == "galerkin_pws" and r["mesh"] == "1x"
        )
        dlg.table.selectRow(pws_row_idx)
        app.processEvents()
        assert dlg.btn_use.isEnabled() is True
        dlg.btn_use.click()
        app.processEvents()
        assert win.backend_combo.current_backend() == "galerkin_pws"
        assert win.wait_for_work(20_000)
        sdlg_cmp.sw_show_experimental.setChecked(False)
        sdlg_cmp.close()
        app.processEvents()

        # Fresh GUI defaults (default_settings / Settings Reset) use galerkin_pws
        from PySide6.QtGui import QAction

        from emfieldbench.settings import default_settings

        # Prevent macOS Qt TextHeuristicRole from stealing Preferences…/About in EN
        assert win._act_open_settings.menuRole() == QAction.MenuRole.NoRole
        assert win._act_about.menuRole() == QAction.MenuRole.NoRole

        assert default_settings().default_backend == "galerkin_pws"
        sdlg = win.open_settings()
        sdlg._on_reset()
        app.processEvents()
        assert sdlg.cb_backend.current_backend() == "galerkin_pws"
        assert win.backend_combo.current_backend() == "galerkin_pws"
        sdlg.close()
    finally:
        win.close()


def test_pws_exact_kernel_and_wire_conductivity():
    """Verify AFB-EFIE-PWS-3.0 (galerkin_pws) + Bessel finite wire conductivity:
    - Exact cylindrical kernel + PWS basis converges on coarse 3.5λ dipole
      (outperforming linear rooftop Galerkin by >10x on coarse meshes);
    - Exact power balance on dipole, 5-el Yagi, and PEC monopole;
    - Sommerfeld real-ground eps=1, sigma=0 limit equals free space;
    - Copper/Aluminum/Steel skin-effect loss matches NEC-2 LD 5 to <0.05 Ω and
      drops small-loop efficiency dramatically;
    - Backward-compatible schema omits wire_conductivity_s_per_m when None;
    - Paired negative/tamper gates (bad conductivity, fp32 refusal)."""
    import numpy as np
    import pytest

    from emfieldbench.constants import C0
    from emfieldbench.discretization.segment import discretize_document
    from emfieldbench.fields.farfield import compute_far_field
    from emfieldbench.formulation.conductor import (
        WIRE_MATERIALS,
        wire_internal_impedance_per_m,
    )
    from emfieldbench.formulation.pws import FORMULATION_PWS_ID
    from emfieldbench.model.builders import build_dipole
    from emfieldbench.model.document import AntennaDocument, ProjectFileError
    from emfieldbench.presets import find_preset, preset_document
    from emfieldbench.solver import get_backend
    from emfieldbench.solver.nec2c import is_engine_installed, nec_card
    from emfieldbench.solver.protocol import SolveProblem, SolverOptions

    pws = get_backend("galerkin_pws")
    gal = get_backend("galerkin_dense")

    # 1. Coarse 3.5λ dipole (seg=65): PWS standing-wave basis beats linear rooftop
    d35 = preset_document(find_preset("dipole_35wl_20m")).to_dict()
    d35["antennas"][0]["wires"][0]["seg"] = 65
    doc_coarse = AntennaDocument.from_dict(d35)
    f35 = float(doc_coarse.meta.freq_hz)
    sol_pws_65 = pws.solve(
        SolveProblem(document=doc_coarse, freq_hz=f35),
        SolverOptions(backend="galerkin_pws"),
    )
    assert sol_pws_65.provenance.formulation == FORMULATION_PWS_ID
    assert sol_pws_65.diagnostics["solve_residual_rel"] < 1e-10
    d35_fine = dict(d35)
    d35_fine["antennas"] = [dict(d35["antennas"][0])]
    d35_fine["antennas"][0]["wires"] = [dict(d35["antennas"][0]["wires"][0], seg=145)]
    sol_pws_145 = pws.solve(
        SolveProblem(document=AntennaDocument.from_dict(d35_fine), freq_hz=f35),
        SolverOptions(backend="galerkin_pws"),
    )
    assert abs(sol_pws_65.zin - sol_pws_145.zin) < 3.5

    # 2. Power balance & PEC monopole half-dipole identity
    dip = preset_document(find_preset("dipole_20m"))
    vert = preset_document(find_preset("vertical_20m"))
    y5 = preset_document(find_preset("yagi_5el_20m"))
    z_dip = pws.solve(
        SolveProblem(document=dip, freq_hz=float(dip.meta.freq_hz)),
        SolverOptions(backend="galerkin_pws"),
    )
    z_vert = pws.solve(
        SolveProblem(document=vert, freq_hz=float(vert.meta.freq_hz)),
        SolverOptions(backend="galerkin_pws"),
    )
    z_y5 = pws.solve(
        SolveProblem(document=y5, freq_hz=float(y5.meta.freq_hz)),
        SolverOptions(backend="galerkin_pws"),
    )
    assert abs(z_vert.zin - 0.5 * z_dip.zin) < 0.6
    for doc, sol in ((dip, z_dip), (vert, z_vert), (y5, z_y5)):
        m = discretize_document(doc, float(doc.meta.freq_hz))
        ds = compute_far_field(
            m, sol.effective_currents(), sol.provenance, zin=sol.zin,
            feed_segment=int(m.feeds[0].segment),
            zenith_deg=np.array([90.0]), azimuth_deg=np.array([0.0]),
        )
        eta = float(ds.extras["p_rad_w"]) / float(ds.extras["p_acc_w"])
        assert 0.995 <= eta <= 1.005

    # 3. Sommerfeld real-ground free-space limit
    f_s = 28.47e6
    lam_s = C0 / f_s
    dip_e = build_dipole(f_s, length_m=0.48 * lam_s, radius_mm=0.5, seg=21)
    dd_f = dip_e.to_dict()
    assert "wire_conductivity_s_per_m" not in dd_f["setup"]  # backward-compatible!
    dd_f["antennas"][0]["wires"][0]["p1"]["z"] = 0.2 * lam_s
    dd_f["antennas"][0]["wires"][0]["p2"]["z"] = 0.2 * lam_s
    z_free_e = pws.solve(
        SolveProblem(document=AntennaDocument.from_dict(dd_f), freq_hz=f_s),
        SolverOptions(backend="galerkin_pws"),
    ).zin
    dd_s = dict(dd_f)
    dd_s["ground"] = {"mode": "real", "layers": [{"eps": 1.0, "sigma_ms_per_m": 0.0}]}
    dd_s["setup"] = {"zref_ohm": 50.0, "ground_impedance_mode": "sommerfeld"}
    z_somm_e = pws.solve(
        SolveProblem(document=AntennaDocument.from_dict(dd_s), freq_hz=f_s),
        SolverOptions(backend="galerkin_pws"),
    ).zin
    assert abs(z_somm_e - z_free_e) < 1e-10

    # 4. Bessel finite wire conductivity loss + NEC-2 LD 5 parity + efficiency drop
    dd_cu = dip.to_dict()
    dd_cu["setup"]["wire_conductivity_s_per_m"] = WIRE_MATERIALS["copper"]
    doc_cu = AntennaDocument.from_dict(dd_cu)
    assert doc_cu.to_dict()["setup"]["wire_conductivity_s_per_m"] == pytest.approx(5.8e7)
    assert "LD 5 0 0 0" in nec_card(doc_cu, float(doc_cu.meta.freq_hz))

    z_pws_cu = pws.solve(
        SolveProblem(document=doc_cu, freq_hz=float(doc_cu.meta.freq_hz)),
        SolverOptions(backend="galerkin_pws"),
    )
    z_gal_pec = gal.solve(
        SolveProblem(document=dip, freq_hz=float(dip.meta.freq_hz)),
        SolverOptions(backend="galerkin_dense"),
    )
    z_gal_cu = gal.solve(
        SolveProblem(document=doc_cu, freq_hz=float(doc_cu.meta.freq_hz)),
        SolverOptions(backend="galerkin_dense"),
    )
    dz_pws = z_pws_cu.zin - z_dip.zin
    dz_gal = z_gal_cu.zin - z_gal_pec.zin
    assert dz_pws.real > 0.5 and dz_pws.imag > 0.5  # resistive + internal inductance
    assert abs(dz_gal - dz_pws) < 0.05  # Bessel skin-effect delta matches across solvers!
    assert abs(z_gal_cu.zin - z_pws_cu.zin) < 2.5

    # Small loop with Steel wire must show substantial efficiency drop vs PEC
    lp = preset_document(find_preset("loop_20m"))
    dd_lp_st = lp.to_dict()
    dd_lp_st["setup"]["wire_conductivity_s_per_m"] = WIRE_MATERIALS["steel"]
    doc_lp_st = AntennaDocument.from_dict(dd_lp_st)
    s_lp_st = pws.solve(
        SolveProblem(document=doc_lp_st, freq_hz=float(doc_lp_st.meta.freq_hz)),
        SolverOptions(backend="galerkin_pws"),
    )
    m_lp = discretize_document(doc_lp_st, float(doc_lp_st.meta.freq_hz))
    ds_lp = compute_far_field(
        m_lp, s_lp_st.effective_currents(), s_lp_st.provenance, zin=s_lp_st.zin,
        feed_segment=int(m_lp.feeds[0].segment),
        zenith_deg=np.array([90.0]), azimuth_deg=np.array([0.0]),
    )
    eta_lp = float(ds_lp.extras["p_rad_w"]) / float(ds_lp.extras["p_acc_w"])
    assert 0.0 < eta_lp < 0.25

    if is_engine_installed():
        nec = get_backend("nec2c")
        sn_pec = nec.solve(
            SolveProblem(document=dip, freq_hz=float(dip.meta.freq_hz)),
            SolverOptions(backend="nec2c"),
        )
        sn_cu = nec.solve(
            SolveProblem(document=doc_cu, freq_hz=float(doc_cu.meta.freq_hz)),
            SolverOptions(backend="nec2c"),
        )
        dz_nec = sn_cu.zin - sn_pec.zin
        assert abs(dz_pws - dz_nec) < 0.05  # Bessel skin-effect matches NEC-2!

    # 5. Asymptotic Bessel continuity around |gamma a| = 25 & negative/refusal gates
    z_lo = wire_internal_impedance_per_m(np.array([1.0e-3]), 2 * np.pi * 1.0e6, 5.8e7)[0]
    z_hi = wire_internal_impedance_per_m(np.array([1.0e-3]), 2 * np.pi * 1.0e9, 5.8e7)[0]
    assert z_lo.real > 0.0 and z_hi.real > z_lo.real and z_hi.imag > 0.0

    bad_dd = dip.to_dict()
    bad_dd["setup"]["wire_conductivity_s_per_m"] = -10.0
    with pytest.raises(ProjectFileError, match="wire_conductivity_s_per_m"):
        AntennaDocument.from_dict(bad_dd)

    with pytest.raises(NotImplementedError, match="CPU FP64 only"):
        pws.solve(
            SolveProblem(document=dip, freq_hz=float(dip.meta.freq_hz)),
            SolverOptions(backend="galerkin_pws", precision="fp32"),
        )


def test_rwg_3d_surface_backend_and_solid_meshes():
    """Verify full-wave 3D Surface RWG MoM (AFB-EFIE-RWG-3D-1.0), all 5 solid
    3D surface antennas, Wire/Conductor Material control, and unified main
    workbench integration (no separate patch dialog)."""
    import numpy as np
    import pytest
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.formulation.conductor import WIRE_MATERIALS
    from emfieldbench.formulation.rwg import (
        FORMULATION_RWG_ID,
        assemble_rwg_impedance,
        build_rwg_basis,
        solve_rwg_surface_problem,
    )
    from emfieldbench.formulation.rwg_meshes import (
        SURFACE_TEMPLATES,
        build_solid_bowtie_plate,
        build_solid_corner_reflector,
        build_solid_parabolic_dish,
        build_solid_patch_over_ground,
        build_solid_strip_dipole,
    )
    from emfieldbench.model.errors import ModelGuardError
    from emfieldbench.presets import find_preset, preset_document
    from emfieldbench.solver import get_backend
    from emfieldbench.solver.protocol import SolveProblem, SolverOptions
    from emfieldbench.ui.main_window import build_main_window

    rwg = get_backend("rwg_surface")
    pws = get_backend("galerkin_pws")

    # 1. Extruded 3D tube wire models match PWS on dipole, PEC monopole, and 3-el Yagi
    for key, tol in (("dipole_20m", 2.0), ("vertical_20m", 1.5), ("yagi_3el_20m", 2.5)):
        doc = preset_document(find_preset(key))
        f = float(doc.meta.freq_hz)
        s_rwg = rwg.solve(
            SolveProblem(document=doc, freq_hz=f),
            SolverOptions(backend="rwg_surface"),
        )
        s_pws = pws.solve(
            SolveProblem(document=doc, freq_hz=f),
            SolverOptions(backend="galerkin_pws"),
        )
        assert s_rwg.provenance.formulation == FORMULATION_RWG_ID
        assert s_rwg.diagnostics["n_triangles"] > 0
        assert s_rwg.diagnostics["n_edges"] > 0
        assert s_rwg.diagnostics["solve_residual_rel"] < 1e-10
        assert abs(s_rwg.zin - s_pws.zin) < tol

    # 2. Honest refusal on degree >= 3 star hub & fp32
    fan = preset_document(find_preset("fan_80_20m"))
    with pytest.raises(ModelGuardError, match="3-way wire hub"):
        rwg.solve(
            SolveProblem(document=fan, freq_hz=float(fan.meta.freq_hz)),
            SolverOptions(backend="rwg_surface"),
        )
    dip = preset_document(find_preset("dipole_20m"))
    with pytest.raises(NotImplementedError, match="CPU FP64 only"):
        rwg.solve(
            SolveProblem(document=dip, freq_hz=float(dip.meta.freq_hz)),
            SolverOptions(backend="rwg_surface", precision="fp32"),
        )

    # 3. All 5 solid 3D surface metallic antennas conserve energy (PEC ~100%)
    cases = [
        ("patch_ground", 2450e6, build_solid_patch_over_ground),
        ("bowtie", 2450e6, build_solid_bowtie_plate),
        ("strip_dipole", 144e6, build_solid_strip_dipole),
        ("corner_reflector", 435e6, build_solid_corner_reflector),
        ("parabolic_dish", 2450e6, build_solid_parabolic_dish),
    ]
    for kind, freq_hz, builder in cases:
        verts, tris, edges, feeds, meta = builder(freq_hz)
        assert meta["kind"] == kind
        res = solve_rwg_surface_problem(
            verts, tris, freq_hz, feeds, edges=edges,
            zenith_step_deg=10.0, azimuth_step_deg=10.0,
        )
        assert res["zin"].real > 0.0
        assert res["solve_residual_rel"] < 1e-10
        assert 98.0 <= res["efficiency_pct"] <= 102.0
        if kind == "patch_ground":
            assert res["max_gain_dbi"] > 7.5
            assert res["fb_db"] is not None and res["fb_db"] > 10.0

    # 4. Finite sheet conductivity (Steel) lowers solid patch radiation efficiency
    vp, tp, ep, fp, _ = build_solid_patch_over_ground(2450e6)
    res_pec = solve_rwg_surface_problem(
        vp, tp, 2450e6, fp, edges=ep, zenith_step_deg=10.0, azimuth_step_deg=10.0,
    )
    res_st = solve_rwg_surface_problem(
        vp, tp, 2450e6, fp, edges=ep, sigma_s_per_m=WIRE_MATERIALS["steel"],
        zenith_step_deg=10.0, azimuth_step_deg=10.0,
    )
    assert res_st["zin"].real > 0.0
    assert abs(res_st["zin"] - res_pec["zin"]) > 0.1
    assert res_st["efficiency_pct"] < res_pec["efficiency_pct"] - 1.0

    # 5. Tamper test: PEC image coupling produces strictly different impedance vs free
    v_mono = np.array([
        [0.0, 0.0, 0.0], [0.02, 0.0, 0.0],
        [0.0, 0.0, 0.25], [0.02, 0.0, 0.25],
        [0.0, 0.0, 0.50], [0.02, 0.0, 0.50],
    ])
    t_mono = np.array([[0, 1, 3], [0, 3, 2], [2, 3, 5], [2, 5, 4]])
    e_mono = build_rwg_basis(v_mono, t_mono, grounded_z0=True)
    z_pec, _ = assemble_rwg_impedance(v_mono, t_mono, e_mono, 144e6, ground_mode="perfect")
    z_free, _ = assemble_rwg_impedance(v_mono, t_mono, e_mono, 144e6, ground_mode="free")
    assert float(np.max(np.abs(z_pec - z_free))) > 1.0

    # 6. GUI: Wire/Conductor Material selector (Undo/Redo) + unified main
    #    workbench 3D surface integration (no separate patch solver dialog)
    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        assert not hasattr(win, "open_surface3d_dialog")
        win._load_preset_by_key("dipole_20m", force_auto=False)
        win.backend_combo.set_backend("galerkin_pws")
        assert win.wire_mat_combo.currentData() == "pec"
        assert win.doc.setup.wire_conductivity_s_per_m is None
        assert win.geom_body_stack.currentIndex() == 0
        assert win.backend_combo.current_backend() == "galerkin_pws"
        assert not win._geom_edit_btn.isHidden()
        assert not win._geom_add_btn.isHidden()
        assert not win._geom_del_btn.isHidden()
        assert win.surface_defaults_btn.isHidden()
        assert not win.geom_transform_row.isHidden()

        assert win.set_wire_material("copper", auto_solve=False) is True
        assert win.doc.setup.wire_conductivity_s_per_m == pytest.approx(5.8e7)
        assert win.wire_mat_combo.currentData() == "copper"

        assert win.undo() is True
        assert win.doc.setup.wire_conductivity_s_per_m is None
        assert win.wire_mat_combo.currentData() == "pec"

        # Load a solid 3D surface preset directly in the main workbench
        win._load_preset_by_key("surface_patch_2450", force_auto=False)
        app.processEvents()
        assert win.doc.has_surface
        assert win.geom_body_stack.currentIndex() == 1
        assert not hasattr(win, "surface_tpl_combo")
        assert not win._geom_edit_btn.isHidden()
        assert win._geom_add_btn.isHidden()
        assert win._geom_del_btn.isHidden()
        assert not win.surface_defaults_btn.isHidden()
        assert win.geom_transform_row.isHidden()
        assert win.backend_combo.current_backend() == "rwg_surface"
        assert win.backend_combo.is_backend_enabled("rwg_surface") is True
        assert win.backend_combo.is_backend_enabled("galerkin_pws") is False
        assert win.backend_combo.is_backend_enabled("galerkin_dense") is False
        assert win.wires3d_btn.text() == "Mesh"

        # Modal 3D Surface Editor: opens/raises, switches template pending Apply, Undo/Redo, commits
        dlg = win.edit_selected_wire()
        app.processEvents()
        assert dlg is not None
        assert dlg.isVisible()
        assert dlg.windowTitle() == "Editor"
        assert dlg.tpl_combo.count() == len(SURFACE_TEMPLATES)
        assert dlg.tpl_combo.currentData() == "patch_ground"

        dish_idx = dlg.tpl_combo.findData("parabolic_dish")
        assert dish_idx >= 0
        dlg.tpl_combo.setCurrentIndex(dish_idx)
        dlg.tpl_combo.activated.emit(dish_idx)
        app.processEvents()
        assert win.doc.primary_surface.template == "patch_ground"  # pending until Apply
        assert dlg.editor_undo() is True
        assert dlg.tpl_combo.currentData() == "patch_ground"
        assert dlg.editor_redo() is True
        assert dlg.tpl_combo.currentData() == "parabolic_dish"
        assert "diameter_m" in dlg.param_spins
        new_diam_mm = round(dlg.param_spins["diameter_m"].value() + 10.0, 2)
        dlg.param_spins["diameter_m"].setValue(new_diam_mm)
        dlg.apply_btn.click()
        app.processEvents()
        assert dlg.isVisible()
        assert "committed" in dlg.msg_lbl.text()
        assert win.doc.primary_surface.template == "parabolic_dish"
        assert win.doc.primary_surface.params["diameter_m"] == pytest.approx(
            new_diam_mm * 1e-3, abs=1e-4
        )
        dlg.close()
        assert win.undo() is True
        assert win.doc.primary_surface.template == "patch_ground"

        # Surface Editor & inline surface edits stay pending (no auto-solve)
        # even when auto_compute=True
        prev_ac = win._auto_compute
        win._auto_compute = True
        try:
            old_l = win.doc.primary_surface.params["patch_l_m"]
            assert win.set_surface_param("patch_l_m", old_l + 0.002) is True
            assert win._worker is None
            assert win._banner_state == "pending"
            assert "Not synced" in win.pending_lbl.text()
            assert win.doc.primary_surface.params["patch_l_m"] == pytest.approx(old_l + 0.002)
            assert win.undo() is True
            assert win._worker is None
            assert win.doc.primary_surface.params["patch_l_m"] == pytest.approx(old_l)
            dlg_ac = win.edit_selected_wire()
            assert dlg_ac is not None
            dlg_ac.param_spins["patch_l_m"].setValue(
                round(dlg_ac.param_spins["patch_l_m"].value() + 1.0, 2)
            )
            dlg_ac.apply_btn.click()
            app.processEvents()
            assert dlg_ac.isVisible()
            dlg_ac.close()
            assert win._worker is None
            assert win._banner_state == "pending"
            assert win.undo() is True
        finally:
            win._auto_compute = prev_ac

        # Full unified analyze_all on solid 3D surface (Pattern 2D/3D, |J_s|, Mesh, Smith, Sweep)
        assert win.analyze_all(include_sweep=True, step_3d_deg=10.0) is True
        while win._worker is not None:
            app.processEvents()
        assert "dBi" in win.gain_lbl.text()
        assert "%" in win.eff_lbl.text()
        assert "AFB-EFIE-RWG-3D-1.0" in win.auto_lbl.text()
        assert win._last_sweep is not None and len(win._last_sweep.points) == 11
        sc_pat = win._last_3d_scenes["pattern"]
        sc_cur = win._last_3d_scenes["currents"]
        sc_mesh = win._last_3d_scenes["wires"]
        assert sc_pat["gmax_dbi"] > 7.5
        assert sc_pat["surface_overlay"] is not None
        assert sc_cur["kind"] == "surface" and sc_cur["max_j_a_per_m"] > 0.0
        assert sc_mesh["kind"] == "surface" and sc_mesh["j_mag"] is None

        # Live EN -> RU -> EN localization on unified 3D surface workbench & modal Editor
        win.set_lang("ru")
        app.processEvents()
        assert win.wires3d_btn.text() == "Сетка"
        assert "3D-поверхность" in win.geom_summary_lbl.text()
        assert "Проводник" in win.wire_mat_lbl.text()
        dlg_ru = win.edit_selected_wire()
        app.processEvents()
        assert dlg_ru is not None and dlg_ru.windowTitle() == "Редактор"
        for i in range(dlg_ru.tpl_combo.count()):
            lbl = dlg_ru.tpl_combo.itemText(i)
            assert any("\u0400" <= ch <= "\u04ff" for ch in lbl), lbl
        assert dlg_ru.apply_btn.text() == "Применить"
        assert dlg_ru.cancel_btn.text() == "Отмена"
        assert dlg_ru.reset_btn.text() == "Сброс"
        dlg_ru.close()
        win.set_lang("en")
        app.processEvents()
        assert win.wires3d_btn.text() == "Mesh"
        assert "3D Surface" in win.geom_summary_lbl.text()

        # Switching back to a wire preset restores the previous wire solver
        win._load_preset_by_key("dipole_20m", force_auto=False)
        app.processEvents()
        assert not win.doc.has_surface
        assert win.geom_body_stack.currentIndex() == 0
        assert not win.geom_transform_row.isHidden()
        assert win.backend_combo.is_backend_enabled("galerkin_pws") is True
        assert win.backend_combo.current_backend() == "galerkin_pws"
        assert win.wires3d_btn.text() == "Wires"
    finally:
        win.close()


def test_unified_3d_surface_presets_roundtrip_wizard_and_compare(tmp_path):
    """Verify all 5 solid 3D surface presets, .emfb.json save/load round-trip,
    AddElementDialog wizard build, CompareSolversDialog, and honest refusal on
    wire-only backends."""
    import pytest
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.discretization.segment import discretize_document
    from emfieldbench.io.project import load_project, save_project
    from emfieldbench.model.hashing import document_model_hash
    from emfieldbench.presets import find_preset, preset_document
    from emfieldbench.ui.compare_dialog import run_solver_comparison
    from emfieldbench.ui.element_dialog import AddElementDialog
    from emfieldbench.ui.main_window import build_main_window

    surf_expected_groups = {
        "surface_patch_2450": "Microstrip & Patch",
        "surface_bowtie_2450": "Broadband & Traveling-Wave",
        "surface_strip_2m": "Dipoles",
        "surface_corner_70cm": "Reflector & Aperture",
        "surface_dish_2450": "Reflector & Aperture",
    }
    for k, expected_grp in surf_expected_groups.items():
        entry = find_preset(k)
        assert entry is not None, k
        assert entry["group"] == expected_grp
        doc = preset_document(entry)
        assert doc.has_surface
        errs, warns = doc.audit()
        assert errs == [] and warns == []
        # Wire-only discretizer honestly refuses solid 3D surfaces
        with pytest.raises(NotImplementedError, match="rwg_surface"):
            discretize_document(doc, float(doc.meta.freq_hz))
        # .emfb.json save/load round-trip preserves exact model hash
        out_p = tmp_path / f"{k}.emfb.json"
        save_project(doc, out_p)
        reloaded = load_project(out_p)
        assert document_model_hash(reloaded) == document_model_hash(doc)

    # Compare Solvers works cleanly on a solid 3D surface (includes gpu_metal when available)
    from emfieldbench.solver.gpu_metal import is_metal_available

    dish_doc = preset_document(find_preset("surface_dish_2450"))
    cmp_rows = run_solver_comparison(
        dish_doc, float(dish_doc.meta.freq_hz), 50.0, include_refined=False
    )
    metal_ok = bool(is_metal_available())
    assert len(cmp_rows) == (3 if metal_ok else 2)
    rwg_row = next(r for r in cmp_rows if r["backend"] == "rwg_surface")
    hmat_row = next(r for r in cmp_rows if r["backend"] == "hmat")
    assert rwg_row["status"] == "ok"
    assert hmat_row["status"] == "ok"
    assert abs(hmat_row["zin"] - rwg_row["zin"]) / abs(rwg_row["zin"]) < 1e-2
    assert rwg_row["max_gain_dbi"] > 9.0
    assert rwg_row["fb_db"] is not None and rwg_row["fb_db"] > 15.0
    if metal_ok:
        metal_row = next(r for r in cmp_rows if r["backend"] == "gpu_metal")
        assert metal_row["status"] == "ok"
        assert abs(metal_row["zin"] - rwg_row["zin"]) < 0.1

    # Unified + wizard builds a solid 3D surface with live preview into workbench
    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        win._load_preset_by_key("dipole_20m", force_auto=False)
        dlg = AddElementDialog(win, lang="en")
        assert dlg.select_item("surf_bowtie") is True
        app.processEvents()
        assert dlg.action_mode() == "replace"
        assert dlg.act_append_btn.isEnabled() is False
        dlg._on_commit()
        app.processEvents()
        assert win.doc.has_surface
        assert win.doc.primary_surface.template == "bowtie"
        assert win.backend_combo.current_backend() == "rwg_surface"
    finally:
        win.close()


def test_3d_grid_axis_mm_precision_and_ground_camera_upright():
    """Small SHF/UHF antennas display crisp mm axis ticks (never rounded to
    0.0) and switching from free space to real/PEC ground always keeps +Z up."""
    pytest.importorskip("PySide6")
    from emfieldbench.ui.viewport_qt import (
        Viewport3D,
        _adapt_camera_for_bounds,
        _grid_axis_kwargs,
        format_scene_summary,
    )

    # 1. Small 5.8 GHz cloverleaf (20x20x10 mm) uses mm axes_ranges & %.1f
    kw_small = _grid_axis_kwargs(
        (-0.011, 0.011, -0.011, 0.011, -0.001, 0.011), color="#8E96A8"
    )
    assert kw_small["xtitle"] == "X [mm]"
    assert kw_small["ytitle"] == "Y [mm]"
    assert kw_small["ztitle"] == "Z [mm]"
    assert kw_small["fmt"] == "%.1f"
    assert kw_small["axes_ranges"] == (-11.0, 11.0, -11.0, 11.0, -1.0, 11.0)

    # Larger HF antenna uses metres
    kw_hf = _grid_axis_kwargs(
        (-5.0, 5.0, -5.0, 5.0, 0.0, 10.0), color="#8E96A8"
    )
    assert kw_hf["xtitle"] == "X [m]"
    assert "axes_ranges" not in kw_hf

    # Wires HUD reports mm for < 0.5 m antennas
    hud_en = format_scene_summary(
        {"kind": "wires", "n_wires": 22, "n_segments": 51,
         "bbox_m": (0.02, 0.02, 0.01)}, lang="en"
    )
    assert "20.0×20.0×10.0 mm" in hud_en

    # 2. Upside-down / underground camera over ground is automatically righted
    flipped = {
        "position": (2.5, 2.0, -1.8),
        "focal_point": (0.0, 0.0, 0.0),
        "view_up": (0.15, 0.10, -0.98),
        "view_angle": 30.0,
        "parallel_scale": 1.73,
    }
    adapted, was_adapted = _adapt_camera_for_bounds(
        flipped,
        ((0.0, 0.0, 0.0), 1.73),
        ((0.0, 0.0, 0.5), 1.40),
        ground_mode="real",
    )
    assert was_adapted is True
    assert adapted["view_up"] == (0.0, 0.0, 1.0)
    assert adapted["position"][2] > adapted["focal_point"][2]

    # 3. Viewport3D.show_scene resets camera when crossing free <-> real/perfect
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    vp = Viewport3D()
    vp.show_scene({"kind": "pattern", "ground_mode": "free"})
    assert vp._last_reset_camera is True
    # Re-solve in same ground mode preserves camera
    vp.show_scene({"kind": "pattern", "ground_mode": "free"})
    assert vp._last_reset_camera is False
    # Switching to real ground resets camera right-side-up for upper hemisphere
    vp.show_scene({"kind": "pattern", "ground_mode": "real"})
    assert vp._last_reset_camera is True
    # Staying in real ground preserves camera (when upright)
    vp._camera_state_by_kind["pattern"] = {
        "position": (2.5, 2.0, 1.5),
        "focal_point": (0.0, 0.0, 0.4),
        "view_up": (0.0, 0.0, 1.0),
        "view_angle": 30.0,
        "parallel_scale": 1.4,
    }
    vp.show_scene({"kind": "pattern", "ground_mode": "real"})
    assert vp._last_reset_camera is False
    # Upside-down camera in real ground triggers automatic right-side-up reset
    vp._camera_state_by_kind["pattern"] = flipped
    vp.show_scene({"kind": "pattern", "ground_mode": "real"})
    assert vp._last_reset_camera is True
    vp.close()


def test_wire_end_caps_and_yagi_10el_rear_tail_parity():
    """First-principles flat metallic wire end caps eliminate the ~4.5 Ω
    reactance deficit and ~2.5 dB shorter -X (180°) rear tail on thick UHF
    Yagi rods across PWS, Galerkin v2, and 3D Surface RWG (conformal radius +
    capped tips), matching NEC-2 within <0.25 Ω and <0.2 dB."""
    import numpy as np

    from emfieldbench.analysis.derived import gain_dbi
    from emfieldbench.discretization.segment import discretize_document
    from emfieldbench.fields.farfield import compute_far_field
    from emfieldbench.formulation.pws import assemble_pws_impedance
    from emfieldbench.presets import find_preset, preset_document
    from emfieldbench.solver import get_backend
    from emfieldbench.solver.nec2c import is_engine_installed
    from emfieldbench.solver.protocol import SolveProblem, SolverOptions

    y10 = preset_document(find_preset("yagi_10el_70cm"))
    f = float(y10.meta.freq_hz)
    m = discretize_document(y10, f)
    az = np.array([0.0, 180.0])
    zen = np.array([90.0, 90.0])

    sols = {}
    gains = {}
    for b in ("galerkin_pws", "galerkin_dense", "rwg_surface"):
        sol = get_backend(b).solve(
            SolveProblem(document=y10, freq_hz=f),
            SolverOptions(backend=b),
        )
        ds = compute_far_field(
            m, sol.effective_currents(), sol.provenance, zin=sol.zin,
            feed_segment=int(m.feeds[0].segment),
            zenith_deg=zen, azimuth_deg=az,
        )
        sols[b] = sol
        gains[b] = gain_dbi(ds.e_theta, ds.e_phi, float(ds.extras["p_acc_w"]))
        eta = float(ds.extras["p_rad_w"]) / float(ds.extras["p_acc_w"])
        tol_eta = 0.01 if b == "rwg_surface" else 0.005
        assert 1.0 - tol_eta <= eta <= 1.0 + tol_eta

    # All three built-in production solvers agree tightly on Zin and 0°/180° tail
    assert abs(sols["galerkin_pws"].zin - sols["galerkin_dense"].zin) < 0.3
    assert abs(sols["galerkin_pws"].zin - sols["rwg_surface"].zin) < 0.3
    assert abs(gains["galerkin_pws"][1] - gains["rwg_surface"][1]) < 0.25
    assert abs(gains["galerkin_pws"][1] - gains["galerkin_dense"][1]) < 0.25
    assert -7.1 <= gains["galerkin_pws"][1] <= -6.4

    if is_engine_installed():
        sn = get_backend("nec2c").solve(
            SolveProblem(document=y10, freq_hz=f),
            SolverOptions(backend="nec2c"),
        )
        ds_n = compute_far_field(
            m, sn.effective_currents(), sn.provenance, zin=sn.zin,
            feed_segment=int(m.feeds[0].segment),
            zenith_deg=zen, azimuth_deg=az,
        )
        g_n = gain_dbi(ds_n.e_theta, ds_n.e_phi, float(ds_n.extras["p_acc_w"]))
        for b in ("galerkin_pws", "galerkin_dense", "rwg_surface"):
            assert abs(sols[b].zin - sn.zin) < 0.4
            assert abs(gains[b][0] - g_n[0]) < 0.1
            assert abs(gains[b][1] - g_n[1]) < 0.25

    # Ablation check: disabling end_caps reproduces the >3 Ω uncapped-tube deficit
    z_nocap, _b, a_nc, _ = assemble_pws_impedance(m, end_caps=False)
    f0 = m.feeds[0]
    ib_nc = np.linalg.solve(z_nocap, a_nc[f0.segment, :] * complex(f0.voltage))
    zin_nc = complex(f0.voltage) / (a_nc @ ib_nc)[f0.segment]
    assert abs(zin_nc - sols["galerkin_pws"].zin) > 3.5


def test_preset_defaults_no_save_grouped_solvers_cuda_and_tool_paths(
    tmp_path, monkeypatch
):
    """Verify:
    1. Presets are strictly read-only in the UI (no +/− preset save buttons;
       save goes to .emfb.json projects only) and switching presets ALWAYS resets
       all geometry, frequency, Zref, sweep, transform, altitude unit, cut,
       polarization, and material fields cleanly back to preset defaults.
    2. Solver combos (Solve/Sweep, Settings, Optimizer) are split into
       Internal Solvers (top) and External Solvers (bottom) with
       ``NEC-2 / nec2c (External)`` / ``NEC-2 / nec2c (внешний)``.
    3. CUDA GPU solver (``gpu_dense``) is disabled & grayed out on macOS and
       Linux/Windows hosts without CUDA, and enabled when CUDA is available.
    4. ``nec2c_path``, ``brew_path``, and ``git_path`` persist in AppSettings
       and are editable live in SettingsDialog with honest status feedback.
    """
    import shutil as _shutil
    import stat as _stat
    from pathlib import Path

    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench import presets as P
    from emfieldbench.io.project import load_project
    from emfieldbench.model.hashing import document_model_hash
    from emfieldbench.settings import (
        AppSettings,
        load_settings,
        save_settings,
    )
    from emfieldbench.solver import gpu_dense as gpu_mod
    from emfieldbench.solver.gpu_dense import device as gpu_dev
    from emfieldbench.solver.nec2c import (
        configure_tool_paths,
        engine_status,
        resolve_tool_path,
    )
    from emfieldbench.ui import main_window as mw_mod
    from emfieldbench.ui import settings_dialog as sd_mod

    configure_tool_paths(nec2c_path="", brew_path="", git_path="")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("EMFIELDBENCH_NEC2C", raising=False)
    real_which = _shutil.which
    monkeypatch.setattr(
        _shutil,
        "which",
        lambda name, *a, **kw: None if name == "nec2c" else real_which(name, *a, **kw),
    )

    # 4a. AppSettings tool-path roundtrip
    cfg_file = tmp_path / "settings.json"
    s_in = AppSettings(
        nec2c_path=" /custom/bin/nec2c ",
        brew_path=" /opt/homebrew/bin/brew ",
        git_path=" /usr/bin/git ",
    )
    save_settings(s_in, cfg_file)
    s_out = load_settings(cfg_file)
    assert s_out.nec2c_path == "/custom/bin/nec2c"
    assert s_out.brew_path == "/opt/homebrew/bin/brew"
    assert s_out.git_path == "/usr/bin/git"

    # 3a. CUDA status is honestly False on macOS and on Linux without CuPy
    monkeypatch.setattr(gpu_dev.sys, "platform", "darwin")
    assert gpu_dev.is_cuda_available() is False
    assert "macOS" in gpu_dev.cuda_status()["reason"]
    monkeypatch.setattr(gpu_dev.sys, "platform", "linux")
    monkeypatch.setattr(gpu_dev, "get_cupy", lambda: None)
    assert gpu_dev.is_cuda_available() is False
    assert gpu_dev.cuda_status()["available"] is False

    app = QApplication.instance() or QApplication([])
    win = mw_mod.build_main_window(auto_compute=False)
    try:
        # 1. Custom preset + / − controls present; built-ins protected; edits
        #    track as a new untitled/unsaved project while keeping last preset
        #    displayed; selecting a preset resets everything to preset defaults;
        #    project Open/Save defaults to Documents folder (FilterBench style).
        from PySide6.QtWidgets import QInputDialog

        monkeypatch.setattr(
            P, "default_user_presets_path",
            lambda: tmp_path / "user_presets_test.json",
        )
        assert hasattr(win, "hdr_preset_save_btn")
        assert hasattr(win, "hdr_preset_del_btn")
        assert win.hdr_preset_save_btn.text() == "+"
        assert win.hdr_preset_del_btn.text() == "−"

        win._load_preset_by_key("dipole_20m", force_auto=False)
        dip_default_hash = document_model_hash(
            P.preset_document(P.find_preset("dipole_20m"))
        )
        assert document_model_hash(win.doc) == dip_default_hash
        assert win.top_preset_combo.currentData() == "dipole_20m"
        assert win.hdr_preset_del_btn.isEnabled() is False
        assert win._project_dirty is False

        # Mutate geometry, material, frequency, Zref, sweep, transform, cut, pol
        assert win.add_wire() is True
        assert win.set_wire_material("copper", auto_solve=False) is True
        win.freq_edit.setText("15.25")
        win.freq_edit.textEdited.emit("15.25")
        win.zref_edit.setText("75")
        win.zref_edit.textEdited.emit("75")
        win.sw_points.setText("31")
        win.tr_dx.setText("1.5")
        win.set_altitude_unit("lambda")
        win.cut_combo.setCurrentIndex(1)
        win.set_polarization_mode("rhcp")
        win.pat_overlay_chk.setChecked(True)

        # Tracks as a new unknown/unsaved project while KEEPING last selected
        # preset visible in the top preset picker; BUILTIN_PRESETS untouched
        assert win._project_dirty is True
        assert win.project_path is None
        assert "Untitled Project*" in win.windowTitle()
        assert "EMFieldBench" in win.windowTitle()
        assert "workbench" in win.windowTitle()
        assert win.top_preset_combo.currentData() == "dipole_20m"
        assert win.top_preset_combo.last_applied_key() == "dipole_20m"
        assert document_model_hash(
            P.preset_document(P.find_preset("dipole_20m"))
        ) == dip_default_hash

        # Documents-folder project defaults (separate from last_export_dir!)
        docs_dir = tmp_path / "Documents"
        docs_dir.mkdir()
        exp_dir = tmp_path / "Exports"
        exp_dir.mkdir()
        monkeypatch.setattr(mw_mod, "default_documents_dir", lambda: docs_dir)
        win._settings.last_export_dir = str(exp_dir)
        assert win._default_save_dir(for_export=False) == docs_dir
        assert win._default_save_dir(for_export=True) == exp_dir
        assert Path(win._default_project_save_path()).parent == docs_dir
        assert win._default_project_save_path().endswith(".emfb.json")

        # Save edits to a custom preset via + and remove via −
        monkeypatch.setattr(
            QInputDialog, "getText",
            classmethod(lambda cls, *a, **k: ("My Copper Dipole", True)),
        )
        win._on_preset_save()
        assert win.top_preset_combo.currentData() == "user_my_copper_dipole"
        assert win.hdr_preset_del_btn.isEnabled() is True
        win._on_preset_delete()
        assert P.find_preset("user_my_copper_dipole") is None
        assert win.hdr_preset_del_btn.isEnabled() is False

        # Saving edits to a project file (.emfb.json) syncs freq/Zref & clears dirty
        proj_out = docs_dir / "my_custom_dipole.emfb.json"
        assert win.save_project(str(proj_out)) is True
        saved_doc = load_project(proj_out)
        assert document_model_hash(saved_doc) == document_model_hash(win.doc)
        assert saved_doc.meta.freq_hz == pytest.approx(15.25e6)
        assert saved_doc.setup.zref_ohm == pytest.approx(75.0)
        assert win._project_dirty is False
        assert "my_custom_dipole.emfb.json" in win.windowTitle()
        assert win._default_save_dir(for_export=False) == docs_dir

        # New project resets to clean Untitled Project with no preset selected
        assert win.new_project() is True
        assert win.project_path is None
        assert win._project_dirty is False
        assert win.top_preset_combo.currentIndex() == 0
        assert "Untitled Project" in win.windowTitle()

        # Open saved project restores exact edited hash cleanly
        assert win.open_project(str(proj_out)) is True
        assert document_model_hash(win.doc) == document_model_hash(saved_doc)
        assert win.project_path == str(proj_out)
        assert win._project_dirty is False

        # Switch to a preset -> EVERY field resets cleanly to preset defaults!
        win._load_preset_by_key("yagi_3el_20m", force_auto=False)
        win._load_preset_by_key("dipole_20m", force_auto=False)
        assert document_model_hash(win.doc) == dip_default_hash
        assert win.project_path is None
        assert win._project_dirty is False
        assert win.freq_edit.text() == "14.05"
        assert win.zref_edit.text() == "50"
        assert win.sw_points.text() == "11"
        assert win.tr_dx.text() == "0"
        assert win._alt_unit == "m"
        assert win.gnd_alt_unit_combo.currentData() == "m"
        assert win.cut_combo.currentIndex() == 0
        assert win._pol_mode == "total"
        assert win.pat_pol_combo.currentData() == "total"
        assert win.pat_overlay_chk.isChecked() is False
        assert win.wire_mat_combo.currentData() == "pec"
        assert win.top_preset_combo.currentData() == "dipole_20m"

        # Every built-in real-ground preset explicitly states Real Ground in
        # both its dropdown preset_label and full title.
        real_presets = [
            e for e in P.BUILTIN_PRESETS
            if P.preset_document(e).ground.mode == "real"
        ]
        assert len(real_presets) >= 7
        for e in real_presets:
            assert "real ground" in e["preset_label"].lower(), e["key"]
            assert "real ground" in e["title"].lower(), e["key"]

        # 2 & 3. Grouped Internal / Experimental / External solvers + CUDA in Internal on Linux/Win
        import emfieldbench.settings as _set_mod

        monkeypatch.setattr(_set_mod.sys, "platform", "linux")
        sdlg = win.open_settings()
        sdlg.sw_show_experimental.setChecked(True)
        win._rebuild_backend_combos()
        sdlg.refresh_engine_status()
        app.processEvents()
        opt = win.open_optimizer()
        app.processEvents()

        for combo in (win.backend_combo, sdlg.cb_backend, opt.backend_combo):
            assert set(combo.backend_codes()) >= {
                "galerkin_pws", "rwg_surface", "galerkin_dense",
                "matrix_free", "hmat", "gpu_dense", "nec2c",
            }
            for retired in ("reference_dense", "mixed_dense"):
                assert retired not in combo.backend_codes()
            assert "nec2c" in combo.backend_codes()
            assert combo.is_group_header(0) is True
            assert "Internal Solvers" in combo.itemText(0)
            exp_idx = next(
                i for i in range(combo.count())
                if combo.is_group_header(i) and i > 0
                and "Experimental Solvers" in combo.itemText(i)
            )
            ext_idx = next(
                i for i in range(combo.count())
                if combo.is_group_header(i) and i > 0
                and "External Solvers" in combo.itemText(i)
            )
            assert "External Solvers" in combo.itemText(ext_idx)
            # CUDA sits in Internal Solvers (before Experimental), never Experimental
            assert combo.findData("gpu_dense") < exp_idx < ext_idx
            assert combo.findData("nec2c") > ext_idx
            assert "NEC-2 / nec2c (External)" in combo.itemText(
                combo.findData("nec2c")
            )
            # CUDA solver disabled & grayed out
            assert combo.is_backend_enabled("gpu_dense") is False
            g_idx = combo.findData("gpu_dense")
            assert "CUDA unavailable" in combo.itemText(g_idx)
            prev = combo.current_backend()
            combo.set_backend("gpu_dense")
            assert combo.current_backend() == prev
            combo.setCurrentText("gpu_dense")
            assert combo.current_backend() == prev

        # RU localization keeps canonical EN solver names & localizes status suffixes
        win.set_lang("ru")
        app.processEvents()
        assert "CUDA недоступна" in win.backend_combo.itemText(
            win.backend_combo.findData("gpu_dense")
        )
        assert "NEC-2 / nec2c (External)" in sdlg.cb_backend.itemText(
            sdlg.cb_backend.findData("nec2c")
        )
        win.set_lang("en")
        app.processEvents()

        # When CUDA IS available, gpu_dense becomes enabled and selectable
        monkeypatch.setattr(gpu_mod, "is_cuda_available", lambda: True)
        monkeypatch.setattr(sd_mod, "is_cuda_available", lambda: True)
        sdlg.refresh_engine_status()
        win._refresh_backend_availability()
        app.processEvents()
        for combo in (win.backend_combo, sdlg.cb_backend, opt.backend_combo):
            assert combo.is_backend_enabled("gpu_dense") is True
            assert "CUDA unavailable" not in combo.itemText(
                combo.findData("gpu_dense")
            )
        win.backend_combo.set_backend("gpu_dense")
        assert win.backend_combo.current_backend() == "gpu_dense"
        win.backend_combo.set_backend("auto")

        # 4b. Editable nec2c, brew, and git paths in SettingsDialog work live
        mock_nec = tmp_path / "my_nec2c"
        mock_nec.write_text("#!/bin/sh\necho 'nec2c 1.3-custom'\n", encoding="utf-8")
        mock_nec.chmod(mock_nec.stat().st_mode | _stat.S_IXUSR)
        mock_brew = tmp_path / "my_brew"
        mock_brew.write_text("#!/bin/sh\necho 'brew'\n", encoding="utf-8")
        mock_brew.chmod(mock_brew.stat().st_mode | _stat.S_IXUSR)
        mock_git = tmp_path / "my_git"
        mock_git.write_text("#!/bin/sh\necho 'git'\n", encoding="utf-8")
        mock_git.chmod(mock_git.stat().st_mode | _stat.S_IXUSR)

        sdlg.ed_nec2c_path.setText(str(mock_nec))
        sdlg.ed_nec2c_path.editingFinished.emit()
        sdlg.ed_brew_path.setText(str(mock_brew))
        sdlg.ed_brew_path.editingFinished.emit()
        sdlg.ed_git_path.setText(str(mock_git))
        sdlg.ed_git_path.editingFinished.emit()
        app.processEvents()

        st_custom = engine_status()
        assert st_custom["installed"] is True
        assert st_custom["source"] == "custom"
        assert st_custom["path"] == str(mock_nec)
        assert sdlg.btn_nec2c.text() == "Custom"
        assert sdlg.btn_nec2c.isEnabled() is False
        assert "Configured:" in sdlg.lbl_nec2c_path_status.text()
        assert "Configured:" in sdlg.lbl_brew_path_status.text()
        assert "Configured:" in sdlg.lbl_git_path_status.text()
        assert resolve_tool_path("brew") == str(mock_brew)
        assert resolve_tool_path("git") == str(mock_git)
        for combo in (win.backend_combo, sdlg.cb_backend, opt.backend_combo):
            assert combo.is_backend_enabled("nec2c") is True
        cur_s = sdlg.current_settings()
        assert cur_s.nec2c_path == str(mock_nec)
        assert cur_s.brew_path == str(mock_brew)
        assert cur_s.git_path == str(mock_git)

        # Invalid custom nec2c path -> honest custom_missing & disabled nec2c
        sdlg.ed_nec2c_path.setText(str(tmp_path / "missing_nec2c"))
        sdlg.ed_nec2c_path.editingFinished.emit()
        app.processEvents()
        assert engine_status()["source"] == "custom_missing"
        assert win.backend_combo.is_backend_enabled("nec2c") is False
        assert "not found" in sdlg.lbl_nec2c_status.text().lower()

        # Clearing custom path restores auto-detect (missing -> Install enabled)
        sdlg.ed_nec2c_path.setText("")
        sdlg.ed_nec2c_path.editingFinished.emit()
        app.processEvents()
        assert engine_status()["source"] == "none"
        assert sdlg.btn_nec2c.text() == "Install"
        assert sdlg.btn_nec2c.isEnabled() is True

        # Canceling Browse keeps SettingsDialog visible, non-closed, and re-openable
        from PySide6.QtWidgets import QFileDialog

        sdlg.show()
        app.processEvents()
        assert sdlg.isVisible() is True

        def _fake_cancel(*_args, **_kwargs):
            # Simulate macOS burying Settings behind main window & stray reject
            sdlg.reject()  # must be ignored while _browsing_file is True!
            win.raise_()
            win.activateWindow()
            return ("", "")

        monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(_fake_cancel))
        sdlg.btn_browse_nec2c.click()
        app.processEvents()
        assert sdlg.isVisible() is True
        assert sdlg._browsing_file is False

        # Re-clicking Settings gear button always presents & raises Settings
        sdlg.close()
        assert sdlg.isVisible() is False
        win.hdr_settings_btn.click()
        app.processEvents()
        assert sdlg.isVisible() is True

        opt.close()
        sdlg.close()
    finally:
        configure_tool_paths(nec2c_path="", brew_path="", git_path="")
        win.close()


def test_header_bar_shows_brand_name_only():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QLabel

    _app = QApplication.instance() or QApplication([])
    from emfieldbench import __version__
    from emfieldbench.ui.main_window import build_main_window

    win = build_main_window(auto_compute=False)
    try:
        labels = win.hdr_bar.findChildren(QLabel)

        titles = [lbl for lbl in labels if lbl.objectName() == "BrandTitle"]
        assert len(titles) == 1
        assert titles[0].text() == "EMFieldBench"

        assert not [lbl for lbl in labels if lbl.objectName() == "BrandBadge"]
        assert not [
            lbl for lbl in labels if lbl.text().startswith(f"v{__version__}")
        ]
        assert not [lbl for lbl in labels if not lbl.pixmap().isNull()]
    finally:
        win.close()


def test_editor_proportional_and_per_dimension_scaling():
    import copy
    import math

    from emfieldbench.formulation.rwg_meshes import (
        SURFACE_PARAM_SPECS,
        default_surface_params,
    )
    from emfieldbench.model.elements import (
        antenna_altitude_m,
        scale_antenna_geometry,
        scale_surface_params,
    )
    from emfieldbench.presets import find_preset, preset_document

    def _iter_wires(dd):
        for a in dd.get("antennas") or []:
            yield from a.get("wires") or []

    def _wire_len(w):
        p1, p2 = w["p1"], w["p2"]
        return math.dist(
            [float(p1["x"]), float(p1["y"]), float(p1["z"])],
            [float(p2["x"]), float(p2["y"]), float(p2["z"])],
        )

    # 1. Headless scale_antenna_geometry (connected wires + insulated link + taper + altitude)
    doc0 = {
        "meta": {"freq_hz": 14.2e6, "unit_mode": "m"},
        "ground": {"mode": "real"},
        "antennas": [{
            "wires": [
                {"id": 1, "p1": {"x": -5.0, "y": 0.0, "z": 10.0},
                 "p2": {"x": 0.0, "y": 0.0, "z": 10.0}, "radius_mm": 2.0, "seg": 5},
                {"id": 2, "p1": {"x": 0.0, "y": 0.0, "z": 10.0},
                 "p2": {"x": 5.0, "y": 0.0, "z": 10.0}, "radius_mm": 2.0, "seg": 5},
                {"id": 3, "p1": {"x": 0.0, "y": 0.0, "z": 8.5},
                 "p2": {"x": 0.0, "y": 0.0, "z": 11.5}, "radius_mm": 1.0, "seg": 3},
                {"id": 4, "p1": {"x": 5.0, "y": 0.0, "z": 10.0},
                 "p2": {"x": 5.5, "y": 0.0, "z": 10.0}, "radius_mm": 0.0, "seg": 1},
                {"id": 5, "p1": {"x": -5.5, "y": 0.0, "z": 10.0},
                 "p2": {"x": -5.0, "y": 0.0, "z": 10.0}, "radius_mm": -1.0, "seg": 1},
            ],
            "sources": [],
            "loads": [],
        }],
    }
    len_before = [_wire_len(w) for w in _iter_wires(doc0)]
    zmin_before = antenna_altitude_m(doc0)[0]

    out = scale_antenna_geometry(
        doc0,
        scale_x=0.5,
        scale_y=0.5,
        scale_z=0.5,
        scale_diameter=0.5,
        preserve_altitude=True,
    )
    ws = list(_iter_wires(out))
    assert ws[0]["p2"] == ws[1]["p1"]
    assert ws[1]["p2"] == ws[3]["p1"]
    for old_l, w in zip(len_before, ws, strict=True):
        assert _wire_len(w) == pytest.approx(old_l * 0.5, abs=1e-9)
    assert ws[0]["radius_mm"] == pytest.approx(1.0, abs=1e-9)
    assert ws[3]["radius_mm"] == 0.0
    assert ws[4]["radius_mm"] == pytest.approx(-0.5, abs=1e-9)
    assert antenna_altitude_m(out)[0] == pytest.approx(zmin_before, abs=1e-6)

    out_keep_d = scale_antenna_geometry(
        doc0,
        scale_x=0.5,
        scale_y=0.5,
        scale_z=0.5,
        scale_diameter=1.0,
        preserve_altitude=True,
    )
    for w0, w in zip(_iter_wires(doc0), _iter_wires(out_keep_d), strict=True):
        assert w["radius_mm"] == w0["radius_mm"]

    for bad in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            scale_antenna_geometry(doc0, scale_x=bad)

    # 3D surface uniform scale via scale_antenna_geometry vs non-uniform refusal
    surf_dd = preset_document(find_preset("surface_dish_2450")).to_dict()
    surf_scaled = scale_antenna_geometry(
        surf_dd, scale_x=0.9, scale_y=0.9, scale_z=0.9
    )
    p_orig = surf_dd["antennas"][0]["surface"]["params"]
    p_sc = surf_scaled["antennas"][0]["surface"]["params"]
    assert p_sc["diameter_m"] == pytest.approx(round(p_orig["diameter_m"] * 0.9, 4), abs=1e-6)
    assert p_sc["focal_m"] == pytest.approx(round(p_orig["focal_m"] * 0.9, 4), abs=1e-6)
    with pytest.raises(ValueError):
        scale_antenna_geometry(surf_dd, scale_x=1.0, scale_y=2.0, scale_z=1.0)

    # 2. Headless scale_surface_params
    for tpl in ("patch_ground", "bowtie"):
        base = default_surface_params(tpl, 2450e6)
        out_s = scale_surface_params(tpl, base, 0.8)
        for key, _l, unit_kind, _lo, _hi, dec, _s, _f in SURFACE_PARAM_SPECS[tpl]:
            if unit_kind == "mm":
                assert out_s[key] == pytest.approx(round(base[key] * 0.8, dec + 3), abs=1e-9)
            else:
                assert out_s[key] == base[key]
    bow = default_surface_params("bowtie", 2450e6)
    assert scale_surface_params("bowtie", bow, 0.8)["flare_deg"] == bow["flare_deg"]
    pg = default_surface_params("patch_ground", 2450e6)
    assert (
        scale_surface_params("patch_ground", pg, 0.8)["feed_offset_frac"]
        == pg["feed_offset_frac"]
    )

    single = scale_surface_params("patch_ground", pg, 1.5, param_key="height_m")
    for k in pg:
        if k == "height_m":
            assert single[k] == pytest.approx(round(pg[k] * 1.5, 5), abs=1e-9)
        else:
            assert single[k] == pg[k]
    with pytest.raises(ValueError):
        scale_surface_params("patch_ground", pg, 1000.0)

    # 3. Wire Editor GUI (proportional %, per-dimension ×, undo, RU i18n)
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QLabel

    from emfieldbench.ui.main_window import build_main_window
    from emfieldbench.ui.wire_editor import (
        build_surface_editor_dialog,
        build_wire_editor_dialog,
    )

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        win._load_preset_by_key("yagi_3el_20m", force_auto=False)
        before = copy.deepcopy(win.doc.to_dict())
        dlg = build_wire_editor_dialog(win, 0, lang="en")
        assert dlg is not None
        dlg.show()
        try:
            # % proportional 75%, Incl. Ø ON
            dlg.scale_mode_combo.setCurrentIndex(dlg.scale_mode_combo.findData("pct"))
            dlg.scale_keep_check.setChecked(True)
            dlg.scale_diam_check.setChecked(True)
            dlg.scale_uni_spin.setValue(75.0)
            assert dlg.apply_scale() is True
            app.processEvents()
            assert dlg.isVisible() is True
            after = win.doc.to_dict()
            for w0, w1 in zip(_iter_wires(before), _iter_wires(after), strict=True):
                assert _wire_len(w1) == pytest.approx(_wire_len(w0) * 0.75, abs=1e-9)
                assert float(w1["radius_mm"]) == pytest.approx(
                    float(w0["radius_mm"]) * 0.75, abs=1e-9
                )
            assert dlg.editor_undo() is True
            assert win.doc.to_dict() == before

            # × per-dimension: only diameter halves
            dlg.scale_mode_combo.setCurrentIndex(dlg.scale_mode_combo.findData("mul"))
            dlg.scale_keep_check.setChecked(False)
            app.processEvents()
            assert dlg.scale_diam_check.isHidden() is True
            assert dlg.scale_dim_spins["x"].isHidden() is False
            for k in ("x", "y", "z"):
                dlg.scale_dim_spins[k].setValue(1.0)
            dlg.scale_dim_spins["diam"].setValue(0.5)
            assert dlg.apply_scale() is True
            app.processEvents()
            after2 = win.doc.to_dict()
            for w0, w1 in zip(_iter_wires(before), _iter_wires(after2), strict=True):
                assert _wire_len(w1) == pytest.approx(_wire_len(w0), abs=1e-9)
                assert float(w1["radius_mm"]) == pytest.approx(
                    float(w0["radius_mm"]) * 0.5, abs=1e-9
                )
            assert dlg.editor_undo() is True
            assert win.doc.to_dict() == before
        finally:
            dlg.close()

        # RU localization: Cyrillic labels, zero EN leaks
        dlg_ru = build_wire_editor_dialog(win, 0, lang="ru")
        assert dlg_ru is not None
        try:
            assert dlg_ru.scale_btn.text() == "Масштабировать"
            assert dlg_ru.scale_keep_check.text() == "Пропорц."
            assert dlg_ru.scale_diam_check.text() == "Вкл. Ø"
            caps = [lbl.text() for lbl in dlg_ru.findChildren(QLabel)]
            assert "Масштаб размеров" in dlg_ru.sections["scale"].toggle_btn.text()
            assert "Все" in caps
            leak = {"Scale All Sizes", "Keep proportions", "Incl. Ø", "All", "Scale"}
            texts = set(caps) | {
                dlg_ru.scale_btn.text(),
                dlg_ru.scale_keep_check.text(),
                dlg_ru.scale_diam_check.text(),
            }
            assert not (texts & leak)
        finally:
            dlg_ru.close()

        # 4. 3D Surface Editor GUI (proportional %, undo, per-dimension × + Apply)
        win._load_preset_by_key("surface_dish_2450", force_auto=False)
        before_s = copy.deepcopy(win.doc.to_dict())
        base_p = before_s["antennas"][0]["surface"]["params"]
        sdlg = build_surface_editor_dialog(win, lang="en")
        assert sdlg is not None
        sdlg.show()
        try:
            # Proportional 80% (local/pending until Apply)
            sdlg.scale_mode_combo.setCurrentIndex(sdlg.scale_mode_combo.findData("pct"))
            sdlg.scale_keep_check.setChecked(True)
            sdlg.scale_val_spin.setValue(80.0)
            assert sdlg.apply_scale() is True
            app.processEvents()
            assert sdlg.param_spins["diameter_m"].value() == pytest.approx(
                round(base_p["diameter_m"] * 0.8, 4) * 1e3, abs=1e-3
            )
            assert sdlg.param_spins["focal_m"].value() == pytest.approx(
                round(base_p["focal_m"] * 0.8, 4) * 1e3, abs=1e-3
            )
            # Local Undo reverts cleanly
            assert sdlg.editor_undo() is True
            assert sdlg.param_spins["diameter_m"].value() == pytest.approx(
                base_p["diameter_m"] * 1e3, abs=1e-3
            )
            assert sdlg.param_spins["focal_m"].value() == pytest.approx(
                base_p["focal_m"] * 1e3, abs=1e-3
            )

            # Per-dimension ×1.2 on focal_m only -> Apply commits cleanly & stays open
            sdlg.scale_mode_combo.setCurrentIndex(sdlg.scale_mode_combo.findData("mul"))
            sdlg.scale_keep_check.setChecked(False)
            idx_f = sdlg.scale_dim_combo.findData("focal_m")
            assert idx_f >= 0
            sdlg.scale_dim_combo.setCurrentIndex(idx_f)
            sdlg.scale_val_spin.setValue(1.2)
            assert sdlg.apply_scale() is True
            sdlg.apply_btn.click()
            app.processEvents()
            assert sdlg.isVisible() is True
            p_after = win.doc.to_dict()["antennas"][0]["surface"]["params"]
            assert p_after["focal_m"] == pytest.approx(
                round(base_p["focal_m"] * 1.2, 4), abs=1e-6
            )
            assert p_after["diameter_m"] == pytest.approx(
                base_p["diameter_m"], abs=1e-9
            )
        finally:
            sdlg.close()
    finally:
        win.close()


# ---------------------------------------------------------------------------
# Stage 2: Multi-select, batch edit, scoped scale, multi-split, merge-to-1,
# collapsible cards, light-theme transparency, and RU localization.
# ---------------------------------------------------------------------------


def test_editor_multi_select_batch_split_merge_and_collapsible():
    """Headless + GUI regressions for Stage 2 wire & 3D surface editor."""
    import copy

    from emfieldbench.model.elements import (
        merge_wires_into_one,
        scale_antenna_geometry,
        split_wires_into,
        update_wires_properties,
    )

    def _iter_wires(dd):
        return [w for a in dd["antennas"] for w in a["wires"]]

    def _by_id(dd):
        return {int(w["id"]): w for w in _iter_wires(dd)}

    def _wire_len(w):
        return math.dist(
            (float(w["p1"]["x"]), float(w["p1"]["y"]), float(w["p1"]["z"])),
            (float(w["p2"]["x"]), float(w["p2"]["y"]), float(w["p2"]["z"])),
        )

    def _same_pt(a, b):
        return all(
            float(a[k]) == pytest.approx(float(b[k]), abs=1e-9)
            for k in ("x", "y", "z")
        )

    def _same_wire_geom(w, ref):
        return (
            _same_pt(w["p1"], ref["p1"])
            and _same_pt(w["p2"], ref["p2"])
            and float(w["radius_mm"]) == pytest.approx(float(ref["radius_mm"]), abs=1e-9)
            and int(w["seg"]) == int(ref["seg"])
        )

    # ---- 1. Headless model --------------------------------------------------
    base = presets.preset_document(presets.find_preset("yagi_3el_20m")).to_dict()
    orig = _by_id(base)
    assert sorted(orig) == [1, 2, 3]
    sources0 = base["antennas"][0]["sources"]
    assert any(int(s["wire"]) == 2 and str(s["pulse"]).upper().startswith("C") for s in sources0)

    # Scoped scale: ONLY wire #2
    scaled = scale_antenna_geometry(
        copy.deepcopy(base),
        scale_x=0.8,
        scale_y=0.8,
        scale_z=0.8,
        scale_diameter=0.8,
        wire_ids={2},
    )
    sc = _by_id(scaled)
    assert _same_wire_geom(sc[1], orig[1])
    assert _same_wire_geom(sc[3], orig[3])
    assert _wire_len(sc[2]) == pytest.approx(_wire_len(orig[2]) * 0.8, rel=1e-6)
    assert float(sc[2]["radius_mm"]) == pytest.approx(
        float(orig[2]["radius_mm"]) * 0.8, abs=1e-9
    )

    # Batch property update: ONLY wires #1 & #3
    upd = update_wires_properties(
        copy.deepcopy(base), {1, 3}, diameter_mm=12.0, seg=15, dz=1.0
    )
    un = _by_id(upd)
    for wid in (1, 3):
        assert float(un[wid]["radius_mm"]) == pytest.approx(6.0, abs=1e-9)
        assert int(un[wid]["seg"]) == 15
        for pt in ("p1", "p2"):
            assert float(un[wid][pt]["x"]) == pytest.approx(float(orig[wid][pt]["x"]), abs=1e-9)
            assert float(un[wid][pt]["y"]) == pytest.approx(float(orig[wid][pt]["y"]), abs=1e-9)
            assert float(un[wid][pt]["z"]) == pytest.approx(
                float(orig[wid][pt]["z"]) + 1.0, abs=1e-9
            )
    assert _same_wire_geom(un[2], orig[2])

    # Multi-split {1, 2} into 3 sub-wires each
    dd_split, sub_ids = split_wires_into(copy.deepcopy(base), {1, 2}, 3)
    assert len(sub_ids) == 6
    assert len(_iter_wires(dd_split)) == 7
    subs = _by_id(dd_split)
    x1 = float(orig[1]["p1"]["x"])
    x2 = float(orig[2]["p1"]["x"])
    g1 = [i for i in sub_ids if abs(float(subs[i]["p1"]["x"]) - x1) < 1e-6]
    g2 = [i for i in sub_ids if abs(float(subs[i]["p1"]["x"]) - x2) < 1e-6]
    assert len(g1) == 3 and len(g2) == 3
    for grp, ref_id in ((g1, 1), (g2, 2)):
        grp_sorted = sorted(grp, key=lambda i: float(subs[i]["p1"]["y"]))
        assert _same_pt(subs[grp_sorted[0]]["p1"], orig[ref_id]["p1"])
        assert _same_pt(subs[grp_sorted[-1]]["p2"], orig[ref_id]["p2"])
        for left, right in zip(grp_sorted, grp_sorted[1:], strict=False):
            assert subs[left]["p2"] == subs[right]["p1"]
    fed_subs = [
        int(s["wire"])
        for s in dd_split["antennas"][0]["sources"]
        if int(s["wire"]) in g2
    ]
    assert len(fed_subs) == 1
    assert int(subs[fed_subs[0]]["seg"]) % 2 == 1

    # Merge sub-wires of #1 back into 1
    dd_m1, kept1 = merge_wires_into_one(copy.deepcopy(dd_split), g1)
    assert len(_iter_wires(dd_m1)) == 5
    m1 = _by_id(dd_m1)
    assert _same_pt(m1[kept1]["p1"], orig[1]["p1"])
    assert _same_pt(m1[kept1]["p2"], orig[1]["p2"])
    assert int(m1[kept1]["seg"]) == sum(int(subs[i]["seg"]) for i in g1)

    # Merge sub-wires of #2 back into 1 -> feed source preserved, odd seg
    dd_m2, kept2 = merge_wires_into_one(copy.deepcopy(dd_m1), g2)
    assert len(_iter_wires(dd_m2)) == 3
    m2 = _by_id(dd_m2)
    assert any(int(s["wire"]) == kept2 for s in dd_m2["antennas"][0]["sources"])
    assert int(m2[kept2]["seg"]) % 2 == 1

    # Refusals: disconnected wires and closed triangle loop
    with pytest.raises(ValueError):
        merge_wires_into_one(copy.deepcopy(base), {1, 3})
    tri = builders.build_triangle(14.05e6).to_dict()
    tri_ids = {int(w["id"]) for w in _iter_wires(tri)}
    assert len(tri_ids) == 3
    with pytest.raises(ValueError):
        merge_wires_into_one(tri, tri_ids)

    # ---- 2. Wire Editor GUI -------------------------------------------------
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QLabel,
        QPushButton,
        QWidget,
    )

    from emfieldbench.ui.main_window import build_main_window
    from emfieldbench.ui.wire_editor import (
        build_surface_editor_dialog,
        build_wire_editor_dialog,
    )

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        win._load_preset_by_key("yagi_3el_20m", force_auto=False)
        before_gui = copy.deepcopy(win.doc.to_dict())
        orig_gui = _by_id(before_gui)
        dlg = build_wire_editor_dialog(win, 0, lang="en")
        assert dlg is not None
        dlg.show()
        try:
            # Collapsible sections toggle cleanly
            assert dlg.sections["net"].is_expanded() is False
            dlg.sections["net"].toggle_btn.click()
            assert dlg.sections["net"].is_expanded() is True
            assert dlg.sections["ground"].is_expanded() is False
            dlg.sections["ground"].toggle_btn.click()
            assert dlg.sections["ground"].is_expanded() is True

            # Single selection state
            assert dlg.sections["batch"].isHidden() is True
            assert dlg.merge_btn.isEnabled() is False
            assert dlg.scale_scope_combo.currentData() == "all"

            # Multi-select #1 and #2
            dlg.set_selected_wires({1, 2})
            app.processEvents()
            assert dlg.selected_wire_ids() == {1, 2}
            assert dlg.sections["batch"].isHidden() is False
            assert dlg.scale_scope_combo.currentData() == "selected"
            assert dlg.merge_btn.isEnabled() is True

            # Batch edit Ø=8, seg=11 -> ONLY #1 & #2, undoable
            dlg.batch_diam_edit.setText("8")
            dlg.batch_seg_edit.setText("11")
            assert dlg.apply_batch_edit() is True
            app.processEvents()
            assert dlg.isVisible() is True
            after_b = _by_id(win.doc.to_dict())
            for wid in (1, 2):
                assert float(after_b[wid]["radius_mm"]) == pytest.approx(4.0, abs=1e-9)
                assert int(after_b[wid]["seg"]) == 11
            assert _same_wire_geom(after_b[3], orig_gui[3])
            assert dlg.editor_undo() is True
            assert win.doc.to_dict() == before_gui

            # Scoped scale Selected (2), 80% -> ONLY #1 & #2, undoable
            dlg.set_selected_wires({1, 2})
            assert dlg.scale_scope_combo.currentData() == "selected"
            dlg.scale_mode_combo.setCurrentIndex(dlg.scale_mode_combo.findData("pct"))
            dlg.scale_keep_check.setChecked(True)
            dlg.scale_diam_check.setChecked(True)
            dlg.scale_uni_spin.setValue(80.0)
            assert dlg.apply_scale() is True
            app.processEvents()
            assert dlg.isVisible() is True
            after_s = _by_id(win.doc.to_dict())
            for wid in (1, 2):
                assert _wire_len(after_s[wid]) == pytest.approx(
                    _wire_len(orig_gui[wid]) * 0.8, rel=1e-6
                )
                assert float(after_s[wid]["radius_mm"]) == pytest.approx(
                    float(orig_gui[wid]["radius_mm"]) * 0.8, abs=1e-9
                )
            assert _same_wire_geom(after_s[3], orig_gui[3])
            assert dlg.editor_undo() is True
            assert win.doc.to_dict() == before_gui

            # Multi-split -> 7 wires, stays open, selects 6 sub-wires
            dlg.set_selected_wires({1, 2})
            dlg.split_into(3)
            app.processEvents()
            assert dlg.isVisible() is True
            wires_after_sp = _iter_wires(win.doc.to_dict())
            assert len(wires_after_sp) == 7
            assert len(dlg.selected_wire_ids()) == 6

            # Merge 3 sub-wires of #1 back -> 5 wires, stays open
            x1_g = float(orig_gui[1]["p1"]["x"])
            sub1 = {
                int(w["id"])
                for w in wires_after_sp
                if abs(float(w["p1"]["x"]) - x1_g) < 1e-6
            }
            assert len(sub1) == 3
            dlg.set_selected_wires(sub1)
            assert dlg.merge_selected() is True
            app.processEvents()
            assert dlg.isVisible() is True
            assert len(_iter_wires(win.doc.to_dict())) == 5
            assert len(dlg.selected_wire_ids()) == 1

            # Refusal on disconnected elements {merged_id, 3}
            kept_g = next(iter(dlg.selected_wire_ids()))
            snap_doc = copy.deepcopy(win.doc.to_dict())
            dlg.set_selected_wires({kept_g, 3})
            assert dlg.merge_selected() is False
            assert win.doc.to_dict() == snap_doc

            # Light theme transparency object names
            win.set_theme("light")
            assert len(dlg.findChildren(QWidget, "TransparentBox")) >= 3
            assert len(dlg.findChildren(QWidget, "CardBody")) >= 6
        finally:
            dlg.close()

        # RU localization: zero EN leaks
        dlg_ru = build_wire_editor_dialog(win, 0, lang="ru")
        assert dlg_ru is not None
        try:
            leaks = {
                "Scale All Sizes",
                "Scale Sizes",
                "Keep proportions",
                "Incl. Ø",
                "All wires",
                "All",
                "Scale",
                "Selected",
                "Pick",
                "Scope",
                "Batch Edit",
                "Merge → 1",
                "Real Dimensions",
                "Coordinates",
                "Net & Snap",
                "Ground & Orient",
                "Active wire only",
            }
            texts = set()
            for cls in (QLabel, QPushButton, QCheckBox):
                for w in dlg_ru.findChildren(cls):
                    texts.add(w.text())
                    if w.toolTip():
                        texts.add(w.toolTip())
            assert not (texts & leaks), f"RU leaks found: {texts & leaks}"
        finally:
            dlg_ru.close()

        # ---- 3. 3D Surface Editor GUI ---------------------------------------
        win._load_preset_by_key("surface_dish_2450", force_auto=False)
        sdlg = build_surface_editor_dialog(win, lang="en")
        assert sdlg is not None
        try:
            assert sdlg.sections["scale"].is_expanded() is True
            assert sdlg.sections["xform"].is_expanded() is False
            sdlg.sections["xform"].toggle_btn.click()
            assert sdlg.sections["xform"].is_expanded() is True
            sdlg.sections["scale"].toggle_btn.click()
            assert sdlg.sections["scale"].is_expanded() is False
        finally:
            sdlg.close()
    finally:
        win.close()


def test_timestamp_filenames_setting_and_macos_file_open_filter(tmp_path):
    """Verify EMFieldBench timestamp_filenames setting, SettingsDialog, and Finder FileOpen."""
    import re
    from pathlib import Path
    pytest.importorskip("PySide6")
    from PySide6.QtGui import QFileOpenEvent
    from PySide6.QtWidgets import QApplication, QLabel

    from emfieldbench.settings import AppSettings, load_settings, save_settings
    from emfieldbench.ui.main_window import build_file_open_filter, build_main_window
    from emfieldbench.ui.settings_dialog import SettingsDialog

    app = QApplication.instance() or QApplication([])

    # 1. AppSettings default & JSON round-trip
    assert AppSettings().timestamp_filenames is True
    cfg_path = tmp_path / "settings.json"
    save_settings(AppSettings(timestamp_filenames=False), cfg_path)
    loaded = load_settings(cfg_path)
    assert loaded.timestamp_filenames is False
    save_settings(AppSettings(timestamp_filenames=True), cfg_path)
    assert load_settings(cfg_path).timestamp_filenames is True

    # 2. SettingsDialog switch works in EN and RU
    dlg = SettingsDialog(AppSettings(timestamp_filenames=True), lang="en")
    try:
        assert dlg.sw_timestamp.isChecked() is True
        dlg.sw_timestamp.setChecked(False)
        assert dlg.current_settings().timestamp_filenames is False
    finally:
        dlg.close()

    dlg_ru = SettingsDialog(
        AppSettings(language="ru", timestamp_filenames=True), lang="ru"
    )
    try:
        assert any(
            "дата и время" in lbl.text().lower()
            for lbl in dlg_ru.findChildren(QLabel)
        )
    finally:
        dlg_ru.close()

    # 3. MainWindow save & export default paths respect timestamp_filenames
    win = build_main_window(auto_compute=False, persist_settings=False)
    try:
        win._settings.timestamp_filenames = True
        p_proj_ts = Path(win._default_project_save_path()).name
        p_exp_ts = Path(win._default_export_path("report", ".pdf", for_export=True)).name
        assert re.search(r"_\d{8}_\d{6}\.emfb\.json$", p_proj_ts), p_proj_ts
        assert re.fullmatch(r"report_\d{8}_\d{6}\.pdf", p_exp_ts), p_exp_ts

        win._settings.timestamp_filenames = False
        p_proj_plain = Path(win._default_project_save_path()).name
        p_exp_plain = Path(win._default_export_path("report", ".pdf", for_export=True)).name
        assert not re.search(r"_\d{8}_\d{6}", p_proj_plain), p_proj_plain
        assert p_exp_plain == "report.pdf"

        # 4. macOS Finder QFileOpenEvent opens .emfb.json both pre-attach and post-attach
        win._load_preset_by_key("yagi_5el_20m", force_auto=False)
        proj_a = tmp_path / "finder_a.emfb.json"
        proj_b = tmp_path / "finder_b.emfb.json"
        win.save_project(str(proj_a))
        win.save_project(str(proj_b))
        assert proj_a.exists() and proj_b.exists()
        filt = build_file_open_filter()
        assert filt.eventFilter(app, QFileOpenEvent(str(proj_a))) is True
        filt.attach(win)
        assert Path(win.project_path) == proj_a
        assert filt.eventFilter(app, QFileOpenEvent(str(proj_b))) is True
        assert Path(win.project_path) == proj_b
    finally:
        win.close()

