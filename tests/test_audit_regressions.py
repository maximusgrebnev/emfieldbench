"""Comprehensive regression tests for every bug fixed during the full
AntFieldBench audit and FilterBench-grade GUI overhaul.
"""
from __future__ import annotations

import json
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from antfieldbench import cli, presets  # noqa: E402
from antfieldbench.analysis import hfcalc  # noqa: E402
from antfieldbench.analysis.matching import match_series_ladder  # noqa: E402
from antfieldbench.constants import C0, ETA0  # noqa: E402
from antfieldbench.discretization.segment import discretize_document  # noqa: E402
from antfieldbench.fields.dataset import FieldDataset  # noqa: E402
from antfieldbench.fields.farfield import compute_far_field  # noqa: E402
from antfieldbench.fields.nearfield import compute_near_field  # noqa: E402
from antfieldbench.io.exports import write_touchstone_s1p  # noqa: E402
from antfieldbench.io.project import load_project, save_project  # noqa: E402
from antfieldbench.io.report import collect_report_data, write_pdf_report  # noqa: E402
from antfieldbench.model import builders  # noqa: E402
from antfieldbench.model.document import AntennaDocument, GroundSpec  # noqa: E402
from antfieldbench.model.errors import ModelGuardError  # noqa: E402
from antfieldbench.model.hashing import document_model_hash  # noqa: E402
from antfieldbench.operators.junction import junction_constraints  # noqa: E402
from antfieldbench.settings import (  # noqa: E402
    AppSettings,
    load_settings,
    save_settings,
)
from antfieldbench.solver import get_backend  # noqa: E402
from antfieldbench.solver.hmat.aca import aca_lowrank  # noqa: E402
from antfieldbench.solver.matrix_free.gmres import gmres  # noqa: E402
from antfieldbench.solver.mixed_precision.precision import (  # noqa: E402
    round_bf16,
    round_tf32,
)
from antfieldbench.solver.nec2c.cardgen import (  # noqa: E402
    nec_card,
    parse_pulse,
)
from antfieldbench.solver.protocol import (  # noqa: E402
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
    from antfieldbench.fields.dataset import (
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
        model_hash="sha256:0", antfieldbench_version="0.1.0",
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
    ref = get_backend("reference_dense").solve(
        SolveProblem(document=ldoc, freq_hz=FREQ), SolverOptions())
    mf = get_backend("matrix_free").solve(
        SolveProblem(document=ldoc, freq_hz=FREQ),
        SolverOptions(backend="matrix_free"))
    assert abs(mf.zin - ref.zin) / abs(ref.zin) < 1e-8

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
    from antfieldbench.analysis.sweep import sweep_frequencies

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
    proj = tmp_path / "loaded.afb.json"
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
    from antfieldbench.analysis.derived import gain_dbi
    from antfieldbench.ui.view3d import pattern_scene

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
    from antfieldbench.ui.main_window import build_main_window

    win = build_main_window("benchmarks/bakeoffs/decks/free_u41.afb.json")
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
        dd = load_project("benchmarks/bakeoffs/decks/free_u41.afb.json").to_dict()
        dd["antennas"][0]["wires"][0]["id"] = 10
        dd["antennas"][0]["sources"][0]["wire"] = 10
        p = tmp_path / "w10.afb.json"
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
    from antfieldbench import presets as P
    from antfieldbench.analysis.derived import gain_dbi
    from antfieldbench.discretization.segment import discretize_document
    from antfieldbench.fields.farfield import compute_far_field
    from antfieldbench.solver import get_backend
    from antfieldbench.solver.protocol import SolveProblem, SolverOptions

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
    from antfieldbench import presets as P
    from antfieldbench.analysis.derived import gain_dbi
    from antfieldbench.discretization.segment import discretize_document
    from antfieldbench.fields.farfield import compute_far_field
    from antfieldbench.solver import get_backend
    from antfieldbench.solver.protocol import SolveProblem, SolverOptions
    from antfieldbench.ui.view3d import pattern_scene, reference_net_scene
    from antfieldbench.ui.viewport_qt import format_scene_summary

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
    from antfieldbench.ui.main_window import build_main_window

    win = build_main_window(auto_compute=True)
    win.show()
    try:
        # Top preset bar is populated and mirrors the Presets tab combo
        assert win.top_preset_combo.count() == win.preset_combo.count()
        idx_mox = next(
            i for i in range(win.top_preset_combo.count())
            if win.top_preset_combo.itemData(i) == "moxon_20m"
        )
        # Picking a fast preset in the top bar computes ALL charts in one pass
        win._on_top_preset_activated(idx_mox)
        assert win.wait_for_work()
        assert win._banner_state == "synced_all"
        assert not win.banner_action_btn.isVisible()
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

        # Heavy preset (210 segs): fast solve + 10° 3D preview + amber banner
        idx_y10 = next(
            i for i in range(win.top_preset_combo.count())
            if win.top_preset_combo.itemData(i) == "yagi_10el_70cm"
        )
        win._on_top_preset_activated(idx_y10)
        assert win.wait_for_work()
        assert win._banner_state == "heavy"
        assert win.banner_action_btn.isVisible() is True
        assert win.sweep_table.rowCount() == 0
        assert win.viewport.scene["kind"] == "pattern"
        assert win.viewport.scene["step_zen_deg"] == pytest.approx(10.0)

        # Clicking the banner button computes full sweep + fine 5° 3D surface
        win.banner_action_btn.click()
        assert win.wait_for_work()
        assert win._banner_state == "synced_all"
        assert win.banner_action_btn.isVisible() is False
        assert win.sweep_table.rowCount() == 11
        assert win.viewport.scene["mesh"].n_points == 73 * 37
    finally:
        win.close()


# ---------------------------------------------------------------------------
# 20. Headless real-world element dims, stepped tubes & auto-connect
# ---------------------------------------------------------------------------

def test_headless_elements_real_dims_stepped_and_auto_connect():
    from antfieldbench.model.builders import build_dipole
    from antfieldbench.model.document import AntennaDocument
    from antfieldbench.model.elements import (
        add_attached_wire,
        add_stepped_element,
        add_straight_element,
        antenna_physical_summary,
        auto_connect_endpoints,
        resize_wire_real_dims,
        wire_real_dimensions,
    )
    from antfieldbench.solver import get_backend
    from antfieldbench.solver.protocol import SolveProblem, SolverOptions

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
    from antfieldbench.ui.main_window import build_main_window

    win = build_main_window("benchmarks/bakeoffs/decks/free_u41.afb.json")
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
    from antfieldbench.ui.main_window import build_main_window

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
        assert win.wait_for_work()
        assert document_model_hash(win.doc) != h_before
        assert len(win.doc.antennas[0].loads) == 1

        # Clear resets overlay
        win._on_embedded_smith_clear()
        assert win.smith_plot.match_data()[0] == []

        # 3D segmented mode switch toggles contextual 3D wire edit bar
        win.tabs_out.setCurrentIndex(1)
        win._switch_3d_mode("wires")
        assert win._v3d_wire_opts_box.isVisible() is True
        assert win._v3d_pat_opts_box.isVisible() is False
        assert win.viewport.scene["kind"] == "wires"

        # Switching tabs after a geometry edit auto-computes non-heavy models
        win.undo()  # reverts matched load -> banner becomes pending
        assert win._banner_state == "pending"
        win.tabs_out.setCurrentIndex(0)  # switch to Pattern tab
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
    from antfieldbench.model.elements import (
        auto_grid_step_m,
        suggest_element_defaults,
    )
    from antfieldbench.presets import find_preset, preset_document
    from antfieldbench.ui.main_window import build_main_window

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
        assert edlg.kind_combo.itemData(0) == "simple"
        assert edlg.unit_combo.currentData() == "cm"
        assert 20.0 <= edlg.len_spin.value() <= 40.0  # UHF cm scale!
        # Switch kinds -> fields adapt cleanly
        edlg.kind_combo.setCurrentIndex(edlg.kind_combo.findData("attached"))
        assert edlg.attach_combo.isVisible() is True
        assert edlg.pos_x.isVisible() is False
        edlg.kind_combo.setCurrentIndex(edlg.kind_combo.findData("stepped"))
        assert edlg.sec_table.isVisible() is True
        edlg.kind_combo.setCurrentIndex(edlg.kind_combo.findData("loop"))
        assert edlg.plane_combo.isVisible() is True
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
        #    and press-to-open editor + lean single-button chart bar
        win.tabs_out.setCurrentIndex(1)
        win._switch_3d_mode("wires")
        assert win._v3d_wire_opts_box.isVisible() is True
        assert win.v3d_edit_wire_btn.isVisible() is True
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
        win._wire_editor_dlg.close()
        # Bidirectional sync: selecting row 0 in grid highlights wire #1 on 3D chart
        win.wire_table.setCurrentCell(0, 0)
        assert win.viewport.selected_wire_id == 1
    finally:
        win.close()
