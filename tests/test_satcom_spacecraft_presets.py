"""Physics, CLI replay, and compliance verification for the 9 Satellite User
Terminal & Spacecraft Onboard Antenna presets.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from emfieldbench import presets as P
from emfieldbench.analysis.derived import gain_dbi, swr_from_zin
from emfieldbench.analysis.limits import evaluate_limits
from emfieldbench.discretization.segment import discretize_document
from emfieldbench.fields.farfield import (
    compute_far_field,
    compute_surface_far_field,
)
from emfieldbench.model.builders import build_surface
from emfieldbench.solver import get_backend
from emfieldbench.solver.protocol import SolveProblem, SolverOptions

SATCOM_PRESET_KEYS: tuple[str, ...] = (
    "leo_ku_hex_aesa_19el",
    "stacked_satcom_patch_4x4",
    "ka_sotm_array_tapered",
    "spacecraft_leo_dra_37el",
    "spacecraft_sband_isoflux_ttc",
    "cubesat_3u_uhf_turnstile",
    "spacecraft_sband_qfh_2250",
    "spacecraft_x_offset_dish_horn",
    "spacecraft_gnss_choke_ring",
)


def _rhcp_lhcp_dbi(ff) -> tuple[np.ndarray, np.ndarray]:
    p_acc = float(ff.extras["p_acc_w"])
    e_r = (ff.e_theta + 1j * ff.e_phi) / math.sqrt(2.0)
    e_l = (ff.e_theta - 1j * ff.e_phi) / math.sqrt(2.0)
    scale = (4.0 * math.pi) / (2.0 * 376.730313668 * p_acc)
    g_r = 10.0 * np.log10(np.maximum(1e-30, (np.abs(e_r) ** 2) * scale))
    g_l = 10.0 * np.log10(np.maximum(1e-30, (np.abs(e_l) ** 2) * scale))
    return g_r, g_l


def test_all_9_satcom_presets_registered_and_guard_clean():
    assert len(P.BUILTIN_PRESETS) == 113
    by_key = {e["key"]: e for e in P.BUILTIN_PRESETS}
    for key in SATCOM_PRESET_KEYS:
        assert key in by_key, f"missing preset {key}"
        entry = by_key[key]
        assert entry["default_pol"] == "rhcp"
        doc = P.preset_document(entry)
        errs, _ = doc.audit()
        assert not errs, f"{key}: {errs}"
        ref = P.preset_reference_spec(key)
        assert ref is not None and ref["source"]


def test_satcom_small_and_medium_spacecraft_physics():
    """Verify full-wave EM behavior on the fast spacecraft & terminal presets."""
    b_rwg = get_backend("rwg_surface")
    b_pws = get_backend("galerkin_pws")

    # 1. Spacecraft S-Band Telemetry QFH (wire PWS, RHCP)
    doc_qfh = P.preset_document(P.find_preset("spacecraft_sband_qfh_2250"))
    sol_qfh = b_pws.solve(
        SolveProblem(document=doc_qfh, freq_hz=doc_qfh.meta.freq_hz),
        SolverOptions(backend="galerkin_pws"),
    )
    m_qfh = discretize_document(doc_qfh, doc_qfh.meta.freq_hz)
    ff_qfh = compute_far_field(
        m_qfh,
        sol_qfh.effective_currents(),
        sol_qfh.provenance,
        zin=sol_qfh.zin,
        feed_segment=m_qfh.feeds[0].segment,
        zenith_step_deg=10.0,
        azimuth_step_deg=15.0,
    )
    gr, gl = _rhcp_lhcp_dbi(ff_qfh)
    assert swr_from_zin(sol_qfh.zin, doc_qfh.setup.zref_ohm) < 1.5
    assert float(np.nanmax(gr)) > 3.0
    assert float(np.nanmax(gr) - np.nanmax(gl)) > 12.0

    # 2. 3U CubeSat Deployable UHF Turnstile (solid 3U chassis + 4 tape blades)
    doc_cs = P.preset_document(P.find_preset("cubesat_3u_uhf_turnstile"))
    sol_cs = b_rwg.solve(
        SolveProblem(document=doc_cs, freq_hz=doc_cs.meta.freq_hz),
        SolverOptions(backend="rwg_surface"),
    )
    ff_cs = compute_surface_far_field(
        doc_cs,
        sol_cs.currents,
        sol_cs.provenance,
        p_acc_w=sol_cs.diagnostics["p_acc_w"],
        freq_hz=doc_cs.meta.freq_hz,
        zenith_step_deg=15.0,
        azimuth_step_deg=30.0,
    )
    gr_cs, gl_cs = _rhcp_lhcp_dbi(ff_cs)
    assert swr_from_zin(sol_cs.zin, doc_cs.setup.zref_ohm) < 1.5
    zen0 = int(np.argmin(np.abs(ff_cs.zenith_deg)))
    assert float(gr_cs[zen0] - gl_cs[zen0]) > 20.0  # pure RHCP at zenith

    # 3. Spacecraft S-Band Isoflux TT&C: batwing dip at nadir < off-nadir peak
    doc_iso = P.preset_document(P.find_preset("spacecraft_sband_isoflux_ttc"))
    sol_iso = b_rwg.solve(
        SolveProblem(document=doc_iso, freq_hz=doc_iso.meta.freq_hz),
        SolverOptions(backend="rwg_surface"),
    )
    ff_iso = compute_surface_far_field(
        doc_iso,
        sol_iso.currents,
        sol_iso.provenance,
        p_acc_w=sol_iso.diagnostics["p_acc_w"],
        freq_hz=doc_iso.meta.freq_hz,
        zenith_step_deg=10.0,
        azimuth_step_deg=20.0,
    )
    g_iso = gain_dbi(ff_iso.e_theta, ff_iso.e_phi, ff_iso.extras["p_acc_w"])
    nadir_g = float(np.mean(g_iso[ff_iso.zenith_deg == 0.0]))
    ring_g = float(np.max(g_iso[(ff_iso.zenith_deg >= 25.0) & (ff_iso.zenith_deg <= 60.0)]))
    assert ring_g > nadir_g + 4.0  # genuine batwing / isoflux dip at nadir

    # 4. Spacecraft X-Band Offset Reflector + 3D Horn: +X beam, XPD > 20 dB
    doc_dish = P.preset_document(P.find_preset("spacecraft_x_offset_dish_horn"))
    sol_dish = b_rwg.solve(
        SolveProblem(document=doc_dish, freq_hz=doc_dish.meta.freq_hz),
        SolverOptions(backend="rwg_surface"),
    )
    ff_dish = compute_surface_far_field(
        doc_dish,
        sol_dish.currents,
        sol_dish.provenance,
        p_acc_w=sol_dish.diagnostics["p_acc_w"],
        freq_hz=doc_dish.meta.freq_hz,
        zenith_step_deg=10.0,
        azimuth_step_deg=15.0,
    )
    g_dish = gain_dbi(ff_dish.e_theta, ff_dish.e_phi, ff_dish.extras["p_acc_w"])
    gr_d, gl_d = _rhcp_lhcp_dbi(ff_dish)
    pk_d = int(np.nanargmax(g_dish))
    assert float(g_dish[pk_d]) > 13.0
    assert abs(float(ff_dish.zenith_deg[pk_d]) - 90.0) <= 10.0
    assert float(gr_d[pk_d] - gl_d[pk_d]) > 20.0

    # 5. Spacecraft GNSS POD Choke-Ring Patch: SWR < 1.4, zenith RHCP > 9 dBi
    doc_gnss = P.preset_document(P.find_preset("spacecraft_gnss_choke_ring"))
    sol_gnss = b_rwg.solve(
        SolveProblem(document=doc_gnss, freq_hz=doc_gnss.meta.freq_hz),
        SolverOptions(backend="rwg_surface"),
    )
    ff_gnss = compute_surface_far_field(
        doc_gnss,
        sol_gnss.currents,
        sol_gnss.provenance,
        p_acc_w=sol_gnss.diagnostics["p_acc_w"],
        freq_hz=doc_gnss.meta.freq_hz,
        zenith_step_deg=10.0,
        azimuth_step_deg=20.0,
    )
    gr_g, gl_g = _rhcp_lhcp_dbi(ff_gnss)
    assert swr_from_zin(sol_gnss.zin, doc_gnss.setup.zref_ohm) < 1.4
    assert float(np.nanmax(gr_g)) > 9.0
    assert float(np.nanmax(gr_g) - np.nanmax(gl_g)) > 10.0


def test_hex_aesa_electronic_steering_and_ka_sotm_limits():
    """Verify hexagonal AESA beam steering and Ka-Band SOTM AFB-02 limits."""
    b_rwg = get_backend("rwg_surface")

    # Compact 1-ring (7-el) Hex AESA steered to theta = +30 deg, phi = 0 deg
    doc_steer = build_surface(
        11.7e9,
        kind="hex_patch_aesa",
        params={"n_rings": 1.0, "steer_theta_deg": 30.0, "steer_phi_deg": 0.0},
    )
    sol_s = b_rwg.solve(
        SolveProblem(document=doc_steer, freq_hz=11.7e9),
        SolverOptions(backend="rwg_surface"),
    )
    ff_s = compute_surface_far_field(
        doc_steer,
        sol_s.currents,
        sol_s.provenance,
        p_acc_w=sol_s.diagnostics["p_acc_w"],
        freq_hz=11.7e9,
        zenith_step_deg=5.0,
        azimuth_step_deg=15.0,
    )
    g_s = gain_dbi(ff_s.e_theta, ff_s.e_phi, ff_s.extras["p_acc_w"])
    pk_s = int(np.nanargmax(g_s))
    assert 15.0 <= float(ff_s.zenith_deg[pk_s]) <= 45.0
    assert float(g_s[pk_s]) > 12.0

    # Ka-Band SOTM preset carries pre-configured AFB-02 Ka-band Rx limit rules
    doc_sotm = P.preset_document(P.find_preset("ka_sotm_array_tapered"))
    assert len(doc_sotm.setup.limits) == 3
    # Verify limits parse & evaluate cleanly at nominal design performance
    pt = {
        "freq_hz": 20.0e9,
        "zin_ohm": 58.0 + 28.0j,
        "swr": swr_from_zin(58.0 + 28.0j, 50.0),
        "max_gain_dbi": 20.0,
        "fb_db": 22.0,
    }
    rep = evaluate_limits(doc_sotm.setup.limits, [pt])
    assert rep.passed, rep.summary_text()


@pytest.mark.parametrize(
    "key",
    ("leo_ku_hex_aesa_19el", "stacked_satcom_patch_4x4", "spacecraft_leo_dra_37el"),
)
def test_large_array_presets_mesh_within_rwg_cap(key):
    from emfieldbench.formulation.rwg import DEFAULT_MAX_SURFACE_RWG_EDGES
    from emfieldbench.formulation.rwg_meshes import build_surface_mesh_from_spec

    doc = P.preset_document(P.find_preset(key))
    verts, tris, edges, feeds, meta = build_surface_mesh_from_spec(
        doc.primary_surface, doc.meta.freq_hz
    )
    assert len(verts) > 0 and len(tris) > 0
    assert 0 < len(edges) <= DEFAULT_MAX_SURFACE_RWG_EDGES
    assert len(feeds) >= 32  # multi-element dual-feed CP arrays
    assert len(meta["port_edge_groups"]) == len(feeds)


def test_3d_and_2d_sidelobe_prominence_excludes_twin_beams_and_omni_ripples():
    """Verify spherical and 1D topological prominence across dual-beam, omni,
    isoflux, and backlobe patterns (no twin-beam or main-lobe-shoulder SL1)."""
    pytest.importorskip("pyvista")
    from emfieldbench.ui.view3d import pattern_scene

    b_pws = get_backend("galerkin_pws")
    b_rwg = get_backend("rwg_surface")

    # 1. Dual-beam DBF 8-el (±25°): SL1 must be the true sidelobe (<= gmax - 4 dB),
    # never the symmetric twin main beam at -25° (-0.0 dB).
    doc_dbf = P.preset_document(P.find_preset("dbf_dual_beam_8el"))
    sol_dbf = b_pws.solve(
        SolveProblem(doc_dbf, doc_dbf.meta.freq_hz),
        SolverOptions(backend="galerkin_pws"),
    )
    m_dbf = discretize_document(doc_dbf, doc_dbf.meta.freq_hz)
    ds_dbf = compute_far_field(
        m_dbf,
        sol_dbf.effective_currents(),
        sol_dbf.provenance,
        zin=sol_dbf.zin,
        feed_segment=int(m_dbf.feeds[0].segment),
        zenith_step_deg=5.0,
        azimuth_step_deg=5.0,
    )
    g_dbf = gain_dbi(ds_dbf.e_theta, ds_dbf.e_phi, ds_dbf.extras["p_acc_w"])
    sc_dbf = pattern_scene(ds_dbf, g_dbf, db_floor=30.0)
    assert sc_dbf["sidelobes"], "expected genuine sidelobes on dbf_dual_beam_8el"
    assert sc_dbf["sidelobes"][0]["gain_dbi"] <= sc_dbf["gmax_dbi"] - 4.0

    # 2. Ground-plane vertical (omni ring): zero false azimuth-ripple sidelobes
    doc_gp = P.preset_document(P.find_preset("gp_40m"))
    sol_gp = b_pws.solve(
        SolveProblem(doc_gp, doc_gp.meta.freq_hz),
        SolverOptions(backend="galerkin_pws"),
    )
    m_gp = discretize_document(doc_gp, doc_gp.meta.freq_hz)
    ds_gp = compute_far_field(
        m_gp,
        sol_gp.effective_currents(),
        sol_gp.provenance,
        zin=sol_gp.zin,
        feed_segment=int(m_gp.feeds[0].segment),
        zenith_step_deg=5.0,
        azimuth_step_deg=5.0,
    )
    g_gp = gain_dbi(ds_gp.e_theta, ds_gp.e_phi, ds_gp.extras["p_acc_w"])
    sc_gp = pattern_scene(ds_gp, g_gp, db_floor=30.0)
    assert sc_gp["sidelobes"] == []

    # 3. Spacecraft S-Band Isoflux TT&C: batwing ring ripples must NOT be SL1
    doc_iso = P.preset_document(P.find_preset("spacecraft_sband_isoflux_ttc"))
    sol_iso = b_rwg.solve(
        SolveProblem(doc_iso, doc_iso.meta.freq_hz),
        SolverOptions(backend="rwg_surface"),
    )
    ds_iso = compute_surface_far_field(
        doc_iso,
        sol_iso.currents,
        sol_iso.provenance,
        p_acc_w=sol_iso.diagnostics["p_acc_w"],
        freq_hz=doc_iso.meta.freq_hz,
        zenith_step_deg=5.0,
        azimuth_step_deg=5.0,
    )
    g_iso = gain_dbi(ds_iso.e_theta, ds_iso.e_phi, ds_iso.extras["p_acc_w"])
    sc_iso = pattern_scene(ds_iso, g_iso, db_floor=30.0, pol="rhcp")
    for sl in sc_iso["sidelobes"]:
        assert sl["gain_dbi"] <= sc_iso["gmax_dbi"] - 10.0

    # 4. Synthetic steered dual-beam 3D pattern (mirrors 37-el DRA ±18° geometry):
    # twin main beam (+16.5 dBic at z=20, a=180) and shallow shoulder ripple must
    # NOT be reported as SL1; true sidelobe (-2.5 dBic at z=25, a=90) IS SL1.
    from emfieldbench.ui.view3d import _find_sidelobes

    u_az = np.arange(0.0, 360.0, 5.0)
    u_zen = np.arange(0.0, 185.0, 5.0)
    az_g, zen_g = np.meshgrid(u_az, u_zen, indexing="ij")
    th = np.deg2rad(zen_g)
    ph = np.deg2rad(az_g)
    dirs = np.stack(
        [np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], axis=-1
    )
    d_b1 = np.array([math.sin(math.radians(15.0)), 0.0, math.cos(math.radians(15.0))])
    d_b2 = np.array([-math.sin(math.radians(20.0)), 0.0, math.cos(math.radians(20.0))])
    d_sl = np.array([0.0, math.sin(math.radians(25.0)), math.cos(math.radians(25.0))])
    ang1 = np.rad2deg(np.arccos(np.clip(np.sum(dirs * d_b1, axis=-1), -1.0, 1.0)))
    ang2 = np.rad2deg(np.arccos(np.clip(np.sum(dirs * d_b2, axis=-1), -1.0, 1.0)))
    ang_sl = np.rad2deg(np.arccos(np.clip(np.sum(dirs * d_sl, axis=-1), -1.0, 1.0)))
    lin = (
        (10.0 ** (16.58 / 10.0)) * np.exp(-0.5 * (ang1 / 5.5) ** 2)
        + (10.0 ** (16.47 / 10.0)) * np.exp(-0.5 * (ang2 / 5.5) ** 2)
        + (10.0 ** (-2.5 / 10.0)) * np.exp(-0.5 * (ang_sl / 4.0) ** 2)
        + 1e-4
    )
    grid_g = 10.0 * np.log10(lin)
    valid = np.ones_like(grid_g, dtype=bool)
    pi, pj = 0, 3  # az=0°, zen=15°
    gmax = float(grid_g[pi, pj])
    sls = _find_sidelobes(
        grid_g,
        valid,
        dirs,
        dirs,
        u_az,
        u_zen,
        dirs[pi, pj],
        gmax - 30.0,
        peak_ij=(pi, pj),
        gmax=gmax,
    )
    assert len(sls) == 1
    assert sls[0]["gain_dbi"] == pytest.approx(-2.5, abs=0.5)
    assert sls[0]["azimuth_deg"] == pytest.approx(90.0, abs=5.0)

    # 5. 2D PatternPlot parity: twin main beam + broad shoulder ripple excluded,
    # true sidelobe kept.
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.ui.pattern_view import PatternPlot

    _app = QApplication.instance() or QApplication([])
    plot = PatternPlot()
    angs = np.arange(0.0, 360.0, 2.0)
    # Realistic dual-beam pattern: twin peaks (+16.58 / +16.48), null, and -2.5 dB SL at 90°
    p1 = (10.0 ** (16.58 / 10.0)) * np.exp(
        -0.5 * (((angs - 0.0 + 180) % 360 - 180) / 8.0) ** 2
    )
    p2 = (10.0 ** (16.48 / 10.0)) * np.exp(
        -0.5 * (((angs - 180.0 + 180) % 360 - 180) / 8.0) ** 2
    )
    psl = (10.0 ** (-2.5 / 10.0)) * np.exp(
        -0.5 * (((angs - 90.0 + 180) % 360 - 180) / 4.0) ** 2
    )
    g2d = 10.0 * np.log10(p1 + p2 + psl + 1e-4)
    plot.set_cut(angs, g2d, "dual-beam test")
    best_i, sl_idx = plot._find_special_indices(full_circle=True)
    assert best_i == 0
    assert len(sl_idx) == 1
    assert angs[sl_idx[0]] == pytest.approx(90.0, abs=2.0)


def test_gui_surface_pill_efficiency_clamp_dbic_unit_zenith_cut_and_ff_limits():
    """Verify UI polish fixes from Ka-band SOTM / 3D surface workbench audit:
    - Activity pill shows clean title & '3D RWG' (never '0 W' or 'builder-surface-').
    - Lossless PEC efficiency displays '100.0%' (never unphysical >100%) with P_rad/P_acc tooltip.
    - Gain KPI displays 'dBic' under RHCP/LHCP and 'dBi' under Total.
    - Zenith-pointing surface preset auto-switches 2D cut to Elevation (az=0°).
    - Gain/F/B limits auto-enable far-field sweep and evaluate to PASS.
    """
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        # 1. Surface preset before solve: clean pill with '3D RWG', no '0 W'
        win._load_preset_by_key("surface_patch_2450", force_auto=False)
        pill_txt = win.activity_lbl.text()
        assert "3D RWG" in pill_txt
        assert "0 W" not in pill_txt
        assert "builder-surface-" not in pill_txt

        # Attach a gain + F/B limit rule and run full analyze_all (fast 2.45 GHz patch)
        win.doc.setup.limits = [
            {"id": "patch_swr", "metric": "swr", "op": "<=", "threshold": 4.0},
            {"id": "patch_gain", "metric": "gain_dbi", "op": ">=", "threshold": 6.0},
            {"id": "patch_fb", "metric": "fb_db", "op": ">=", "threshold": 8.0},
        ]
        win.sw_points.setText("3")
        win.analyze_all(preserve_view=False)
        assert win.wait_for_work()
        app.processEvents()

        # 2. Limits auto-evaluated with far-field sweep -> PASS (not FAIL 2 violated!)
        assert "PASS" in win.limit_pill_lbl.text(), win.limit_pill_lbl.text()

        # 3. Zenith-pointing patch auto-selected Elevation cut (index 1)
        assert win.cut_combo.currentIndex() == 1

        # 4. Efficiency never reports >100% on lossless PEC, tooltip shows raw P_rad/P_acc
        assert win.eff_lbl.text().startswith("100.0%"), win.eff_lbl.text()
        assert "P_rad / P_acc" in win.eff_lbl.toolTip()

        # 5. Gain KPI reflects dBic under RHCP and dBi under Total
        win.set_polarization_mode("rhcp")
        app.processEvents()
        assert "dBic" in win.gain_lbl.text(), win.gain_lbl.text()
        win.set_polarization_mode("total")
        app.processEvents()
        assert "dBi" in win.gain_lbl.text() and "dBic" not in win.gain_lbl.text()
    finally:
        win.close()


def test_symmetric_patch_stations_exact_probe_pinning_and_sotm_subdiv4_convergence():
    """Regression guard: finer patch meshes (n_cells >= 4) must pin the exact
    feed_frac inset station instead of snapping to uniform linspace nodes (which
    previously shifted the probe from 0.25*L to 0.20*L at subdiv=4 and collapsed
    active R_in by ~30%), and sotm_phased_array exposes feed_offset_frac cleanly.
    """
    from emfieldbench.formulation.rwg_satcom import _symmetric_patch_stations

    # 1. Station geometry invariants across n_cells=2..6 and feed_frac=0.18..0.40
    counts = []
    for n_cells in (2, 3, 4, 5, 6):
        c0, _, _, _ = _symmetric_patch_stations(0.015, 0.0114, n_cells, feed_frac=0.25)
        counts.append(len(c0))
    assert counts == sorted(counts) and len(set(counts)) == len(counts), counts

    for n_cells in (3, 4, 5, 6):
        for frac in (0.18, 0.22, 0.25, 0.30, 0.36, 0.40):
            coords, f_idx, mid_lo, mid_hi = _symmetric_patch_stations(
                0.015, 0.0114, n_cells, feed_frac=frac
            )
            assert np.all(np.diff(coords) > 0.0)
            assert np.allclose(coords + coords[::-1], 2.0 * 0.015, atol=1e-15)
            assert coords[0] == pytest.approx(0.015 - 0.5 * 0.0114, abs=1e-15)
            assert coords[-1] == pytest.approx(0.015 + 0.5 * 0.0114, abs=1e-15)
            assert coords[mid_hi] - coords[mid_lo] == pytest.approx(
                0.10 * 0.0114, abs=1e-15
            )
            assert 1 <= f_idx < mid_lo
            assert coords[f_idx] == pytest.approx(
                0.015 - frac * 0.0114, abs=1e-15
            )
            # Mirrored probe station on odd-indexed elements also lands on +frac*L
            fx_mir = len(coords) - 1 - f_idx
            assert coords[fx_mir] == pytest.approx(
                0.015 + frac * 0.0114, abs=1e-15
            )

    # 2. Full-wave EM convergence (subdiv 3 -> 4) & monotonic feed_offset_frac tuning
    b_rwg = get_backend("rwg_surface")
    freq = 11.7e9
    base_params = {
        "nx": 2.0,
        "ny": 2.0,
        "patch_size_m": 0.0114,
        "height_m": 0.00085,
        "pitch_m": 0.0138,
        "taylor_sll_db": 28.0,
        "pol_sense": 1.0,
    }
    sol_s3 = b_rwg.solve(
        SolveProblem(
            build_surface(
                freq,
                kind="sotm_phased_array",
                params={**base_params, "mesh_subdiv": 3.0, "feed_offset_frac": 0.25},
            ),
            freq,
        ),
        SolverOptions(backend="rwg_surface"),
    )
    rs_s4 = []
    for f_off in (0.20, 0.25, 0.32):
        sol_f = b_rwg.solve(
            SolveProblem(
                build_surface(
                    freq,
                    kind="sotm_phased_array",
                    params={**base_params, "mesh_subdiv": 4.0, "feed_offset_frac": f_off},
                ),
                freq,
            ),
            SolverOptions(backend="rwg_surface"),
        )
        rs_s4.append(float(sol_f.zin.real))

    # At default 0.25, subdiv=4 must stay close to subdiv=3 (no 30% R_in collapse)
    assert rs_s4[1] > 0.78 * float(sol_s3.zin.real)
    # Increasing feed_offset_frac toward radiating edge raises active R_in monotonically
    assert rs_s4[0] < rs_s4[1] < rs_s4[2], rs_s4


def test_inset_subdiv2_consistency_and_converged_satcom_presets():
    """Verify subdiv=2 true-inset pinning (no edge-fed jump on subdiv 2->3->4)
    and that tuned Satcom presets stay well-matched & pass limits at refined meshes."""
    from dataclasses import replace

    from emfieldbench.formulation.rwg_satcom import _symmetric_patch_stations

    # 1. side=-1/+1 pins exact +-feed_frac*L even at n_cells=2
    for side, sign in ((-1, -1.0), (+1, +1.0)):
        for n_cells in (2, 3, 4, 5):
            coords, f_idx, mid_lo, mid_hi = _symmetric_patch_stations(
                0.015, 0.0114, n_cells, feed_frac=0.38, side=side
            )
            assert np.all(np.diff(coords) > 0.0)
            assert coords[mid_hi] - coords[mid_lo] == pytest.approx(
                0.10 * 0.0114, abs=1e-15
            )
            assert coords[f_idx] == pytest.approx(
                0.015 + sign * 0.38 * 0.0114, abs=1e-15
            )

    try:
        b_fast = get_backend("gpu_metal")
        bk_fast = "gpu_metal"
        if not b_fast.is_available():
            b_fast = get_backend("rwg_surface")
            bk_fast = "rwg_surface"
    except Exception:
        b_fast = get_backend("rwg_surface")
        bk_fast = "rwg_surface"

    # 2. Ka SOTM 6x6 passes all 3 built-in Ka-Rx limits (19.7-20.2 GHz) at subdiv=2
    #    (and at subdiv=3: full 3-pt band on GPU, center 20 GHz on CPU-only CI).
    base_sotm = P.preset_document(P.find_preset("ka_sotm_array_tapered"))
    sub_freqs = (
        (2.0, (19.7e9, 20.0e9, 20.2e9)),
        (3.0, (19.7e9, 20.0e9, 20.2e9) if bk_fast == "gpu_metal" else (20.0e9,)),
    )
    for sub, freqs_check in sub_freqs:
        ant = base_sotm.antennas[0]
        assert ant.surface is not None
        p = dict(ant.surface.params)
        p["mesh_subdiv"] = sub
        doc = replace(base_sotm, antennas=[replace(ant, surface=replace(ant.surface, params=p))])
        pts = []
        for f_hz in freqs_check:
            sol = b_fast.solve(SolveProblem(doc, f_hz), SolverOptions(backend=bk_fast))
            ff = compute_surface_far_field(
                doc,
                sol.currents,
                sol.provenance,
                p_acc_w=sol.diagnostics["p_acc_w"],
                freq_hz=f_hz,
                zenith_step_deg=15.0,
                azimuth_step_deg=30.0,
            )
            g = gain_dbi(ff.e_theta, ff.e_phi, ff.extras["p_acc_w"])
            g_zen = float(np.mean(g[np.isclose(ff.zenith_deg, 0.0)]))
            g_nad = float(np.mean(g[np.isclose(ff.zenith_deg, 180.0)]))
            pts.append(
                {
                    "freq_hz": f_hz,
                    "zin_ohm": sol.zin,
                    "swr": swr_from_zin(sol.zin, doc.setup.zref_ohm),
                    "max_gain_dbi": float(np.nanmax(g)),
                    "fb_db": g_zen - g_nad,
                }
            )
        rep = evaluate_limits(doc.setup.limits, pts)
        assert rep.passed, f"ka_sotm subdiv={sub}: {rep.summary_text()} pts={pts}"

    # 3. LEO Ku 19-El Hex AESA & Stacked 4x4 stay matched to 50 ohm at subdiv=2 & 3
    for key in ("leo_ku_hex_aesa_19el", "stacked_satcom_patch_4x4"):
        base = P.preset_document(P.find_preset(key))
        assert base.setup.zref_ohm == pytest.approx(50.0)
        for sub in (2.0, 3.0):
            ant = base.antennas[0]
            assert ant.surface is not None
            p = dict(ant.surface.params)
            p["mesh_subdiv"] = sub
            doc = replace(base, antennas=[replace(ant, surface=replace(ant.surface, params=p))])
            sol = b_fast.solve(SolveProblem(doc, doc.meta.freq_hz), SolverOptions(backend=bk_fast))
            swr = swr_from_zin(sol.zin, doc.setup.zref_ohm)
            assert swr < 1.75, f"{key} subdiv={sub}: Zin={sol.zin}, SWR={swr:.2f}"

