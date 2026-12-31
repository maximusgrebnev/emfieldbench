"""Physics, CLI replay, MIMO, and 3D RWG verification for the 8 new
Driven Arrays (+4) and Microstrip & Patch (+4) built-in presets.
"""
from __future__ import annotations

import math
import shlex

import numpy as np
import pytest

from emfieldbench import cli
from emfieldbench import presets as P
from emfieldbench.analysis.derived import gain_dbi, swr_from_zin
from emfieldbench.analysis.multiport import (
    check_passivity,
    check_reciprocity,
    compute_s_params,
)
from emfieldbench.discretization.segment import discretize_document
from emfieldbench.fields.farfield import (
    compute_far_field,
    compute_surface_far_field,
)
from emfieldbench.formulation.rwg import DEFAULT_MAX_SURFACE_RWG_EDGES
from emfieldbench.formulation.rwg_meshes import (
    SURFACE_DEFAULT_FREQ_MHZ,
    SURFACE_PARAM_SPECS,
    SURFACE_TEMPLATES,
    build_surface_mesh_from_spec,
    default_surface_params,
    validate_surface_params,
)
from emfieldbench.io.project import load_project
from emfieldbench.model.document import SURFACE_TEMPLATES as DOC_SURFACE_TEMPLATES
from emfieldbench.model.hashing import document_model_hash
from emfieldbench.solver import get_backend
from emfieldbench.solver.protocol import SolveProblem, SolverOptions

NEW_DRIVEN_KEYS: tuple[str, ...] = (
    "phased_verticals_2el_40m",
    "four_square_20m",
    "collinear_4el_uhf",
    "vivaldi_tsa_4el_uwb",
)

NEW_PATCH_KEYS: tuple[str, ...] = (
    "patch_eshaped_5800",
    "patch_truncated_cp_915",
    "patch_seq_rot_2x2_5800",
    "radar_series_patch_1x8_77g",
)

ALL_8_NEW_KEYS: tuple[str, ...] = NEW_DRIVEN_KEYS + NEW_PATCH_KEYS

NEW_SURFACE_TEMPLATES: tuple[str, ...] = (
    "vivaldi_tsa",
    "patch_eshaped",
    "patch_truncated_cp",
    "patch_seq_rot_array",
    "radar_series_patch",
)


def _rhcp_lhcp_ar_db(ff) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p_acc = float(ff.extras["p_acc_w"])
    e_r = (ff.e_theta + 1j * ff.e_phi) / math.sqrt(2.0)
    e_l = (ff.e_theta - 1j * ff.e_phi) / math.sqrt(2.0)
    scale = (4.0 * math.pi) / (2.0 * 376.730313668 * p_acc)
    g_r = 10.0 * np.log10(np.maximum(1e-30, (np.abs(e_r) ** 2) * scale))
    g_l = 10.0 * np.log10(np.maximum(1e-30, (np.abs(e_l) ** 2) * scale))
    ar_lin = (np.abs(e_r) + np.abs(e_l)) / np.maximum(
        1e-12, np.abs(np.abs(e_r) - np.abs(e_l))
    )
    ar_db = 20.0 * np.log10(np.maximum(1.0, ar_lin))
    return g_r, g_l, ar_db


def test_all_8_driven_and_patch_presets_registered_and_guard_clean():
    assert len(P.BUILTIN_PRESETS) == 113
    assert SURFACE_TEMPLATES == DOC_SURFACE_TEMPLATES
    assert len(SURFACE_TEMPLATES) == 25

    by_key = {e["key"]: e for e in P.BUILTIN_PRESETS}
    driven = [e for e in P.BUILTIN_PRESETS if e["group"] == "Driven Arrays"]
    patches = [e for e in P.BUILTIN_PRESETS if e["group"] == "Microstrip & Patch"]
    assert len(driven) == 9
    assert len(patches) == 12

    for key in NEW_DRIVEN_KEYS:
        assert key in by_key
        assert by_key[key]["group"] == "Driven Arrays"
    for key in NEW_PATCH_KEYS:
        assert key in by_key
        assert by_key[key]["group"] == "Microstrip & Patch"

    assert by_key["patch_truncated_cp_915"]["default_pol"] == "rhcp"
    assert by_key["patch_seq_rot_2x2_5800"]["default_pol"] == "rhcp"

    for key in ALL_8_NEW_KEYS:
        entry = by_key[key]
        doc = P.preset_document(entry)
        errs, _ = doc.audit()
        assert not errs, f"{key}: {errs}"
        ref = P.preset_reference_spec(key)
        assert ref is not None and ref["source"], f"missing ref spec for {key}"

    # All 5 new 3D surface templates validate, mesh cleanly, and have EN/RU i18n keys
    from emfieldbench.ui.i18n import CATALOG

    for tpl in NEW_SURFACE_TEMPLATES:
        assert tpl in SURFACE_TEMPLATES
        assert tpl in SURFACE_DEFAULT_FREQ_MHZ
        assert tpl in SURFACE_PARAM_SPECS
        f_hz = float(SURFACE_DEFAULT_FREQ_MHZ[tpl]) * 1e6
        params = default_surface_params(tpl, f_hz)
        assert validate_surface_params(tpl, params) == []
        for lang in ("en", "ru"):
            assert f"s3d_tpl_{tpl}" in CATALOG[lang], (lang, tpl)
            for spec_row in SURFACE_PARAM_SPECS[tpl]:
                assert spec_row[1] in CATALOG[lang], (lang, tpl, spec_row[1])


@pytest.mark.parametrize("key", ALL_8_NEW_KEYS)
def test_all_8_presets_cli_replay_exact_model_hash(key, tmp_path):
    entry = P.find_preset(key)
    assert entry is not None
    expected_hash = document_model_hash(P.preset_document(entry))

    out_path = tmp_path / f"{key}.afproj"
    tokens = shlex.split(entry["cli"])
    assert tokens[0] == "emfieldbench"
    args = [str(out_path) if tok == "OUT" else tok for tok in tokens[1:]]
    rc = cli.main(args)
    assert rc == 0, f"CLI replay failed for {key}: {entry['cli']}"

    replayed = load_project(out_path)
    assert document_model_hash(replayed) == expected_hash


def test_driven_wire_arrays_fullwave_physics_and_mimo():
    """Verify full-wave galerkin_pws patterns, F/B, and AFB-05 S-params on the
    3 new wire driven arrays (2-el phased verticals, 4-square, 4-el collinear)."""
    b_pws = get_backend("galerkin_pws")

    # 1. 2-El Phased Vertical Array · 40m (Cardioid)
    doc_2v = P.preset_document(P.find_preset("phased_verticals_2el_40m"))
    sol_2v = b_pws.solve(
        SolveProblem(document=doc_2v, freq_hz=doc_2v.meta.freq_hz),
        SolverOptions(backend="galerkin_pws"),
    )
    m_2v = discretize_document(doc_2v, doc_2v.meta.freq_hz)
    ff_2v = compute_far_field(
        m_2v,
        sol_2v.effective_currents(),
        sol_2v.provenance,
        zin=sol_2v.zin,
        feed_segment=int(m_2v.feeds[0].segment),
        zenith_step_deg=5.0,
        azimuth_step_deg=5.0,
    )
    g_2v = gain_dbi(ff_2v.e_theta, ff_2v.e_phi, ff_2v.extras["p_acc_w"])
    gmax_2v = float(np.nanmax(g_2v))
    horiz_2v = np.isclose(ff_2v.zenith_deg, 90.0)
    g_fwd = float(g_2v[horiz_2v & np.isclose(ff_2v.azimuth_deg, 0.0)][0])
    g_back = float(g_2v[horiz_2v & np.isclose(ff_2v.azimuth_deg, 180.0)][0])
    assert gmax_2v > 8.0
    assert (g_fwd - g_back) > 22.0
    sp_2v = compute_s_params(doc_2v, doc_2v.meta.freq_hz, backend_name="galerkin_pws")
    assert sp_2v.s_params.shape == (2, 2)
    assert check_reciprocity(sp_2v.s_params)[0]
    assert check_passivity(sp_2v.s_params)[0]
    s21_db = 20.0 * math.log10(max(1e-12, abs(sp_2v.s_params[1, 0])))
    assert -15.0 < s21_db < -5.0  # genuine strong λ/4 mutual coupling

    # 2. 4-Square Vertical Array · 20m (14.15 MHz)
    doc_4s = P.preset_document(P.find_preset("four_square_20m"))
    sol_4s = b_pws.solve(
        SolveProblem(document=doc_4s, freq_hz=doc_4s.meta.freq_hz),
        SolverOptions(backend="galerkin_pws"),
    )
    m_4s = discretize_document(doc_4s, doc_4s.meta.freq_hz)
    ff_4s = compute_far_field(
        m_4s,
        sol_4s.effective_currents(),
        sol_4s.provenance,
        zin=sol_4s.zin,
        feed_segment=int(m_4s.feeds[0].segment),
        zenith_step_deg=5.0,
        azimuth_step_deg=5.0,
    )
    g_4s = gain_dbi(ff_4s.e_theta, ff_4s.e_phi, ff_4s.extras["p_acc_w"])
    gmax_4s = float(np.nanmax(g_4s))
    horiz_4s = np.isclose(ff_4s.zenith_deg, 90.0)
    rear_sector = horiz_4s & (
        (ff_4s.azimuth_deg >= 120.0) & (ff_4s.azimuth_deg <= 240.0)
    )
    fb_4s_sector = float(
        g_4s[horiz_4s & np.isclose(ff_4s.azimuth_deg, 0.0)][0]
        - np.nanmax(g_4s[rear_sector])
    )
    assert gmax_4s > 10.2
    assert fb_4s_sector > 20.0
    sp_4s = compute_s_params(doc_4s, doc_4s.meta.freq_hz, backend_name="galerkin_pws")
    assert sp_4s.s_params.shape == (4, 4)
    assert check_reciprocity(sp_4s.s_params)[0]
    assert check_passivity(sp_4s.s_params)[0]
    # Classic 4-Square dump-load effect: rear port (Port 4) has negative real active Z
    assert sp_4s.active_z[3].real < 0.0

    # 3. Collinear Dipole Array · 4-El UHF (435 MHz)
    doc_col = P.preset_document(P.find_preset("collinear_4el_uhf"))
    sol_col = b_pws.solve(
        SolveProblem(document=doc_col, freq_hz=doc_col.meta.freq_hz),
        SolverOptions(backend="galerkin_pws"),
    )
    m_col = discretize_document(doc_col, doc_col.meta.freq_hz)
    ff_col = compute_far_field(
        m_col,
        sol_col.effective_currents(),
        sol_col.provenance,
        zin=sol_col.zin,
        feed_segment=int(m_col.feeds[0].segment),
        zenith_step_deg=2.0,
        azimuth_step_deg=10.0,
    )
    g_col = gain_dbi(ff_col.e_theta, ff_col.e_phi, ff_col.extras["p_acc_w"])
    horiz_col = np.isclose(ff_col.zenith_deg, 90.0)
    az_ripple = float(np.nanmax(g_col[horiz_col]) - np.nanmin(g_col[horiz_col]))
    assert float(np.nanmax(g_col)) > 7.5
    assert az_ripple < 0.2
    assert swr_from_zin(sol_col.zin, doc_col.setup.zref_ohm) < 1.9
    # Measure elevation HPBW at az = 0°
    az0_mask = np.isclose(ff_col.azimuth_deg, 0.0)
    z_col = ff_col.zenith_deg[az0_mask]
    g_el = g_col[az0_mask]
    above = z_col[g_el >= float(np.nanmax(g_el)) - 3.0]
    hpbw_el = float(np.max(above) - np.min(above))
    assert 12.0 <= hpbw_el <= 22.0


def test_vivaldi_tsa_and_eshaped_patch_wideband_rwg_physics():
    """Verify >2:1 UWB impedance match on Vivaldi TSA and >18% fractional BW
    on the twin-slot E-shaped patch using full-wave RWG MoM."""
    b_rwg = get_backend("rwg_surface")

    # 1. Vivaldi TSA 4-El UWB (6.0 GHz, Zref = 100 Ω)
    doc_viv = P.preset_document(P.find_preset("vivaldi_tsa_4el_uwb"))
    verts, tris, edges, feeds, _meta = build_surface_mesh_from_spec(
        doc_viv.primary_surface, doc_viv.meta.freq_hz
    )
    assert 0 < len(edges) <= DEFAULT_MAX_SURFACE_RWG_EDGES
    assert len(feeds) == 4

    for f_ghz in (3.5, 4.5, 6.0, 7.5, 9.0):
        sol = b_rwg.solve(
            SolveProblem(document=doc_viv, freq_hz=f_ghz * 1e9),
            SolverOptions(backend="rwg_surface"),
        )
        swr = swr_from_zin(sol.zin, doc_viv.setup.zref_ohm)
        assert swr < 2.2, f"Vivaldi TSA VSWR={swr:.2f} at {f_ghz} GHz"
        if f_ghz == 6.0:
            ff = compute_surface_far_field(
                doc_viv,
                sol.currents,
                sol.provenance,
                p_acc_w=sol.diagnostics["p_acc_w"],
                freq_hz=6.0e9,
                zenith_step_deg=10.0,
                azimuth_step_deg=15.0,
            )
            g = gain_dbi(ff.e_theta, ff.e_phi, ff.extras["p_acc_w"])
            pk = int(np.nanargmax(g))
            assert float(g[pk]) > 9.0
            # Forward beam aligned to az = 0° (+X) with positive end-fire F/B
            assert min(float(ff.azimuth_deg[pk]), 360.0 - float(ff.azimuth_deg[pk])) <= 15.0
            h90 = np.isclose(ff.zenith_deg, 90.0)
            g_az = g[h90]
            az_h = ff.azimuth_deg[h90]
            pk_az = float(az_h[int(np.nanargmax(g_az))])
            assert min(pk_az, 360.0 - pk_az) <= 15.0
            g_fwd = float(g_az[np.isclose(az_h, 0.0)][0])
            g_back = float(g_az[np.isclose(az_h, 180.0)][0])
            assert (g_fwd - g_back) > 6.0

    # 2. E-Shaped Wideband Patch · 5.8 GHz (>18% VSWR < 2.0 across 5.2–6.4 GHz)
    doc_ep = P.preset_document(P.find_preset("patch_eshaped_5800"))
    _, _, edges_ep, feeds_ep, _ = build_surface_mesh_from_spec(
        doc_ep.primary_surface, doc_ep.meta.freq_hz
    )
    assert 0 < len(edges_ep) <= DEFAULT_MAX_SURFACE_RWG_EDGES
    assert len(feeds_ep) == 1

    for f_ghz in (5.2, 5.5, 5.8, 6.1, 6.4):
        sol = b_rwg.solve(
            SolveProblem(document=doc_ep, freq_hz=f_ghz * 1e9),
            SolverOptions(backend="rwg_surface"),
        )
        swr = swr_from_zin(sol.zin, doc_ep.setup.zref_ohm)
        assert swr < 2.0, f"E-shaped patch VSWR={swr:.2f} at {f_ghz} GHz"
        if f_ghz == 5.8:
            ff = compute_surface_far_field(
                doc_ep,
                sol.currents,
                sol.provenance,
                p_acc_w=sol.diagnostics["p_acc_w"],
                freq_hz=5.8e9,
                zenith_step_deg=10.0,
                azimuth_step_deg=30.0,
            )
            g = gain_dbi(ff.e_theta, ff.e_phi, ff.extras["p_acc_w"])
            g_zen = float(np.mean(g[np.isclose(ff.zenith_deg, 0.0)]))
            g_nad = float(np.mean(g[np.isclose(ff.zenith_deg, 180.0)]))
            assert g_zen > 9.0
            assert (g_zen - g_nad) > 12.0


def test_cp_patches_and_77ghz_radar_series_patch_rwg_physics():
    """Verify RHCP purity on the truncated-corner & 2×2 sequential-rotation
    patches, and narrow low-SLL fan beam on the 77 GHz series-fed radar comb."""
    b_rwg = get_backend("rwg_surface")

    # 1. Truncated-Corner CP Patch · 915 MHz (single-feed RHCP)
    doc_cp = P.preset_document(P.find_preset("patch_truncated_cp_915"))
    sol_cp = b_rwg.solve(
        SolveProblem(document=doc_cp, freq_hz=doc_cp.meta.freq_hz),
        SolverOptions(backend="rwg_surface"),
    )
    assert swr_from_zin(sol_cp.zin, doc_cp.setup.zref_ohm) < 1.8
    ff_cp = compute_surface_far_field(
        doc_cp,
        sol_cp.currents,
        sol_cp.provenance,
        p_acc_w=sol_cp.diagnostics["p_acc_w"],
        freq_hz=doc_cp.meta.freq_hz,
        zenith_step_deg=10.0,
        azimuth_step_deg=30.0,
    )
    gr, gl, ar = _rhcp_lhcp_ar_db(ff_cp)
    z0 = np.isclose(ff_cp.zenith_deg, 0.0)
    assert float(np.mean(gr[z0])) > 8.5
    assert float(np.mean(ar[z0])) < 2.0
    assert float(np.mean(gr[z0] - gl[z0])) > 18.0

    # 2. 2×2 Sequential-Rotation CP Patch Array · 5.8 GHz (broadband AR < 1.2 dB)
    doc_sr = P.preset_document(P.find_preset("patch_seq_rot_2x2_5800"))
    _, _, edges_sr, feeds_sr, _ = build_surface_mesh_from_spec(
        doc_sr.primary_surface, doc_sr.meta.freq_hz
    )
    assert 0 < len(edges_sr) <= DEFAULT_MAX_SURFACE_RWG_EDGES
    assert len(feeds_sr) == 4

    for f_ghz in (5.6, 5.8, 6.0):
        sol_sr = b_rwg.solve(
            SolveProblem(document=doc_sr, freq_hz=f_ghz * 1e9),
            SolverOptions(backend="rwg_surface"),
        )
        ff_sr = compute_surface_far_field(
            doc_sr,
            sol_sr.currents,
            sol_sr.provenance,
            p_acc_w=sol_sr.diagnostics["p_acc_w"],
            freq_hz=f_ghz * 1e9,
            zenith_step_deg=15.0,
            azimuth_step_deg=45.0,
        )
        gr_s, _gl_s, ar_s = _rhcp_lhcp_ar_db(ff_sr)
        z0_s = np.isclose(ff_sr.zenith_deg, 0.0)
        ar_z0 = float(np.mean(ar_s[z0_s]))
        assert ar_z0 < 1.2, f"AR={ar_z0:.2f} at {f_ghz} GHz"
        if f_ghz == 5.8:
            assert swr_from_zin(sol_sr.zin, doc_sr.setup.zref_ohm) < 1.5
            assert float(np.mean(gr_s[z0_s])) > 13.0
            g_back = float(np.mean(gr_s[np.isclose(ff_sr.zenith_deg, 180.0)]))
            assert (float(np.mean(gr_s[z0_s])) - g_back) > 20.0

    # 3. 77 GHz Automotive Radar Series-Fed Patch Array (1×8)
    doc_rad = P.preset_document(P.find_preset("radar_series_patch_1x8_77g"))
    _, _, edges_rad, feeds_rad, _ = build_surface_mesh_from_spec(
        doc_rad.primary_surface, doc_rad.meta.freq_hz
    )
    assert 0 < len(edges_rad) <= DEFAULT_MAX_SURFACE_RWG_EDGES
    assert len(feeds_rad) == 1

    sol_rad = b_rwg.solve(
        SolveProblem(document=doc_rad, freq_hz=doc_rad.meta.freq_hz),
        SolverOptions(backend="rwg_surface"),
    )
    assert swr_from_zin(sol_rad.zin, doc_rad.setup.zref_ohm) < 1.6
    ff_rad = compute_surface_far_field(
        doc_rad,
        sol_rad.currents,
        sol_rad.provenance,
        p_acc_w=sol_rad.diagnostics["p_acc_w"],
        freq_hz=doc_rad.meta.freq_hz,
        zenith_step_deg=1.0,
        azimuth_step_deg=90.0,
    )
    g_rad = gain_dbi(ff_rad.e_theta, ff_rad.e_phi, ff_rad.extras["p_acc_w"])
    # E-plane cut along X (az=0° and az=180°)
    m0 = np.isclose(ff_rad.azimuth_deg, 0.0) & (ff_rad.zenith_deg <= 90.0)
    m180 = (
        np.isclose(ff_rad.azimuth_deg, 180.0)
        & (ff_rad.zenith_deg > 0.0)
        & (ff_rad.zenith_deg <= 90.0)
    )
    th_cut = np.concatenate([-ff_rad.zenith_deg[m180][::-1], ff_rad.zenith_deg[m0]])
    g_cut = np.concatenate([g_rad[m180][::-1], g_rad[m0]])
    pk_i = int(np.nanargmax(g_cut))
    gmax_rad = float(g_cut[pk_i])
    assert gmax_rad > 14.0
    assert abs(float(th_cut[pk_i])) <= 5.0
    above = th_cut[(g_cut >= gmax_rad - 3.0) & (np.abs(th_cut) <= 20.0)]
    hpbw = float(np.max(above) - np.min(above))
    assert 8.0 <= hpbw <= 15.0
    # First sidelobe local maxima (10° <= |theta| <= 65°) must sit below -18 dB
    sl_peaks = [
        float(g_cut[i] - gmax_rad)
        for i in range(1, len(g_cut) - 1)
        if 10.0 <= abs(float(th_cut[i])) <= 65.0
        and g_cut[i] > g_cut[i - 1]
        and g_cut[i] > g_cut[i + 1]
    ]
    assert sl_peaks, "expected E-plane sidelobe local maxima on 1x8 radar array"
    assert max(sl_peaks) <= -18.0, f"Radar first sidelobe {max(sl_peaks):.1f} dB > -18 dB"


def test_patch_mesh_refinement_probe_conformity_regression():
    """Regression guard: refining patch_truncated_cp (n_patch=5 -> 7) must never
    split the vertical probe foot into a non-conforming T-junction or stair-step
    corner chamfers, and refining surface_patch_2450 keeps probe X_L stable."""
    from dataclasses import replace

    b_rwg = get_backend("rwg_surface")

    # 1. patch_truncated_cp_915 stays matched & RHCP at both n_patch=5 and n_patch=7
    base_cp = P.preset_document(P.find_preset("patch_truncated_cp_915"))
    for n_p in (5.0, 7.0):
        ant = base_cp.antennas[0]
        assert ant.surface is not None
        p = dict(ant.surface.params)
        p["n_patch"] = n_p
        doc = replace(base_cp, antennas=[replace(ant, surface=replace(ant.surface, params=p))])
        sol = b_rwg.solve(SolveProblem(doc, doc.meta.freq_hz), SolverOptions(backend="rwg_surface"))
        swr = swr_from_zin(sol.zin, doc.setup.zref_ohm)
        assert swr < 1.8, f"patch_truncated_cp n_patch={n_p}: Zin={sol.zin}, SWR={swr:.2f}"
        ff = compute_surface_far_field(
            doc,
            sol.currents,
            sol.provenance,
            p_acc_w=sol.diagnostics["p_acc_w"],
            freq_hz=doc.meta.freq_hz,
            zenith_step_deg=15.0,
            azimuth_step_deg=45.0,
        )
        gr, gl, ar = _rhcp_lhcp_ar_db(ff)
        z0 = np.isclose(ff.zenith_deg, 0.0)
        assert float(np.mean(gr[z0])) > 8.5
        assert float(np.mean(ar[z0])) < 2.0
        assert float(np.mean(gr[z0] - gl[z0])) > 18.0

    # 2. surface_patch_2450 stays matched across nx=ny=8 and nx=ny=12
    base_pg = P.preset_document(P.find_preset("surface_patch_2450"))
    for n_xy in (8.0, 12.0):
        ant = base_pg.antennas[0]
        assert ant.surface is not None
        p = dict(ant.surface.params)
        p["nx_patch"] = n_xy
        p["ny_patch"] = n_xy
        doc = replace(base_pg, antennas=[replace(ant, surface=replace(ant.surface, params=p))])
        sol = b_rwg.solve(SolveProblem(doc, doc.meta.freq_hz), SolverOptions(backend="rwg_surface"))
        swr = swr_from_zin(sol.zin, doc.setup.zref_ohm)
        assert swr < 1.4, f"surface_patch_2450 n={n_xy}: Zin={sol.zin}, SWR={swr:.2f}"

