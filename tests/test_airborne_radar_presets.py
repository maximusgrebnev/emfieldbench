"""Verification suite for the 6 Airborne & Radar Phased Array 3D RWG presets
and draggable table column dividers across EMFieldBench UI tables.

Covers:
1. Catalog registration (96 presets, 20 surface templates), strict bare
   engineering groups, reference cards, EN/RU i18n completeness, headless core.
2. Deterministic rebuild, CLI ``presets build`` exact hash replay, port basis
   identity ``||B @ w_nom - rhs|| < 1e-13``, and CAD structural layer analysis.
3. Full-wave RWG physics gates for all 6 presets (Taylor SLL suppression,
   60° wide-angle scan & active scan Z drift, conformal curvature gain recovery,
   monopulse Σ/Δ_az/Δ_el >30 dB boresight nulls, 6–18 GHz dual-pol egg-crate
   Vivaldi, and 8-element LCMV >40 dB spatial null + Multi-Port S-parameters).
4. Draggable interactive header dividers across app tables (``surf_ports_table``,
   ``wire_table``, ``src_table``, ``ld_table``, ``sweep_table``, ``active_table``,
   ``limits_dialog``, ``compare_dialog``).
"""
from __future__ import annotations

import math
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import lu_factor, lu_solve

from emfieldbench import cli
from emfieldbench import presets as P
from emfieldbench.analysis.multiport import (
    check_passivity,
    check_reciprocity,
    compute_s_params,
)
from emfieldbench.constants import ETA0
from emfieldbench.formulation.rwg import (
    DEFAULT_MAX_SURFACE_RWG_EDGES,
    assemble_rwg_impedance,
    extract_surface_ports,
    rwg_far_field,
    rwg_port_impedance,
    rwg_triangle_currents,
    surface_port_basis_matrix,
)
from emfieldbench.formulation.rwg_airborne import (
    build_adaptive_null_array,
    build_conformal_cyl_patch,
    build_vivaldi_eggcrate,
    circular_taylor_weights,
    lcmv_null_weights,
)
from emfieldbench.formulation.rwg_meshes import (
    SURFACE_DEFAULT_FREQ_MHZ,
    SURFACE_PARAM_SPECS,
    SURFACE_TEMPLATES,
    build_surface_mesh_from_spec,
)
from emfieldbench.formulation.rwg_satcom import build_hex_patch_aesa
from emfieldbench.formulation.surface_layers import analyze_surface_topology
from emfieldbench.io.project import load_project
from emfieldbench.model.document import AntennaDocument
from emfieldbench.model.hashing import document_model_hash
from emfieldbench.preset_references import PRESET_REFERENCE_SPECS
from emfieldbench.ui.i18n import CATALOG

AIRBORNE_RADAR_KEYS: dict[str, str] = {
    "airborne_wx_radar_xband": "Phased Arrays",
    "airborne_fuselage_satcom_ku": "Phased Arrays",
    "uav_conformal_cyl_patch_5800": "Microstrip & Patch",
    "radar_monopulse_xband_aesa": "Phased Arrays",
    "vivaldi_eggcrate_dualpol_uwb": "Driven Arrays",
    "adaptive_null_steering_array": "Phased Arrays",
}

NEW_SURFACE_TEMPLATES = (
    "conformal_cyl_patch",
    "vivaldi_eggcrate",
    "adaptive_null_array",
)


def _solve_cut(
    verts: np.ndarray,
    tris: np.ndarray,
    edges,
    feeds,
    meta: dict,
    freq_hz: float,
    *,
    zref: float = 50.0,
    plane: str = "xz",
    z_lu=None,
) -> dict:
    rhs = np.zeros(len(edges), dtype=np.complex128)
    for ei, v in feeds:
        rhs[ei] += v * edges[ei].length
    if z_lu is None:
        z_mat, _ = assemble_rwg_impedance(verts, tris, edges, freq_hz)
        z_lu = lu_factor(z_mat)
    i_edge = lu_solve(z_lu, rhs)
    zin, p_acc, z_ports, _ = rwg_port_impedance(edges, feeds, i_edge, rhs, meta=meta)
    gamma = abs((zin - zref) / (zin + zref))
    swr = (1.0 + gamma) / max(1.0 - gamma, 1e-15) if gamma < 1.0 else math.inf

    cents, areas, j_tri = rwg_triangle_currents(verts, tris, edges, i_edge)
    thetas = np.linspace(-90.0, 90.0, 361)  # 0.5 deg grid
    zen_deg = np.abs(thetas)
    az_deg = (
        np.where(thetas >= 0.0, 0.0, 180.0)
        if plane == "xz"
        else np.where(thetas >= 0.0, 90.0, 270.0)
    )
    eth, eph, _ = rwg_far_field(cents, areas, j_tri, freq_hz, zen_deg, az_deg)
    pin = max(float(p_acc), 1e-30)
    g_tot = 4.0 * math.pi * (np.abs(eth) ** 2 + np.abs(eph) ** 2) / (2.0 * ETA0 * pin)
    e_rhcp = (eth + 1j * eph) / math.sqrt(2.0)
    e_lhcp = (eth - 1j * eph) / math.sqrt(2.0)
    g_rhcp = 4.0 * math.pi * (np.abs(e_rhcp) ** 2) / (2.0 * ETA0 * pin)
    g_lhcp = 4.0 * math.pi * (np.abs(e_lhcp) ** 2) / (2.0 * ETA0 * pin)
    g_db = 10.0 * np.log10(np.maximum(g_tot, 1e-14))
    g_rhcp_db = 10.0 * np.log10(np.maximum(g_rhcp, 1e-14))
    g_lhcp_db = 10.0 * np.log10(np.maximum(g_lhcp, 1e-14))

    # Back-hemisphere gain at nadir (theta = 180 deg) for F/B
    eth_b, eph_b, _ = rwg_far_field(
        cents, areas, j_tri, freq_hz, np.array([180.0]), np.array([0.0])
    )
    g_back_db = float(
        10.0
        * np.log10(
            max(
                4.0
                * math.pi
                * (float(abs(eth_b[0]) ** 2) + float(abs(eph_b[0]) ** 2))
                / (2.0 * ETA0 * pin),
                1e-14,
            )
        )
    )

    pk_i = int(np.argmax(g_db))
    l_n = pk_i
    while l_n > 1 and g_db[l_n - 1] <= g_db[l_n]:
        l_n -= 1
    r_n = pk_i
    while r_n < len(g_db) - 2 and g_db[r_n + 1] <= g_db[r_n]:
        r_n += 1
    mask = np.ones(len(g_db), dtype=bool)
    mask[l_n : r_n + 1] = False
    sll = float(np.max(g_db[mask]) - g_db[pk_i]) if np.any(mask) else -99.0

    return {
        "zin": zin,
        "swr": float(swr),
        "z_ports": z_ports,
        "g_pk": float(g_db[pk_i]),
        "th_pk": float(thetas[pk_i]),
        "g_0": float(g_db[180]),
        "g_rhcp_pk": float(g_rhcp_db[pk_i]),
        "xpol_pk_db": float(g_rhcp_db[pk_i] - g_lhcp_db[pk_i]),
        "fb_db": float(g_db[180] - g_back_db),
        "sll_db": sll,
        "thetas": thetas,
        "g_db": g_db,
        "z_lu": z_lu,
    }


# ---------------------------------------------------------------------------
# 1. Catalog, Governance, Reference Cards, i18n & Headless Core
# ---------------------------------------------------------------------------


def test_catalog_groups_refs_and_i18n():
    assert len(P.BUILTIN_PRESETS) == 113
    assert len(SURFACE_TEMPLATES) == 25
    by_key = {e["key"]: e for e in P.BUILTIN_PRESETS}
    for key, expected_grp in AIRBORNE_RADAR_KEYS.items():
        assert key in by_key, f"Missing preset {key}"
        assert by_key[key]["group"] == expected_grp
        assert expected_grp in P.PRESET_GROUPS
        assert key in PRESET_REFERENCE_SPECS, f"Missing reference card for {key}"

    for tpl in NEW_SURFACE_TEMPLATES:
        assert tpl in SURFACE_TEMPLATES
        assert tpl in SURFACE_DEFAULT_FREQ_MHZ
        assert tpl in SURFACE_PARAM_SPECS
        tpl_i18n = f"s3d_tpl_{tpl}"
        assert tpl_i18n in CATALOG["en"] and tpl_i18n in CATALOG["ru"]
        for _pkey, lbl_key, *_rest in SURFACE_PARAM_SPECS[tpl]:
            assert lbl_key in CATALOG["en"], f"Missing EN key {lbl_key}"
            assert lbl_key in CATALOG["ru"], f"Missing RU key {lbl_key}"

    # Verify new hex_patch_aesa params also exist in EN & RU
    for _pkey, lbl_key, *_rest in SURFACE_PARAM_SPECS["hex_patch_aesa"]:
        assert lbl_key in CATALOG["en"], f"Missing EN key {lbl_key}"
        assert lbl_key in CATALOG["ru"], f"Missing RU key {lbl_key}"


def test_headless_core_imports_zero_gui():
    code = (
        "import sys; "
        "import emfieldbench.formulation.rwg_airborne, "
        "emfieldbench.formulation.rwg_satcom, "
        "emfieldbench.formulation.rwg_meshes; "
        "bad = [m for m in sys.modules if any(k in m.lower() "
        "for k in ('pyside6', 'pyqt', 'pyvista', 'vtk', 'matplotlib'))]; "
        "assert not bad, f'GUI leak: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_analytic_weights_contracts():
    # Circular Taylor monotonic radial roll-off
    radii = np.linspace(0.0, 1.0, 8)
    w_t = circular_taylor_weights(radii, 1.05, sll_db=32.0, n_bar=5)
    assert w_t[0] == pytest.approx(1.0, abs=1e-9)
    assert w_t[-1] < 0.45 and np.all(w_t > 0.0)

    # LCMV weights place a deep array-factor null at null_theta_deg while holding steer=0
    pos = np.array([[(k - 3.5) * 0.068, 0.0, 0.005] for k in range(8)])
    w_l = lcmv_null_weights(pos, 2.45e9, steer_theta_deg=0.0, null_theta_deg=28.0)
    k0 = 2.0 * math.pi * 2.45e9 / 299792458.0
    af0 = abs(np.sum(w_l))
    af_null = abs(np.sum(w_l * np.exp(1j * k0 * pos[:, 0] * math.sin(math.radians(28.0)))))
    assert 20.0 * math.log10(max(af_null / af0, 1e-12)) < -80.0


# ---------------------------------------------------------------------------
# 2. Deterministic Rebuild, CLI Parity, Port Basis & Structural Layers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key", list(AIRBORNE_RADAR_KEYS))
def test_preset_rebuild_cli_port_matrix_and_layers(key: str, tmp_path: Path):
    entry = P.find_preset(key)
    assert entry is not None
    doc = P.preset_document(entry)
    doc2 = AntennaDocument.from_dict(doc.to_dict())
    assert document_model_hash(doc) == document_model_hash(doc2)
    assert doc.primary_surface is not None

    # CLI parity: entry["cli"] replays cleanly through emfieldbench CLI
    out_file = tmp_path / f"{key}.afproj"
    tokens = shlex.split(entry["cli"])
    assert tokens[0] == "emfieldbench"
    args = [str(out_file) if tok == "OUT" else tok for tok in tokens[1:]]
    rc = cli.main(args)
    assert rc == 0, f"CLI replay failed for {key}: {entry['cli']}"
    assert out_file.exists()
    cli_doc = load_project(out_file)
    assert document_model_hash(cli_doc) == document_model_hash(doc)

    # Mesh size, watertightness, exact port basis B @ w_nom == rhs_total, and layers
    verts, tris, edges, feeds, meta = build_surface_mesh_from_spec(
        doc.primary_surface, doc.meta.freq_hz
    )
    assert 0 < len(edges) <= DEFAULT_MAX_SURFACE_RWG_EDGES
    ports = extract_surface_ports(
        verts, tris, edges, feeds, meta=meta, zref_ohm=doc.setup.zref_ohm
    )
    assert len(ports) >= 4
    b_mat, w_nom = surface_port_basis_matrix(len(edges), ports)
    rhs = np.zeros(len(edges), dtype=np.complex128)
    for ei, v in feeds:
        rhs[ei] += v * edges[ei].length
    assert float(np.linalg.norm(b_mat @ w_nom - rhs)) < 1.0e-12

    topo = analyze_surface_topology(verts, tris, edges, feeds)
    assert len(topo.layers) >= 2
    assert len(topo.feed_points) == len(feeds)


# ---------------------------------------------------------------------------
# 3. Full-Wave RWG Physics Gates (All 6 Architectures)
# ---------------------------------------------------------------------------


def test_airborne_wx_radar_xband_physics():
    entry = P.find_preset("airborne_wx_radar_xband")
    doc = P.preset_document(entry)
    freq_hz = doc.meta.freq_hz
    surf = doc.primary_surface
    assert surf is not None
    v, t, e, f_t, m_t = build_surface_mesh_from_spec(surf, freq_hz)
    res_t = _solve_cut(v, t, e, f_t, m_t, freq_hz)

    # Compare against uniform illumination (taylor_sll_db = 0) on the same mesh
    p_unif = dict(surf.params)
    _, _, _, f_u, m_u = build_hex_patch_aesa(
        freq_hz,
        n_rings=int(round(p_unif["n_rings"])),
        pitch_m=p_unif["pitch_m"],
        patch_size_m=p_unif["patch_size_m"],
        height_m=p_unif["height_m"],
        feed_offset_frac=p_unif["feed_offset_frac"],
        pol_sense=int(round(p_unif["pol_sense"])),
        taylor_sll_db=0.0,
        mesh_subdiv=int(round(p_unif["mesh_subdiv"])),
    )
    res_u = _solve_cut(v, t, e, f_u, m_u, freq_hz, z_lu=res_t["z_lu"])

    assert res_t["swr"] < 2.2
    assert res_t["g_pk"] > 18.5
    assert res_t["g_rhcp_pk"] > 18.0
    assert res_t["xpol_pk_db"] > 10.0
    assert abs(res_t["th_pk"]) <= 1.0
    # Circular Taylor -32 dB suppresses sidelobes substantially vs uniform
    assert res_t["sll_db"] < -23.0
    assert res_t["sll_db"] < res_u["sll_db"] - 6.0


def test_airborne_fuselage_satcom_ku_60deg_scan():
    entry = P.find_preset("airborne_fuselage_satcom_ku")
    doc = P.preset_document(entry)
    freq_hz = doc.meta.freq_hz
    surf = doc.primary_surface
    assert surf is not None
    v, t, e, f60, m60 = build_surface_mesh_from_spec(surf, freq_hz)
    r60 = _solve_cut(v, t, e, f60, m60, freq_hz)

    p0 = dict(surf.params)
    _, _, _, f0, m0 = build_hex_patch_aesa(
        freq_hz,
        n_rings=int(round(p0["n_rings"])),
        pitch_m=p0["pitch_m"],
        patch_size_m=p0["patch_size_m"],
        height_m=p0["height_m"],
        feed_offset_frac=p0["feed_offset_frac"],
        steer_theta_deg=0.0,
        pol_sense=int(round(p0["pol_sense"])),
        taylor_sll_db=p0["taylor_sll_db"],
        taylor_nbar=int(round(p0["taylor_nbar"])),
        chassis_depth_m=p0["chassis_depth_m"],
        mesh_subdiv=int(round(p0["mesh_subdiv"])),
    )
    r0 = _solve_cut(v, t, e, f0, m0, freq_hz, z_lu=r60["z_lu"])

    assert r0["swr"] < 2.2
    assert r0["g_pk"] > 19.0
    # Scanned 60 deg beam: wide-angle peak >= +45 deg, no grating lobe in -90..0 deg
    assert r60["th_pk"] >= 45.0
    assert r60["g_pk"] > 16.5
    assert 0.8 < (r0["g_pk"] - r60["g_pk"]) < 4.5
    neg_mask = r60["thetas"] < -15.0
    assert float(np.max(r60["g_db"][neg_mask])) < r60["g_pk"] - 10.0
    # Active scan impedance drifts measurably at 60 deg scan
    assert abs(r60["zin"] - r0["zin"]) > 40.0


def test_uav_conformal_cyl_patch_physics_and_multiport():
    entry = P.find_preset("uav_conformal_cyl_patch_5800")
    doc = P.preset_document(entry)
    freq_hz = doc.meta.freq_hz
    surf = doc.primary_surface
    assert surf is not None
    v, t, e, f1, m1 = build_surface_mesh_from_spec(surf, freq_hz)
    # Non-planar curved cylindrical shell spans > 10 mm in Z
    assert float(np.ptp(v[:, 2])) > 0.010

    r1 = _solve_cut(v, t, e, f1, m1, freq_hz)
    p = surf.params
    _, _, _, f0, m0 = build_conformal_cyl_patch(
        freq_hz,
        n_elements=int(round(p["n_elements"])),
        cyl_radius_m=p["cyl_radius_m"],
        angular_pitch_deg=p["angular_pitch_deg"],
        patch_arc_m=p["patch_arc_m"],
        patch_w_m=p["patch_w_m"],
        height_m=p["height_m"],
        phase_comp=0,
        mesh_subdiv=int(round(p["mesh_subdiv"])),
    )
    r0 = _solve_cut(v, t, e, f0, m0, freq_hz, z_lu=r1["z_lu"])

    assert r1["swr"] < 1.5
    assert r1["g_0"] > 12.5
    assert abs(r1["th_pk"]) <= 1.0
    # Curvature path-length phase compensation recovers > +3.5 dB broadside gain
    assert (r1["g_0"] - r0["g_0"]) > 3.5

    # Full 4-port Multi-Port S-matrix reciprocity & passivity (AFB-05)
    mp = compute_s_params(doc, freq_hz, backend_name="rwg_surface")
    assert mp.s_params.shape == (4, 4)
    assert check_reciprocity(mp.s_params)[0]
    assert check_passivity(mp.s_params)[0]


def test_radar_monopulse_xband_sum_and_difference_nulls():
    entry = P.find_preset("radar_monopulse_xband_aesa")
    doc = P.preset_document(entry)
    freq_hz = doc.meta.freq_hz
    surf = doc.primary_surface
    assert surf is not None
    v, t, e, fs, ms = build_surface_mesh_from_spec(surf, freq_hz)
    rs = _solve_cut(v, t, e, fs, ms, freq_hz)

    p = surf.params
    _, _, _, fa, ma = build_hex_patch_aesa(
        freq_hz,
        n_rings=int(round(p["n_rings"])),
        pitch_m=p["pitch_m"],
        patch_size_m=p["patch_size_m"],
        height_m=p["height_m"],
        feed_offset_frac=p["feed_offset_frac"],
        pol_sense=0,
        taylor_sll_db=p["taylor_sll_db"],
        taylor_nbar=int(round(p["taylor_nbar"])),
        monopulse_mode=1,
        mesh_subdiv=int(round(p["mesh_subdiv"])),
    )
    ra = _solve_cut(v, t, e, fa, ma, freq_hz, plane="xz", z_lu=rs["z_lu"])

    _, _, _, fe, me = build_hex_patch_aesa(
        freq_hz,
        n_rings=int(round(p["n_rings"])),
        pitch_m=p["pitch_m"],
        patch_size_m=p["patch_size_m"],
        height_m=p["height_m"],
        feed_offset_frac=p["feed_offset_frac"],
        pol_sense=0,
        taylor_sll_db=p["taylor_sll_db"],
        taylor_nbar=int(round(p["taylor_nbar"])),
        monopulse_mode=2,
        mesh_subdiv=int(round(p["mesh_subdiv"])),
    )
    re_ = _solve_cut(v, t, e, fe, me, freq_hz, plane="yz", z_lu=rs["z_lu"])

    assert rs["swr"] < 1.8
    assert rs["g_pk"] > 18.5
    assert rs["sll_db"] < -25.0
    # Difference modes produce > 30 dB boresight nulls with flanking twin peaks
    assert (ra["g_pk"] - ra["g_0"]) > 30.0
    assert abs(ra["th_pk"]) >= 10.0
    assert (re_["g_pk"] - re_["g_0"]) > 30.0
    assert abs(re_["th_pk"]) >= 10.0


def test_vivaldi_eggcrate_dualpol_uwb_physics():
    entry = P.find_preset("vivaldi_eggcrate_dualpol_uwb")
    doc = P.preset_document(entry)
    freq_hz = doc.meta.freq_hz
    surf = doc.primary_surface
    assert surf is not None
    v, t, e, f, m = build_surface_mesh_from_spec(surf, freq_hz)
    r6 = _solve_cut(v, t, e, f, m, 6.0e9, zref=100.0)
    r12 = _solve_cut(v, t, e, f, m, 12.0e9, zref=100.0)
    r18 = _solve_cut(v, t, e, f, m, 18.0e9, zref=100.0)

    assert r12["swr"] < 2.2
    assert r12["xpol_pk_db"] > 20.0
    # Monotonic forward aperture gain scaling across full 3:1 band (6–18 GHz)
    assert r18["g_pk"] > r12["g_pk"] > r6["g_pk"] > 8.0
    assert r6["fb_db"] > 10.0 and r12["fb_db"] > 12.0 and r18["fb_db"] > 12.0

    # Verify orthogonal linear polarization switching (0=V vs 1=H)
    _, _, _, fv, _mv = build_vivaldi_eggcrate(12.0e9, pol_mode=0)
    _, _, _, fh, _mh = build_vivaldi_eggcrate(12.0e9, pol_mode=1)
    assert len(fv) == 12 and len(fh) == 12
    assert {ei for ei, _ in fv}.isdisjoint({ei for ei, _ in fh})


def test_adaptive_null_steering_array_physics_and_multiport():
    entry = P.find_preset("adaptive_null_steering_array")
    doc = P.preset_document(entry)
    freq_hz = doc.meta.freq_hz
    surf = doc.primary_surface
    assert surf is not None
    v, t, e, f1, m1 = build_surface_mesh_from_spec(surf, freq_hz)
    r1 = _solve_cut(v, t, e, f1, m1, freq_hz)

    p = surf.params
    _, _, _, f0, m0 = build_adaptive_null_array(
        freq_hz,
        n_elements=int(round(p["n_elements"])),
        pitch_m=p["pitch_m"],
        patch_l_m=p["patch_l_m"],
        patch_w_m=p["patch_w_m"],
        height_m=p["height_m"],
        steer_theta_deg=0.0,
        null_theta_deg=28.0,
        null_enable=0,
        mesh_subdiv=int(round(p["mesh_subdiv"])),
    )
    r0 = _solve_cut(v, t, e, f0, m0, freq_hz, z_lu=r1["z_lu"])

    assert r1["swr"] < 1.6
    assert r1["g_0"] > 15.0
    assert (r0["g_0"] - r1["g_0"]) < 0.8
    idx_28 = int(np.argmin(np.abs(r1["thetas"] - 28.0)))
    null_depth_28 = r1["g_0"] - float(r1["g_db"][idx_28])
    assert null_depth_28 > 40.0

    # Full 8-port Multi-Port S-matrix reciprocity & passivity (AFB-05)
    mp = compute_s_params(doc, freq_hz, backend_name="rwg_surface")
    assert mp.s_params.shape == (8, 8)
    assert check_reciprocity(mp.s_params)[0]
    assert check_passivity(mp.s_params)[0]


# ---------------------------------------------------------------------------
# 4. Draggable Column Dividers Across App Tables
# ---------------------------------------------------------------------------


def test_all_tables_have_interactive_draggable_column_dividers():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QHeaderView

    from emfieldbench.ui.compare_dialog import CompareSolversDialog
    from emfieldbench.ui.limits_dialog import LimitsDialog
    from emfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    win.resize(1400, 900)
    win.show()
    app.processEvents()
    try:
        # Load a 3D multi-port preset so surf_ports_table populates
        win._load_preset_by_key("uav_conformal_cyl_patch_5800", force_auto=False)
        app.processEvents()

        tables = [
            ("surf_ports_table", win.surf_ports_table),
            ("wire_table", win.wire_table),
            ("src_table", win.src_table),
            ("ld_table", win.ld_table),
            ("sweep_table", win.sweep_table),
            ("multiport.active_table", win.multiport_tab.active_table),
            ("multiport.s_table", win.multiport_tab.s_table),
            ("multiport.mimo_table", win.multiport_tab.mimo_table),
        ]
        for name, tbl in tables:
            hdr = tbl.horizontalHeader()
            assert hdr.stretchLastSection(), f"{name}: stretchLastSection should be True"
            for col in range(tbl.columnCount()):
                mode = hdr.sectionResizeMode(col)
                assert mode == QHeaderView.ResizeMode.Interactive, (
                    f"{name} col {col}: expected Interactive resize mode, got {mode}"
                )

        # Verify dragging/resizing a header section genuinely updates columnWidth
        sp_hdr = win.surf_ports_table.horizontalHeader()
        sp_hdr.resizeSection(2, 260)
        app.processEvents()
        assert win.surf_ports_table.columnWidth(2) == 260
        sp_hdr.resizeSection(2, 175)
        app.processEvents()
        assert win.surf_ports_table.columnWidth(2) == 175

        # LimitsDialog and CompareSolversDialog tables also expose Interactive headers
        lim_dlg = LimitsDialog([], parent=win)
        lim_hdr = lim_dlg.table.horizontalHeader()
        assert lim_hdr.stretchLastSection()
        for col in range(lim_dlg.table.columnCount()):
            assert lim_hdr.sectionResizeMode(col) == QHeaderView.ResizeMode.Interactive
        lim_dlg.close()

        cmp_dlg = CompareSolversDialog(win, parent=win)
        cmp_hdr = cmp_dlg.table.horizontalHeader()
        assert cmp_hdr.stretchLastSection()
        assert cmp_hdr.sectionResizeMode(0) == QHeaderView.ResizeMode.Interactive
        cmp_dlg.close()
    finally:
        win.close()
