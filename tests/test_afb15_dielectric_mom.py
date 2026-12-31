"""AFB-15 verification pyramid: PMCHWT 3D Dielectric MoM & 2.5D Multilayer Substrate MoM."""
from __future__ import annotations

import json
import math
import shlex
from pathlib import Path

import numpy as np
import pytest

from emfieldbench.ai.tools_extended import em_list_materials
from emfieldbench.analysis.derived import swr_from_zin
from emfieldbench.analysis.trust import audit_validity_envelope
from emfieldbench.benchmarks.hardware import load_hardware_card, run_hardware_card
from emfieldbench.cli import main as cli_main
from emfieldbench.constants import ETA0
from emfieldbench.fields.farfield import compute_surface_far_field
from emfieldbench.formulation.materials import (
    SubstrateLayerSpec,
    complex_medium_params,
    find_material,
    list_materials,
)
from emfieldbench.formulation.pmchwt import (
    FORMULATION_PMCHWT_ID,
    build_icosphere_mesh,
    mie_sphere_rcs,
    solve_pmchwt_scattering,
    wilton_grad_1_over_r_triangle,
)
from emfieldbench.formulation.rwg import (
    assemble_rwg_impedance,
    build_rwg_basis,
    rwg_triangle_currents,
)
from emfieldbench.formulation.rwg_meshes import _make_grid_quads
from emfieldbench.formulation.substrate_25d import (
    FORMULATION_SUBSTRATE_25D_ID,
    GroundedMultilayerSlab,
    assemble_substrate_25d_impedance,
    build_substrate_green_tables,
    compute_substrate_25d_far_field,
    compute_tm0_surface_wave_power,
)
from emfieldbench.io.project import load_project
from emfieldbench.model.builders import build_surface
from emfieldbench.model.document import AntennaDocument, ProjectFileError, SurfaceSubstrateSpec
from emfieldbench.model.hashing import document_model_hash
from emfieldbench.presets import find_preset, preset_document
from emfieldbench.solver import BACKENDS, get_backend
from emfieldbench.solver.protocol import SolveProblem, SolverOptions

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Headless Purity & Material Catalog
# ---------------------------------------------------------------------------


def test_afb15_headless_purity_and_material_catalog() -> None:
    """All AFB-15 core modules stay strictly free of PySide6/pyvista/vtk imports."""
    for rel in (
        "src/emfieldbench/formulation/materials.py",
        "src/emfieldbench/formulation/pmchwt.py",
        "src/emfieldbench/formulation/substrate_25d.py",
        "src/emfieldbench/solver/pmchwt_rwg/backend.py",
        "src/emfieldbench/solver/multilayer_25d_mom/backend.py",
    ):
        text = (ROOT / rel).read_text(encoding="utf-8")
        for forbidden in ("PySide6", "pyvista", "import vtk", "from vtk"):
            assert forbidden not in text, f"{rel} imports forbidden GUI module {forbidden!r}"

    mats = list_materials()
    assert len(mats) >= 18
    expected_ids = {
        "rogers_rt5880",
        "taconic_tly5",
        "rogers_ro4003c",
        "rogers_ro4350b",
        "isola_itera_mt40",
        "panasonic_megtron6",
        "rogers_ro3003",
        "rogers_ro3006",
        "rogers_ro3010",
        "rogers_tmm10i",
        "alumina_996",
        "fr4_standard",
        "fr4_high_freq",
        "faf_4d",
        "flan_5",
        "flan_10",
        "polycor_al2o3",
    }
    assert expected_ids <= {m.key for m in mats}
    r5880 = find_material("rogers_rt5880")
    assert r5880 is not None
    assert math.isclose(r5880.eps_r, 2.20, abs_tol=1e-6)
    assert math.isclose(r5880.tan_delta, 0.0009, abs_tol=1e-6)
    assert r5880.standard_thicknesses_mm == (0.127, 0.254, 0.381, 0.508, 0.787, 1.575)
    assert math.isclose(r5880.max_freq_ghz, 40.0)
    assert find_material("RT5880") == r5880
    assert find_material("FR-4") == find_material("fr4_standard")
    assert find_material("megtron6") == find_material("panasonic_megtron6")
    assert find_material("alumina_995") == find_material("alumina_996")
    from emfieldbench.formulation.materials import substrates_catalog_dict

    cat_j = substrates_catalog_dict()
    assert cat_j["schema_version"] == "1.0.0"
    assert expected_ids <= {s["id"] for s in cat_j["substrates"]}

    eps_c, _mu_c, k_c, eta_c = complex_medium_params(2.45e9, 4.4, 0.02, 1.0)
    assert eps_c.imag < 0.0
    assert k_c.real > 0.0 and k_c.imag < 0.0
    assert eta_c.real > 0.0
    assert "pmchwt_rwg" in BACKENDS and "multilayer_25d_mom" in BACKENDS


# ---------------------------------------------------------------------------
# 2. Track A — PMCHWT 3D Dielectric MoM & Analytical Mie (1908) Oracle
# ---------------------------------------------------------------------------


def test_graglia_grad_1_over_r_matches_high_order_quadrature() -> None:
    """Exact Graglia analytical ∇(1/R) triangle integral agrees with 24×24 GL to < 1e-13."""
    v0 = np.array([0.0, 0.0, 0.0])
    v1 = np.array([0.8, 0.15, 0.0])
    v2 = np.array([0.2, 0.75, 0.0])
    obs = np.array([0.3, 0.25, 0.4])
    analytic = wilton_grad_1_over_r_triangle(obs, v0, v1, v2)

    gx, gw = np.polynomial.legendre.leggauss(24)
    u = 0.5 * (gx + 1.0)
    wu = 0.5 * gw
    area = 0.5 * float(np.linalg.norm(np.cross(v1 - v0, v2 - v0)))
    num = np.zeros(3, dtype=np.float64)
    for i in range(len(u)):
        for j in range(len(u)):
            s = u[i]
            t = (1.0 - s) * u[j]
            w = wu[i] * wu[j] * (1.0 - s) * 2.0 * area
            rp = (1.0 - s - t) * v0 + s * v1 + t * v2
            d = obs - rp
            r = float(np.linalg.norm(d))
            num += w * (-d / (r ** 3))

    rel_err = float(np.linalg.norm(analytic - num) / np.linalg.norm(num))
    assert rel_err < 1.0e-13


def test_pmchwt_transparent_limit_and_mie_sphere_oracle() -> None:
    """PMCHWT reproduces zero scatter at εr=1 and matches exact Mie (1908) for εr=4, ka=1.5."""
    f_hz = 3.0e9
    a_m = 0.023873

    # 1. Transparent medium (εr = 1, μr = 1): scattered RCS must vanish (< -70 dBsm)
    v1, t1 = build_icosphere_mesh(a_m, subdiv=1)
    res_air = solve_pmchwt_scattering(v1, t1, f_hz, eps_r=1.0, tan_delta=0.0)
    assert res_air.monostatic_rcs_dbsm < -70.0
    assert res_air.forward_rcs_dbsm < -65.0
    assert res_air.symmetry_diag["sym_ej"] < 1.0e-3
    assert res_air.symmetry_diag["sym_em"] < 2.5e-2

    # 2. Canonical lossless dielectric sphere εr = 4.0, ka = 1.501 vs exact Mie series
    mie = mie_sphere_rcs(f_hz, a_m, eps_r=4.0, tan_delta=0.0)
    v2, t2 = build_icosphere_mesh(a_m, subdiv=2)
    res = solve_pmchwt_scattering(v2, t2, f_hz, eps_r=4.0, tan_delta=0.0)
    assert res.solve_residual_rel < 1.0e-11
    assert abs(res.monostatic_rcs_dbsm - mie.monostatic_rcs_dbsm) < 0.25
    assert abs(res.forward_rcs_dbsm - mie.forward_rcs_dbsm) < 0.25
    assert res.optical_theorem_rel_err < 0.02

    # 3. Lossy dielectric sphere (tan δ = 0.05): Optical Theorem + absorption vs exact Mie
    mie_l = mie_sphere_rcs(f_hz, a_m, eps_r=4.0, tan_delta=0.05)
    res_l = solve_pmchwt_scattering(v2, t2, f_hz, eps_r=4.0, tan_delta=0.05)
    assert abs(res_l.monostatic_rcs_dbsm - mie_l.monostatic_rcs_dbsm) < 0.25
    assert res_l.absorption_cs_m2 > 0.0
    assert abs(res_l.absorption_cs_m2 - mie_l.absorption_cs_m2) / mie_l.absorption_cs_m2 < 0.08
    assert res_l.optical_theorem_rel_err < 0.01


def test_pmchwt_alumina_dra_and_loss_monotonicity() -> None:
    """Alumina 3.5 GHz DRA solves via pmchwt_rwg/auto with passive loss scaling."""
    doc = preset_document(find_preset("alumina_dra_3500"))
    sol = get_backend("auto").solve(
        SolveProblem(document=doc, freq_hz=doc.meta.freq_hz),
        SolverOptions(backend="auto", precision="fp64"),
    )
    assert sol.provenance.backend == "pmchwt_rwg"
    assert sol.provenance.formulation == FORMULATION_PMCHWT_ID
    assert sol.zin.real > 10.0
    assert swr_from_zin(sol.zin, 50.0) < 2.2

    ff_low = compute_surface_far_field(
        doc,
        sol.effective_currents(),
        sol.provenance,
        freq_hz=doc.meta.freq_hz,
        p_acc_w=float(sol.diagnostics["p_acc_w"]),
    )
    eta_low = float(ff_low.extras["radiation_efficiency"])
    assert 0.85 < eta_low <= 1.02
    assert float(ff_low.extras["max_gain_dbi"]) > 3.5

    # Raise tan δ from 0.0001 -> 0.03: efficiency & gain must decrease monotonically
    dd = doc.to_dict()
    dd["antennas"][0]["surface"]["substrate"]["layers"][0]["tan_delta"] = 0.03
    doc_lossy = AntennaDocument.from_dict(dd)
    sol_lossy = get_backend("pmchwt_rwg").solve(
        SolveProblem(document=doc_lossy, freq_hz=doc_lossy.meta.freq_hz),
        SolverOptions(backend="pmchwt_rwg", precision="fp64"),
    )
    ff_lossy = compute_surface_far_field(
        doc_lossy,
        sol_lossy.effective_currents(),
        sol_lossy.provenance,
        freq_hz=doc_lossy.meta.freq_hz,
        p_acc_w=float(sol_lossy.diagnostics["p_acc_w"]),
    )
    eta_lossy = float(ff_lossy.extras["radiation_efficiency"])
    assert 0.0 < eta_lossy < eta_low - 0.05
    assert float(ff_lossy.extras["p_abs_w"]) > float(ff_low.extras["p_abs_w"])


# ---------------------------------------------------------------------------
# 3. Track B — 2.5D Multilayer Grounded-Substrate MPIE MoM
# ---------------------------------------------------------------------------


def test_substrate_25d_layer_split_invariance_and_air_limit() -> None:
    """Layer-splitting (h = h/2 + h/2) is invariant and εr=1 matches PEC-image rwg_surface."""
    f_hz = 2.45e9
    h = 0.001575

    # 1. Exact spectral & spatial invariance when splitting 1 layer into 2 identical half-layers
    slab1 = GroundedMultilayerSlab((SubstrateLayerSpec(h, 2.2, 0.0009),), f_hz)
    slab2 = GroundedMultilayerSlab(
        (SubstrateLayerSpec(0.5 * h, 2.2, 0.0009), SubstrateLayerSpec(0.5 * h, 2.2, 0.0009)),
        f_hz,
    )
    kr = np.linspace(2.0, 500.0, 50) + 4.0j
    ga1, gq1, _ = slab1.spectral_greens_top(kr)
    ga2, gq2, _ = slab2.spectral_greens_top(kr)
    assert float(np.max(np.abs(ga1 - ga2)) / np.max(np.abs(ga1))) < 1.0e-12
    assert float(np.max(np.abs(gq1 - gq2)) / np.max(np.abs(gq1))) < 1.0e-11

    t1 = build_substrate_green_tables(slab1, 0.06)
    t2 = build_substrate_green_tables(slab2, 0.06)
    r_pts = np.linspace(0.003, 0.05, 16)
    a1, a2 = t1.eval_full_a(r_pts), t2.eval_full_a(r_pts)
    q1, q2 = t1.eval_full_q(r_pts), t2.eval_full_q(r_pts)
    assert float(np.max(np.abs(a1 - a2)) / np.max(np.abs(a1))) < 5.0e-4
    assert float(np.max(np.abs(q1 - q2)) / np.max(np.abs(q1))) < 5.0e-4

    # 2. Exact εr = 1.0 reduction against PEC-image rwg_surface on a horizontal metal sheet
    xs = np.linspace(-0.02, 0.02, 6)
    ys = np.linspace(-0.024, 0.024, 6)
    vh, th_l = _make_grid_quads(xs, ys, lambda _x, _y: h)
    th = np.asarray(th_l, dtype=np.int64)
    eh = build_rwg_basis(vh, th)
    slab_air = GroundedMultilayerSlab((SubstrateLayerSpec(h, 1.0, 0.0),), f_hz)
    z_25d, sym_air, _ = assemble_substrate_25d_impedance(vh, th, eh, f_hz, slab_air)
    z_pec, _ = assemble_rwg_impedance(vh, th, eh, f_hz, ground_mode="perfect")
    assert sym_air < 1.0e-3
    assert float(np.max(np.abs(z_25d - z_pec)) / np.max(np.abs(z_pec))) < 2.0e-3


def test_substrate_25d_rogers5880_fr4_and_surface_wave_power_balance() -> None:
    """Rogers 5880 & FR-4 presets match physics; lossless slab closes P_rad + P_sw = P_acc."""
    # 1. Rogers RT/duroid 5880 2.45 GHz preset via AutoBackend
    doc_r = preset_document(find_preset("rogers5880_patch_2450"))
    sol_r = get_backend("auto").solve(
        SolveProblem(document=doc_r, freq_hz=doc_r.meta.freq_hz),
        SolverOptions(backend="auto", precision="fp64"),
    )
    assert sol_r.provenance.backend == "multilayer_25d_mom"
    assert sol_r.provenance.formulation == FORMULATION_SUBSTRATE_25D_ID
    assert swr_from_zin(sol_r.zin, 50.0) < 1.35
    ff_r = compute_surface_far_field(
        doc_r,
        sol_r.effective_currents(),
        sol_r.provenance,
        freq_hz=doc_r.meta.freq_hz,
        p_acc_w=float(sol_r.diagnostics["p_acc_w"]),
    )
    assert 6.6 <= float(ff_r.extras["max_gain_dbi"]) <= 7.8

    # 2a. Exact pure-horizontal lossless Rogers 5880 energy closure: P_rad + P_sw == P_acc (< 0.5%)
    f_r = doc_r.meta.freq_hz
    h_r = 0.001575
    xs_h = np.linspace(-0.020, 0.020, 9)
    ys_h = np.linspace(-0.024, 0.024, 7)
    vh_p, th_l = _make_grid_quads(xs_h, ys_h, lambda _x, _y: h_r)
    th_p = np.asarray(th_l, dtype=np.int64)
    eh_p = build_rwg_basis(vh_p, th_p)
    slab_h0 = GroundedMultilayerSlab((SubstrateLayerSpec(h_r, 2.2, 0.0),), f_r)
    z_h0, _, _ = assemble_substrate_25d_impedance(vh_p, th_p, eh_p, f_r, slab_h0)
    # Center horizontal delta-gap excitation across x = 0
    rhs_h = np.zeros(len(eh_p), dtype=np.complex128)
    for idx_e, e in enumerate(eh_p):
        emid = 0.5 * (vh_p[e.u] + vh_p[e.v])
        if abs(emid[0]) < 1e-6 and abs(vh_p[e.u, 0] - vh_p[e.v, 0]) < 1e-6:
            rhs_h[idx_e] = e.length
    i_h0 = np.linalg.solve(z_h0, rhs_h)
    p_acc_h0 = 0.5 * float(np.real(np.vdot(i_h0, rhs_h)))
    cents_h, areas_h, j_h = rwg_triangle_currents(vh_p, th_p, eh_p, i_h0)
    gl_u, gl_w = np.polynomial.legendre.leggauss(36)
    u_q, w_u = 0.5 * (gl_u + 1.0), 0.5 * gl_w
    zen_q = np.rad2deg(np.arccos(np.clip(u_q, -1.0, 1.0)))
    az_q = np.linspace(0.0, 355.0, 72)
    zq, aq = np.repeat(zen_q, 72), np.tile(az_q, zen_q.size)
    wq = np.repeat(w_u, 72) * (2.0 * math.pi / 72.0)
    et_h, ep_h = compute_substrate_25d_far_field(cents_h, areas_h, j_h, slab_h0, zq, aq)
    p_rad_h0 = float(np.sum(wq * (np.abs(et_h) ** 2 + np.abs(ep_h) ** 2))) / (2.0 * ETA0)
    p_sw_h0 = compute_tm0_surface_wave_power(cents_h, areas_h, j_h, slab_h0)
    assert p_sw_h0 > 0.0
    assert abs(p_rad_h0 + p_sw_h0 - p_acc_h0) / p_acc_h0 < 0.005

    # 2b. Lossless SMA-tabbed Rogers 5880 preset: TM0 pole exact & bounded energy balance
    dd0 = doc_r.to_dict()
    dd0["antennas"][0]["surface"]["substrate"]["layers"][0]["tan_delta"] = 0.0
    doc_r0 = AntennaDocument.from_dict(dd0)
    sol_r0 = get_backend("multilayer_25d_mom").solve(
        SolveProblem(document=doc_r0, freq_hz=doc_r0.meta.freq_hz),
        SolverOptions(backend="multilayer_25d_mom", precision="fp64"),
    )
    assert sol_r0.diagnostics["tm0_pole_k_over_k0"] is not None
    assert 1.0005 < float(sol_r0.diagnostics["tm0_pole_k_over_k0"]) < 1.002
    ff_r0 = compute_surface_far_field(
        doc_r0,
        sol_r0.effective_currents(),
        sol_r0.provenance,
        freq_hz=doc_r0.meta.freq_hz,
        p_acc_w=float(sol_r0.diagnostics["p_acc_w"]),
    )
    assert float(ff_r0.extras["p_sw_w"]) > 0.0
    assert float(ff_r0.extras["power_balance_rel"]) < 0.08

    # 3. FR-4 5.8 GHz lossy preset: realistic efficiency drop vs lossless
    doc_fr4 = preset_document(find_preset("fr4_patch_5800"))
    sol_fr4 = get_backend("multilayer_25d_mom").solve(
        SolveProblem(document=doc_fr4, freq_hz=doc_fr4.meta.freq_hz),
        SolverOptions(backend="multilayer_25d_mom", precision="fp64"),
    )
    assert swr_from_zin(sol_fr4.zin, 50.0) < 1.4
    ff_fr4 = compute_surface_far_field(
        doc_fr4,
        sol_fr4.effective_currents(),
        sol_fr4.provenance,
        freq_hz=doc_fr4.meta.freq_hz,
        p_acc_w=float(sol_fr4.diagnostics["p_acc_w"]),
    )
    eta_fr4 = float(ff_fr4.extras["radiation_efficiency"])
    assert 0.15 < eta_fr4 < 0.70

    # 4. Probe-fed patch_ground with Rogers 5880 substrate attached strips finite ground cleanly
    doc_probe = build_surface(
        2.45e9,
        kind="patch_ground",
        ground_mode="perfect",
        params={
            "patch_l_m": 0.0402,
            "patch_w_m": 0.0484,
            "height_m": 0.001575,
            "nx_patch": 8,
            "ny_patch": 6,
        },
        substrate={
            "model": "multilayer_25d",
            "material": "rogers_rt5880",
            "layers": [{"thickness_m": 0.001575, "eps_r": 2.2, "tan_delta": 0.0009, "mu_r": 1.0}],
        },
    )
    sol_p = get_backend("multilayer_25d_mom").solve(
        SolveProblem(document=doc_probe, freq_hz=2.45e9),
        SolverOptions(backend="multilayer_25d_mom", precision="fp64"),
    )
    assert sol_p.diagnostics["substrate_stripped_finite_ground"] is True
    assert sol_p.zin.real > 5.0


# ---------------------------------------------------------------------------
# 4. Schema, Trust Audit, Hardware Benchmarks, CLI Replay & MCP
# ---------------------------------------------------------------------------


def test_schema_validation_trust_audit_and_hardware_cards() -> None:
    """Schema validates substrates strictly; trust audit clears PEC warning; hw-007/008 PASS."""
    # Legacy PEC patch omits 'substrate' key completely (backward-compatible hash!)
    doc_air = preset_document(find_preset("surface_patch_2450"))
    assert "substrate" not in doc_air.to_dict()["antennas"][0]["surface"]

    # Strict schema guards reject unphysical εr < 1 or tan δ < 0
    with pytest.raises(ProjectFileError):
        SurfaceSubstrateSpec.from_dict(
            "sub",
            {
                "model": "multilayer_25d",
                "material": "bad",
                "layers": [{"thickness_m": 0.001, "eps_r": 0.5}],
            },
        )
    with pytest.raises(ProjectFileError):
        SurfaceSubstrateSpec.from_dict(
            "sub",
            {
                "model": "multilayer_25d",
                "material": "bad",
                "layers": [{"thickness_m": 0.001, "eps_r": 2.2, "tan_delta": -0.01}],
            },
        )

    # Trust audit clears pec_substrate_approx on Rogers 5880 preset & flags thick substrates
    doc_r = preset_document(find_preset("rogers5880_patch_2450"))
    audit_r = audit_validity_envelope(doc_r)
    codes_r = {f.code for f in audit_r.findings}
    assert "pec_substrate_approx" not in codes_r
    assert "active_dielectric_substrate" in codes_r

    dd_thick = doc_r.to_dict()
    # 5 mm at 2.45 GHz on Rogers 5880 -> h/lambda_d = 0.061 > 0.05 -> warns
    dd_thick["antennas"][0]["surface"]["substrate"]["layers"][0]["thickness_m"] = 0.005
    audit_thick = audit_validity_envelope(AntennaDocument.from_dict(dd_thick))
    assert any(
        f.code == "thick_substrate_surface_wave" and f.severity == "warn"
        for f in audit_thick.findings
    )

    # Frequency exceeding substrate max_freq_ghz triggers substrate_freq_exceeds_rated warning
    doc_fr4_58 = preset_document(find_preset("fr4_patch_5800"))
    audit_fr4_ok = audit_validity_envelope(doc_fr4_58)
    assert not any(f.code == "substrate_freq_exceeds_rated" for f in audit_fr4_ok.findings)
    dd_fr4_std = doc_fr4_58.to_dict()
    dd_fr4_std["antennas"][0]["surface"]["substrate"]["material"] = "fr4_standard"
    audit_fr4_over = audit_validity_envelope(AntennaDocument.from_dict(dd_fr4_std))
    assert any(
        f.code == "substrate_freq_exceeds_rated" and f.severity == "warn"
        for f in audit_fr4_over.findings
    )

    # Hardware benchmark cards hw-007 (Mie) and hw-008 (Rogers 5880) PASS; hw-009 REFUSED
    hw_dir = ROOT / "benchmarks" / "hardware"
    r7 = run_hardware_card(load_hardware_card(hw_dir / "hw-007-mie-dielectric-sphere-ref.json"))
    r8 = run_hardware_card(load_hardware_card(hw_dir / "hw-008-rogers-patch-substrate-ref.json"))
    r9 = run_hardware_card(load_hardware_card(hw_dir / "hw-009-inhomogeneous-pcb-shield-ref.json"))
    assert r7.status == "passed" and r7.backend == "pmchwt_rwg"
    assert r8.status == "passed" and r8.backend == "multilayer_25d_mom"
    assert r9.status == "refused" and "AFB-16" in r9.message


def test_cli_materials_mie_rcs_preset_replay_and_mcp(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI materials, mie-rcs, preset CLI-replay hashes, and MCP em_list_materials work."""
    assert cli_main(["materials", "--json"]) == 0
    mdata = json.loads(capsys.readouterr().out)
    assert mdata["kind"] == "materials"
    assert any(m["key"] == "rogers_rt5880" for m in mdata["materials"])

    rc_mie = cli_main(
        [
            "mie-rcs",
            "--freq-mhz",
            "3000",
            "--radius-mm",
            "23.873",
            "--eps-r",
            "4.0",
            "--subdiv",
            "1",
            "--json",
        ]
    )
    assert rc_mie == 0
    mie_j = json.loads(capsys.readouterr().out)
    assert mie_j["kind"] == "mie_pmchwt_rcs"
    assert abs(mie_j["delta_monostatic_db"]) < 0.35

    # Exact CLI replay hash parity for all 3 new dielectric presets
    for key in ("rogers5880_patch_2450", "fr4_patch_5800", "alumina_dra_3500"):
        entry = find_preset(key)
        assert entry is not None
        doc_direct = preset_document(entry)
        out_file = tmp_path / f"{key}.emfb.json"
        argv = shlex.split(entry["cli"])[1:]
        argv = [str(out_file) if tok == "OUT" else tok for tok in argv] + ["--force"]
        assert cli_main(argv) == 0
        capsys.readouterr()
        doc_cli = load_project(out_file)
        assert document_model_hash(doc_cli) == document_model_hash(doc_direct)

    # MCP em_list_materials
    mcp_res = em_list_materials()
    assert mcp_res["ok"] is True and mcp_res["count"] >= 10


def test_gui_substrate_selector_offscreen() -> None:
    """Offscreen GUI validates all 3 dielectric presets end-to-end + substrate switching."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.ui.compare_dialog import run_solver_comparison
    from emfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        # 1. Full end-to-end GUI analyze_all (Solve + 2D/3D Pattern + Sweep + Trust + Compare)
        for key, exp_backend, max_swr in (
            ("rogers5880_patch_2450", "multilayer_25d_mom", 1.30),
            ("fr4_patch_5800", "multilayer_25d_mom", 1.30),
            ("alumina_dra_3500", "pmchwt_rwg", 1.30),
        ):
            win._load_preset_by_key(key, force_auto=False)
            app.processEvents()
            assert not win.substrate_bar.isHidden()
            win.analyze_all()
            assert win.wait_for_work(timeout_ms=90_000)
            app.processEvents()
            assert win._last_solve_ok, f"{key} GUI solve failed"
            sp = win._last_solve_payload
            assert sp is not None and sp["backend_used"] == exp_backend
            assert sp["swr"] < max_swr, (key, sp["swr"])
            assert win._last_sweep is not None and len(win._last_sweep.points) >= 5
            ds3 = win._last_3d_raw[0]
            assert float(ds3.extras["max_gain_direction_zenith_deg"]) <= 15.0
            cmp_rows = run_solver_comparison(win.doc, win.doc.meta.freq_hz, 50.0)
            assert len(cmp_rows) == 1 and cmp_rows[0]["status"] == "ok"
            assert cmp_rows[0]["backend"] == exp_backend

        # 1b. Every registered backend has EN & RU i18n labels; CompareSolversDialog
        #     displays translated dielectric solver names, clean F/B banner (no "... dB"),
        #     and supports surface convergence refinement when include_refined=True.
        from emfieldbench.solver import BACKENDS
        from emfieldbench.ui.compare_dialog import CompareSolversDialog
        from emfieldbench.ui.i18n import CATALOG

        for bcode in BACKENDS:
            assert f"backend_{bcode}" in CATALOG["en"], f"missing EN label for {bcode}"
            assert f"backend_{bcode}" in CATALOG["ru"], f"missing RU label for {bcode}"

        win._load_preset_by_key("rogers5880_patch_2450", force_auto=False)
        app.processEvents()
        cdlg = CompareSolversDialog(win, lang="en")
        try:
            cdlg.chk_refine.setChecked(True)
            rows_ref = cdlg.run_comparison_sync()
            assert len(rows_ref) == 2
            assert {r["mesh"] for r in rows_ref} == {"1x", "1.4x"}
            assert all(r["status"] == "ok" for r in rows_ref)
            # No raw i18n key leak in table or status footer
            col0_txt = cdlg.table.item(0, 0).text()
            assert "backend_multilayer_25d_mom" not in col0_txt
            assert "2.5D Multilayer Substrate MoM" in col0_txt
            assert "backend_multilayer_25d_mom" not in cdlg.lbl_status.text()
            # Clean F/B banner without dangling 'dB' after '(infinite PEC ground)'
            assert "∞ (infinite PEC ground) dB" not in cdlg.lbl_ref_metrics.text()
            assert "∞ (infinite PEC ground)" in cdlg.lbl_ref_metrics.text()
        finally:
            cdlg.close()

        # 2. Substrate selector switches Rogers -> RO4003C -> FR-4 -> Air,
        #    auto-filling default thickness & exposing quick-pick standard thickness chips
        win._load_preset_by_key("rogers5880_patch_2450", force_auto=False)
        app.processEvents()
        assert win.sub_mat_combo.currentData() == "rogers_rt5880"
        assert math.isclose(win.sub_eps_spin.value(), 2.20, abs_tol=1e-3)
        assert math.isclose(win.sub_tand_spin.value(), 0.0009, abs_tol=1e-5)
        assert not win.sub_thick_row.isHidden()
        assert len(win._sub_thick_chips) == 6
        assert "40" in win.sub_maxf_lbl.text()

        # Clicking a standard thickness chip (0.787 mm) syncs height_m & substrate thickness
        chip_787 = next(
            b for b in win._sub_thick_chips if math.isclose(b.property("thickness_mm"), 0.787)
        )
        chip_787.click()
        app.processEvents()
        assert math.isclose(
            win.doc.primary_surface.substrate.layers[0]["thickness_m"], 0.000787, abs_tol=1e-7
        )
        assert math.isclose(win.doc.primary_surface.params["height_m"], 0.000787, abs_tol=1e-7)

        win.set_surface_param("height_m", 0.003175)
        assert win.doc.primary_surface is not None
        assert win.doc.primary_surface.substrate is not None
        assert math.isclose(
            win.doc.primary_surface.substrate.layers[0]["thickness_m"], 0.003175, abs_tol=1e-7
        )
        win.reset_surface_defaults()
        assert win.doc.primary_surface.substrate is not None

        # Switch to Rogers RO4003C via UI combo -> auto-fills default thickness 0.508 mm
        idx_4003 = win.sub_mat_combo.findData("rogers_ro4003c")
        assert idx_4003 >= 0
        win.sub_mat_combo.setCurrentIndex(idx_4003)
        app.processEvents()
        assert win.doc.primary_surface.substrate is not None
        assert win.doc.primary_surface.substrate.material == "rogers_ro4003c"
        assert math.isclose(
            win.doc.primary_surface.substrate.layers[0]["thickness_m"], 0.000508, abs_tol=1e-7
        )
        assert math.isclose(win.doc.primary_surface.params["height_m"], 0.000508, abs_tol=1e-7)

        # Switch to FR-4 Standard via UI combo -> auto-fills 1.600 mm & εr=4.40
        idx_fr4 = win.sub_mat_combo.findData("fr4_standard")
        assert idx_fr4 >= 0
        win.sub_mat_combo.setCurrentIndex(idx_fr4)
        app.processEvents()
        assert win.doc.primary_surface.substrate is not None
        assert win.doc.primary_surface.substrate.material == "fr4_standard"
        sub_eps = win.doc.primary_surface.substrate.layers[0]["eps_r"]
        assert math.isclose(sub_eps, 4.40, abs_tol=1e-3)
        assert math.isclose(
            win.doc.primary_surface.substrate.layers[0]["thickness_m"], 0.0016, abs_tol=1e-7
        )

        # Switch back to Air (PEC) -> hides quick-pick chips
        idx_air = win.sub_mat_combo.findData("air")
        win.sub_mat_combo.setCurrentIndex(idx_air)
        app.processEvents()
        assert win.doc.primary_surface.substrate is None
        assert win.sub_thick_row.isHidden()
    finally:
        win.close()


# ---------------------------------------------------------------------------
# 5. Multi-Elevation 2.5D MoM (Embedded Radomes & Dual-PCB Stacked Patches)
# ---------------------------------------------------------------------------


def test_multilayer_embedded_and_dual_pcb_stacked_physics_cli_mcp_gui(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify multi-elevation 2.5D oracles, 8-preset group, CLI replay, MCP, and GUI stackup."""
    from emfieldbench.ai.tools_core import em_build_template, em_solve
    from emfieldbench.ai.tools_extended import em_edit_antenna
    from emfieldbench.constants import C0
    from emfieldbench.formulation.rwg_meshes import build_surface_mesh_from_spec
    from emfieldbench.formulation.surface_layers import analyze_surface_topology
    from emfieldbench.presets import BUILTIN_PRESETS, PRESET_GROUPS

    # 1. Multi-elevation 3-layer air exactness & lossy reciprocity (< 1e-13)
    f_hz = 5.8e9
    k0 = 2.0 * math.pi * f_hz / C0
    kr = np.array([0.3 * k0, 0.8 * k0, 1.7 * k0 + 0.1j * k0, 15.0 * k0 + 0.0j])
    air3 = GroundedMultilayerSlab(
        (
            SubstrateLayerSpec(0.000508, 1.0, 0.0, 1.0, "L1"),
            SubstrateLayerSpec(0.002400, 1.0, 0.0, 1.0, "L2"),
            SubstrateLayerSpec(0.000508, 1.0, 0.0, 1.0, "L3"),
        ),
        f_hz,
    )
    zs = air3.interface_heights
    for o in (1, 2, 3):
        for s in (1, 2, 3):
            ga, gq, kz0 = air3.spectral_greens_pair(kr, o, s)
            ex = (np.exp(-1j * kz0 * abs(zs[o] - zs[s])) - np.exp(-1j * kz0 * (zs[o] + zs[s]))) / (
                2j * kz0
            )
            assert float(np.max(np.abs(ga - ex) / np.abs(ex))) < 1.0e-13
            assert float(np.max(np.abs(gq - ex) / np.abs(ex))) < 1.0e-13

    diel3 = GroundedMultilayerSlab(
        (
            SubstrateLayerSpec(0.000508, 3.48, 0.0037, 1.0, "rogers_ro4350b"),
            SubstrateLayerSpec(0.002400, 1.05, 0.0002, 1.0, "air"),
            SubstrateLayerSpec(0.000508, 2.20, 0.0009, 1.0, "rogers_rt5880"),
        ),
        f_hz,
    )
    for o in (1, 2, 3):
        for s in (1, 2, 3):
            ga1, gq1, _ = diel3.spectral_greens_pair(kr, o, s)
            ga2, gq2, _ = diel3.spectral_greens_pair(kr, s, o)
            assert float(np.max(np.abs(ga1 - ga2) / np.maximum(np.abs(ga1), 1e-30))) < 1.0e-13
            assert float(np.max(np.abs(gq1 - gq2) / np.maximum(np.abs(gq1), 1e-30))) < 1.0e-13

    # 2. Dedicated 'Dielectric & PCB Substrates' preset group (14 presets) + exact CLI replay
    assert "Dielectric & PCB Substrates" in PRESET_GROUPS
    group_entries = [e for e in BUILTIN_PRESETS if e["group"] == "Dielectric & PCB Substrates"]
    expected_keys = {
        "rogers5880_patch_2450",
        "fr4_patch_5800",
        "ro3003_mmwave_patch_28ghz",
        "ro3010_gps_patch_1575",
        "faf4d_xband_patch_10ghz",
        "multilayer_radome_patch_2450",
        "stacked_dual_pcb_patch_5800",
        "satcom_ku_dual_pcb_array_12ghz",
        "satcom_ka_sotm_pcb_array_20ghz",
        "satcom_lband_iridium_dual_pcb_1620",
        "fpv_58ghz_dual_pcb_cp_array",
        "fpv_58ghz_cp_radome_patch",
        "uav_915mhz_elrs_dual_pcb_cp",
        "alumina_dra_3500",
    }
    assert {e["key"] for e in group_entries} == expected_keys

    for e in group_entries:
        key = e["key"]
        doc_d = preset_document(e)
        out_f = tmp_path / f"replay_{key}.emfb.json"
        argv = [str(out_f) if tok == "OUT" else tok for tok in shlex.split(e["cli"])[1:]] + [
            "--force"
        ]
        assert cli_main(argv) == 0
        capsys.readouterr()
        assert document_model_hash(load_project(out_f)) == document_model_hash(doc_d)

    # 3. Physics + Trust Audit + CP AR + 3D Layer classification on multi-layer presets
    for key, min_gain, max_ar in (
        ("multilayer_radome_patch_2450", 4.5, None),
        ("stacked_dual_pcb_patch_5800", 7.2, None),
        ("satcom_ku_dual_pcb_array_12ghz", 12.0, 0.5),
        ("satcom_ka_sotm_pcb_array_20ghz", 11.8, 0.5),
        ("satcom_lband_iridium_dual_pcb_1620", 7.0, 2.0),
        ("fpv_58ghz_dual_pcb_cp_array", 10.0, 0.5),
        ("fpv_58ghz_cp_radome_patch", 6.2, 0.5),
        ("uav_915mhz_elrs_dual_pcb_cp", 5.8, 2.0),
    ):
        doc_k = preset_document(find_preset(key))
        sol_k = get_backend("auto").solve(
            SolveProblem(document=doc_k, freq_hz=doc_k.meta.freq_hz),
            SolverOptions(backend="auto", precision="fp64"),
        )
        assert sol_k.provenance.backend == "multilayer_25d_mom"
        assert swr_from_zin(sol_k.zin, 50.0) < 1.30
        ff_k = compute_surface_far_field(
            doc_k,
            sol_k.effective_currents(),
            sol_k.provenance,
            freq_hz=doc_k.meta.freq_hz,
            p_acc_w=float(sol_k.diagnostics["p_acc_w"]),
        )
        assert float(ff_k.extras["max_gain_dbi"]) >= min_gain
        if max_ar is not None:
            assert float(ff_k.extras["peak_ar_db"]) <= max_ar
        aud_k = audit_validity_envelope(
            doc_k, doc_k.meta.freq_hz, solution=sol_k, farfield_extras=ff_k.extras
        )
        assert aud_k.status == "trusted"

    # Surface layer topology splits Dual-PCB stacked patch into radiating + parasitic + feed_probes
    doc_stk = preset_document(find_preset("stacked_dual_pcb_patch_5800"))
    v_s, t_s, e_s, f_s, _ = build_surface_mesh_from_spec(
        doc_stk.primary_surface, doc_stk.meta.freq_hz
    )
    topo = analyze_surface_topology(v_s, t_s, e_s, f_s)
    layer_keys = {ly.key for ly in topo.layers}
    assert {"radiating", "parasitic", "feed_probes"} <= layer_keys

    # 4. MCP multi-layer Dual-PCB build + solve + set_substrate
    mcp_path = str(tmp_path / "mcp_dual_pcb.emfb.json")
    b_res = em_build_template(
        "patch_stacked_substrate",
        mcp_path,
        5.8e9,
        options={
            "nx_patch": 8,
            "ny_patch": 6,
            "substrate": {
                "layers": [
                    {"material": "rogers_ro4350b", "thickness_mm": 0.508},
                    {"material": "air", "eps_r": 1.05, "tan_delta": 0.0002, "thickness_mm": 2.4},
                    {"material": "rogers_rt5880", "thickness_mm": 0.508},
                ]
            },
        },
    )
    assert b_res["ok"] is True
    s_res = em_solve(mcp_path, include_farfield=False)
    assert s_res["ok"] is True
    assert s_res["provenance"]["backend"] == "multilayer_25d_mom"
    assert s_res["substrate"]["n_layers"] == 3
    assert len(s_res["substrate"]["layers"]) == 3
    e_res = em_edit_antenna(
        mcp_path,
        "set_substrate",
        {
            "layers": [
                {"material": "rogers_ro4003c", "thickness_mm": 0.813},
                {"material": "air", "thickness_mm": 2.0},
            ]
        },
    )
    assert e_res["ok"] is True
    doc_ed = load_project(mcp_path)
    assert len(doc_ed.primary_surface.substrate.layers) == 2
    assert math.isclose(doc_ed.primary_surface.params["spacer_h_m"], 0.002, abs_tol=1e-7)

    # 5. Offscreen GUI multi-layer stackup editor (pills, add/remove, per-layer h sync)
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        win._load_preset_by_key("stacked_dual_pcb_patch_5800", force_auto=False)
        app.processEvents()
        assert not win.sub_stack_row.isHidden()
        assert len(win._sub_layer_pills) == 3
        assert not win.sub_layer_h_spin.isHidden()
        assert not win.btn_sub_del_layer.isHidden()

        # Select L2 (spacer) and verify thickness spinbox shows 2.4 mm
        win._sub_layer_pills[1].click()
        app.processEvents()
        assert win._sub_active_layer_idx == 1
        assert math.isclose(win.sub_layer_h_spin.value(), 2.4, abs_tol=1e-3)

        # Add L4 -> 4 layers, then remove L4 -> back to 3 layers
        win.btn_sub_add_layer.click()
        app.processEvents()
        assert len(win.doc.primary_surface.substrate.layers) == 4
        assert len(win._sub_layer_pills) == 4
        win.btn_sub_del_layer.click()
        app.processEvents()
        assert len(win.doc.primary_surface.substrate.layers) == 3
    finally:
        win.close()
