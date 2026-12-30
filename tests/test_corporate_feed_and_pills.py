"""Tests for corporate feed S-parameter cascade, 3D RWG corporate templates/presets,
upgraded catalog search, and non-truncating option pill chips."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from emfieldbench.ai.tools import dispatch_tool
from emfieldbench.analysis.corporate_feed import (
    hammerstad_microstrip_z0,
    qwt_two_port_s,
    synthesize_microstrip_line,
)
from emfieldbench.analysis.multiport import (
    check_passivity,
    check_reciprocity,
    compute_s_params,
)
from emfieldbench.io.project import save_project
from emfieldbench.presets import find_preset, preset_document


def test_hammerstad_microstrip_and_qwt_physics() -> None:
    for z_t in (50.0, 70.71, 100.0):
        res = synthesize_microstrip_line(z_t, 5.8e9, eps_r=3.55, substrate_h_mm=0.508)
        z_chk, eps_eff = hammerstad_microstrip_z0(res["w_over_h"], 3.55)
        assert abs(z_chk - z_t) < 0.05
        assert 1.0 < eps_eff < 3.55
        assert res["width_mm"] > 0.0 and res["length_mm"] > 0.0

    # Exact quarter-wave impedance transformer: Z_qwt = sqrt(50 * 150) matches 150 Ω -> 50 Ω
    z_qwt = math.sqrt(50.0 * 150.0)
    s11, s12, s21, s22 = qwt_two_port_s(z_qwt, 50.0, electrical_length_deg=90.0)
    s_mat = np.array([[s11, s12], [s21, s22]], dtype=np.complex128)
    assert np.allclose(s_mat.conj().T @ s_mat, np.eye(2), atol=1e-12)
    gamma_load = (150.0 - 50.0) / (150.0 + 50.0)
    gamma_in = s11 + (s12 * s21 * gamma_load) / (1.0 - s22 * gamma_load)
    assert abs(gamma_in) < 1e-12


def test_em_corporate_feed_cascade_on_cad_array(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    cad_path = repo_root / "examples" / "cad_meshes" / "vivaldi_eggcrate_2x2_5800mhz_mm.obj"
    proj_path = tmp_path / "eggcrate.emfb.json"
    imp = dispatch_tool(
        "em_import_cad_mesh",
        {
            "mesh_path": str(cad_path),
            "out_path": str(proj_path),
            "freq_hz": 5.8e9,
            "unit": "mm",
        },
    )
    assert imp["ok"] is True

    r_dir = dispatch_tool(
        "em_corporate_feed",
        {"project_path": str(proj_path), "topology": "wilkinson"},
    )
    assert r_dir["ok"] is True
    assert r_dir["n_ports"] == 12
    assert r_dir["power_budget"]["conservation_residual"] < 1e-12

    applied_path = tmp_path / "eggcrate_corp_qwt.emfb.json"
    r_qwt = dispatch_tool(
        "em_corporate_feed",
        {
            "project_path": str(proj_path),
            "topology": "wilkinson",
            "branch_qwt_z_ohm": "auto",
            "apply_out_path": str(applied_path),
        },
    )
    assert r_qwt["ok"] is True
    assert r_qwt["common_port"]["swr"] < 1.15
    assert r_qwt["common_port"]["swr"] < r_dir["common_port"]["swr"]
    assert r_qwt["power_budget"]["total_efficiency_pct"] > 95.0
    assert r_qwt["power_budget"]["conservation_residual"] < 1e-12
    assert applied_path.is_file()
    assert r_qwt["coupled_farfield"]["max_gain_dbi"] > 10.0

    r_tj = dispatch_tool(
        "em_corporate_feed",
        {
            "project_path": str(proj_path),
            "topology": "t_junction",
            "branch_qwt_z_ohm": "auto",
        },
    )
    assert r_tj["ok"] is True
    assert r_tj["power_budget"]["p_dissipated_isolation_resistors"] == 0.0
    assert r_tj["power_budget"]["conservation_residual"] < 1e-12


def test_corporate_array_and_divider_presets_full_wave(tmp_path: Path) -> None:
    # 1. Single-port 1x4 corporate-fed microstrip patch array preset
    p_arr = find_preset("patch_corp_1x4_5800")
    assert p_arr is not None
    doc_arr = preset_document(p_arr)
    arr_file = tmp_path / "patch_corp_1x4.emfb.json"
    save_project(doc_arr, arr_file)
    sol = dispatch_tool("em_solve", {"project_path": str(arr_file), "include_farfield": True})
    assert sol["ok"] is True
    assert sol["swr"] < 1.6
    assert sol["max_gain_dbi"] > 14.0
    assert sol["fb_db"] > 18.0

    # 2. Full-wave 3-port 1-to-2 and 5-port 1-to-4 microstrip power dividers
    for key, expected_ports, max_s11, s21_lo, s21_hi in [
        ("corp_divider_1to2_5800", 3, -15.0, -3.8, -2.9),
        ("corp_divider_1to4_5800", 5, -14.0, -7.2, -5.8),
    ]:
        p_div = find_preset(key)
        assert p_div is not None
        doc_div = preset_document(p_div)
        sp = compute_s_params(doc_div, float(doc_div.meta.freq_hz), backend_name="rwg_surface")
        assert sp.n_ports == expected_ports
        ok_r, _ = check_reciprocity(sp.s_params, tol=1e-6)
        ok_p, _, _ = check_passivity(sp.s_params)
        assert ok_r is True and ok_p is True
        sdb = sp.s_db()
        assert float(sdb[0, 0]) < max_s11
        for k in range(1, expected_ports):
            assert s21_lo < float(sdb[k, 0]) < s21_hi


def test_em_list_catalog_corporate_feed_discovery() -> None:
    res_p = dispatch_tool("em_list_catalog", {"kind": "presets", "query": "corporate feed"})
    assert res_p["ok"] is True
    keys = {p["key"] for p in res_p["presets"]}
    assert "patch_corp_1x4_5800" in keys
    assert "corp_divider_1to2_5800" in keys
    assert "corp_divider_1to4_5800" in keys
    assert any("em_corporate_feed" in s for s in res_p.get("feed_network_tools", []))

    res_d = dispatch_tool("em_list_catalog", {"kind": "presets", "query": "power divider"})
    assert res_d["ok"] is True and res_d["preset_count"] >= 2

    res_t = dispatch_tool("em_list_catalog", {"kind": "templates", "query": "corporate"})
    assert "corporate_power_divider" in res_t["surface_templates"]


def test_ask_user_card_option_pill_never_clips_demibold() -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtGui import QFont, QFontMetrics
    from PySide6.QtWidgets import QApplication

    from emfieldbench.ui.copilot_panel import _AskUserCardWidget

    app = QApplication.instance() or QApplication([])
    label = "Evaluate a corporate feed and multi-port excitation"
    card = _AskUserCardWidget(
        {
            "title": "Next step",
            "questions": [{"question": "Choose?", "options": [label]}],
        },
        pal={"is_dark": False, "text": "#111", "muted": "#666", "accent": "#2E8BFF"},
    )
    try:
        card.resize(620, 180)
        card.show()
        app.processEvents()
        btn = card._rows[0]["buttons"][0]
        btn.setChecked(True)
        app.processEvents()
        f = QFont(btn.font())
        f.setPixelSize(11)
        f.setWeight(QFont.Weight.DemiBold)
        adv = QFontMetrics(f).horizontalAdvance(label)
        assert btn.width() >= adv + 30
    finally:
        card.close()


def test_solve_inspect_sparams_extent_realized_gain_and_compaction(tmp_path) -> None:
    import json
    import math

    from emfieldbench.ai.context import _deterministic_compact_summary
    from emfieldbench.ai.guides import (
        ANTENNA_METHODOLOGY_INSTRUCTIONS,
        render_optimization_guide,
    )

    proj = str(tmp_path / "dipole.emfb.json")
    built = dispatch_tool(
        "em_build_template",
        {"template": "dipole", "freq_hz": 145e6, "out_path": proj},
    )
    assert built["ok"] is True

    insp = dispatch_tool("em_inspect_project", {"project_path": proj})
    assert insp["ok"] is True
    assert "extent_mm" in insp and len(insp["extent_mm"]) == 3
    assert max(insp["extent_mm"]) > 800.0  # ~1 m half-wave 145 MHz dipole
    assert "bbox_mm" in insp and "min" in insp["bbox_mm"] and "max" in insp["bbox_mm"]

    sol = dispatch_tool(
        "em_solve", {"project_path": proj, "freq_hz": 145e6, "include_farfield": True}
    )
    assert sol["ok"] is True
    assert "extent_mm" in sol and sol["extent_mm"] == insp["extent_mm"]
    assert sol["mismatch_loss_db"] is not None and sol["mismatch_loss_db"] <= 0.0
    assert sol["realized_gain_dbi"] is not None
    assert math.isclose(
        sol["realized_gain_dbi"],
        sol["max_gain_dbi"] + sol["mismatch_loss_db"],
        rel_tol=1e-6,
        abs_tol=1e-6,
    )

    # Multi-port S-params: tarc_db, tarc_mismatch_loss_db & negative Re(Z_active) note
    sotm = str(tmp_path / "sotm_2x2.emfb.json")
    b2 = dispatch_tool(
        "em_build_template",
        {"template": "patch_seq_rot_array", "freq_hz": 5.8e9, "out_path": sotm},
    )
    assert b2["ok"] is True
    sp = dispatch_tool(
        "em_s_params",
        {
            "project_path": sotm,
            "freq_hz": 5.8e9,
            "include_mimo": False,
            "weights": "1@0deg,0.05@180deg,1@0deg,0.05@180deg",
        },
    )
    assert sp["ok"] is True
    assert sp["tarc_db"] is not None
    assert sp["tarc_mismatch_loss_db"] is not None and sp["tarc_mismatch_loss_db"] <= 0.0
    if any(v is None for v in sp["active_swr"]):
        assert "active_impedance_note" in sp and "Re(Z_active)" in sp["active_impedance_note"]

    # Compaction preserves extent_mm, realized_gain_dbi, and active_impedance_note
    summary = _deterministic_compact_summary(
        [
            {"role": "user", "content": "Maximize broadside gain"},
            {"role": "tool", "name": "em_solve", "content": json.dumps(sol)},
            {
                "role": "tool",
                "name": "em_s_params",
                "content": json.dumps(
                    {
                        "ok": True,
                        "tarc": 0.59,
                        "tarc_mismatch_loss_db": -1.87,
                        "active_impedance_note": "Port(s) [2, 4] have negative Re(Z_active)",
                    }
                ),
            },
        ]
    )
    assert "extent_mm=" in summary
    assert "realized_gain_dbi=" in summary
    assert "tarc_mismatch_loss_db=-1.87" in summary
    assert "Re(Z_active)" in summary

    # Guides contain stop-rule and realized-gain / extent instructions
    opt_guide = render_optimization_guide()
    assert "realized_gain_dbi" in ANTENNA_METHODOLOGY_INSTRUCTIONS
    assert "extent_mm" in ANTENNA_METHODOLOGY_INSTRUCTIONS
    assert "0.05 dB" in ANTENNA_METHODOLOGY_INSTRUCTIONS
    assert "Stop-rule on flat plateaus" in opt_guide
    assert "realized_gain_dbi" in opt_guide
