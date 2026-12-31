"""AFB-14 verification suite: Validity Audit, 1-Click Mesh Convergence & Hardware Benchmarks."""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from emfieldbench.ai.tools_core import em_solve
from emfieldbench.ai.tools_extended import em_verify_mesh
from emfieldbench.analysis.convergence import (
    refine_document_for_convergence,
    verify_mesh_convergence,
)
from emfieldbench.analysis.trust import audit_validity_envelope
from emfieldbench.benchmarks.hardware import (
    discover_hardware_cards,
    format_hardware_benchmark_markdown,
    load_hardware_card,
    run_hardware_benchmarks,
    write_hardware_benchmark_plot,
)
from emfieldbench.cli import main as cli_main
from emfieldbench.io.cad_mesh import CadMeshData, find_feed_edge_nearest_xyz, validate_rwg_mesh
from emfieldbench.io.project import save_project
from emfieldbench.io.report import collect_report_data, write_pdf_report
from emfieldbench.model.builders import build_dipole, build_imported_mesh_document
from emfieldbench.model.errors import ModelGuardError
from emfieldbench.presets import find_preset, preset_document
from emfieldbench.solver import get_backend
from emfieldbench.solver.protocol import Provenance, Solution, SolveProblem, SolverOptions

ROOT = Path(__file__).resolve().parents[1]
DECK_U41 = ROOT / "benchmarks" / "bakeoffs" / "decks" / "free_u41.emfb.json"


# ---------------------------------------------------------------------------
# 1. Headless purity & Explicit Validity Envelope Audit
# ---------------------------------------------------------------------------


def test_afb14_headless_modules_have_zero_gui_imports() -> None:
    """AFB-14 core modules never import PySide6, pyvista, or vtk."""
    for rel in (
        "src/emfieldbench/analysis/trust.py",
        "src/emfieldbench/analysis/convergence.py",
        "src/emfieldbench/benchmarks/hardware.py",
    ):
        text = (ROOT / rel).read_text(encoding="utf-8")
        for forbidden in ("PySide6", "pyvista", "import vtk", "from vtk"):
            assert forbidden not in text, f"{rel} imports forbidden GUI module {forbidden!r}"


def test_validity_audit_trusted_wire_and_pathological_flags() -> None:
    """Validity audit passes clean dipole and flags coarse, thick, and low-Fresnel models."""
    doc = preset_document(find_preset("dipole_20m"))
    sol = get_backend("galerkin_pws").solve(
        SolveProblem(document=doc, freq_hz=doc.meta.freq_hz), SolverOptions()
    )
    audit = audit_validity_envelope(
        doc, doc.meta.freq_hz, solution=sol, farfield_extras={"power_balance_rel": 5e-4}
    )
    assert audit.status == "trusted"
    assert audit.badge_label == "TRUSTED"
    assert audit.n_fail == 0 and audit.n_warn == 0

    # Coarse wire (Δ > λ/5 -> fail: 15 m / 3 = 5 m = 0.234 λ @ 14.05 MHz)
    coarse = build_dipole(14.05e6, length_m=15.0, radius_mm=1.0, seg=3)
    a_coarse = audit_validity_envelope(coarse)
    assert a_coarse.status == "warning"
    assert any(f.code == "wire_seg_too_coarse" and f.severity == "fail" for f in a_coarse.findings)

    # Thick wire aspect violation (a/Δ > 0.50 -> fail)
    thick = build_dipole(14.05e6, length_m=10.0, radius_mm=300.0, seg=41)
    a_thick = audit_validity_envelope(thick)
    assert a_thick.status == "warning"
    assert any(
        f.code == "wire_aspect_ratio_exceeded" and f.severity == "fail"
        for f in a_thick.findings
    )

    # Low real-ground antenna (0.14 λ < 0.20 λ) without Sommerfeld Z -> warn; Sommerfeld clears it
    low_gnd = build_dipole(
        14.05e6, length_m=10.0, radius_mm=1.0, seg=21, height_m=3.0, ground_mode="real"
    )
    a_fresnel = audit_validity_envelope(low_gnd)
    assert any(
        f.code == "real_ground_low_height_fresnel" and f.severity == "warn"
        for f in a_fresnel.findings
    )
    low_somm = replace(
        low_gnd, setup=replace(low_gnd.setup, ground_impedance_mode="sommerfeld")
    )
    a_somm = audit_validity_envelope(low_somm)
    assert not any(f.code == "real_ground_low_height_fresnel" for f in a_somm.findings)


def test_validity_audit_surface_pec_disclosure_and_tamper_invariants() -> None:
    """Planar 3D patch emits PEC-substrate info; tampered residual/PB/Zin trigger fail."""
    doc = preset_document(find_preset("surface_patch_2450"))
    audit = audit_validity_envelope(doc)
    assert audit.model_kind == "surface"
    assert any(f.code == "pec_substrate_approx" and f.severity == "info" for f in audit.findings)

    # Tamper tests: negative Re(Zin), high residual, and 8% lossless power-balance drift
    doc_w = preset_document(find_preset("dipole_20m"))
    bad_sol = Solution(
        zin=complex(-2.5, 10.0),
        currents=np.ones(21, dtype=np.complex128),
        provenance=Provenance(
            solver="test",
            backend="galerkin_pws",
            formulation="AFB-EFIE-PWS-3.0",
            precision="fp64",
            model_hash="sha256:0",
            emfieldbench_version="0.2.1",
        ),
        diagnostics={"solve_residual_rel": 0.05},
    )
    tampered = audit_validity_envelope(
        doc_w,
        doc_w.meta.freq_hz,
        solution=bad_sol,
        farfield_extras={"power_balance_rel": 0.08},
    )
    assert tampered.status == "warning"
    codes = {f.code for f in tampered.findings if f.severity == "fail"}
    assert {"non_passive_zin", "solver_residual_high", "power_balance_drift_fail"} <= codes

    # Lossy real ground does NOT trigger a false lossless power-balance fail
    real_doc = build_dipole(
        14.05e6, length_m=10.0, radius_mm=1.0, seg=21, height_m=5.0, ground_mode="real"
    )
    ok_sol = replace(bad_sol, zin=complex(65.0, 0.0), diagnostics={"solve_residual_rel": 1e-12})
    a_lossy = audit_validity_envelope(
        real_doc,
        real_doc.meta.freq_hz,
        solution=ok_sol,
        farfield_extras={"power_balance_rel": 0.25},
    )
    assert not any(f.code == "power_balance_drift_fail" for f in a_lossy.findings)
    assert any(f.code == "dissipated_power_accounting" for f in a_lossy.findings)


# ---------------------------------------------------------------------------
# 2. 1-Click Mesh Convergence Verification (Wire, Parametric 3D, Imported CAD)
# ---------------------------------------------------------------------------


def test_mesh_convergence_wire_and_cp_surface() -> None:
    """1-click verification converges cleanly on dipole_20m and patch_truncated_cp_915."""
    doc_w = preset_document(find_preset("dipole_20m"))
    rep_w = verify_mesh_convergence(doc_w, backend="galerkin_pws", factor=1.4)
    assert rep_w.verdict == "converged"
    assert rep_w.passed is True
    assert rep_w.refined.unknowns > rep_w.baseline.unknowns
    assert rep_w.delta_s11_db < 0.2
    assert rep_w.delta_zin_rel < 0.02
    assert rep_w.delta_gain_db is not None and rep_w.delta_gain_db < 0.05
    assert "CONVERGED" in rep_w.compact_stamp("en")
    assert "СХОДИТСЯ" in rep_w.compact_stamp("ru")

    doc_cp = preset_document(find_preset("patch_truncated_cp_915"))
    rep_cp = verify_mesh_convergence(doc_cp, backend="rwg_surface", factor=1.4)
    assert rep_cp.refined.unknowns > rep_cp.baseline.unknowns
    assert rep_cp.delta_ar_db is not None and rep_cp.delta_ar_db < 0.5
    assert rep_cp.delta_gain_db is not None and rep_cp.delta_gain_db < 0.25
    assert rep_cp.verdict in ("converged", "marginal")

    # Short-stub wire antenna (J-Pole) clamps stub wires safely at Δ/a >= 8 instead of failing
    doc_jp = preset_document(find_preset("jpole_2m"))
    rep_jp = verify_mesh_convergence(doc_jp, backend="galerkin_pws", factor=1.4)
    assert rep_jp.refined.unknowns > rep_jp.baseline.unknowns
    assert rep_jp.refinement_details.get("clamped_wires")
    assert math.isfinite(rep_jp.refined.zin_ohm.real)

    # 77 GHz series-fed radar patch refines natively via optional mesh_subdiv
    doc_rad = preset_document(find_preset("radar_series_patch_1x8_77g"))
    ref_rad, meta_rad = refine_document_for_convergence(doc_rad, factor=1.4)
    assert meta_rad["strategy"] == "surface_param_refinement"
    assert ref_rad.antennas[0].surface is not None
    assert ref_rad.antennas[0].surface.params.get("mesh_subdiv") == 2.0

    # Parametric 3D surface already at max mesh_subdiv ceiling (e.g. subdiv=4)
    # performs a clean Richardson step-back check (subdiv 3 vs 4) without T-junction errors!
    doc_hex = preset_document(find_preset("leo_ku_hex_aesa_19el"))
    ant_h = doc_hex.antennas[0]
    assert ant_h.surface is not None
    p_max = dict(ant_h.surface.params)
    p_max["mesh_subdiv"] = 4.0
    doc_max = replace(
        doc_hex,
        antennas=[replace(ant_h, surface=replace(ant_h.surface, params=p_max))],
    )
    alt_doc, meta_max = refine_document_for_convergence(doc_max, factor=1.4)
    assert meta_max["strategy"] == "surface_param_coarsen_check"
    assert meta_max["direction"] == "coarsen"
    assert alt_doc.antennas[0].surface is not None
    assert alt_doc.antennas[0].surface.params["mesh_subdiv"] == 3.0


def test_mesh_convergence_imported_cad_conformal_1to4_subdivision() -> None:
    """Imported CAD mesh refines via conformal 1-to-4 midpoint subdivision preserving feed slit."""
    # Build a small flat strip dipole (L = 0.46λ @ 1 GHz, W = 0.04λ, 6x1 quad grid -> 12 tris)
    f_hz = 1.0e9
    lam = 299792458.0 / f_hz
    xs = np.linspace(-0.23 * lam, 0.23 * lam, 7)
    ys = np.array([-0.02 * lam, 0.02 * lam])
    verts = np.array([[x, y, 0.0] for x in xs for y in ys], dtype=np.float64)
    tris = []
    for i in range(6):
        v00, v01 = 2 * i, 2 * i + 1
        v10, v11 = 2 * (i + 1), 2 * (i + 1) + 1
        tris.append([v00, v10, v11])
        tris.append([v00, v11, v01])
    tris_arr = np.asarray(tris, dtype=np.int64)
    edges, _ = validate_rwg_mesh(verts, tris_arr, freq_hz=f_hz)
    feed_idx, _dist = find_feed_edge_nearest_xyz(verts, edges, (0.0, 0.0, 0.0))
    mesh = CadMeshData(
        vertices_m=verts,
        triangles=tris_arr,
        source_format="stl",
        unit_scale_m=1.0,
    )
    doc = build_imported_mesh_document(
        mesh,
        freq_hz=f_hz,
        feeds=[{"edge_idx": feed_idx, "voltage_v": 1.0, "phase_deg": 0.0}],
        name="cad-strip-test",
    )

    ref_doc, meta = refine_document_for_convergence(doc, factor=1.4)
    assert meta["strategy"] == "surface_1to4_subdivision"
    assert meta["param_changes"]["triangles"] == [12.0, 48.0]
    assert ref_doc.antennas[0].surface is not None
    # Original 1 feed edge splits into 2 contiguous half-edges forming the same slit port
    assert len(ref_doc.antennas[0].surface.feeds) == 2

    rep = verify_mesh_convergence(doc, backend="rwg_surface")
    assert rep.baseline.n_triangles == 12
    assert rep.refined.n_triangles == 48
    assert math.isfinite(rep.refined.zin_ohm.real) and rep.refined.zin_ohm.real > 10.0
    assert rep.delta_gain_db is not None and rep.delta_gain_db < 0.25


# ---------------------------------------------------------------------------
# 3. Public Measured-Hardware & Cross-Solver Benchmark Suite
# ---------------------------------------------------------------------------


def test_hardware_benchmarks_pass_refuse_tamper_and_plot(tmp_path: Path) -> None:
    """All 6 runnable IEEE/NBS cards pass, 2 dielectric cards refuse, tamper fails, plot works."""
    cards = discover_hardware_cards()
    assert len(cards) >= 8

    results = run_hardware_benchmarks(run_cross_solver=False)
    by_id = {r.card_id: r for r in results}
    passed_ids = [r.card_id for r in results if r.status == "passed"]
    refused_ids = [r.card_id for r in results if r.status == "refused"]
    assert len(passed_ids) == 6, [r.to_dict() for r in results]
    assert set(refused_ids) == {
        "hw-007-mie-dielectric-sphere-ref",
        "hw-008-rogers-patch-substrate-ref",
    }
    assert all(r.status in ("passed", "refused") for r in results)
    assert "AFB-15" in by_id["hw-007-mie-dielectric-sphere-ref"].message

    md = format_hardware_benchmark_markdown(results)
    assert "hw-001-nbs-yagi-5el" in md and "REFUSED" in md

    plot_path = write_hardware_benchmark_plot(results, tmp_path / "hw_overlay.png")
    assert plot_path.is_file() and plot_path.stat().st_size > 4000

    # Tamper check: corrupting problem block must fail model_hash verification
    orig = json.loads(cards[0].read_text(encoding="utf-8"))
    orig["problem"]["tampered"] = True
    bad_card_path = tmp_path / "hw-999-tampered.json"
    bad_card_path.write_text(json.dumps(orig), encoding="utf-8")
    loaded = load_hardware_card(bad_card_path)
    with pytest.raises(ModelGuardError, match="model_hash mismatch"):
        loaded.verify_model_hash()


# ---------------------------------------------------------------------------
# 4. CLI, PDF Report Dossier & MCP / AI Tools
# ---------------------------------------------------------------------------


def test_cli_verify_mesh_trust_audit_hw_bench_and_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI commands verify-mesh, trust-audit, hw-bench, and report --verify-mesh succeed."""
    rc = cli_main(["verify-mesh", str(DECK_U41), "--json"])
    assert rc == 0
    vm_data = json.loads(capsys.readouterr().out)
    assert vm_data["kind"] == "mesh_convergence"
    assert vm_data["verdict"] == "converged"
    assert vm_data["baseline_audit"]["status"] == "trusted"

    rc = cli_main(["trust-audit", str(DECK_U41), "--json"])
    assert rc == 0
    ta_data = json.loads(capsys.readouterr().out)
    assert ta_data["status"] == "trusted"

    plot_png = tmp_path / "cli_hw.png"
    rc = cli_main(["hw-bench", "--no-cross-solver", "--plot", str(plot_png), "--json"])
    assert rc == 0
    hw_data = json.loads(capsys.readouterr().out)
    assert hw_data["n_passed"] == 6 and hw_data["n_refused"] == 2
    assert plot_png.is_file() and plot_png.stat().st_size > 4000

    pdf_en = tmp_path / "dossier_en.pdf"
    rc = cli_main(
        ["report", str(DECK_U41), "--verify-mesh", "--out", str(pdf_en), "--json"]
    )
    assert rc == 0
    rep_data = json.loads(capsys.readouterr().out)
    assert rep_data["validity_audit"]["status"] == "trusted"
    assert rep_data["mesh_convergence"]["verdict"] == "converged"
    assert pdf_en.read_bytes()[:5] == b"%PDF-"

    # Also verify Russian PDF rendering with validity + convergence sections
    pdf_ru = tmp_path / "dossier_ru.pdf"
    doc = preset_document(find_preset("dipole_20m"))
    payload_ru = collect_report_data(
        doc, backend="galerkin_pws", sweep_points=3, include_convergence=True
    )
    write_pdf_report(payload_ru, pdf_ru, lang="ru")
    assert pdf_ru.read_bytes()[:5] == b"%PDF-"


def test_ai_tools_verify_mesh_and_solve_validity(tmp_path: Path) -> None:
    """em_verify_mesh returns convergence + audit; em_solve includes validity_status."""
    proj = tmp_path / "dip.emfb.json"
    save_project(preset_document(find_preset("dipole_20m")), proj)

    s_res = em_solve(str(proj))
    assert s_res["ok"] is True
    assert s_res["validity_status"] == "trusted"
    assert s_res["validity_warnings"] == []

    v_res = em_verify_mesh(str(proj), backend="galerkin_pws")
    assert v_res["ok"] is True
    assert v_res["verdict"] == "converged"
    assert v_res["baseline_audit"]["status"] == "trusted"


# ---------------------------------------------------------------------------
# 5. Offscreen GUI Trust Badge, Verify Mesh Button & Dialog
# ---------------------------------------------------------------------------


def test_gui_trust_badge_and_verify_mesh_dialog() -> None:
    """Offscreen GUI shows Trust pill, Verify Mesh button, and opens 3-tab dialog cleanly."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window()
    try:
        win.show()
        app.processEvents()
        assert hasattr(win, "trust_pill_lbl")
        assert hasattr(win, "trust_lbl")
        assert hasattr(win, "btn_verify_mesh")

        doc = preset_document(find_preset("dipole_20m"))
        win._adopt(doc, None, "test")
        app.processEvents()
        assert win.trust_pill_lbl.isVisible()
        assert win.trust_pill_lbl.text() == win.T("trust_pill_trusted")

        # Retranslate to RU -> zero EN text on pill
        win.set_lang("ru")
        app.processEvents()
        assert win.trust_pill_lbl.text() == win.T("trust_pill_trusted")

        # Switch back to EN + Sodium Vapor theme -> pill stays cleanly styled
        win.set_lang("en")
        win.set_theme("sodium_amber")
        app.processEvents()
        assert win.trust_pill_lbl.isVisible()

        # Open VerifyMeshDialog and populate a convergence report directly
        dlg = win.open_verify_mesh_dialog(initial_tab=0, auto_run=False)
        assert dlg is not None
        assert dlg.close_btn.text() == "Close"
        assert dlg.conv_progress.objectName() == "ViewProgress"
        assert dlg.hw_progress.objectName() == "ViewProgress"
        assert dlg.tabs.count() == 3
        rep = verify_mesh_convergence(doc, backend="galerkin_pws")
        dlg._on_conv_finished(rep)
        app.processEvents()
        assert win._last_convergence_report is rep
        assert "CONVERGED" in win.trust_lbl.text()
        assert dlg.conv_table.rowCount() >= 8
        assert dlg.apply_refined_btn.isEnabled() is True

        # Verify Apply Refined Mesh updates active document cleanly with Undo history
        orig_hash = win.doc.to_dict()
        dlg.apply_refined_btn.click()
        app.processEvents()
        assert win.doc.to_dict() != orig_hash
        assert len(win._undo_stack) >= 1

        # Re-open dialog to test Save Overlay Plot Cancel guard
        dlg = win.open_verify_mesh_dialog(initial_tab=2, auto_run=False)
        assert dlg is not None

        # Canceling Save Overlay Plot (even with a macOS-style stray reject) must NOT close dlg
        from unittest.mock import patch

        dlg._hw_results = run_hardware_benchmarks(
            [discover_hardware_cards()[1]], run_cross_solver=False
        )
        dlg.show()
        app.processEvents()

        def _fake_cancel(*_args, **_kwargs):
            dlg.reject()
            return ("", "")

        with patch(
            "emfieldbench.ui.verify_mesh_dialog.QFileDialog.getSaveFileName",
            side_effect=_fake_cancel,
        ):
            dlg._save_hardware_plot()
        dlg.reject()  # stray queued reject immediately after sheet dismiss
        app.processEvents()
        assert dlg.isVisible() is True
        dlg.close()
    finally:
        win.close()
        app.processEvents()
