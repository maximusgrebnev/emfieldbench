"""Tests for Stage 1: Apple Silicon Metal GPU solver (``gpu_metal``),
``show_experimental_solvers`` toggle & platform-aware dropdown filtering,
and per-item Ground environment tooltips & compact active hints.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from antfieldbench.analysis.derived import swr_from_zin
from antfieldbench.presets import BUILTIN_PRESETS, preset_document
from antfieldbench.settings import (
    AppSettings,
    load_settings,
    save_settings,
    visible_backend_groups,
)
from antfieldbench.solver import get_backend
from antfieldbench.solver.gpu_metal import (
    device as metal_dev,
)
from antfieldbench.solver.gpu_metal import (
    metal_bridge,
    metal_status,
)
from antfieldbench.solver.protocol import SolveProblem, SolverOptions

_PRESETS_BY_KEY = {e["key"]: e for e in BUILTIN_PRESETS}


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Metal test")
def test_gpu_metal_status_and_parity_wire_and_surface():
    """On Apple Silicon, gpu_metal compiles via clang, reports unified memory,
    and matches galerkin_pws / rwg_surface well within 0.1% Zin & SWR parity."""
    metal_dev._reset_metal_status_cache()
    st = metal_status()
    assert st["available"] is True
    assert st["metal_gpu"] is True
    assert st["mode"] == "metal_gpu"
    assert isinstance(st["device"], str) and st["device"]
    assert int(st["unified_memory_bytes"]) > 0

    metal = get_backend("gpu_metal")
    pws = get_backend("galerkin_pws")
    rwg = get_backend("rwg_surface")

    for key in (
        "dipole_20m",
        "yagi_5el_20m",
        "qfh_noaa_137",
        "vertical_20m",
        "ocfd_40_20_10m",
    ):
        doc = preset_document(_PRESETS_BY_KEY[key])
        ref = pws.solve(
            SolveProblem(doc, doc.meta.freq_hz),
            SolverOptions(backend="galerkin_pws"),
        )
        got = metal.solve(
            SolveProblem(doc, doc.meta.freq_hz),
            SolverOptions(backend="gpu_metal"),
        )
        rel_z = abs(got.zin - ref.zin) / abs(ref.zin)
        swr_ref = swr_from_zin(ref.zin, 50.0)
        swr_got = swr_from_zin(got.zin, 50.0)
        rel_swr = abs(swr_got - swr_ref) / swr_ref
        assert rel_z < 1e-3, f"{key}: rel_z={rel_z:.3e}"
        assert rel_swr < 1e-3, f"{key}: rel_swr={rel_swr:.3e}"
        assert got.diagnostics["solve_residual_rel"] <= 1e-6
        assert got.diagnostics["metal"]["mode"] == "metal_gpu"
        assert got.diagnostics["metal"]["metal_kernel_calls"] >= 1
        assert got.provenance.backend == "gpu_metal"

    for key in ("surface_patch_2450", "surface_bowtie_2450"):
        doc = preset_document(_PRESETS_BY_KEY[key])
        ref = rwg.solve(
            SolveProblem(doc, doc.meta.freq_hz),
            SolverOptions(backend="rwg_surface"),
        )
        got = metal.solve(
            SolveProblem(doc, doc.meta.freq_hz),
            SolverOptions(backend="gpu_metal"),
        )
        rel_z = abs(got.zin - ref.zin) / abs(ref.zin)
        swr_ref = swr_from_zin(ref.zin, 50.0)
        swr_got = swr_from_zin(got.zin, 50.0)
        rel_swr = abs(swr_got - swr_ref) / swr_ref
        assert rel_z < 1e-3, f"{key}: rel_z={rel_z:.3e}"
        assert rel_swr < 1e-3, f"{key}: rel_swr={rel_swr:.3e}"
        assert got.diagnostics["solve_residual_rel"] <= 1e-6
        assert got.diagnostics["is_surface"] is True
        assert got.diagnostics["metal"]["mode"] == "metal_gpu"
        assert got.provenance.backend == "gpu_metal"


def test_gpu_metal_accelerate_fallback_and_non_macos_refusal(monkeypatch):
    """When Metal library loading fails on macOS, falls back cleanly to
    Accelerate CPU; on non-macOS hosts, reports unavailable and refuses."""
    metal_dev._reset_metal_status_cache()
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(metal_dev, "metal_device_info", lambda: None)
    monkeypatch.setattr(metal_bridge, "load_metal_library", lambda: None)
    st = metal_status()
    assert st["available"] is True
    assert st["metal_gpu"] is False
    assert st["mode"] == "accelerate_fallback"

    metal = get_backend("gpu_metal")
    pws = get_backend("galerkin_pws")
    doc_w = preset_document(_PRESETS_BY_KEY["dipole_20m"])
    ref_w = pws.solve(
        SolveProblem(doc_w, doc_w.meta.freq_hz),
        SolverOptions(backend="galerkin_pws"),
    )
    got_w = metal.solve(
        SolveProblem(doc_w, doc_w.meta.freq_hz),
        SolverOptions(backend="gpu_metal"),
    )
    assert got_w.diagnostics["metal"]["mode"] == "accelerate_fallback"
    assert abs(got_w.zin - ref_w.zin) / abs(ref_w.zin) < 1e-10

    rwg = get_backend("rwg_surface")
    doc_s = preset_document(_PRESETS_BY_KEY["surface_bowtie_2450"])
    ref_s = rwg.solve(
        SolveProblem(doc_s, doc_s.meta.freq_hz),
        SolverOptions(backend="rwg_surface"),
    )
    got_s = metal.solve(
        SolveProblem(doc_s, doc_s.meta.freq_hz),
        SolverOptions(backend="gpu_metal"),
    )
    assert got_s.diagnostics["metal"]["mode"] == "accelerate_fallback"
    assert abs(got_s.zin - ref_s.zin) / abs(ref_s.zin) < 1e-10

    metal_dev._reset_metal_status_cache()
    monkeypatch.setattr(sys, "platform", "linux")
    st_lin = metal_status()
    assert st_lin["available"] is False
    assert st_lin["mode"] == "unavailable"
    with pytest.raises(NotImplementedError, match="only available on macOS"):
        metal.solve(
            SolveProblem(doc_w, doc_w.meta.freq_hz),
            SolverOptions(backend="gpu_metal"),
        )
    metal_dev._reset_metal_status_cache()


def test_visible_backend_groups_platform_matrix():
    """Verify platform-aware Internal / Experimental / External grouping."""
    # macOS default (show_experimental=False): gpu_metal visible, CUDA hidden
    g_mac = visible_backend_groups(
        show_experimental=False, platform_name="darwin", metal_available=True
    )
    assert [k for k, _ in g_mac] == [
        "backend_grp_internal",
        "backend_grp_external",
    ]
    assert g_mac[0][1] == (
        "galerkin_pws",
        "rwg_surface",
        "galerkin_dense",
        "gpu_metal",
    )
    assert g_mac[1][1] == ("nec2c",)

    # macOS advanced (show_experimental=True): Experimental section revealed
    g_mac_exp = visible_backend_groups(
        show_experimental=True, platform_name="darwin", metal_available=True
    )
    assert [k for k, _ in g_mac_exp] == [
        "backend_grp_internal",
        "backend_grp_experimental",
        "backend_grp_external",
    ]
    assert g_mac_exp[1][1] == ("matrix_free", "hmat", "gpu_dense")

    # macOS pinned experimental project keeps only that solver visible
    g_mac_pin = visible_backend_groups(
        show_experimental=False,
        platform_name="darwin",
        metal_available=True,
        pinned_backend="hmat",
    )
    assert [k for k, _ in g_mac_pin] == [
        "backend_grp_internal",
        "backend_grp_experimental",
        "backend_grp_external",
    ]
    assert g_mac_pin[1][1] == ("hmat",)

    # Linux with CUDA: gpu_dense in Internal, gpu_metal absent
    g_lin_cuda = visible_backend_groups(
        show_experimental=False, platform_name="linux", cuda_available=True
    )
    assert "gpu_dense" in g_lin_cuda[0][1]
    assert "gpu_metal" not in g_lin_cuda[0][1]

    # Linux without CUDA: neither gpu_metal nor gpu_dense in default view
    g_lin_cpu = visible_backend_groups(
        show_experimental=False, platform_name="linux", cuda_available=False
    )
    assert g_lin_cpu[0][1] == (
        "galerkin_pws",
        "rwg_surface",
        "galerkin_dense",
    )


def test_settings_toggle_pinned_project_and_ground_tooltips(tmp_path: Path):
    """GUI tests for:
    - show_experimental_solvers default Off, live toggle On/Off, persistence;
    - opening a project referencing an experimental backend pins it temporarily;
    - per-item ToolTipRole & active one-line Ground hint in EN and RU.
    """
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from antfieldbench.ui.main_window import build_main_window

    # Settings persistence
    cfg = tmp_path / "settings.json"
    s0 = AppSettings()
    assert s0.show_experimental_solvers is False
    save_settings(AppSettings(show_experimental_solvers=True), cfg)
    assert load_settings(cfg).show_experimental_solvers is True

    app = QApplication.instance() or QApplication([])
    win = build_main_window(
        settings=AppSettings(default_backend="galerkin_pws"),
        auto_compute=False,
    )
    try:
        sdlg = win.open_settings()
        opt = win.open_optimizer()
        app.processEvents()

        # Default Off: no "(Experimental)" items in any dropdown
        for combo in (win.backend_combo, sdlg.cb_backend, opt.backend_combo):
            labels = combo.backend_labels()
            assert not any("(Experimental)" in lbl for lbl in labels)
            if sys.platform == "darwin":
                assert "gpu_metal" in combo.backend_codes()
                assert combo.is_backend_enabled("gpu_metal") is True

        # Toggle On live -> Experimental Solvers group appears in all 3 combos
        sdlg.sw_show_experimental.setChecked(True)
        app.processEvents()
        for combo in (win.backend_combo, sdlg.cb_backend, opt.backend_combo):
            codes = combo.backend_codes()
            assert "hmat" in codes
            assert "matrix_free" in codes
            assert "gpu_dense" in codes
            assert "reference_dense" not in codes
            assert "mixed_dense" not in codes
            assert "auto" not in codes
            assert any(
                combo.is_group_header(i)
                and "Experimental Solvers" in combo.itemText(i)
                for i in range(combo.count())
            )

        # Toggle back Off -> hidden again
        sdlg.sw_show_experimental.setChecked(False)
        app.processEvents()
        for combo in (win.backend_combo, sdlg.cb_backend, opt.backend_combo):
            assert "hmat" not in combo.backend_codes()

        # Opening a project whose results used 'hmat' pins it temporarily
        doc = preset_document(_PRESETS_BY_KEY["dipole_20m"])
        dd = doc.to_dict()
        dd["results"] = [{"provenance": {"backend": "hmat"}, "zin": [73.0, 0.0]}]
        proj_file = tmp_path / "exp_proj.afb.json"
        proj_file.write_text(json.dumps(dd), encoding="utf-8")
        assert win.open_project(str(proj_file)) is True
        app.processEvents()
        assert win.backend_combo.current_backend() == "hmat"
        assert "hmat" in win.backend_combo.backend_codes()
        assert win._settings.show_experimental_solvers is False

        # Loading a preset clears the temporary experimental pin
        win._load_preset_by_key("dipole_20m", force_auto=False)
        app.processEvents()
        assert "hmat" not in win.backend_combo.backend_codes()
        assert win.backend_combo.current_backend() == "galerkin_pws"

        # Ground environment per-item tooltips & active hint (EN + RU)
        model = win.gnd_kind_combo.model()
        for code, needle in (
            ("free", "Reference mode without ground reflections"),
            ("perfect", "Lossless infinite metallic ground plane"),
            ("real", "Models reflections and soil losses"),
        ):
            idx = win.gnd_kind_combo.findData(code)
            tip = model.item(idx).data(Qt.ItemDataRole.ToolTipRole)
            assert needle in str(tip)

        win.gnd_kind_combo.setCurrentIndex(win.gnd_kind_combo.findData("free"))
        app.processEvents()
        assert "zero ground reflections" in win.gnd_hint_lbl.text()
        assert "Reference mode" in win.gnd_kind_combo.toolTip()

        win.gnd_kind_combo.setCurrentIndex(win.gnd_kind_combo.findData("real"))
        app.processEvents()
        assert "soil loss" in win.gnd_hint_lbl.text()

        win.gnd_kind_combo.setCurrentIndex(win.gnd_kind_combo.findData("perfect"))
        app.processEvents()
        assert "infinite metal plane" in win.gnd_hint_lbl.text()

        # RU localization updates both item tooltips and active hint
        win.set_lang("ru")
        win.gnd_kind_combo.setCurrentIndex(win.gnd_kind_combo.findData("perfect"))
        app.processEvents()
        assert "зеркальных расчётов" in win.gnd_hint_lbl.text()
        idx_free = win.gnd_kind_combo.findData("free")
        assert "Эталонный режим" in str(
            model.item(idx_free).data(Qt.ItemDataRole.ToolTipRole)
        )

        # Surface doc keeps both rwg_surface and gpu_metal enabled on macOS
        win.set_lang("en")
        win._load_preset_by_key("surface_patch_2450", force_auto=False)
        app.processEvents()
        assert win.backend_combo.is_backend_enabled("rwg_surface") is True
        if sys.platform == "darwin":
            assert win.backend_combo.is_backend_enabled("gpu_metal") is True
        assert win.backend_combo.is_backend_enabled("galerkin_pws") is False
    finally:
        win.close()


def test_preset_reference_specs_complete_and_compare_dialog(monkeypatch):
    """All 56 built-in presets have textbook/datasheet target values, and
    CompareSolversDialog includes gpu_metal when available + renders target card."""
    from PySide6.QtWidgets import QApplication

    from antfieldbench.preset_references import (
        PRESET_REFERENCE_SPECS,
        preset_reference_spec,
    )
    from antfieldbench.ui import compare_dialog as cmp_mod
    from antfieldbench.ui.main_window import build_main_window

    req_fields = ("zin", "swr", "gain_dbi", "fb_db", "source", "note")
    for entry in BUILTIN_PRESETS:
        key = entry["key"]
        assert key in PRESET_REFERENCE_SPECS, f"missing ref spec for {key}"
        spec = PRESET_REFERENCE_SPECS[key]
        for fld in req_fields:
            assert isinstance(spec.get(fld), str) and spec[fld].strip(), (
                f"{key}.{fld} is empty"
            )

    # Fallback lookup by title works cleanly
    by_title = preset_reference_spec(
        None, title="Half-wave dipole, 20 m band"
    )
    assert by_title is not None and by_title["key"] == "dipole_20m"
    assert preset_reference_spec(None, title="My Custom Scratch Antenna") is None

    # run_solver_comparison includes gpu_metal iff Metal is available
    dip_doc = preset_document(_PRESETS_BY_KEY["dipole_20m"])
    monkeypatch.setattr(cmp_mod, "is_metal_available", lambda: False)
    rows_no_metal = cmp_mod.run_solver_comparison(dip_doc, dip_doc.meta.freq_hz, 50.0)
    assert all(r["backend"] != "gpu_metal" for r in rows_no_metal)

    if sys.platform == "darwin":
        monkeypatch.setattr(cmp_mod, "is_metal_available", lambda: True)
        rows_metal = cmp_mod.run_solver_comparison(dip_doc, dip_doc.meta.freq_hz, 50.0)
        m_row = next(r for r in rows_metal if r["backend"] == "gpu_metal")
        p_row = next(r for r in rows_metal if r["backend"] == "galerkin_pws")
        assert m_row["status"] == "ok"
        assert abs(m_row["zin"] - p_row["zin"]) / abs(p_row["zin"]) < 1e-3

    # include_experimental=False hides experimental solvers; True includes PWS matrix_free & hmat
    exp_codes = ("matrix_free", "hmat")
    rows_std = cmp_mod.run_solver_comparison(
        dip_doc, dip_doc.meta.freq_hz, 50.0, include_experimental=False
    )
    assert all(r["backend"] not in exp_codes for r in rows_std)
    prog_events: list[tuple[int, int, str, str]] = []
    rows_exp = cmp_mod.run_solver_comparison(
        dip_doc,
        dip_doc.meta.freq_hz,
        50.0,
        include_experimental=True,
        progress_cb=lambda s, t, b, m: prog_events.append((s, t, b, m)),
    )
    assert all(r["backend"] not in ("reference_dense", "mixed_dense") for r in rows_exp)
    for ec in exp_codes:
        er = next(r for r in rows_exp if r["backend"] == ec)
        assert er["status"] == "ok", (ec, er.get("error"))
        assert er["formulation"] == "AFB-EFIE-PWS-3.0", ec
    assert len(prog_events) == len(rows_exp) + 1
    assert prog_events[-1][2] == ""
    assert prog_events[-1][0] == prog_events[-1][1]
    assert [e[0] for e in prog_events[:-1]] == list(range(1, len(rows_exp) + 1))

    # GUI CompareSolversDialog target banner & progress bar in EN & RU
    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        win._load_preset_by_key("yagi_10el_70cm", force_auto=False)
        dlg = win.open_compare_dialog()
        dlg.show()
        app.processEvents()
        assert dlg.ref_spec is not None
        assert dlg.ref_spec["key"] == "yagi_10el_70cm"
        assert not dlg.ref_card.isHidden()
        assert "13.0–14.5" in dlg.lbl_ref_metrics.text()
        assert "NBS TN-688" in dlg.lbl_ref_title.text()

        # Progress bar displays per-solver progress and hides on finish
        dlg._on_progress(3, 5, "rwg_surface", "1x")
        assert not dlg.progress_bar.isHidden()
        assert 4 <= dlg.progress_bar.value() <= 95
        assert "3/5" in dlg.lbl_status.text()
        win.set_lang("ru")
        dlg._on_progress(3, 5, "rwg_surface", "1x")
        assert "Расчёт 3/5" in dlg.lbl_status.text()
        dlg._on_finished([])
        assert dlg.progress_bar.isHidden()
        assert dlg.progress_bar.value() == 100

        assert "Справочный ориентир" in dlg.lbl_ref_title.text()
        assert "Усиление: 13.0–14.5 дБи" in dlg.lbl_ref_metrics.text()

        win.new_project()
        win.set_lang("en")
        dlg._refresh_reference_banner()
        assert dlg.ref_spec is None
        assert dlg.ref_card.isHidden()
        dlg.close()
    finally:
        win.close()


def test_stage2_preset_ground_audit_and_helix_screens(tmp_path: Path):
    """Verify Stage 2 preset ground audit & explicit helix wire-grid screens:
    - dipole_20m remains Free Space reference;
    - 6 audited HF presets default to Real Ground with >= 0.1 λ clearance and
      'Real Ground' in both preset_label and title;
    - gps_l1_helix and helix_6turn_2450 run in Free Space with a centered
      0.96 λ 3-ring wire-grid ground reflector (97 wires);
    - printed CLI commands replay to bit-exact model hashes.
    """
    import shlex

    from antfieldbench import cli
    from antfieldbench.constants import C0
    from antfieldbench.discretization.segment import discretize_document
    from antfieldbench.fields.farfield import compute_far_field
    from antfieldbench.io.project import load_project
    from antfieldbench.model.hashing import document_model_hash

    # 1. dipole_20m stays Free Space textbook reference
    d20 = preset_document(_PRESETS_BY_KEY["dipole_20m"])
    assert d20.ground.mode == "free"

    pws = get_backend("galerkin_pws")

    # 2. 6 audited HF presets -> Real Ground with >= 0.1 λ clearance
    hf_real_keys = (
        "dipole_40m",
        "dipole_10m",
        "fan_80_20m",
        "fan_40_20_10m",
        "invv_20m",
        "quad_2el_10m",
    )
    for key in hf_real_keys:
        entry = _PRESETS_BY_KEY[key]
        assert "real ground" in entry["preset_label"].lower(), key
        assert "real ground" in entry["title"].lower(), key
        doc = preset_document(entry)
        assert doc.ground.mode == "real", key
        assert doc.audit()[0] == [], key
        lam = C0 / float(doc.meta.freq_hz)
        min_z = min(
            min(w.p1.z, w.p2.z) for ant in doc.antennas for w in ant.wires
        )
        assert min_z >= 0.1 * lam, f"{key}: min_z={min_z:.3f} < {0.1 * lam:.3f}"

        sol = pws.solve(
            SolveProblem(doc, doc.meta.freq_hz),
            SolverOptions(backend="galerkin_pws"),
        )
        assert sol.diagnostics["solve_residual_rel"] <= 1e-6
        assert sol.zin.real > 0.0
        if sys.platform == "darwin":
            msol = get_backend("gpu_metal").solve(
                SolveProblem(doc, doc.meta.freq_hz),
                SolverOptions(backend="gpu_metal"),
            )
            assert abs(msol.zin - sol.zin) / abs(sol.zin) < 1e-3

        # CLI replay matches exact model hash
        out_p = tmp_path / f"{key}.afb.json"
        argv = shlex.split(entry["cli"])
        argv[argv.index("OUT")] = str(out_p)
        argv.append("--force")
        assert cli.main(argv[1:]) == 0, (key, entry["cli"])
        reloaded = load_project(out_p)
        assert document_model_hash(reloaded) == document_model_hash(doc), key

    # 3. Axial-mode helices -> Free Space + 0.96 λ 3-ring wire-grid reflector
    for key in ("gps_l1_helix", "helix_6turn_2450"):
        entry = _PRESETS_BY_KEY[key]
        doc = preset_document(entry)
        assert doc.ground.mode == "free", key
        assert doc.audit()[0] == [], key
        assert len(doc.antennas[0].wires) == 97, key

        sol = pws.solve(
            SolveProblem(doc, doc.meta.freq_hz),
            SolverOptions(backend="galerkin_pws"),
        )
        mod = discretize_document(doc, doc.meta.freq_hz)
        ds = compute_far_field(
            mod,
            sol.effective_currents(),
            sol.provenance,
            zin=sol.zin,
            feed_segment=int(mod.feeds[0].segment),
            zenith_step_deg=15.0,
            azimuth_step_deg=15.0,
        )
        swr = swr_from_zin(sol.zin, doc.setup.zref_ohm)
        assert swr < 2.0, (key, sol.zin, swr)
        assert ds.extras["peak_pol_sense"] == "RHCP", key
        assert ds.extras["peak_ar_db"] < 1.0, (key, ds.extras["peak_ar_db"])
        assert ds.extras["max_gain_dbi"] > 8.0, (key, ds.extras["max_gain_dbi"])
        assert ds.extras["fb_db"] > 5.0, (key, ds.extras["fb_db"])

        out_p = tmp_path / f"{key}.afb.json"
        argv = shlex.split(entry["cli"])
        argv[argv.index("OUT")] = str(out_p)
        argv.append("--force")
        assert cli.main(argv[1:]) == 0, (key, entry["cli"])
        reloaded = load_project(out_p)
        assert document_model_hash(reloaded) == document_model_hash(doc), key
