"""Tests for AFB-08 — REW-Inspired Interactive Chart UI & Waterfall."""
from __future__ import annotations

import json
import math
import threading
from pathlib import Path

import numpy as np
import pytest


def _qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _preset_doc(key: str):
    from emfieldbench.presets import find_preset, preset_document

    entry = find_preset(key)
    assert entry is not None, f"preset {key!r} not found"
    return preset_document(entry)


def _make_sweep(freqs_hz: np.ndarray, zin: complex = 50.0 + 0.0j):
    from emfieldbench.analysis.derived import swr_from_zin
    from emfieldbench.analysis.sweep import SweepDataset, SweepPoint

    swr = swr_from_zin(zin, 50.0)
    pts = tuple(
        SweepPoint(
            freq_hz=float(f),
            zin_ohm=zin,
            swr=swr,
            zref_ohm=50.0,
            n_segments=21,
            solve_seconds=0.01,
            backend="galerkin_pws",
            precision="fp64",
            model_hash="abc123",
            formulation="AFB-EFIE-PWS-3.0",
            emfieldbench_version="0.1.1",
            max_gain_dbi=2.15,
        )
        for f in freqs_hz
    )
    return SweepDataset(
        points=pts,
        zref_ohm=50.0,
        far_field=True,
        design_freq_hz=float(freqs_hz[len(freqs_hz) // 2]),
        backend="galerkin_pws",
        precision="fp64",
        formulation="AFB-EFIE-PWS-3.0",
        emfieldbench_version="0.1.1",
    )


def test_headless_purity():
    forbidden = (
        "PySide6",
        "pyvista",
        "vtk",
        "matplotlib",
        "pywt",
        "emfieldbench.ui",
    )
    for rel in (
        "src/emfieldbench/analysis/band_strip.py",
        "src/emfieldbench/analysis/waterfall.py",
    ):
        text = Path(rel).read_text(encoding="utf-8")
        for token in forbidden:
            assert f"import {token}" not in text, (rel, token)
            assert f"from {token}" not in text, (rel, token)


def test_band_strip_overlaps_and_label_threshold():
    from emfieldbench.analysis.band_strip import BANDS, overlaps

    assert len(BANDS) == 12
    inside = overlaps(BANDS, 14.05, 14.30)
    assert len(inside) == 1
    assert inside[0].band.name == "20m"
    assert inside[0].show_label is True

    spanning = overlaps(BANDS, 6.5, 15.0)
    assert [ov.band.name for ov in spanning] == ["40m", "20m"]

    assert overlaps(BANDS, 10.0, 12.0) == []

    edge = overlaps(BANDS, 14.35, 15.0)
    assert any(ov.band.name == "20m" for ov in edge)
    ov20 = next(ov for ov in edge if ov.band.name == "20m")
    assert ov20.width_frac == pytest.approx(0.0)
    assert ov20.show_label is False

    wide = overlaps(BANDS, 1.0, 100.0)
    by_name = {ov.band.name: ov for ov in wide}
    assert by_name["20m"].show_label is False
    assert by_name["6m"].show_label is True


def test_crosshair_interpolation_midpoint_and_out_of_range():
    from emfieldbench.analysis.band_strip import (
        interpolate_sweep_readout,
        interpolate_trace,
    )

    xs = [14.0, 14.2]
    ys = [50.0, 70.0]
    assert interpolate_trace(xs, ys, 14.1) == pytest.approx(60.0, abs=1e-9)
    assert interpolate_trace(xs, ys, 13.9) is None
    assert interpolate_trace(xs, ys, 14.3) is None

    readout = interpolate_sweep_readout(
        [14.0, 14.2], [50.0, 70.0], [-10.0, 10.0], [1.2, 2.0], 14.1
    )
    assert readout is not None
    assert readout["r_ohm"] == pytest.approx(60.0, abs=1e-9)
    assert readout["x_ohm"] == pytest.approx(0.0, abs=1e-9)
    assert readout["swr"] == pytest.approx(1.6, abs=1e-9)
    assert (
        interpolate_sweep_readout(
            [14.0, 14.2], [50.0, 70.0], [-10.0, 10.0], [1.2, 2.0], 13.5
        )
        is None
    )
    assert (
        interpolate_sweep_readout(
            [14.0, 14.2], [50.0, 70.0], [-10.0, 10.0], [1.2, 2.0], 14.5
        )
        is None
    )


def test_load_reactance_resonance_and_solver_zin_shift():
    pytest.importorskip("PySide6")
    from emfieldbench.formulation.loads import load_impedance
    from emfieldbench.model.document import AntennaDocument
    from emfieldbench.solver import get_backend
    from emfieldbench.solver.protocol import SolveProblem, SolverOptions
    from emfieldbench.ui.load_cards import load_reactance_curve

    f0 = 14.15e6
    l_h = 2.0e-6
    c_f = 1.0 / ((2.0 * math.pi * f0) ** 2 * l_h)
    rlc_load = {
        "kind": "rlc",
        "wire": 1,
        "pulse": "C0",
        "params": {"l_h": l_h, "c_f": c_f, "r_ohm": 5.0},
    }
    _freqs, xs = load_reactance_curve(rlc_load, f0, span_frac=0.20, n_pts=41)
    assert len(xs) == 41
    assert abs(xs[20]) < 1e-6 * float(np.nanmax(np.abs(xs)))

    backend = get_backend("galerkin_pws")

    def solve_with(loads):
        dd = _preset_doc("dipole_20m").to_dict()
        dd["antennas"][0]["loads"] = list(loads)
        doc = AntennaDocument.from_dict(dd)
        return backend.solve(
            SolveProblem(document=doc, freq_hz=f0),
            SolverOptions(backend="galerkin_pws"),
        )

    z0 = complex(solve_with([]).zin)
    z_rlc = complex(solve_with([rlc_load]).zin)
    trap_load = {
        "kind": "trap",
        "wire": 1,
        "pulse": "C0",
        "params": {"l_uh": 2.0, "c_pf": 40.0, "q": 100.0},
    }
    z_trap = complex(solve_with([trap_load]).zin)

    omega = 2.0 * math.pi * f0
    z_rlc_exp = load_impedance("rlc", rlc_load["params"], omega)
    assert abs((z_rlc - z0) - z_rlc_exp) < 1.5

    z_trap_exp = load_impedance("trap", trap_load["params"], omega)
    assert abs((z_trap - z0) - z_trap_exp) < 2.5


def test_cwt_spectrogram_decaying_sinusoid_ridge_and_tdr():
    from emfieldbench.analysis.tdr import compute_tdr_profile
    from emfieldbench.analysis.waterfall import (
        compute_tdr_spectrogram,
        cwt_spectrogram,
    )

    dt = 1e-9
    n = 256
    t = np.arange(n) * dt
    f0 = 120e6
    h = np.exp(-t / 40e-9) * np.cos(2.0 * math.pi * f0 * t)
    spec = cwt_spectrogram(h, dt)
    assert spec.power.shape == (len(spec.scales), n)
    i_true = int(np.argmin(np.abs(spec.freqs_hz - f0)))
    i_peak = int(np.argmin(np.abs(spec.freqs_hz - spec.peak_freq_hz())))
    assert abs(i_peak - i_true) <= 1
    json.dumps(spec.to_dict())

    freqs_sweep = np.linspace(10e6, 200e6, 32)
    gamma = 0.25 * np.exp(-1j * 2.0 * np.pi * freqs_sweep * 10e-9)
    prof = compute_tdr_profile(freqs_sweep, gamma, z0_ohm=50.0)
    tdr_spec = compute_tdr_spectrogram(prof)
    assert tdr_spec.power_db.shape == (48, len(prof.impulse))
    assert np.all(np.isfinite(tdr_spec.power_db))


def test_pattern_waterfall_wire_surface_and_cancel():
    from emfieldbench.analysis.waterfall import compute_pattern_waterfall
    from emfieldbench.model.errors import ComputeCancelled

    doc = _preset_doc("dipole_20m")
    res = compute_pattern_waterfall(
        doc, [13.8e6, 14.15e6, 14.5e6], cut="az", step_deg=30.0
    )
    assert res.gain_dbi.shape == (3, 12)
    assert res.fb_grid_db.shape == (3, 12)
    assert np.all(np.diff(res.freqs_hz) > 0)
    json.dumps(res.to_dict())
    assert len(res.to_csv().strip().splitlines()) == 3 * 12 + 1

    patch = _preset_doc("patch_truncated_cp_915")
    res2 = compute_pattern_waterfall(
        patch, [905.0e6, 915.0e6], cut="E", step_deg=45.0
    )
    assert res2.gain_dbi.shape == (2, 8)
    assert res2.backend == "rwg_surface"

    ev = threading.Event()
    ev.set()
    with pytest.raises(ComputeCancelled):
        compute_pattern_waterfall(
            doc, [13.8e6, 14.5e6], cut="az", step_deg=30.0, cancel_event=ev
        )


def test_cli_pattern_waterfall_json_csv_and_guards(tmp_path, capsys):
    from emfieldbench.cli import main as cli_main
    from emfieldbench.io.project import save_project

    proj = tmp_path / "dip.emfb.json"
    save_project(_preset_doc("dipole_20m"), proj)
    csv_path = tmp_path / "pattern.csv"
    rc = cli_main(
        [
            "pattern-waterfall",
            str(proj),
            "--range",
            "13.8e6",
            "14.5e6",
            "3",
            "--cut",
            "az",
            "--step",
            "30",
            "--out",
            str(csv_path),
            "--json",
        ]
    )
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data["gain_dbi"]) == 3
    assert len(data["angles_deg"]) == 12
    assert csv_path.exists()

    # Refuses overwrite without --force
    rc = cli_main(
        [
            "pattern-waterfall",
            str(proj),
            "--range",
            "13.8e6",
            "14.5e6",
            "3",
            "--cut",
            "az",
            "--step",
            "30",
            "--out",
            str(csv_path),
        ]
    )
    assert rc == 2

    # Invalid reversed frequency range -> rc 2
    rc = cli_main(
        [
            "pattern-waterfall",
            str(proj),
            "--range",
            "15e6",
            "14e6",
            "3",
            "--cut",
            "az",
            "--step",
            "30",
        ]
    )
    assert rc == 2


def test_gui_offscreen_legend_band_ribbon_tdr_waterfall_and_load_cards():
    app = _qapp()
    from emfieldbench.ui.main_window import build_main_window

    win = build_main_window(auto_compute=False)
    try:
        win._load_preset_by_key("dipole_20m", force_auto=False)
        app.processEvents()
        doc = win.doc
        dd = doc.to_dict()
        dd["antennas"][0]["loads"] = [
            {
                "kind": "rlc",
                "wire": 1,
                "pulse": "C0",
                "params": {"l_h": 2.0e-6, "c_f": 1.0e-10, "r_ohm": 5.0},
            },
            {
                "kind": "trap",
                "wire": 1,
                "pulse": "B3",
                "params": {"l_uh": 2.0, "c_pf": 40.0, "q": 100.0},
            },
            {
                "kind": "laplace",
                "wire": 1,
                "pulse": "E-3",
                "params": {"a": [10.0, 0.0], "b": [1.0, 0.0]},
            },
        ]
        assert win.apply_candidate(dd, "add test loads")
        app.processEvents()

        assert len(win.load_cards_strip.cards) == 3
        laplace_card = win.load_cards_strip.cards[2]
        assert laplace_card.stepper_buttons == {}

        # Step L on RLC card -> exact +0.1 uH change & 1 undo snapshot
        rlc_card = win.load_cards_strip.cards[0]
        original_l = float(win.doc.antennas[0].loads[0].params["l_h"])
        undo_before = len(win._undo_stack)
        rlc_card.stepper_buttons["l_uh"][1].click()
        app.processEvents()
        assert float(win.doc.antennas[0].loads[0].params["l_h"]) == pytest.approx(
            original_l + 1e-7, abs=1e-12
        )
        assert len(win._undo_stack) == undo_before + 1
        assert win.undo()
        assert float(win.doc.antennas[0].loads[0].params["l_h"]) == pytest.approx(
            original_l, abs=1e-12
        )

        # Bypass removes load from doc on next solve, un-bypass restores it
        count_before = len(win.doc.antennas[0].loads)
        win.load_cards_strip.cards[0].bypass_chk.setChecked(True)
        app.processEvents()
        assert len(win.doc.antennas[0].loads) == count_before - 1
        # Bypassed card remains visible as dimmed card at the end
        bypassed_cards = [c for c in win.load_cards_strip.cards if c.bypassed]
        assert len(bypassed_cards) == 1
        bypassed_cards[0].bypass_chk.setChecked(False)
        app.processEvents()
        assert len(win.doc.antennas[0].loads) == count_before

        # Legend strip has 4 trace toggles + band strip toggle
        assert set(win.sweep_legend_strip.trace_checks) == {
            "unmatched",
            "mask",
            "matched",
            "reference",
        }
        assert win.sweep_legend_strip.band_strip_check is not None

        # Band ribbon shows ONLY overlapping bands
        ds_20m = _make_sweep(np.linspace(13.5e6, 14.5e6, 5))
        win.sweep_plot.set_sweep(ds_20m)
        assert [
            ov.band.name for ov in win.sweep_plot.visible_band_overlaps()
        ] == ["20m"]

        # Crosshair inside range activates readout; outside range clears silently
        win.sweep_plot.update_tracker_at(win.sweep_plot._ax_z, 14.0)
        assert win.sweep_legend_strip.is_crosshair_active() is True
        assert (
            win.sweep_plot.update_tracker_at(win.sweep_plot._ax_z, 12.0) is None
        )
        assert win.sweep_legend_strip.is_crosshair_active() is False

        ds_off = _make_sweep(np.linspace(10.0e6, 12.0e6, 5))
        win.sweep_plot.set_sweep(ds_off)
        assert win.sweep_plot.visible_band_overlaps() == []

        # TDR Morlet CWT spectrogram mode
        f_tdr = np.linspace(10e6, 200e6, 16)
        g_tdr = np.full(16, 0.2 + 0.0j)
        win.tdr_plot.set_sweep_data(f_tdr, g_tdr, 50.0)
        win.tdr_plot.set_view_mode("spectrogram")
        assert win.tdr_plot.spectrogram is not None

        # Pattern Waterfall — synced to Solve/Sweep points, auto-compute, Export menu
        assert not hasattr(win.waterfall_view, "run_btn")
        assert not hasattr(win.waterfall_view, "pts_spin")
        step_vals = [
            win.waterfall_view.step_combo.itemData(i)
            for i in range(win.waterfall_view.step_combo.count())
        ]
        assert step_vals == [1.0, 3.0, 5.0, 10.0, 15.0]
        assert win.waterfall_view.step_combo.currentData() == pytest.approx(5.0)
        # Equalized 26 px height across waterfall value selectors
        for w in (
            win.waterfall_view.style_combo,
            win.waterfall_view.floor_combo,
            win.waterfall_view.step_combo,
            win.waterfall_view.cut_combo,
            win.waterfall_view.metric_combo,
            win.waterfall_view.cmap_combo,
        ):
            assert w.height() == 26 or w.maximumHeight() == 26

        win.waterfall_view.step_combo.setCurrentIndex(4)  # 15 deg for fast test
        win.sw_start.setText("13.8")
        win.sw_stop.setText("14.5")
        win.sw_points.setText("5")
        win.tabs_out.setCurrentIndex(3)
        win.set_sweep_subview("waterfall")
        assert win.waterfall_view._external_runner is True
        assert win.wait_for_work(timeout_ms=30_000)
        assert win.waterfall_view.result is not None
        assert len(win.waterfall_view.result.freqs_hz) == 5
        req = win.waterfall_view.current_request()
        assert req["f_start_hz"] == pytest.approx(13.8e6, rel=1e-6)
        assert req["f_stop_hz"] == pytest.approx(14.5e6, rel=1e-6)
        assert req["n_pts"] == 5
        assert req["backend_name"] == win.backend_combo.current_backend()

        # Header Export dropdown visible & enabled with CSV + PNG actions and polished popup
        from PySide6.QtCore import Qt as _Qt

        assert win.wf_export_btn.isHidden() is False
        assert win.wf_export_btn.isEnabled() is True
        assert len(win.wf_export_menu.actions()) == 2
        assert win.wf_export_menu.testAttribute(
            _Qt.WidgetAttribute.WA_TranslucentBackground
        )
        assert bool(
            win.wf_export_menu.windowFlags() & _Qt.WindowType.FramelessWindowHint
        )

        # Unified progress bar drives banner, 3D View, and Waterfall together
        win._set_progress_ui(True, 42, "Computing pattern waterfall…")
        assert win.banner_progress.value() == 42
        assert win.v3d_progress_bar.value() == 42
        assert win.waterfall_view.progress_bar.value() == 42
        win._set_progress_ui(False, 0, "")
        assert win.waterfall_view.progress_bar.isVisible() is False

        assert win.waterfall_view.viewport.scene is not None
        assert win.waterfall_view.viewport.scene["kind"] == "waterfall"
        assert "Max:" in win.waterfall_view.hud_lbl.text()

        # 3D View display controls update Viewport3D options & scene floor live
        win.waterfall_view.style_combo.setCurrentIndex(2)  # triangulated
        win.waterfall_view.floor_combo.setCurrentIndex(4)  # 40 dB
        win.waterfall_view.chk_body.setChecked(True)
        win.waterfall_view.chk_ortho.setChecked(True)
        win.waterfall_view.pan_btn.click()
        app.processEvents()
        opts = win.waterfall_view.viewport.display_options
        assert opts["mesh_style"] == "triangulated"
        assert opts["waterfall_body"] is True
        assert opts["parallel_projection"] is True
        assert win.waterfall_view.viewport.nav_mode == "pan"
        assert win.waterfall_view.viewport.scene["db_floor"] == pytest.approx(40.0)

        # Metric switch rebuilds scene for F/B without re-solving
        win.waterfall_view.metric_combo.setCurrentIndex(1)  # fb
        app.processEvents()
        assert win.waterfall_view.viewport.scene["metric"] == "fb"

        # Changing Cut triggers automatic recompute
        win.waterfall_view.cut_combo.setCurrentIndex(1)  # E-plane
        win.waterfall_view.cut_combo.activated.emit(1)
        assert win.wait_for_work(timeout_ms=30_000)
        assert win.waterfall_view.result.cut == "E"

        # Language switch updates HUD & toolbar cleanly
        win.waterfall_view.set_lang("ru")
        assert "Макс:" in win.waterfall_view.hud_lbl.text()
        win.waterfall_view.set_lang("en")

        # 3D solid surface hides load cards cleanly & resolves surface backend
        win._load_preset_by_key("patch_truncated_cp_915", force_auto=False)
        app.processEvents()
        assert win.load_cards_strip.isVisible() is False
        _f1, _f2, _n, surf_b = win._resolve_waterfall_context()
        assert surf_b in ("rwg_surface", "gpu_metal", "gpu_dense", "hmat")
    finally:
        win.close()
        app.processEvents()


def test_waterfall_scene_and_offscreen_png_export(tmp_path):
    _qapp()
    pytest.importorskip("pyvista")
    from emfieldbench.analysis.waterfall import compute_pattern_waterfall
    from emfieldbench.ui.view3d import waterfall_scene
    from emfieldbench.ui.viewport_qt import Viewport3D, format_scene_summary

    doc = _preset_doc("yagi_5el_20m")
    res = compute_pattern_waterfall(
        doc, np.linspace(13.87e6, 14.43e6, 9), cut="az", step_deg=15.0
    )
    sc = waterfall_scene(res, metric="gain", db_floor=30.0)
    assert sc["kind"] == "waterfall"
    assert sc["n_freq"] == 9
    assert sc["n_angle"] == 24
    assert sc["surface"].n_points == 9 * 25  # wrapped 360 deg seam
    assert sc["body_surface"].n_points > sc["surface"].n_points
    assert sc["body_surface"].n_cells > sc["surface"].n_cells
    assert sc["ref_grid"] is not None
    freq_ticks = [t for _p, t in sc["tick_labels"] if "MHz" in t or "GHz" in t]
    assert len(freq_ticks) == 5
    assert len(set(freq_ticks)) == 5
    assert "Max:" in format_scene_summary(sc, lang="en")
    assert "Макс:" in format_scene_summary(sc, lang="ru")

    vp = Viewport3D()
    vp.show_scene(sc)
    out_png = tmp_path / "wf.png"
    assert vp.save_screenshot(str(out_png), width=640, height=480) is True
    data = out_png.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(data) > 5000

    vp.set_display_options(waterfall_body=True)
    out_body_png = tmp_path / "wf_body.png"
    assert vp.save_screenshot(str(out_body_png), width=640, height=480) is True
    assert out_body_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_results_header_export_all_chart_types_and_applicability(tmp_path):
    """RESULTS header Export ▾ adapts to every chart tab/sub-mode/geometry,
    hides when inapplicable, and writes valid PNG/CSV/STL/MIMO files."""
    app = _qapp()
    from emfieldbench.ui.main_window import build_main_window

    win = build_main_window(auto_compute=False)
    win.resize(1360, 860)
    win.show()
    app.processEvents()
    try:
        def _act_texts() -> list[str]:
            return [a.text() for a in win.results_export_menu.actions()]

        # 1. Wire preset before solve: Pattern disabled, 3D Wires enabled, Multi-Port hidden
        win._load_preset_by_key("yagi_5el_20m", force_auto=False)
        app.processEvents()
        win.tabs_out.setCurrentIndex(0)
        app.processEvents()
        assert win.results_export_btn.isHidden() is False
        assert win.results_export_btn.isEnabled() is False

        win.tabs_out.setCurrentIndex(1)
        win._switch_3d_mode("wires")
        app.processEvents()
        assert win.results_export_btn.isHidden() is False
        assert win.results_export_btn.isEnabled() is True
        assert _act_texts() == ["Export PNG…", "Export Wires Table…"]

        # Multi-Port on 1-port model: inapplicable -> Export button hidden
        win.tabs_out.setCurrentIndex(4)
        app.processEvents()
        assert win.results_export_btn.isHidden() is True

        # 2. Solve + sweep wire preset and verify every RESULTS chart tab
        win.tabs_out.setCurrentIndex(0)
        win.sw_points.setText("9")
        win.analyze_all()
        assert win.wait_for_work(timeout_ms=30_000)
        app.processEvents()

        # Tab 0: Pattern 2D
        win.tabs_out.setCurrentIndex(0)
        app.processEvents()
        assert win.results_export_btn.isHidden() is False
        assert win.results_export_btn.isEnabled() is True
        assert _act_texts() == [
            "Export PNG…",
            "Export Pattern Cut CSV…",
            "Export 3D Far-Field CSV…",
        ]
        pat_png = tmp_path / "pat2d.png"
        pat_csv = tmp_path / "pat_cut.csv"
        assert win.export_pattern_png(str(pat_png)) is True
        assert pat_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert win.export_pattern_cut_csv(str(pat_csv)) is True
        assert "angle_deg" in pat_csv.read_text(encoding="utf-8")

        # Tab 1: 3D View (Pattern 3D / Currents / Wires)
        win.tabs_out.setCurrentIndex(1)
        win._switch_3d_mode("pattern")
        app.processEvents()
        assert win.results_export_btn.isEnabled() is True
        assert _act_texts() == ["Export PNG…", "Export 3D Far-Field CSV…"]
        p3d_png = tmp_path / "pat3d.png"
        assert win.export_3d_png(str(p3d_png)) is True
        assert p3d_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        win._switch_3d_mode("currents")
        app.processEvents()
        assert win.results_export_btn.isEnabled() is True
        assert _act_texts() == ["Export PNG…", "Export Currents CSV…"]

        # Tab 2: Smith Chart (with sweep -> PNG + s1p + Sweep CSV)
        win.tabs_out.setCurrentIndex(2)
        app.processEvents()
        assert win.results_export_btn.isEnabled() is True
        assert _act_texts() == [
            "Export PNG…",
            "Export Touchstone (.s1p)…",
            "Export Sweep CSV…",
        ]
        sm_png = tmp_path / "smith.png"
        assert win.export_smith_png(str(sm_png)) is True
        assert sm_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        # Tab 3: Sweep -> Impedance/SWR, TDR Profile, TDR Wavelet, Pattern Waterfall
        win.tabs_out.setCurrentIndex(3)
        win.set_sweep_subview("impedance", auto_run=False)
        app.processEvents()
        assert win.results_export_btn.isEnabled() is True
        assert _act_texts() == [
            "Export PNG…",
            "Export Sweep CSV…",
            "Export Touchstone (.s1p)…",
        ]
        sw_png = tmp_path / "sweep.png"
        assert win.export_sweep_png(str(sw_png)) is True
        assert sw_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        win.set_sweep_subview("tdr", auto_run=False)
        win.tdr_plot.set_view_mode("profile")
        app.processEvents()
        assert win.results_export_btn.isEnabled() is True
        assert _act_texts() == ["Export PNG…", "Export TDR Profile CSV…"]
        tdr_png = tmp_path / "tdr.png"
        tdr_csv = tmp_path / "tdr.csv"
        assert win.export_tdr_png(str(tdr_png)) is True
        assert tdr_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert win.export_tdr_csv(str(tdr_csv)) is True
        assert "distance_m,time_ns,rho,impulse,z_ohm" in tdr_csv.read_text(
            encoding="utf-8"
        )

        win.tdr_plot.set_view_mode("spectrogram")
        app.processEvents()
        assert _act_texts() == ["Export PNG…", "Export Wavelet CSV…"]
        wav_csv = tmp_path / "wavelet.csv"
        assert win.export_tdr_csv(str(wav_csv)) is True
        assert "freq_mhz,time_ns,power_db" in wav_csv.read_text(encoding="utf-8")

        win.set_sweep_subview("waterfall", auto_run=False)
        app.processEvents()
        assert _act_texts() == ["Export CSV…", "Export PNG…"]

        # 3. 3D Surface multi-port preset: STL mesh, Surface Currents CSV, Multi-Port MIMO
        win._load_preset_by_key("patch_seq_rot_2x2_5800", force_auto=False)
        app.processEvents()
        win.tabs_out.setCurrentIndex(1)
        win._switch_3d_mode("wires")
        app.processEvents()
        assert win.results_export_btn.isEnabled() is True
        assert _act_texts() == ["Export PNG…", "Export 3D Mesh (.stl)…"]
        stl_path = tmp_path / "patch2x2.stl"
        assert win.export_surface_mesh_stl(str(stl_path)) is True
        stl_txt = stl_path.read_text(encoding="utf-8")
        assert stl_txt.startswith("solid ") and "facet normal" in stl_txt

        # Verify Surface Currents CSV when surface current data is present
        sc_cur = dict(win.viewport.scene)
        nt = int(sc_cur["n_triangles"])
        sc_cur["j_mag"] = np.linspace(0.1, 2.5, nt)
        sc_cur["max_j_a_per_m"] = 2.5
        sc_cur["rho_mag"] = np.linspace(1e-9, 5e-9, nt)
        win._v3d_mode = "currents"
        win.viewport.show_scene(sc_cur, reset_camera=False)
        win._refresh_v3d_hud()
        app.processEvents()
        assert _act_texts() == ["Export PNG…", "Export Surface Currents CSV…"]
        sc_csv = tmp_path / "surf_currents.csv"
        assert win.export_surface_currents_csv(str(sc_csv)) is True
        assert "abs_js_a_per_m,abs_rho_s_c_per_m2" in sc_csv.read_text(
            encoding="utf-8"
        )

        # Multi-Port / MIMO (4-port): visible & disabled before compute; after compute
        # shows .sNp + S-Matrix/MIMO CSV, and adds S-Param Chart PNG only when swept!
        win.tabs_out.setCurrentIndex(4)
        app.processEvents()
        assert win.results_export_btn.isHidden() is False
        assert win.results_export_btn.isEnabled() is False

        from emfieldbench.analysis.multiport import MimoReport, SParamsResult

        s_mat = np.eye(4, dtype=complex) * 0.25 + 0.05
        z_mat = np.eye(4, dtype=complex) * 50.0
        y_mat = np.eye(4, dtype=complex) / 50.0
        s_res = SParamsResult(
            freq_hz=5.8e9,
            zref_ohm=50.0,
            z_port=z_mat,
            y_port=y_mat,
            s_params=s_mat,
            active_z=[50.0 + 0.0j] * 4,
            active_swr=[1.2] * 4,
            weights=(1 + 0j, 1 + 0j, 1 + 0j, 1 + 0j),
        )
        mimo_rep = MimoReport(
            ecc=np.eye(4, dtype=float) * 0.01,
            diversity_gain_db=np.full((4, 4), 9.95),
            tarc=0.28,
            per_port_gains_dbi=(6.2, 6.2, 6.2, 6.2),
        )
        win._last_s_params = s_res
        win._last_mimo = mimo_rep
        win._last_s_sweep = []
        win._refresh_multiport_tab()
        app.processEvents()
        assert win.results_export_btn.isEnabled() is True
        assert _act_texts() == [
            "Export Touchstone (.sNp)…",
            "Export S-Matrix / MIMO CSV…",
        ]
        mp_csv = tmp_path / "multiport.csv"
        assert win.export_multiport_csv(str(mp_csv)) is True
        assert "port_i,port_j,s_mag_db" in mp_csv.read_text(encoding="utf-8")

        # Once S-parameter sweep exists, S-Param Chart PNG appears too!
        s_sw = [
            SParamsResult(
                freq_hz=f,
                zref_ohm=50.0,
                z_port=z_mat,
                y_port=y_mat,
                s_params=s_mat,
                active_z=[50.0 + 0.0j] * 4,
                active_swr=[1.2] * 4,
                weights=(1 + 0j, 1 + 0j, 1 + 0j, 1 + 0j),
            )
            for f in (5.7e9, 5.8e9, 5.9e9)
        ]
        win._last_s_sweep = s_sw
        win._refresh_multiport_tab()
        app.processEvents()
        assert _act_texts() == [
            "Export Touchstone (.sNp)…",
            "Export S-Matrix / MIMO CSV…",
            "Export S-Param Chart PNG…",
        ]
        sp_png = tmp_path / "sparam.png"
        assert win.export_multiport_sparam_png(str(sp_png)) is True
        assert sp_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        # 4. Russian localization updates button & dropdown cleanly
        win.set_lang("ru")
        app.processEvents()
        assert win.results_export_btn.text() == "Экспорт"
        assert all(
            any("\u0400" <= ch <= "\u04ff" for ch in txt) for txt in _act_texts()
        )
    finally:
        win.close()
        app.processEvents()
