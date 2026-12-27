"""AFB-03 — Post-Processing Trio tests: Feedline/Balun, 3D Phase Animation, I/Q Hotspots."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from emfieldbench import cli
from emfieldbench.analysis.feedline import (
    CABLE_PRESETS,
    FeedlineSpec,
    alpha_np_per_m,
    sweep_transform,
    transform,
)
from emfieldbench.analysis.hotspots import charge_density_per_wire, find_hotspots
from emfieldbench.discretization.segment import discretize_document
from emfieldbench.io.project import save_project
from emfieldbench.presets import find_preset, preset_document
from emfieldbench.solver import get_backend
from emfieldbench.solver.protocol import SolveProblem, SolverOptions

# ---------------------------------------------------------------------------
# 1. Feedline / Balun headless oracles & tamper guards
# ---------------------------------------------------------------------------


def test_feedline_identity_matched_loss_balun_and_extremes():
    freq = 14.15e6
    z_ant = 73.1 + 42.5j

    # ideal_50, L=0, 1:1 -> exact identity
    r0 = transform(z_ant, freq, FeedlineSpec("ideal_50", 0.0, "1:1", 50.0))
    assert r0.z_shack == z_ant
    assert r0.z_bal == z_ant
    assert r0.line_loss_db == 0.0
    assert r0.provenance["attenuation_law"] == "skin_sqrt_f_v0.2.0"
    assert r0.provenance["balun_model"] == "ideal_transformer"

    # 50 ohm load on any 50 ohm cable -> Z_shack == 50 ohm for all L (matched invariance)
    for key in ("ideal_50", "rg58", "rg213", "lmr400"):
        for length in (0.0, 5.0, 23.7, 100.0):
            r = transform(50.0 + 0j, freq, FeedlineSpec(key, length, "1:1", 50.0))
            assert abs(r.z_shack - 50.0) < 1e-11
            assert r.swr_shack == pytest.approx(1.0, abs=1e-11)

    # lossy line on 50 ohm load -> exact matched line_loss_db = -20*log10(exp(alpha*L))
    alpha = alpha_np_per_m("rg58", freq)
    length = 25.0
    r_loss = transform(50.0 + 0j, freq, FeedlineSpec("rg58", length, "1:1", 50.0))
    expected_loss = -20.0 * math.log10(math.exp(alpha * length))
    assert r_loss.line_loss_db == pytest.approx(expected_loss, abs=1e-9)
    assert r_loss.line_loss_db < 0.0
    assert r_loss.delivered_power_fraction == pytest.approx(
        math.exp(-2.0 * alpha * length), rel=1e-9
    )

    # balun 4:1 on Z_ant = 200 -> Z_bal = 50 -> matched at any L
    r_bal = transform(200.0 + 0j, freq, FeedlineSpec("rg58", 20.0, "4:1", 50.0))
    assert abs(r_bal.z_bal - 50.0) < 1e-12
    assert abs(r_bal.z_shack - 50.0) < 1e-11
    assert r_bal.swr_shack == pytest.approx(1.0, abs=1e-11)

    # delivered_power_fraction < 1 and strictly decreases with L on lossy cable
    p_short = transform(
        73.0 + 20j, freq, FeedlineSpec("rg58", 5.0, "1:1", 50.0)
    ).delivered_power_fraction
    p_mid = transform(
        73.0 + 20j, freq, FeedlineSpec("rg58", 20.0, "1:1", 50.0)
    ).delivered_power_fraction
    p_long = transform(
        73.0 + 20j, freq, FeedlineSpec("rg58", 60.0, "1:1", 50.0)
    ).delivered_power_fraction
    assert 0.0 < p_long < p_mid < p_short < 1.0

    # Quarter-wave lossless transformer (Z0=50, Z_L=100 -> Z_in=25) & short-circuit stub
    lam = 299792458.0 / 100e6
    r_qw = transform(100.0 + 0j, 100e6, FeedlineSpec("ideal_50", lam / 4.0, "1:1", 50.0))
    assert abs(r_qw.z_shack - 25.0) < 1e-9
    # Short at lambda/8 -> +j*Z0
    r_sc = transform(0.0 + 0j, 100e6, FeedlineSpec("ideal_50", lam / 8.0, "1:1", 50.0))
    assert abs(r_sc.z_shack - 50.0j) < 1e-9
    # Open (very high Z) at lambda/8 -> -j*Z0
    r_oc = transform(1e12 + 0j, 100e6, FeedlineSpec("ideal_50", lam / 8.0, "1:1", 50.0))
    assert abs(r_oc.z_shack - (-50.0j)) < 1e-6

    # sweep_transform does not mutate inputs
    pts = [(14.0e6, 65.0 - 15j), (14.15e6, 73.0 + 0j), (14.3e6, 82.0 + 18j)]
    res_list = sweep_transform(pts, FeedlineSpec("lmr400", 15.0, "1:1", 50.0))
    assert len(res_list) == 3
    assert pts[1][1] == 73.0 + 0j
    assert len(CABLE_PRESETS) == 6


def test_feedline_tamper_refusals():
    # Negative length
    with pytest.raises(ValueError, match="length_m"):
        transform(50 + 0j, 14e6, FeedlineSpec("rg58", -1.0, "1:1", 50.0))
    # Custom vf > 1.0
    with pytest.raises(ValueError, match="custom_vf"):
        transform(
            50 + 0j,
            14e6,
            FeedlineSpec(
                "custom",
                10.0,
                "1:1",
                50.0,
                custom_z0_ohm=50.0,
                custom_vf=1.5,
                custom_alpha_100mhz_db_per_100m=2.0,
            ),
        )
    # Unknown cable preset
    with pytest.raises(ValueError, match="unknown cable preset"):
        transform(50 + 0j, 14e6, FeedlineSpec("bogus_coax", 10.0, "1:1", 50.0))
    # Unknown balun ratio
    with pytest.raises(ValueError, match="unknown balun_ratio"):
        transform(50 + 0j, 14e6, FeedlineSpec("rg58", 10.0, "7:3", 50.0))
    # Non-positive zref
    with pytest.raises(ValueError, match="zref_ohm"):
        transform(50 + 0j, 14e6, FeedlineSpec("rg58", 10.0, "1:1", 0.0))


# ---------------------------------------------------------------------------
# 2. Hotspots headless oracles & tamper guards
# ---------------------------------------------------------------------------


def test_hotspots_dipole_and_uniform_wire():
    doc = preset_document(find_preset("dipole_20m"))
    freq = float(doc.meta.freq_hz)
    model = discretize_document(doc, freq)
    sol = get_backend("galerkin_pws").solve(
        SolveProblem(doc, freq), SolverOptions(backend="galerkin_pws")
    )

    rep = find_hotspots(model, sol.currents, top_n=3)
    assert rep.current_hotspots[0].pulse == "C0"
    # Charge maxima at the two open dipole ends
    top2_q_pulses = {rep.charge_hotspots[0].pulse, rep.charge_hotspots[1].pulse}
    assert top2_q_pulses == {"B0", "E0"}

    # Single straight wire with uniform current -> |q| == 0 everywhere interior, > 0 at ends
    uniform = np.full(model.n_segments, 1.0 + 0.0j, dtype=np.complex128)
    q_uni = charge_density_per_wire(model, uniform)
    assert np.allclose(q_uni[1:-1], 0.0, atol=1e-18)
    assert q_uni[0] > 0.0 and q_uni[-1] > 0.0

    # Refusals: empty / length mismatch / non-finite
    with pytest.raises(ValueError):
        charge_density_per_wire(model, np.array([], dtype=np.complex128))
    bad = sol.currents.copy()
    bad[0] = complex(float("nan"), 0.0)
    with pytest.raises(ValueError):
        charge_density_per_wire(model, bad)


# ---------------------------------------------------------------------------
# 3. CLI feedline + GUI Reference Plane / 3D Phase Animation / Hotspots
# ---------------------------------------------------------------------------


def test_cli_feedline_and_gui_postproc_trio(tmp_path, capsys, monkeypatch):
    doc = preset_document(find_preset("dipole_20m"))
    proj = tmp_path / "dip.emfb.json"
    save_project(doc, proj)

    rc = cli.main(
        [
            "feedline",
            str(proj),
            "--cable",
            "rg58",
            "--length",
            "20",
            "--balun",
            "1:1",
            "--json",
        ]
    )
    assert rc == 0
    cli_data = json.loads(capsys.readouterr().out)
    assert cli_data["line_loss_db"] < 0.0
    assert 0.0 < cli_data["delivered_power_fraction"] < 1.0

    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from emfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        win._load_preset_by_key("dipole_20m", force_auto=False)
        assert win.analyze_all(include_sweep=True, step_3d_deg=10.0) is True
        while win._worker is not None:
            app.processEvents()

        raw_zin_before = complex(win._last_solve_payload["zin"])
        raw_sweep_zin0 = complex(win._last_sweep.points[0].zin_ohm)

        # Switch Reference Plane to Transceiver End (RG-58, 20 m, 1:1)
        win.smith_feedline_bar.set_state(
            shack=True, cable="rg58", length_m=20.0, balun_ratio="1:1"
        )
        win._on_feedline_bar_changed(win.smith_feedline_bar)
        app.processEvents()

        # CLI matches GUI badge to 0.01 dB and raw terminal Zin is untouched!
        badge = win.smith_feedline_bar.badge_lbl.text()
        assert f"{cli_data['line_loss_db']:.2f} dB" in badge
        assert win.sweep_feedline_bar.is_shack_plane() is True
        assert complex(win._last_solve_payload["zin"]) == raw_zin_before
        assert complex(win._last_sweep.points[0].zin_ohm) == raw_sweep_zin0

        # 3D Currents mode: phase animation & hotspots — ZERO solver calls across 10 ticks!
        win._switch_3d_mode("currents")
        while win._worker is not None:
            app.processEvents()
        assert win.viewport is not None

        solve_count = {"n": 0}
        orig_solve = get_backend("galerkin_pws").solve

        def _counting_solve(*args, **kwargs):
            solve_count["n"] += 1
            return orig_solve(*args, **kwargs)

        monkeypatch.setattr(get_backend("galerkin_pws"), "solve", _counting_solve)

        # Start animation & advance 10 ticks
        win.v3d_anim_btn.setChecked(True)
        for _ in range(10):
            win._on_v3d_anim_tick()
        assert solve_count["n"] == 0
        st_anim = win.viewport.wire_scalar_state()
        assert st_anim["scalar_mode"] == "phase"
        assert st_anim["phase_deg"] == pytest.approx(60.0, abs=1e-6)
        assert st_anim["clim"][0] == pytest.approx(-st_anim["clim"][1], rel=1e-12)
        assert st_anim["clim"][1] > 0.0

        # Slider directly sets phase and swaps Palette dropdown to signed bipolar options
        idx_plasma = win.v3d_cmap_combo.findData("plasma")
        # Pause first to pick a custom sequential palette ("plasma")
        win.v3d_anim_btn.setChecked(False)
        idx_plasma = win.v3d_cmap_combo.findData("plasma")
        assert idx_plasma >= 0
        win.v3d_cmap_combo.setCurrentIndex(idx_plasma)
        assert win.viewport.wire_scalar_state()["cmap"] == "plasma"

        # Turning Animate back ON swaps Palette combo to SIGNED_CMAP_GROUPS ("bwr" default)
        win.v3d_anim_btn.setChecked(True)
        assert win._v3d_cmap_mode == "signed"
        assert win.v3d_cmap_combo.currentData() == "bwr"
        assert win.viewport.wire_scalar_state()["cmap"] == "bwr"
        idx_cw = win.v3d_cmap_combo.findData("coolwarm")
        assert idx_cw >= 0
        win.v3d_cmap_combo.setCurrentIndex(idx_cw)
        assert win.viewport.wire_scalar_state()["cmap"] == "coolwarm"

        # Switching Scalar while animating must NOT stop animation — switches live to Charge phase!
        idx_q = win.v3d_scalar_combo.findData("charge")
        win.v3d_scalar_combo.setCurrentIndex(idx_q)
        assert win.v3d_anim_btn.isChecked() is True
        st_q_anim = win.viewport.wire_scalar_state()
        assert st_q_anim["scalar_mode"] == "phase"
        assert st_q_anim["phase_base"] == "charge"
        assert st_q_anim["cmap"] == "coolwarm"
        assert "Re(q" in st_q_anim["title"]
        idx_i = win.v3d_scalar_combo.findData("current")
        win.v3d_scalar_combo.setCurrentIndex(idx_i)
        assert win.v3d_anim_btn.isChecked() is True
        assert win.viewport.wire_scalar_state()["phase_base"] == "current"

        win.v3d_phase_slider.setValue(135)
        assert win.viewport.wire_scalar_state()["phase_deg"] == pytest.approx(135.0)
        assert solve_count["n"] == 0

        # Stop resets phase to 0, restores |I|, restores "plasma", and restores "▶ Animate"
        win.v3d_anim_btn.setChecked(False)
        assert win._v3d_cmap_mode == "seq"
        assert win.v3d_cmap_combo.currentData() == "plasma"
        assert win.viewport.wire_scalar_state()["scalar_mode"] == "current"
        assert win.viewport.wire_scalar_state()["cmap"] == "plasma"
        assert win.v3d_phase_slider.value() == 0
        assert "Animate" in win.v3d_anim_btn.text()

        # Re-entering Animate remembers the user's chosen signed palette ("coolwarm")
        win.v3d_anim_btn.setChecked(True)
        assert win.v3d_cmap_combo.currentData() == "coolwarm"
        win.v3d_anim_btn.setChecked(False)

        # Switch scalar to Charge |Q| and toggle Hotspots -> creates pins!
        idx_q = win.v3d_scalar_combo.findData("charge")
        win.v3d_scalar_combo.setCurrentIndex(idx_q)
        win.v3d_hotspots_chk.setChecked(True)
        st_q = win.viewport.wire_scalar_state()
        assert st_q["scalar_mode"] == "charge"
        assert len(st_q["hotspot_pins"]) >= 4
        assert any("|I|" in p["label"] for p in st_q["hotspot_pins"])
        assert any("|q|" in p["label"] for p in st_q["hotspot_pins"])
        assert solve_count["n"] == 0

        # Solid 3D surface now supports current/charge animation & hotspots too!
        win._load_preset_by_key("surface_patch_2450", force_auto=False)
        app.processEvents()
        assert win.v3d_anim_btn.isEnabled() is True
        assert win.v3d_hotspots_chk.isEnabled() is True
        assert win.v3d_chk_sources.isEnabled() is False
    finally:
        win.close()


def test_3d_phase_animation_inplace_vtk_updates_pixels():
    pv = pytest.importorskip("pyvista")
    from emfieldbench.discretization.segment import discretize_document
    from emfieldbench.ui.theme import LIGHT_PALETTE
    from emfieldbench.ui.view3d import wires_scene
    from emfieldbench.ui.viewport_qt import render_scene_into_plotter

    doc = preset_document(find_preset("yagi_5el_20m"))
    model = discretize_document(doc, doc.meta.freq_hz)
    sol = get_backend("galerkin_pws").solve(
        SolveProblem(doc, doc.meta.freq_hz),
        SolverOptions(backend="galerkin_pws"),
    )
    sc = wires_scene(model, sol.currents)
    targets: list[dict] = []
    pl = pv.Plotter(off_screen=True, window_size=(520, 380))
    try:
        render_scene_into_plotter(
            pl,
            sc,
            palette=LIGHT_PALETTE,
            options={"scalar_mode": "phase", "phase_deg": 0.0},
            reset_camera=True,
            phase_targets_out=targets,
        )
        assert len(targets) == 1
        img0 = pl.screenshot(return_img=True)

        # In-place scalar mutation to phi = 180 deg MUST visibly flip wire colors
        tgt = targets[0]
        mesh = tgt["mesh"]
        mesh.cell_data["scalar"][:] = -tgt["i_re"] * tgt["scale"]
        mesh.set_active_scalars("scalar", preference="cell")
        mesh.Modified()
        tgt["actor"].mapper.Modified()
        pl.render()
        img180 = pl.screenshot(return_img=True)

        diff = np.abs(img0.astype(int) - img180.astype(int))
        assert int(np.sum(diff.max(axis=2) > 5)) > 1000
        assert int(diff.max()) > 100
    finally:
        pl.close()
