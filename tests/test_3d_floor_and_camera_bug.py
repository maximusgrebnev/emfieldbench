"""Regression tests for 3D View Floor (20/30/40 dB) switching and cross-kind
camera isolation in ``Viewport3D``.

Covers the bug where changing ``Floor`` while viewing ``Currents`` overwrote
the viewport with a ``Pattern 3D`` scene while reusing the physical-scale
``Currents`` camera (placing the camera inside the normalized r=1.0 lobe).
"""

from __future__ import annotations

import numpy as np
import pytest


def _ensure_qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_currents_mode_disables_pattern_controls_and_blocks_floor_hijack():
    _ensure_qapp()
    from emfieldbench.ui.main_window import build_main_window

    win = build_main_window(auto_compute=True)
    win.show()
    try:
        for preset_key, expected_cur_kind in (
            ("surface_dish_2450", "surface"),
            ("circle_2wl_clover_2m", "wires"),
        ):
            win._load_preset_by_key(preset_key, force_auto=True)
            assert win.wait_for_work()
            win.tabs_out.setCurrentIndex(1)

            # In Pattern 3D mode, all pattern controls are enabled
            win._switch_3d_mode("pattern")
            assert win.wait_for_work()
            assert win.viewport.scene["kind"] == "pattern"
            for w in (
                win._v3d_style_lbl,
                win.v3d_style_combo,
                win._v3d_floor_lbl,
                win.v3d_floor_combo,
                win._v3d_step_lbl,
                win.v3d_step_combo,
                win._v3d_pol_lbl,
                win.v3d_pol_combo,
                win.v3d_cmap_combo,
            ):
                assert w.isEnabled() is True

            # Switching to Currents disables Pattern-only controls & keeps Palette
            win._switch_3d_mode("currents")
            assert win.wait_for_work()
            assert win._v3d_mode == "currents"
            assert win.viewport.scene["kind"] == expected_cur_kind
            hud_currents = win.v3d_hud_lbl.text()

            for w in (
                win._v3d_style_lbl,
                win.v3d_style_combo,
                win._v3d_floor_lbl,
                win.v3d_floor_combo,
                win._v3d_step_lbl,
                win.v3d_step_combo,
                win._v3d_pol_lbl,
                win.v3d_pol_combo,
            ):
                assert w.isEnabled() is False
            assert win.v3d_cmap_combo.isEnabled() is True
            assert win._v3d_pat_opts_box.isVisible() is True

            # Programmatically changing Floor while in Currents must NOT hijack
            # the viewport or HUD, but must update cached Pattern scene + key
            for target_floor in (20.0, 40.0):
                idx = win.v3d_floor_combo.findData(target_floor)
                assert idx >= 0
                win.v3d_floor_combo.setCurrentIndex(idx)
                assert win._v3d_mode == "currents"
                assert win.viewport.scene["kind"] == expected_cur_kind
                assert win.v3d_hud_lbl.text() == hud_currents
                assert win._last_3d_scenes["pattern"]["db_floor"] == pytest.approx(
                    target_floor
                )
                assert win._last_3d_key is not None
                assert win._last_3d_key[3] == pytest.approx(target_floor)

            # Switching back to Pattern 3D shows the updated 40 dB floor
            win._switch_3d_mode("pattern")
            assert win.wait_for_work()
            assert win.viewport.scene["kind"] == "pattern"
            assert win.viewport.scene["db_floor"] == pytest.approx(40.0)
            assert "Floor:" in win.v3d_hud_lbl.text() or "Пол:" in win.v3d_hud_lbl.text()
    finally:
        win.close()


def test_pattern_3d_floor_switching_20_30_40_stays_bounded():
    _ensure_qapp()
    from emfieldbench.ui.main_window import build_main_window

    win = build_main_window(auto_compute=True)
    win.show()
    try:
        cases = (
            ("surface_dish_2450", "total"),
            ("circle_2wl_clover_2m", "h"),
        )
        for preset_key, pol in cases:
            win._load_preset_by_key(preset_key, force_auto=True)
            assert win.wait_for_work()
            win.tabs_out.setCurrentIndex(1)
            win._switch_3d_mode("pattern")
            assert win.wait_for_work()
            win.set_polarization_mode(pol)
            assert win.viewport.scene["kind"] == "pattern"

            for fl in (20.0, 30.0, 40.0, 20.0):
                idx = win.v3d_floor_combo.findData(fl)
                assert idx >= 0
                win.v3d_floor_combo.setCurrentIndex(idx)
                sc = win.viewport.scene
                assert sc["kind"] == "pattern"
                assert sc["db_floor"] == pytest.approx(fl)
                assert win.viewport._last_reset_camera is False
                pts = np.asarray(sc["mesh"].points, dtype=float)
                assert np.all(np.isfinite(pts))
                radii = np.linalg.norm(pts, axis=1)
                rmin = float(sc["rmin"])
                rmax = float(sc["rmax"])
                assert float(np.min(radii)) >= rmin - 1e-6
                assert float(np.max(radii)) <= rmax + 1e-6
    finally:
        win.close()


def test_viewport_cross_kind_camera_isolation_headless_and_gl_mock(monkeypatch):
    _ensure_qapp()
    from emfieldbench.ui import viewport_qt
    from emfieldbench.ui.viewport_qt import Viewport3D

    # 1. Headless: cross-kind transition with reset_camera=False forces reset
    #    when the target kind has never been framed; once framed, it preserves.
    vp = Viewport3D()
    try:
        vp.gl_ok = False
        vp.show_scene({"kind": "surface", "ground_mode": "free"})
        assert vp._last_reset_camera is True
        vp.show_scene(
            {"kind": "pattern", "ground_mode": "free"}, reset_camera=False
        )
        assert vp._last_reset_camera is True
        vp.show_scene(
            {"kind": "pattern", "ground_mode": "free"}, reset_camera=False
        )
        assert vp._last_reset_camera is False
    finally:
        vp.close()

    # 2. Live-GL mock: ensure a small physical-scale surface camera (0.2,0.2,0.1)
    #    is NEVER leaked into an unframed Pattern 3D scene even if caller passes
    #    reset_camera=False or an empty {} sentinel sits in _camera_state_by_kind.
    class _FakeCamera:
        def __init__(self):
            self.position = (0.2, 0.2, 0.1)
            self.focal_point = (0.0, 0.0, 0.0)
            self.up = (0.0, 0.0, 1.0)
            self.view_angle = 30.0
            self.parallel_scale = 0.18

    class _FakeRenderer:
        def ResetCameraClippingRange(self):
            pass

    class _FakePlotter:
        def __init__(self):
            self.camera = _FakeCamera()
            self.renderer = _FakeRenderer()

        def reset_camera_clipping_range(self):
            pass

        def render(self):
            pass

    render_calls: list[bool] = []
    applied_positions: list[tuple[float, float, float]] = []

    def _fake_render_into(
        plotter, scene, *, palette, options, handles, selected_wire_id, reset_camera
    ):
        render_calls.append(bool(reset_camera))
        if reset_camera and scene.get("kind") == "pattern":
            plotter.camera.position = (2.8, 2.2, 1.6)
            plotter.camera.focal_point = (0.0, 0.0, 0.0)

    monkeypatch.setattr(viewport_qt, "render_scene_into_plotter", _fake_render_into)

    vp2 = Viewport3D()
    try:
        vp2._plotter = _FakePlotter()
        vp2.gl_ok = True
        orig_apply = vp2.apply_camera_state

        def _spy_apply(state):
            if state and state.get("position") is not None:
                applied_positions.append(tuple(state["position"]))
            return orig_apply(state)

        vp2.apply_camera_state = _spy_apply
        vp2.scene = {"kind": "surface", "ground_mode": "free"}
        vp2._camera_state_by_kind["pattern"] = {}  # simulate stale empty sentinel

        vp2.show_scene(
            {"kind": "pattern", "ground_mode": "free"}, reset_camera=False
        )
        assert vp2._last_reset_camera is True
        assert render_calls == [True]
        assert (0.2, 0.2, 0.1) not in applied_positions
        assert vp2._plotter.camera.position == (2.8, 2.2, 1.6)
        assert vp2._camera_state_by_kind["pattern"]["position"] == (2.8, 2.2, 1.6)

        # Subsequent same-kind pattern update (e.g. Floor change) preserves it
        vp2.show_scene(
            {"kind": "pattern", "ground_mode": "free"}, reset_camera=False
        )
        assert vp2._last_reset_camera is False
        assert render_calls[-1] is False
        assert vp2._plotter.camera.position == (2.8, 2.2, 1.6)
    finally:
        vp2.close()


def test_expanded_floor_options_and_adaptive_rings():
    _ensure_qapp()
    pytest.importorskip("pyvista")
    from emfieldbench.ui.main_window import build_main_window
    from emfieldbench.ui.view3d import reference_net_scene

    win = build_main_window(auto_compute=False)
    try:
        floors = [
            float(win.v3d_floor_combo.itemData(i))
            for i in range(win.v3d_floor_combo.count())
        ]
        assert floors == [10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0]
        assert float(win.v3d_floor_combo.currentData()) == pytest.approx(30.0)
    finally:
        win.close()

    # Adaptive equatorial rings: 5 dB step at 10 dB, 10 dB at 30 dB, 15 dB at 60 dB
    ref10 = reference_net_scene(db_floor=10.0, gmax_dbi=2.1)
    assert len(ref10["db_labels"]) >= 2
    ref15 = reference_net_scene(db_floor=15.0, gmax_dbi=2.1)
    assert len(ref15["db_labels"]) >= 3
    ref30 = reference_net_scene(db_floor=30.0, gmax_dbi=2.1)
    assert len(ref30["db_labels"]) >= 3
    ref60 = reference_net_scene(db_floor=60.0, gmax_dbi=2.1)
    assert len(ref60["db_labels"]) >= 4


def test_cp_presets_preselect_native_polarization():
    _ensure_qapp()
    from emfieldbench.presets import find_preset
    from emfieldbench.ui.main_window import build_main_window

    rhcp_keys = (
        "qfh_noaa_137",
        "cloverleaf_5800",
        "spw_5800",
        "gps_l1_helix",
        "turnstile_2m",
        "planar_spiral_70cm",
        "helix_6turn_2450",
    )
    for k in rhcp_keys:
        assert find_preset(k)["default_pol"] == "rhcp"
    assert find_preset("conical_spiral_70cm")["default_pol"] == "lhcp"
    for k in ("dipole_20m", "yagi_3el_20m", "surface_dish_2450"):
        assert find_preset(k)["default_pol"] == "total"

    win = build_main_window(auto_compute=True)
    win.show()
    try:
        win._load_preset_by_key("turnstile_2m", force_auto=True)
        assert win.wait_for_work()
        assert win._pol_mode == "rhcp"
        assert win.pat_pol_combo.currentData() == "rhcp"
        assert win.v3d_pol_combo.currentData() == "rhcp"
        assert win.viewport.scene["pol_mode"] == "rhcp"
        assert win.viewport.scene["scalar_unit"] == "dBic"

        win._load_preset_by_key("conical_spiral_70cm", force_auto=False)
        assert win._pol_mode == "lhcp"
        assert win.pat_pol_combo.currentData() == "lhcp"
        assert win.v3d_pol_combo.currentData() == "lhcp"

        win._load_preset_by_key("dipole_20m", force_auto=False)
        assert win._pol_mode == "total"
        assert win.pat_pol_combo.currentData() == "total"
        assert win.v3d_pol_combo.currentData() == "total"
    finally:
        win.close()


def test_smooth_zoom_dolly_keeps_fov_fixed_and_ground_plane_mm_scale():
    """Regression guard for:
    1. Trackpad scroll-out blowing perspective ``view_angle`` to 179° (causing
       stretched perspective wedges across Currents & Mesh tabs).
    2. Hardcoded 0.25 m ground-plane floor dwarfing mm-scale microwave presets
       (Rogers 5880 2.45 GHz, FR-4 5.8 GHz, Alumina DRA 3.5 GHz).
    3. ``_adapt_camera_for_bounds`` respecting mm-scale bounding radii.
    """
    _ensure_qapp()
    pytest.importorskip("pyvista")
    from emfieldbench.formulation.rwg_meshes import build_surface_mesh_from_spec
    from emfieldbench.presets import find_preset, preset_document
    from emfieldbench.ui.view3d import ground_plane_scene, surface_scene
    from emfieldbench.ui.viewport_qt import (
        Viewport3D,
        _adapt_camera_for_bounds,
        _apply_zoom_delta,
        _compute_wires_world_bounds,
    )

    # 1. Perspective & Ortho zoom never mutate view_angle away from 30° and
    #    remain strictly bounded relative to scene radius.
    ref_r = 0.04
    cam0 = {
        "position": (0.08, 0.08, 0.08),
        "focal_point": (0.0, 0.0, 0.001),
        "view_up": (0.0, 0.0, 1.0),
        "view_angle": 30.0,
        "parallel_scale": 0.037,
    }
    st_out = dict(cam0)
    for _ in range(50):
        st_out = _apply_zoom_delta(
            st_out, -0.10, parallel_projection=False, ref_radius=ref_r
        )
    dist_out = float(
        np.linalg.norm(
            np.asarray(st_out["position"]) - np.asarray(st_out["focal_point"])
        )
    )
    assert st_out["view_angle"] == pytest.approx(30.0)
    assert dist_out == pytest.approx(25.0 * ref_r, rel=1e-4)

    st_in = dict(cam0)
    for _ in range(50):
        st_in = _apply_zoom_delta(
            st_in, 0.10, parallel_projection=False, ref_radius=ref_r
        )
    dist_in = float(
        np.linalg.norm(
            np.asarray(st_in["position"]) - np.asarray(st_in["focal_point"])
        )
    )
    assert st_in["view_angle"] == pytest.approx(30.0)
    assert dist_in == pytest.approx(0.08 * ref_r, rel=1e-4)

    # Ortho zoom scales parallel_scale within [0.04*r, 20*r] and keeps view_angle 30°
    st_ortho = dict(cam0)
    for _ in range(50):
        st_ortho = _apply_zoom_delta(
            st_ortho, -0.10, parallel_projection=True, ref_radius=ref_r
        )
    assert st_ortho["view_angle"] == pytest.approx(30.0)
    assert st_ortho["parallel_scale"] == pytest.approx(20.0 * ref_r, rel=1e-4)

    # apply_camera_state clamps any stale/corrupted view_angle into [15°, 60°]
    class _FakeCam:
        position = (0.0, 0.0, 1.0)
        focal_point = (0.0, 0.0, 0.0)
        up = (0.0, 1.0, 0.0)
        view_angle = 30.0
        parallel_scale = 1.0

    class _FakeRend:
        def ResetCameraClippingRange(self):
            pass

    class _FakePlot:
        camera = _FakeCam()
        renderer = _FakeRend()

    vp = Viewport3D()
    try:
        vp._plotter = _FakePlot()
        vp.gl_ok = True
        vp.apply_camera_state({**cam0, "view_angle": 179.0})
        assert 15.0 <= vp._plotter.camera.view_angle <= 60.0
    finally:
        vp.close()

    # 2. mm-scale microwave presets get proportional ground sheets matching world bounds
    for key, max_half_m in (
        ("rogers5880_patch_2450", 0.05),
        ("fr4_patch_5800", 0.025),
        ("alumina_dra_3500", 0.035),
    ):
        doc = preset_document(find_preset(key))
        surf = doc.antennas[0].surface
        v, t, feeds, *_ = build_surface_mesh_from_spec(surf, doc.meta.freq_hz)
        sc = surface_scene(
            v,
            t,
            feeds=feeds,
            ground_mode=doc.ground.mode,
            wavelength_m=3e8 / doc.meta.freq_hz,
            template=surf.template,
        )
        gp = ground_plane_scene(
            kind="wires",
            ground_mode=doc.ground.mode,
            wire_bounds=sc["wire_bounds"],
            ground_z=0.0,
            wavelength_m=sc["wavelength_m"],
        )
        pb = gp["plane_bounds"]
        half_x = 0.5 * (pb[1] - pb[0])
        assert 0.005 < half_x <= max_half_m
        wb_info = _compute_wires_world_bounds(sc, {"show_ground": True})
        assert wb_info is not None
        wb = wb_info[0]
        assert pb[0] == pytest.approx(wb[0], abs=1e-6)
        assert pb[1] == pytest.approx(wb[1], abs=1e-6)
        assert pb[2] == pytest.approx(wb[2], abs=1e-6)
        assert pb[3] == pytest.approx(wb[3], abs=1e-6)

    # 3. _adapt_camera_for_bounds adapts accurately for 15 mm -> 30 mm microwave resize
    adapted, did_adapt = _adapt_camera_for_bounds(
        {
            "position": (0.04, 0.04, 0.04),
            "focal_point": (0.0, 0.0, 0.0),
            "view_up": (0.0, 0.0, 1.0),
            "view_angle": 30.0,
            "parallel_scale": 0.02,
        },
        ((0.0, 0.0, 0.0), 0.015),
        ((0.0, 0.0, 0.0), 0.030),
        ground_mode="perfect",
    )
    assert did_adapt is True
    new_dist = float(
        np.linalg.norm(
            np.asarray(adapted["position"]) - np.asarray(adapted["focal_point"])
        )
    )
    assert 0.05 < new_dist < 0.25
