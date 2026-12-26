"""Tests for headless 3D edge-tier/layer topology and CAD Surface Editor viewport."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from antfieldbench.formulation.rwg_meshes import build_surface_mesh_from_spec
from antfieldbench.formulation.surface_layers import analyze_surface_topology
from antfieldbench.presets import all_presets, find_preset, preset_document

# ---------------------------------------------------------------------------
# 1. Headless topology analyzer across all 18 3D surface presets
# ---------------------------------------------------------------------------


def test_surface_layers_module_is_headless_pure() -> None:
    """surface_layers must stay pure NumPy/stdlib with zero GUI/VTK imports."""
    assert "antfieldbench.formulation.surface_layers" in sys.modules
    src = Path(
        "src/antfieldbench/formulation/surface_layers.py"
    ).read_text(encoding="utf-8")
    for forbidden in ("PySide6", "pyvista", "vtk", "matplotlib"):
        assert forbidden not in src


def test_analyze_surface_topology_all_presets() -> None:
    """Every 3D surface preset produces valid edge tiers, unit normals, and layers."""
    surf_presets = [p for p in all_presets() if preset_document(p).has_surface]
    assert len(surf_presets) >= 18

    for preset in surf_presets:
        pkey = str(preset["key"])
        doc = preset_document(preset)
        spec = doc.primary_surface
        assert spec is not None
        verts, tris, edges, feeds, _meta = build_surface_mesh_from_spec(
            spec, float(doc.meta.freq_hz)
        )
        topo = analyze_surface_topology(verts, tris, edges, feeds)

        assert len(topo.tris) == len(tris)
        assert len(topo.tri_layer_ids) == len(tris)
        assert len(topo.layers) >= 1, pkey
        assert sum(lyr.tri_count for lyr in topo.layers) == len(tris)
        assert len(topo.edge_verts) > 0
        # Open boundaries (tier 2) and RWG feed edges (tier 3) must be detected
        assert int(np.sum(topo.edge_tiers == 2)) > 0, pkey
        assert int(np.sum(topo.edge_tiers == 3)) >= 1, pkey
        assert len(topo.feed_points) >= 1, pkey
        # All layer labels present in EN & RU
        for lyr in topo.layers:
            assert lyr.label_en and lyr.label_ru
            assert lyr.color_dark.startswith("#") and lyr.color_light.startswith("#")

    # Specific multi-layer structures verify physical layer separation
    doc_stacked = preset_document(find_preset("stacked_satcom_patch_4x4"))
    v, t, e, f, _ = build_surface_mesh_from_spec(
        doc_stacked.primary_surface, float(doc_stacked.meta.freq_hz)
    )
    topo_stacked = analyze_surface_topology(v, t, e, f)
    keys_stacked = {lyr.key for lyr in topo_stacked.layers}
    assert {"parasitic", "radiating", "feed_probes", "ground_plane"} <= keys_stacked

    doc_choke = preset_document(find_preset("spacecraft_gnss_choke_ring"))
    v, t, e, f, _ = build_surface_mesh_from_spec(
        doc_choke.primary_surface, float(doc_choke.meta.freq_hz)
    )
    topo_choke = analyze_surface_topology(v, t, e, f)
    keys_choke = {lyr.key for lyr in topo_choke.layers}
    assert {"radiating", "walls", "ground_plane"} <= keys_choke

    # Dual-pol orthogonal fin array (Vivaldi eggcrate): X-fins, Y-fins, ground
    doc_egg = preset_document(find_preset("vivaldi_eggcrate_dualpol_uwb"))
    v, t, e, f, _ = build_surface_mesh_from_spec(
        doc_egg.primary_surface, float(doc_egg.meta.freq_hz)
    )
    topo_egg = analyze_surface_topology(v, t, e, f)
    keys_egg = {lyr.key for lyr in topo_egg.layers}
    assert {"radiating", "cross_fins", "ground_plane"} <= keys_egg

    # Conformal cylindrical patch array: curved ground fuselage stays intact
    doc_cyl = preset_document(find_preset("uav_conformal_cyl_patch_5800"))
    v, t, e, f, _ = build_surface_mesh_from_spec(
        doc_cyl.primary_surface, float(doc_cyl.meta.freq_hz)
    )
    topo_cyl = analyze_surface_topology(v, t, e, f)
    by_key_cyl = {lyr.key: lyr.tri_count for lyr in topo_cyl.layers}
    assert set(by_key_cyl) == {"radiating", "feed_probes", "ground_plane"}
    assert by_key_cyl["ground_plane"] >= 400
    assert by_key_cyl["radiating"] >= 160


# ---------------------------------------------------------------------------
# 2. CAD Surface Editor Viewport & Layers UI (EN/RU, multi-view, alpha, edges)
# ---------------------------------------------------------------------------


def test_surface_editor_cad_viewport_views_alpha_thickness_and_layers() -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from antfieldbench.ui.main_window import build_main_window
    from antfieldbench.ui.wire_editor import build_surface_editor_dialog

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        win._load_preset_by_key("stacked_satcom_patch_4x4", force_auto=False)
        app.processEvents()
        dlg = build_surface_editor_dialog(win, lang="en")
        assert dlg is not None
        dlg.show()
        app.processEvents()
        try:
            vp = dlg.viewport
            assert dlg.preview_widget is vp
            assert vp.canvas is vp.view3d

            # Default mode: Hybrid 3D+2D (3D + XY visible; XZ/YZ hidden)
            assert vp.view_mode == "hybrid"
            assert vp.view3d.isHidden() is False
            assert vp.views["xy"].isHidden() is False
            assert vp.views["xz"].isHidden() is True
            assert vp.views["yz"].isHidden() is True

            # Quad-view 3D+3x2D shows all 4 projections
            vp.set_view_mode("all3")
            app.processEvents()
            assert vp.view3d.isHidden() is False
            assert all(v.isHidden() is False for v in vp.views.values())

            # Single-plane modes
            vp.set_view_mode("xz")
            app.processEvents()
            assert vp.view3d.isHidden() is True
            assert vp.views["xz"].isHidden() is False
            assert vp.views["xy"].isHidden() is True

            vp.set_view_mode("hybrid")
            app.processEvents()

            # Alpha slider updates opacity & disables when Solid unchecked
            assert vp.display_state.alpha == pytest.approx(0.72, abs=0.01)
            dlg.alpha_slider.setValue(45)
            assert vp.display_state.alpha == pytest.approx(0.45, abs=0.01)
            assert vp.alpha_val_lbl.text() == "45%"

            vp.solid_cb.setChecked(False)
            assert vp.display_state.show_solid is False
            assert vp.alpha_slider.isEnabled() is False
            vp.solid_cb.setChecked(True)
            assert vp.alpha_slider.isEnabled() is True

            # Display layer toggles (Mesh / Ports / Net / Ground / Outlines)
            vp.mesh_cb.setChecked(False)
            assert vp.display_state.show_mesh is False
            vp.ports_cb.setChecked(False)
            assert vp.display_state.show_ports is False
            vp.net_cb.setChecked(False)
            assert vp.display_state.show_net is False
            vp.ground_cb.setChecked(False)
            assert vp.display_state.show_ground is False
            dlg.outline_check.setChecked(False)
            assert vp.display_state.show_outline is False

            # Edge thickness preset updates weight_scale
            dlg.edge_weight_combo.setCurrentIndex(
                dlg.edge_weight_combo.findData("bold")
            )
            assert vp.display_state.edge_weight == "bold"
            assert vp.display_state.weight_scale > 1.2
            dlg.edge_weight_combo.setCurrentIndex(
                dlg.edge_weight_combo.findData("fine")
            )
            assert vp.display_state.weight_scale < 0.8

            # Structural layers populated & independently toggleable
            assert set(dlg.layer_checks) >= {
                "parasitic",
                "radiating",
                "feed_probes",
                "ground_plane",
            }
            dlg.layer_checks["parasitic"].setChecked(False)
            assert "parasitic" in vp.display_state.hidden_layers
            dlg.layer_checks["parasitic"].setChecked(True)
            assert "parasitic" not in vp.display_state.hidden_layers

            # Explode slider separates structural layers in 3D and XZ/YZ views
            assert dlg.explode_slider.isEnabled() is True
            assert dlg.explode_slider.value() == 0
            assert dlg.explode_val_lbl.text() == "0%"
            vp.set_view_mode("all3")
            app.processEvents()
            img3d_0 = vp.view3d.grab().toImage()
            imgxz_0 = vp.views["xz"].grab().toImage()
            dlg.explode_slider.setValue(60)
            app.processEvents()
            assert vp.display_state.explode == pytest.approx(0.60, abs=0.01)
            assert dlg.explode_val_lbl.text() == "60%"
            assert vp.view3d.grab().toImage() != img3d_0
            assert vp.views["xz"].grab().toImage() != imgxz_0

            # Reset restores all display layers, alpha, explode, edge weight, and cameras
            dlg.layer_checks["radiating"].setChecked(False)
            dlg.reset_defaults()
            app.processEvents()
            assert vp.display_state.show_solid is True
            assert vp.display_state.show_mesh is True
            assert vp.display_state.show_ports is True
            assert vp.display_state.show_net is True
            assert vp.display_state.show_ground is True
            assert vp.display_state.show_outline is True
            assert vp.display_state.edge_weight == "normal"
            assert vp.display_state.alpha == pytest.approx(0.72, abs=0.01)
            assert vp.display_state.explode == pytest.approx(0.0, abs=1e-6)
            assert dlg.explode_slider.value() == 0
            assert dlg.explode_val_lbl.text() == "0%"
            assert vp.display_state.hidden_layers == set()
        finally:
            dlg.close()

        # Single-layer surface auto-disables Explode slider cleanly
        win._load_preset_by_key("surface_bowtie_2450", force_auto=False)
        app.processEvents()
        dlg_single = build_surface_editor_dialog(win, lang="en")
        assert dlg_single is not None
        try:
            assert dlg_single.explode_slider.isEnabled() is False
            assert dlg_single.explode_slider.value() == 0
        finally:
            dlg_single.close()
        win._load_preset_by_key("stacked_satcom_patch_4x4", force_auto=False)
        app.processEvents()

        # Russian localization check (zero untranslated EN leaks in toolbar/layers)
        dlg_ru = build_surface_editor_dialog(win, lang="ru")
        assert dlg_ru is not None
        try:
            assert dlg_ru.viewport.solid_cb.text() == "Заливка"
            assert dlg_ru.viewport.mesh_cb.text() == "Каркас"
            assert dlg_ru.viewport.ports_cb.text() == "Порты"
            assert dlg_ru.viewport.net_cb.text() == "Сетка"
            assert dlg_ru.viewport.ground_cb.text() == "Земля"
            assert dlg_ru.outline_check.text() == "Контуры"
            assert "Излучающий" in dlg_ru.layer_checks["radiating"].text()
        finally:
            dlg_ru.close()
    finally:
        win.close()


def test_editors_have_fill_screen_button_maximize_hints_and_toggle() -> None:
    """Wire Editor, 3D Surface Editor, and Add/Build Element dialog all expose
    a checkable Fill-Screen toggle (+ native Maximize button hint) that expands
    to cover the screen and cleanly restores the previous geometry."""
    pytest.importorskip("PySide6")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from antfieldbench.ui.element_dialog import AddElementDialog
    from antfieldbench.ui.main_window import build_main_window
    from antfieldbench.ui.wire_editor import (
        build_surface_editor_dialog,
        build_wire_editor_dialog,
    )

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        # 1. Wire Editor
        win._load_preset_by_key("yagi_5el_20m", force_auto=False)
        app.processEvents()
        wdlg = build_wire_editor_dialog(win, 0, lang="en")
        assert wdlg is not None
        wdlg.show()
        app.processEvents()
        try:
            assert bool(wdlg.windowFlags() & Qt.WindowType.WindowMaximizeButtonHint)
            assert wdlg.fullscreen_btn.isCheckable() is True
            assert wdlg.fullscreen_btn.isChecked() is False
            assert "F11" in wdlg.fullscreen_btn.toolTip()
            assert wdlg.toggle_fill_screen(True) is True
            assert wdlg.fullscreen_btn.isChecked() is True
            assert wdlg.toggle_fill_screen(False) is False
            assert wdlg.fullscreen_btn.isChecked() is False
        finally:
            wdlg.close()

        # 2. 3D Surface Editor (RU tooltip check too)
        win._load_preset_by_key("leo_ku_hex_aesa_19el", force_auto=False)
        app.processEvents()
        sdlg = build_surface_editor_dialog(win, lang="ru")
        assert sdlg is not None
        sdlg.show()
        app.processEvents()
        try:
            assert bool(sdlg.windowFlags() & Qt.WindowType.WindowMaximizeButtonHint)
            assert "экран" in sdlg.fullscreen_btn.toolTip().lower()
            assert sdlg.toggle_fill_screen(True) is True
            assert sdlg.fullscreen_btn.isChecked() is True
            assert sdlg.toggle_fill_screen(False) is False
            assert sdlg.fullscreen_btn.isChecked() is False
        finally:
            sdlg.close()

        # 3. Unified Add / Build Element Dialog
        win._load_preset_by_key("dipole_20m", force_auto=False)
        app.processEvents()
        edlg = AddElementDialog(win, lang="en")
        edlg.show()
        app.processEvents()
        try:
            assert bool(edlg.windowFlags() & Qt.WindowType.WindowMaximizeButtonHint)
            assert edlg.toggle_fill_screen(True) is True
            assert edlg.fullscreen_btn.isChecked() is True
            assert edlg.toggle_fill_screen(False) is False
            assert edlg.fullscreen_btn.isChecked() is False
        finally:
            edlg.close()
    finally:
        win.close()


def test_3d_view_mesh_structural_layers_color_explode_and_toggles(
    tmp_path: Path,
) -> None:
    """RESULTS -> 3D View -> Mesh partitions complex 3D shapes into colored
    structural layers with per-layer checkboxes, Explode slider, CAD outlines,
    RWG port markers, and verified pixel differences across render modes."""
    pytest.importorskip("PySide6")
    pv = pytest.importorskip("pyvista")
    from PySide6.QtWidgets import QApplication

    from antfieldbench.ui.main_window import build_main_window
    from antfieldbench.ui.theme import get_palette
    from antfieldbench.ui.view3d import surface_scene
    from antfieldbench.ui.viewport_qt import (
        DEFAULT_DISPLAY_OPTIONS,
        render_scene_into_plotter,
    )

    # 1. Verify surface_scene attaches per-layer geometry + RWG feed markers
    doc_stk = preset_document(find_preset("stacked_satcom_patch_4x4"))
    v, t, e, f, _ = build_surface_mesh_from_spec(
        doc_stk.primary_surface, float(doc_stk.meta.freq_hz)
    )
    sc = surface_scene(v, t, edges=e, feeds=f, n_edges=len(e))
    lkeys = {info["key"] for info in sc["layer_infos"]}
    assert {"parasitic", "radiating", "feed_probes", "ground_plane"} <= lkeys
    assert set(sc["layer_meshes"].keys()) == lkeys
    assert sc["feed_edges_mesh"] is not None
    assert len(sc["feed_points"]) >= 16

    # 2. Verify offscreen PyVista render reflects color-by-layer, hiding, explode
    def _grab(opts_override: dict[str, object]) -> np.ndarray:
        pl = pv.Plotter(off_screen=True, window_size=(360, 260))
        try:
            opts = {**DEFAULT_DISPLAY_OPTIONS, **opts_override}
            render_scene_into_plotter(
                pl, sc, palette=get_palette("light"), options=opts, reset_camera=True
            )
            img = pl.screenshot(return_img=True)
            assert img is not None
            return np.asarray(img)
        finally:
            pl.close()

    img_colored = _grab({"surface_color_by_layer": True, "surface_explode": 0.0})
    img_uniform = _grab({"surface_color_by_layer": False, "surface_explode": 0.0})
    img_hidden = _grab(
        {
            "surface_color_by_layer": True,
            "surface_hidden_layers": ("ground_plane",),
        }
    )
    img_exploded = _grab({"surface_color_by_layer": True, "surface_explode": 0.6})
    assert float(np.mean(np.abs(img_colored.astype(float) - img_uniform.astype(float)))) > 0.3
    assert float(np.mean(np.abs(img_colored.astype(float) - img_hidden.astype(float)))) > 0.5
    assert float(np.mean(np.abs(img_colored.astype(float) - img_exploded.astype(float)))) > 0.5

    # 3. Verify MainWindow 3D View -> Mesh toolbar, swatches, toggles, reset & i18n
    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        win._load_preset_by_key("adaptive_null_steering_array", force_auto=False)
        win._switch_3d_mode("wires")
        app.processEvents()

        assert win._v3d_surf_opts_box.isHidden() is False
        assert win._v3d_pat_opts_box.isHidden() is True
        assert set(win._v3d_surf_layer_checks.keys()) == {
            "radiating",
            "feed_probes",
            "ground_plane",
        }
        for chk in win._v3d_surf_layer_checks.values():
            assert not chk.icon().isNull()
            assert chk.isChecked() is True

        assert win.v3d_chk_surf_color.isHidden() is False
        assert win.v3d_chk_surf_edges.isHidden() is False
        assert win.v3d_chk_surf_ports.isHidden() is False
        assert win.v3d_chk_trans.isHidden() is False
        assert win.v3d_chk_sources.isHidden() is True
        assert win.v3d_chk_sources.isEnabled() is False

        # Toggle Ground Plane off, Color Layers off, Explode 55%
        win._v3d_surf_layer_checks["ground_plane"].setChecked(False)
        win.v3d_chk_surf_color.setChecked(False)
        win.v3d_chk_surf_edges.setChecked(False)
        win.v3d_chk_surf_ports.setChecked(False)
        win.v3d_explode_slider.setValue(55)
        app.processEvents()

        dopts = win.viewport.display_options
        assert "ground_plane" in dopts["surface_hidden_layers"]
        assert dopts["surface_color_by_layer"] is False
        assert dopts["surface_show_edges"] is False
        assert dopts["surface_show_ports"] is False
        assert dopts["surface_explode"] == pytest.approx(0.55)
        assert win.v3d_explode_val_lbl.text() == "55%"

        # Loading another 3D preset resets hidden layers & explode cleanly
        win._load_preset_by_key("stacked_satcom_patch_4x4", force_auto=False)
        app.processEvents()
        assert win._v3d_surf_hidden_layers == set()
        assert win.v3d_explode_slider.value() == 0
        assert set(win._v3d_surf_layer_checks.keys()) == {
            "parasitic",
            "radiating",
            "feed_probes",
            "ground_plane",
        }

        # RU localization + dark theme swatch refresh
        win.set_lang("ru")
        win.set_theme("dark")
        app.processEvents()
        assert win._v3d_surf_layer_checks["parasitic"].text() == "Верхний"
        assert win._v3d_surf_layer_checks["ground_plane"].text() == "Экран"
        assert win._v3d_explode_lbl.text() == "Разнести"
        assert win.v3d_chk_surf_color.text() == "Цвета слоёв"

        # Switching to a wire preset hides surface Mesh controls cleanly
        win._load_preset_by_key("yagi_5el_20m", force_auto=False)
        app.processEvents()
        assert win._v3d_surf_opts_box.isHidden() is True
        assert win.v3d_chk_surf_color.isHidden() is True
        assert win.v3d_chk_sources.isEnabled() is True
    finally:
        win.close()
