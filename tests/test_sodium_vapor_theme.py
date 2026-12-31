"""Regression tests for full Sodium Vapor (sodium_amber) UI/3D/2D harmonization."""
from __future__ import annotations

import os

import matplotlib
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
pytest.importorskip("pyvista")

from PySide6.QtCore import QSize  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from emfieldbench.formulation.rwg_meshes import build_surface_mesh_from_spec  # noqa: E402
from emfieldbench.ui.circuit_widget import AntennaCircuitWidget  # noqa: E402
from emfieldbench.ui.controls import (  # noqa: E402
    ToastNotification,
    make_cmap_swatch_icon,
)
from emfieldbench.ui.element_preview import ElementPreviewWidget  # noqa: E402
from emfieldbench.ui.main_window import build_main_window  # noqa: E402
from emfieldbench.ui.surface_viewport import SurfaceEditorViewport  # noqa: E402
from emfieldbench.ui.theme import (  # noqa: E402
    SODIUM_AMBER_PALETTE,
    SODIUM_LAYER_COLORS,
    build_qss,
    ensure_sodium_bipolar_colormap,
    ensure_sodium_colormap,
)
from emfieldbench.ui.view3d import surface_scene  # noqa: E402
from emfieldbench.ui.viewport_qt import (  # noqa: E402
    VALID_CMAPS,
    VALID_SIGNED_CMAPS,
    render_scene_into_plotter,
)


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_sodium_colormaps_and_layer_palette_registered() -> None:
    assert ensure_sodium_colormap() == "sodium_amber"
    assert ensure_sodium_bipolar_colormap() == "sodium_bipolar"
    assert "sodium_amber" in VALID_CMAPS
    assert "sodium_bipolar" in VALID_SIGNED_CMAPS

    cmap_seq = matplotlib.colormaps["sodium_amber"]
    cmap_bip = matplotlib.colormaps["sodium_bipolar"]
    # Sequential: dark obsidian at 0, bright glowing gold/cream at 1
    c0 = cmap_seq(0.0)
    c1 = cmap_seq(1.0)
    assert c0[0] < 0.15 and c0[2] < 0.1
    assert c1[0] > 0.9 and c1[1] > 0.85
    # Bipolar: dark neutral trough at 0.5, ember orange at 0, pale gold at 1
    cmid = cmap_bip(0.5)
    assert cmid[0] < 0.2 and cmid[1] < 0.15 and cmid[2] < 0.1

    expected_layers = {
        "radiating",
        "parasitic",
        "ground_plane",
        "feed_probes",
        "walls",
        "cross_fins",
        "curved_shell",
        "feed_assembly",
        "surface",
    }
    assert expected_layers.issubset(set(SODIUM_LAYER_COLORS.keys()))
    for hex_col in SODIUM_LAYER_COLORS.values():
        assert hex_col.startswith("#") and len(hex_col) == 7

    qss = build_qss(SODIUM_AMBER_PALETTE)
    assert "#FF5714" in qss
    assert "#FF453A" not in qss


def test_sodium_swatch_icons_render(qapp) -> None:  # noqa: ARG001
    for name in ("sodium_amber", "sodium_bipolar"):
        ic = make_cmap_swatch_icon(name)
        pm = ic.pixmap(QSize(28, 12))
        assert not pm.isNull()
        assert pm.width() > 0 and pm.height() > 0


def test_main_window_sodium_theme_auto_switches_and_restores_palettes(
    qapp,  # noqa: ARG001
) -> None:
    win = build_main_window(auto_compute=False)
    try:
        win.apply_theme("dark", persist=False)
        assert win._v3d_seq_cmap == "inferno"
        assert win._v3d_phase_cmap == "bwr"
        assert win.v3d_cmap_combo.currentData() == "inferno"
        assert win.waterfall_view.cmap_combo.currentData() != "sodium_amber"

        win.apply_theme("sodium_amber", persist=False)
        assert win._pal.get("instrument_mode") is True
        assert win._v3d_seq_cmap == "sodium_amber"
        assert win._v3d_phase_cmap == "sodium_bipolar"
        assert win.v3d_cmap_combo.currentData() == "sodium_amber"
        assert win.waterfall_view.cmap_combo.currentData() == "sodium_amber"
        if win.viewport is not None:
            assert win.viewport.display_options["cmap"] == "sodium_amber"
            assert win.viewport.display_options["phase_cmap"] == "sodium_bipolar"

        # Translucent checkbox must remain visible in Pattern, Currents, and Surface Mesh
        win._set_3d_mode_ui("currents")
        assert win.v3d_chk_trans.isHidden() is False

        # Switching back to dark restores previous palettes
        win.apply_theme("dark", persist=False)
        assert win._v3d_seq_cmap == "inferno"
        assert win._v3d_phase_cmap == "bwr"
        assert win.v3d_cmap_combo.currentData() == "inferno"
        assert win.waterfall_view.cmap_combo.currentData() != "sodium_amber"
    finally:
        win.close()


def test_sodium_3d_offscreen_render_mesh_and_currents_no_blue_or_cyan() -> None:
    pyvista = pytest.importorskip("pyvista")

    verts, tris, edges, feeds, _meta = build_surface_mesh_from_spec(
        {"template": "patch_seq_rot_array", "params": {}},
        design_freq_hz=5.8e9,
    )

    # 1. Surface Mesh 3D under Sodium Vapor
    scene_mesh = surface_scene(
        verts,
        tris,
        edges=edges,
        feeds=feeds,
        ground_mode="free",
    )
    pl_mesh = pyvista.Plotter(off_screen=True, window_size=(640, 480))
    try:
        render_scene_into_plotter(
            pl_mesh,
            scene_mesh,
            palette=SODIUM_AMBER_PALETTE,
            options={
                "cmap": "sodium_amber",
                "phase_cmap": "sodium_bipolar",
                "surface_color_by_layer": True,
                "surface_show_edges": True,
                "surface_show_ports": True,
                "show_axes_net": True,
            },
            reset_camera=True,
        )
        img_mesh = pl_mesh.screenshot(return_img=True)
        assert img_mesh is not None and img_mesh.size > 0
        # No sky-blue / cool-cyan dominant pixels (B > R + 25) anywhere in Sodium Vapor!
        r = img_mesh[..., 0].astype(np.int32)
        g = img_mesh[..., 1].astype(np.int32)
        b = img_mesh[..., 2].astype(np.int32)
        blue_px = int(np.sum((b > r + 25) & (b > 60)))
        green_px = int(np.sum((g > r + 25) & (g > 60)))
        assert blue_px == 0, f"Found {blue_px} cool-blue pixels in Sodium Vapor Mesh 3D"
        assert green_px == 0, f"Found {green_px} neon-green pixels in Sodium Vapor Mesh 3D"
    finally:
        pl_mesh.close()

    # 2. Surface Currents 3D (instantaneous phase arrows) under Sodium Vapor
    n_t = len(tris)
    rng = np.random.default_rng(42)
    j_tri = rng.uniform(-10.0, 10.0, size=(n_t, 3)) + 1j * rng.uniform(
        -10.0, 10.0, size=(n_t, 3)
    )
    j_mag = np.linalg.norm(j_tri, axis=-1)
    scene_cur = surface_scene(
        verts,
        tris,
        j_mag=j_mag,
        j_tri=j_tri,
        edges=edges,
        feeds=feeds,
        ground_mode="free",
    )
    pl_cur = pyvista.Plotter(off_screen=True, window_size=(640, 480))
    try:
        render_scene_into_plotter(
            pl_cur,
            scene_cur,
            palette=SODIUM_AMBER_PALETTE,
            options={
                "cmap": "sodium_amber",
                "phase_cmap": "sodium_bipolar",
                "scalar_mode": "phase",
                "phase_base": "current",
                "phase_deg": 45.0,
                "show_axes_net": True,
            },
            reset_camera=True,
        )
        img_cur = pl_cur.screenshot(return_img=True)
        assert img_cur is not None and img_cur.size > 0
        r = img_cur[..., 0].astype(np.int32)
        g = img_cur[..., 1].astype(np.int32)
        b = img_cur[..., 2].astype(np.int32)
        blue_px = int(np.sum((b > r + 25) & (b > 60)))
        green_px = int(np.sum((g > r + 25) & (g > 60)))
        assert blue_px == 0, f"Found {blue_px} cyan/blue pixels in Sodium Vapor Currents 3D"
        assert green_px == 0, f"Found {green_px} neon-green pixels in Sodium Vapor Currents 3D"
    finally:
        pl_cur.close()


def test_sodium_2d_editors_and_toast_paint_cleanly(qapp) -> None:  # noqa: ARG001
    verts, tris, edges, feeds, _meta = build_surface_mesh_from_spec(
        {"template": "patch_seq_rot_array", "params": {}},
        design_freq_hz=5.8e9,
    )
    sv = SurfaceEditorViewport(palette=SODIUM_AMBER_PALETTE, lang="en")
    sv.resize(520, 380)
    sv.set_surface_mesh(
        verts,
        tris,
        edges=edges,
        feeds=feeds,
        ground_mode="perfect",
        info_text="Sodium check",
    )
    img_sv = QImage(520, 380, QImage.Format.Format_ARGB32)
    sv.render(img_sv)

    ep = ElementPreviewWidget(palette=SODIUM_AMBER_PALETTE, lang="en")
    ep.resize(360, 260)
    ep.update_preview(
        new_wires=[
            {
                "id": 1,
                "p1": {"x": 0.0, "y": -0.25, "z": 1.0},
                "p2": {"x": 0.0, "y": 0.25, "z": 1.0},
                "radius_mm": 2.0,
            }
        ],
        existing_wires=[
            {
                "id": 2,
                "p1": {"x": 0.2, "y": -0.24, "z": 1.0},
                "p2": {"x": 0.2, "y": 0.24, "z": 1.0},
                "radius_mm": 2.0,
            }
        ],
        feed_points=[(0.0, 0.0, 1.0)],
        ground_mode="perfect",
        info_text="Dipole",
    )
    img_ep = QImage(360, 260, QImage.Format.Format_ARGB32)
    ep.render(img_ep)

    cw = AntennaCircuitWidget(palette=SODIUM_AMBER_PALETTE, lang="en")
    cw.resize(420, 220)
    cw.set_palette(SODIUM_AMBER_PALETTE)
    img_cw = QImage(420, 220, QImage.Format.Format_ARGB32)
    cw.render(img_cw)

    toast = ToastNotification(sv, palette=SODIUM_AMBER_PALETTE)
    for kind in ("success", "info", "error"):
        toast.show_message("Sodium check", kind=kind, duration_ms=0)
        assert "#070401" in toast._icon_lbl.styleSheet()
        assert "#30D158" not in toast._icon_lbl.styleSheet()
