"""M8i 3D viewport gates.

The scene builders are pure data functions over the CANONICAL engine
outputs, so the core gates run headless (no Qt, no windowed GL).
The Qt-embedded widget gates the honest degradation (offscreen platform
-> visible reason, scene data still recorded). One render smoke uses
pyvista's non-Qt offscreen renderer where GL exists, and skips by name
where it does not — pixel VALUES are never asserted, only that a real
PNG comes out of the real pipeline.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

pv = pytest.importorskip("pyvista")
pytest.importorskip("pyvistaqt")

from antfieldbench.discretization.segment import discretize_document  # noqa: E402
from antfieldbench.model.document import AntennaDocument  # noqa: E402
from antfieldbench.ui.view3d import pattern_scene, wires_scene  # noqa: E402

DECKS = Path("benchmarks/bakeoffs/decks")
FREQ = 14.05e6


def _deck():
    return AntennaDocument.from_dict(json.loads(
        (DECKS / "free_u41.afb.json").read_text()))


def _engine_ds_and_gain(doc):
    from antfieldbench.analysis.derived import gain_dbi
    from antfieldbench.fields.farfield import compute_far_field
    from antfieldbench.solver import get_backend
    from antfieldbench.solver.protocol import SolveProblem, SolverOptions

    sol = get_backend("reference_dense").solve(
        SolveProblem(document=doc, freq_hz=FREQ), SolverOptions())
    model = discretize_document(doc, FREQ)
    zen = np.repeat(np.linspace(0.0, 180.0, 37), 72)
    az = np.tile(np.linspace(0.0, 355.0, 72), 37)
    ds = compute_far_field(
        model, sol.currents, sol.provenance, zin=sol.zin,
        feed_segment=int(model.feeds[0].segment),
        zenith_deg=zen, azimuth_deg=az,
        rear_sector_deg=float(doc.setup.fb_rear_sector_deg))
    gain = gain_dbi(ds.e_theta, ds.e_phi, float(ds.extras["p_acc_w"]))
    return ds, gain, sol, model


# -- builders (headless, no Qt) ----------------------------------------------

def test_wires_scene_matches_model_and_currents():
    doc = _deck()
    model = discretize_document(doc, FREQ)
    _, _, sol, _ = _engine_ds_and_gain(doc)

    scene = wires_scene(model)
    assert scene["n_wires"] == len(model.wires)
    assert len(scene["blocks"]) == len(model.wires)
    assert scene["current_mag"] is None

    scene_c = wires_scene(model, sol.currents)
    # per-wire slicing via model.wire_of must reassemble the FULL
    # solve-order magnitudes (segment-count pin from the deck family:
    # u41 -> 41 segments on one wire)
    assert model.n_segments == 41
    assert np.allclose(scene_c["current_mag"], np.abs(sol.currents))
    block = scene_c["blocks"][0]
    assert np.allclose(block.cell_data["|I|"], np.abs(sol.currents))


def test_pattern_scene_arrays_equal_engine():
    doc = _deck()
    ds, gain, _sol, _model = _engine_ds_and_gain(doc)
    scene = pattern_scene(ds, gain)

    n_zen, n_az = 37, 72
    assert (scene["n_zen"], scene["n_az"]) == (n_zen, n_az)
    assert scene["mesh"].n_points == (n_az + 1) * n_zen

    # documented radius mapping, recomputed independently here
    valid = np.asarray(ds.valid, dtype=bool) & np.isfinite(gain)
    gmax = float(np.max(gain[valid]))
    gfloor = gmax - 20.0
    t = np.clip((np.asarray(gain) - gfloor) / (gmax - gfloor), 0.0, 1.0)
    t[~valid] = 0.0
    r_exp = 0.25 + 0.75 * t
    assert np.allclose(scene["radius"], r_exp)

    # mesh scalars are exactly the engine gains (with the wrap column
    # duplicating az=0): compare as multisets against engine + copy
    scalars = np.sort(np.asarray(scene["mesh"]["gain_dbi"]))
    u_az = np.unique(np.asarray(ds.azimuth_deg))
    az0 = np.sort(np.asarray(gain)[np.asarray(ds.azimuth_deg) == u_az.min()])
    expected = np.sort(np.concatenate([np.asarray(gain), az0]))
    assert np.allclose(scalars, expected)

    # geometry pin: mesh radius of each ORIGINAL sample equals r_exp
    pts = np.asarray(scene["mesh"].points)[: n_az * n_zen]
    # (StructuredGrid ordering is Fortran over (az, zen); compare norms
    # as a multiset against r_exp — the scalars gate pins the mapping)
    norms = np.sort(np.linalg.norm(pts, axis=1))
    assert np.allclose(norms, np.sort(r_exp))


def test_pattern_scene_refuses_non_product_grid():
    import types

    doc = _deck()
    ds, gain, _sol, _model = _engine_ds_and_gain(doc)
    zen = np.asarray(ds.zenith_deg).copy()
    zen[0] = 45.5  # drops the 0.0 unique row -> no longer a full product
    ds2 = types.SimpleNamespace(
        zenith_deg=zen, azimuth_deg=np.asarray(ds.azimuth_deg),
        valid=np.asarray(ds.valid), coords=np.asarray(ds.coords))
    with pytest.raises(ValueError, match="product|parallel"):
        pattern_scene(ds2, np.asarray(gain))


# -- Qt widget degradation + workbench integration (offscreen) ---------------

def test_viewport3d_offscreen_degrades_honestly():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    from antfieldbench.ui.viewport_qt import Viewport3D

    vp = Viewport3D()
    # offscreen platform: no GL — the fallback must be VISIBLE and the
    # scene must still be recorded (data path never dies with GL)
    assert vp.gl_ok is False
    assert vp.gl_reason  # names the cause
    vp.show_scene({"kind": "wires", "blocks": [], "n_wires": 0,
                   "n_segments": 0, "current_mag": None})
    assert vp.scene is not None and vp.scene["kind"] == "wires"
    vp.close()


def test_viewport3d_onscreen_gl_end_to_end():
    """Runs ONLY on a real windowed platform (dev box: run without
    QT_QPA_PLATFORM=offscreen). Honest skip on CI/headless. This is
    the gate that the M8i offscreen runs could NEVER provide: real
    GL context, real VTK render window, handle PolyData (pyvista
    >=0.49 refuses bare lists), custom interactor install.
    Motivation: the user's first on-screen macOS run exposed the
    whole GL branch as untested code (wrong plotter-API assumption:
    pyvistaqt >=0.9 interactors ARE the plotter)."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])  # noqa: F841
    from PySide6.QtGui import QGuiApplication

    if QGuiApplication.platformName() == "offscreen":
        pytest.skip("needs a windowed platform "
                    "(unset QT_QPA_PLATFORM on a desktop session)")
    from antfieldbench.ui.main_window import build_main_window

    win = build_main_window(str(DECKS / "free_u41.afb.json"))
    try:
        assert win.viewport is not None
        assert win.viewport.gl_ok is True, win.viewport.gl_reason
        win._on_view_currents()   # real scene -> add_mesh + handles
        assert win.wait_for_work()
        assert win.viewport.scene["kind"] == "wires"
        win._on_view_pattern()    # real pattern mesh render
        assert win.wait_for_work()
        assert win.viewport.scene["kind"] == "pattern"
    finally:
        win.close()


def test_workbench_3d_integration_offscreen():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    from antfieldbench.ui.main_window import build_main_window

    win = build_main_window(str(DECKS / "free_u41.afb.json"))
    try:
        assert win.viewport is not None
        # wires scene installed on open (engine == model, no solve needed)
        assert win.viewport.scene["kind"] == "wires"
        assert win.viewport.scene["n_segments"] == 41

        win._on_view_pattern()
        assert win.wait_for_work()
        assert win.viewport.scene["kind"] == "pattern"
        assert win.viewport.scene["mesh"].n_points == 73 * 37

        win._on_view_currents()
        assert win.wait_for_work()
        assert win.viewport.scene["kind"] == "wires"
        assert win.viewport.scene["current_mag"] is not None
        assert "3D surface grid" in win.log_view.toPlainText()
    finally:
        win.close()


# -- render smoke (real VTK where GL exists; skips by name otherwise) --------

def test_nonqt_offscreen_render_smoke(tmp_path):
    doc = _deck()
    ds, gain, _sol, _model = _engine_ds_and_gain(doc)
    scene = pattern_scene(ds, gain)
    plotter = pv.Plotter(off_screen=True)
    plotter.add_mesh(scene["mesh"], scalars="gain_dbi")
    out = tmp_path / "render.png"
    try:
        plotter.screenshot(str(out))
    except Exception as exc:  # headless CI without GL — honest skip
        pytest.skip(f"VTK offscreen render unavailable here: {exc}")
    finally:
        plotter.close()
    assert out.is_file() and out.read_bytes()[:4] == b"\x89PNG"


def test_mmwave_basis_and_bounds_scale_proportionally():
    """Millimeter-scale antennas (e.g. 77 GHz array, 1.0x16.4x3.8 mm) must
    not get clamped to 0.05 m bounds or 0.02 m basis arrows."""
    from antfieldbench.ui.viewport_qt import (
        _add_origin_vector_basis,
        _compute_peak_camera_pose,
        _compute_wires_world_bounds,
    )

    wb_bounds = (-0.0005, 0.0005, -0.0082, 0.0082, -0.0019, 0.0019)
    scene = {
        "kind": "wires",
        "wire_bounds": wb_bounds,
        "ground_mode": "free",
        "markers": [],
    }
    res = _compute_wires_world_bounds(scene, {"show_ground": False})
    assert res is not None
    bounds, _center, rad = res
    assert rad < 0.02, f"mmWave radius clamped too large: {rad}"

    pose = _compute_peak_camera_pose(scene, {"show_ground": False})
    assert pose is not None
    assert pose["parallel_scale"] < 0.02

    # Verify _add_origin_vector_basis creates arrows proportional to 0.0164 m
    added_meshes: list = []

    class _DummyPlotter:
        def add_mesh(self, mesh, **_kw):
            added_meshes.append(mesh)

        def add_point_labels(self, *_a, **_kw):
            pass

    _add_origin_vector_basis(_DummyPlotter(), bounds, is_dark=False)
    assert len(added_meshes) == 6  # 3 shafts + 3 cones
    max_coord = max(
        float(np.max(np.abs(m.bounds))) for m in added_meshes
    )
    span = max(wb_bounds[1] - wb_bounds[0], wb_bounds[3] - wb_bounds[2],
               wb_bounds[5] - wb_bounds[4])
    assert max_coord < 0.25 * span, (
        f"mmWave basis arrow tip {max_coord:.5f} m exceeds 0.25x span ({span:.5f} m)"
    )


def test_v3d_sources_checkbox_and_marker_gating():
    from PySide6.QtWidgets import QApplication

    from antfieldbench.ui.main_window import build_main_window
    from antfieldbench.ui.viewport_qt import (
        DEFAULT_DISPLAY_OPTIONS,
        render_scene_into_plotter,
    )

    assert DEFAULT_DISPLAY_OPTIONS["show_sources"] is True

    class _MarkerPlotter:
        def __init__(self):
            self.points_calls = 0
            self.label_calls = 0

        def clear(self):
            pass

        def add_mesh(self, *_a, **_kw):
            pass

        def add_points(self, *_a, **_kw):
            self.points_calls += 1

        def add_point_labels(self, *_a, **_kw):
            self.label_calls += 1

        def show_grid(self, **_kw):
            pass

        def add_axes(self, **_kw):
            pass

        def view_isometric(self):
            pass

        def reset_camera(self, **_kw):
            pass

        def reset_camera_clipping_range(self):
            pass

    scene = {
        "kind": "wires",
        "blocks": [],
        "wire_bounds": (-0.01, 0.01, -0.01, 0.01, 0.0, 0.02),
        "ground_mode": "free",
        "feed_markers": [{"xyz": (0.0, 0.0, 0.01), "label": "V1 · 1V"}],
        "load_markers": [{"xyz": (0.005, 0.0, 0.01), "label": "L1 · 1µH"}],
    }
    pl_on = _MarkerPlotter()
    render_scene_into_plotter(
        pl_on,
        scene,
        options={**DEFAULT_DISPLAY_OPTIONS, "show_axes_net": False, "show_sources": True},
    )
    assert pl_on.points_calls == 2
    assert pl_on.label_calls == 2

    pl_off = _MarkerPlotter()
    render_scene_into_plotter(
        pl_off,
        scene,
        options={**DEFAULT_DISPLAY_OPTIONS, "show_axes_net": False, "show_sources": False},
    )
    assert pl_off.points_calls == 0
    assert pl_off.label_calls == 0

    QApplication.instance() or QApplication([])
    win = build_main_window(lang="en", persist_settings=False, auto_compute=False)
    try:
        assert hasattr(win, "v3d_chk_sources")
        assert win.v3d_chk_sources.text() == "Feed && Loads"
        assert win.v3d_chk_sources.isChecked() is True
        win._set_3d_mode_ui("pattern")
        assert win.v3d_chk_sources.isHidden() is True
        win._set_3d_mode_ui("currents")
        assert win.v3d_chk_sources.isHidden() is False
        win._set_3d_mode_ui("wires")
        assert win.v3d_chk_sources.isHidden() is False

        win.v3d_chk_sources.setChecked(False)
        if win.viewport is not None:
            assert win.viewport._options["show_sources"] is False
        win.v3d_chk_sources.setChecked(True)
        if win.viewport is not None:
            assert win.viewport._options["show_sources"] is True
    finally:
        win.close()
