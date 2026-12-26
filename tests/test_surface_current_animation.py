"""Tests for 3D RWG surface current/charge phase animation, vector arrows, and hotspots."""
from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from antfieldbench.formulation.rwg import (
    compute_surface_hotspots,
    rwg_triangle_charges,
    rwg_triangle_currents,
)
from antfieldbench.formulation.rwg_meshes import build_surface_mesh_from_spec
from antfieldbench.presets import find_preset, preset_document
from antfieldbench.solver import get_backend
from antfieldbench.solver.gpu_metal.device import is_metal_available
from antfieldbench.solver.protocol import SolveProblem, SolverOptions


def _best_surface_backend() -> str:
    return "gpu_metal" if is_metal_available() else "rwg_surface"


def test_rwg_surface_charge_conservation_and_hotspots() -> None:
    """Exact RWG continuity guarantees net charge sum(A_t * rho_s) == 0 on isolated PEC."""
    for pkey in ("surface_patch_2450", "leo_ku_hex_aesa_19el"):
        doc = preset_document(find_preset(pkey))
        freq = float(doc.meta.freq_hz)
        bname = _best_surface_backend()
        sol = get_backend(bname).solve(
            SolveProblem(doc, freq), SolverOptions(backend=bname)
        )
        verts, tris, edges, _feeds, _meta = build_surface_mesh_from_spec(
            doc.primary_surface, freq
        )
        eff = sol.effective_currents()
        cents, areas, j_tri = rwg_triangle_currents(verts, tris, edges, eff)
        rho_tri = rwg_triangle_charges(verts, tris, edges, eff, freq)

        assert rho_tri.shape == (len(tris),)
        assert np.all(np.isfinite(rho_tri.real)) and np.all(np.isfinite(rho_tri.imag))
        q_abs = float(np.sum(areas * np.abs(rho_tri)))
        q_net = abs(complex(np.sum(areas * rho_tri)))
        assert q_abs > 0.0
        # Exact global charge conservation on isolated ungrounded PEC mesh
        assert q_net / q_abs < 1e-13

        hs = compute_surface_hotspots(cents, np.linalg.norm(j_tri, axis=-1), np.abs(rho_tri))
        assert len(hs["current_hotspots"]) >= 1
        assert len(hs["charge_hotspots"]) >= 1


def test_3d_surface_phase_animation_inplace_vtk_updates_pixels_and_arrows() -> None:
    """Both Current+Arrows and Charge diverging waves update VTK pixels in-place."""
    pv = pytest.importorskip("pyvista")
    from antfieldbench.ui.theme import DARK_PALETTE
    from antfieldbench.ui.view3d import surface_scene
    from antfieldbench.ui.viewport_qt import (
        _compute_surface_arrow_points,
        render_scene_into_plotter,
    )

    doc = preset_document(find_preset("leo_ku_hex_aesa_19el"))
    freq = float(doc.meta.freq_hz)
    bname = _best_surface_backend()
    sol = get_backend(bname).solve(
        SolveProblem(doc, freq), SolverOptions(backend=bname)
    )
    verts, tris, edges, _feeds, _meta = build_surface_mesh_from_spec(
        doc.primary_surface, freq
    )
    eff = sol.effective_currents()
    cents, _areas, j_tri = rwg_triangle_currents(verts, tris, edges, eff)
    rho_tri = rwg_triangle_charges(verts, tris, edges, eff, freq)
    j_mag = np.linalg.norm(j_tri, axis=-1)
    hs = compute_surface_hotspots(cents, j_mag, np.abs(rho_tri))

    sc = surface_scene(
        verts, tris,
        j_mag=j_mag,
        j_tri=j_tri,
        rho_tri=rho_tri,
        centroids=cents,
        hotspots=hs,
        n_edges=len(edges),
    )

    # 1. Current + rotating 3D vector arrows phase update
    targets_cur: list[dict] = []
    pl = pv.Plotter(off_screen=True, window_size=(520, 380))
    try:
        render_scene_into_plotter(
            pl,
            sc,
            palette=DARK_PALETTE,
            options={
                "scalar_mode": "phase",
                "phase_base": "current",
                "phase_deg": 0.0,
                "show_hotspots": True,
            },
            phase_targets_out=targets_cur,
        )
        kinds = {t["kind"] for t in targets_cur}
        assert kinds == {"surface_current", "surface_arrows"}
        img0 = np.asarray(pl.screenshot(return_img=True))

        # In-place update to phi = 90 deg (quadrature rotation on RHCP AESA!)
        arrow_tgt = next(t for t in targets_cur if t["kind"] == "surface_arrows")
        pts0 = np.asarray(arrow_tgt["mesh"].points, dtype=float).copy()
        cur_tgt = next(t for t in targets_cur if t["kind"] == "surface_current")

        c90, s90 = 0.0, 1.0
        cur_tgt["mesh"].cell_data["surface_scalar"][:] = (
            np.linalg.norm(cur_tgt["j_re"] * c90 - cur_tgt["j_im"] * s90, axis=-1)
            * cur_tgt["scale"]
        )
        cur_tgt["mesh"].Modified()
        pts90 = _compute_surface_arrow_points(
            arrow_tgt["centers"],
            arrow_tgt["normals"],
            arrow_tgt["j_re"],
            arrow_tgt["j_im"],
            j_max=arrow_tgt["j_max"],
            max_len=arrow_tgt["max_len"],
            lift_m=arrow_tgt["lift_m"],
            phase_deg=90.0,
        )
        arrow_tgt["mesh"].points[:] = pts90
        arrow_tgt["mesh"].Modified()
        pl.render()
        img90 = np.asarray(pl.screenshot(return_img=True))

        assert float(np.max(np.abs(pts90 - pts0))) > 1e-5
        assert int(np.sum(np.any(img0 != img90, axis=-1))) > 150
    finally:
        pl.close()

    # 2. Charge diverging wave phase update (Re(rho_s * e^{j*phi}))
    targets_q: list[dict] = []
    pl2 = pv.Plotter(off_screen=True, window_size=(520, 380))
    try:
        render_scene_into_plotter(
            pl2,
            sc,
            palette=DARK_PALETTE,
            options={
                "scalar_mode": "phase",
                "phase_base": "charge",
                "phase_deg": 0.0,
            },
            phase_targets_out=targets_q,
        )
        assert len(targets_q) == 1 and targets_q[0]["kind"] == "surface_charge"
        img_q0 = np.asarray(pl2.screenshot(return_img=True))
        qt = targets_q[0]
        qt["mesh"].cell_data["surface_scalar"][:] = (-qt["rho_im"]) * qt["scale"]
        qt["mesh"].Modified()
        pl2.render()
        img_q90 = np.asarray(pl2.screenshot(return_img=True))
        assert int(np.sum(np.any(img_q0 != img_q90, axis=-1))) > 300
    finally:
        pl2.close()


def test_gui_3d_surface_current_charge_animation_zero_solve(monkeypatch) -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from antfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        win._load_preset_by_key("surface_patch_2450", force_auto=False)
        win.backend_combo.set_backend(_best_surface_backend())
        app.processEvents()

        # Compute 3D surface currents
        win._switch_3d_mode("currents")
        while win._worker is not None:
            app.processEvents()
        assert win.viewport is not None
        assert win._v3d_mode == "currents"

        # Count solver calls during animation / scrubbing / charge / hotspots -> MUST BE 0!
        calls = {"n": 0}
        b_act = win.backend_combo.current_backend()
        be = get_backend(b_act)
        orig = be.solve

        def _counting(*a, **kw):
            calls["n"] += 1
            return orig(*a, **kw)

        monkeypatch.setattr(be, "solve", _counting)

        # Play current animation for 5 ticks (30 deg)
        win.v3d_anim_btn.setChecked(True)
        for _ in range(5):
            win._on_v3d_anim_tick()
        st = win.viewport.wire_scalar_state()
        assert st["scalar_mode"] == "phase"
        assert st["phase_base"] == "current"
        assert st["phase_deg"] == pytest.approx(30.0, abs=1e-6)
        assert calls["n"] == 0

        # Switch to Charge wave while playing -> stays playing, switches to symmetric bwr!
        idx_q = win.v3d_scalar_combo.findData("charge")
        win.v3d_scalar_combo.setCurrentIndex(idx_q)
        st_q = win.viewport.wire_scalar_state()
        assert st_q["scalar_mode"] == "phase"
        assert st_q["phase_base"] == "charge"
        assert st_q["cmap"] == "bwr"
        assert st_q["clim"][0] == pytest.approx(-st_q["clim"][1], rel=1e-12)
        assert calls["n"] == 0

        # Toggle Hotspots on 3D surface -> populates both J# and Q# pins
        win.v3d_hotspots_chk.setChecked(True)
        st_hs = win.viewport.wire_scalar_state()
        assert any("|Js|" in p["label"] for p in st_hs["hotspot_pins"])
        assert any("|ρs|" in p["label"] for p in st_hs["hotspot_pins"])
        assert calls["n"] == 0

        # Stop resets phase to 0 and restores Play label
        win.v3d_anim_btn.setChecked(False)
        assert win.v3d_phase_slider.value() == 0
        assert "Animate" in win.v3d_anim_btn.text()
        assert win.viewport.wire_scalar_state()["scalar_mode"] == "charge"
    finally:
        win.close()
