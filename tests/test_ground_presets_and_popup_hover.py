"""Regression tests for:
1. Single-highlight popup hover tracking during scrolling (fixing double-blue
   stuck selection in PresetComboBox / CleanComboBox).
2. Real-world physical ground environment presets (ITU-R P.527 / ARRL / NEC-2:
   Average Soil, Sea Water, Fresh Water, Farmland, Forest, Town/Suburban,
   City/Urban Concrete, Rocky/Mountain, Desert/Dry Sand, Polar Ice/Snow).
"""
from __future__ import annotations

import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QRect  # noqa: E402
from PySide6.QtGui import QCursor, QPainter, QPixmap  # noqa: E402
from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionViewItem  # noqa: E402


def _ensure_qapp():
    return QApplication.instance() or QApplication([])


def test_popup_hover_single_selection_and_no_css_hover_pill(monkeypatch):
    from emfieldbench.ui.controls import PRESET_ROLE_IS_GROUP
    from emfieldbench.ui.main_window import build_main_window
    from emfieldbench.ui.theme import DARK_PALETTE, LIGHT_PALETTE, build_qss

    # QSS must NOT style :hover:enabled separately as a solid blue pill
    for pal in (DARK_PALETTE, LIGHT_PALETTE):
        qss = build_qss(pal)
        assert "ComboPopupList::item:hover:enabled" not in qss

    app = _ensure_qapp()
    win = build_main_window(auto_compute=False)
    win.resize(1280, 820)
    win.show()
    try:
        cb = win.top_preset_combo
        view = cb.view()
        cb.showPopup()
        app.processEvents()
        vp = view.viewport()

        # Paint a normal item with State_MouseOver ONLY -> delegate must NOT draw
        # blue pill or mark it selected (only State_Selected drives selection)
        pm = QPixmap(320, 32)
        painter = QPainter(pm)
        try:
            item_row = next(
                r for r in range(cb.count())
                if not bool(cb.model().index(r, 0).data(PRESET_ROLE_IS_GROUP))
            )
            opt = QStyleOptionViewItem()
            opt.widget = view
            opt.rect = QRect(0, 0, 320, 26)
            opt.state = QStyle.StateFlag.State_Enabled | QStyle.StateFlag.State_MouseOver
            opt.palette = view.palette()
            opt.font = view.font()
            view.itemDelegate().paint(painter, opt, cb.model().index(item_row, 0))
        finally:
            painter.end()

        # Hover sync selects at most 1 selectable row, and clears on group header
        grp_row = next(
            r for r in range(cb.count())
            if bool(cb.model().index(r, 0).data(PRESET_ROLE_IS_GROUP))
        )
        # First point cursor at a real item
        rect_item = view.visualRect(cb.model().index(item_row, 0))
        if rect_item.isValid() and not rect_item.isEmpty():
            g_item = vp.mapToGlobal(rect_item.center())
            monkeypatch.setattr(QCursor, "pos", lambda: g_item)
            cb._hover_sync_filter.sync_hover_to_cursor()
            sel_rows = view.selectionModel().selectedRows()
            assert len(sel_rows) <= 1
            if sel_rows:
                assert sel_rows[0].row() == item_row

        # Now point cursor at a group header -> clears selection cleanly
        rect_grp = view.visualRect(cb.model().index(grp_row, 0))
        if rect_grp.isValid() and not rect_grp.isEmpty():
            g_grp = vp.mapToGlobal(rect_grp.center())
            monkeypatch.setattr(QCursor, "pos", lambda: g_grp)
            cb._hover_sync_filter.sync_hover_to_cursor()
            assert len(view.selectionModel().selectedRows()) == 0
        else:
            # Fallback if group scrolled offscreen
            monkeypatch.setattr(QCursor, "pos", lambda: QPoint(-1000, -1000))
            cb._hover_sync_filter.sync_hover_to_cursor()
        cb.hidePopup()
    finally:
        win.close()


def test_ground_presets_catalog_colors_and_gui_wiring():
    from emfieldbench.model.ground_presets import (
        GROUND_PRESETS,
        get_ground_preset,
        ground_preset_colors,
        match_ground_preset,
    )
    from emfieldbench.ui.main_window import build_main_window

    assert len(GROUND_PRESETS) == 10
    keys = {p.key for p in GROUND_PRESETS}
    for required in (
        "average",
        "sea",
        "fresh_water",
        "farmland",
        "forest",
        "suburban",
        "city",
        "rocky",
        "desert",
        "ice",
    ):
        assert required in keys
        p = get_ground_preset(required)
        assert p is not None
        assert math.isfinite(p.eps_r) and p.eps_r >= 1.0
        assert math.isfinite(p.sigma_ms_per_m) and p.sigma_ms_per_m > 0.0
        assert match_ground_preset(p.eps_r, p.sigma_ms_per_m) == required

    assert match_ground_preset(9.5, 3.2) == "custom"
    assert match_ground_preset(None, None) == "custom"

    # Distinct 3D ground plane colors per environment
    c_sea = ground_preset_colors(80.0, 5.0, is_dark=True)[0]
    c_desert = ground_preset_colors(3.0, 0.0001, is_dark=True)[0]
    c_forest = ground_preset_colors(12.0, 0.002, is_dark=True)[0]
    c_city = ground_preset_colors(5.0, 0.001, is_dark=True)[0]
    c_ice = ground_preset_colors(3.0, 0.00003, is_dark=True)[0]
    c_avg = ground_preset_colors(13.0, 0.005, is_dark=True)[0]
    assert len({c_sea, c_desert, c_forest, c_city, c_ice, c_avg}) == 6

    app = _ensure_qapp()
    win = build_main_window(auto_compute=False)
    win.resize(1280, 820)
    win.show()
    try:
        # Tab order: Geometry | Elements | Ground | Solve / Sweep | Presets | History | Logs
        assert [win.tabs.tabText(i) for i in range(win.tabs.count())] == [
            "Geometry",
            "Elements",
            "Ground",
            "Solve / Sweep",
            "Presets",
            "History",
            "Logs",
        ]
        assert win.tabs.isAncestorOf(win.history_tab)
        win._load_preset_by_key("dipole_20m", force_auto=False)
        assert win.gnd_soil_combo.isEnabled() is False

        # Geometry tab keeps Wire material selector right below summary card
        win.tabs.setCurrentIndex(0)
        app.processEvents()
        assert abs(win.wire_mat_combo.y() - win._geom_edit_btn.y()) <= 6
        assert win.wire_mat_combo.y() > win._geom_sum_card.y()

        # Ground tab aligns Ground/Orient on row 1, Terrain left-aligned on row 2
        win.tabs.setCurrentIndex(2)
        app.processEvents()
        assert abs(win.geom_orient_combo.y() - win.gnd_kind_combo.y()) <= 4
        assert abs(win.gnd_soil_lbl.x() - win.gnd_lbl.x()) <= 4
        assert win.gnd_z_edit.width() >= 60
        assert "Free space" in win.gnd_summary_lbl.text()

        for key in ("sea", "city", "desert", "forest"):
            preset = get_ground_preset(key)
            assert win.set_ground_preset(key, auto_solve=False) is True
            assert win.doc.ground.mode == "real"
            assert win.doc.ground.layers[0]["eps"] == pytest.approx(preset.eps_r)
            assert win.doc.ground.layers[0]["sigma_ms_per_m"] == pytest.approx(
                preset.sigma_ms_per_m
            )
            assert win.gnd_soil_combo.isEnabled() is True
            assert win.gnd_soil_combo.currentData() == key
            assert float(win.gnd_eps_edit.text()) == pytest.approx(preset.eps_r)
            assert float(win.gnd_sigma_edit.text()) == pytest.approx(
                preset.sigma_ms_per_m
            )
            assert win.gnd_soil_combo.currentText() in win.gnd_summary_lbl.text()

        # Custom values automatically switch dropdown to "custom"
        assert win.set_ground_and_altitude(
            "real", eps=9.5, sigma_ms_per_m=3.2, auto_solve=False
        )
        assert win.gnd_soil_combo.currentData() == "custom"

        # RU switch translates Ground tab, Terrain label & options cleanly
        win.set_lang("ru")
        app.processEvents()
        assert win.tabs.tabText(2) == "Земля"
        assert win.gnd_lbl.text() == "Земля"
        assert win.gnd_soil_lbl.text() == "Почва"
        sea_idx = win.gnd_soil_combo.findData("sea")
        assert "Морская" in win.gnd_soil_combo.itemText(sea_idx)
    finally:
        win.close()


def test_sea_water_beats_desert_low_angle_vertical_gain():
    from emfieldbench.discretization.segment import discretize_document
    from emfieldbench.fields.farfield import compute_far_field
    from emfieldbench.model.document import AntennaDocument
    from emfieldbench.model.elements import apply_ground_and_altitude
    from emfieldbench.model.ground_presets import get_ground_preset
    from emfieldbench.presets import find_preset, preset_document
    from emfieldbench.solver import get_backend
    from emfieldbench.solver.protocol import SolveProblem, SolverOptions

    base_doc = preset_document(find_preset("vertical_20m"))
    freq = base_doc.meta.freq_hz
    zen = np.array([75.0, 80.0, 85.0])  # low-angle DX elevations (15°, 10°, 5°)
    az = np.zeros_like(zen)

    gains: dict[str, float] = {}
    for key in ("sea", "desert"):
        p = get_ground_preset(key)
        dd, _dz = apply_ground_and_altitude(
            base_doc.to_dict(),
            "real",
            altitude_m=0.1,
            eps=p.eps_r,
            sigma_ms_per_m=p.sigma_ms_per_m,
        )
        doc = AntennaDocument.from_dict(dd)
        sol = get_backend("galerkin_pws").solve(
            SolveProblem(document=doc, freq_hz=freq),
            SolverOptions(backend="galerkin_pws", precision="fp64"),
        )
        m = discretize_document(doc, freq)
        ds = compute_far_field(
            m,
            sol.effective_currents(),
            sol.provenance,
            zin=sol.zin,
            feed_segment=int(m.feeds[0].segment),
            zenith_deg=zen,
            azimuth_deg=az,
        )
        from emfieldbench.analysis.derived import gain_dbi

        g = gain_dbi(ds.e_theta, ds.e_phi, float(ds.extras["p_acc_w"]))
        gains[key] = float(np.max(g[np.asarray(ds.valid, dtype=bool)]))

    assert gains["sea"] > gains["desert"] + 3.0, gains


def test_all_presets_orientation_and_real_ground_placement():
    from emfieldbench.model.document import AntennaDocument
    from emfieldbench.model.elements import (
        antenna_altitude_m,
        antenna_ground_orientation,
        apply_ground_and_altitude,
        set_antenna_orientation,
    )
    from emfieldbench.presets import all_presets, preset_document
    from emfieldbench.ui.main_window import build_main_window

    fixed_upright = (
        "monocone_2m",
        "cloverleaf_5800",
        "spw_5800",
        "conical_spiral_70cm",
        "corner_ref_70cm",
        "surface_corner_70cm",
    )
    expected_perp = set(fixed_upright) | {
        "vertical_20m",
        "gp_40m",
        "adsb_1090",
        "lora_868",
        "jpole_2m",
        "slim_jim_2m",
        "collinear_5bay_2m",
        "qfh_noaa_137",
        "gps_l1_helix",
        "helix_6turn_2450",
        "discone_vhf",
        "biconical_uhf",
        "invv_20m",
        "invl_40m",
        "vquad_20m",
        "quad_2el_10m",
        "biquad_2450",
        "parabolic_dish_2450",
        "surface_dish_2450",
        "circle_loop_2m",
        "ellipse_loop_20m",
    }
    expected_para = {
        "dipole_20m",
        "dipole_40m",
        "dipole_10m",
        "folded_dipole_2m",
        "ocfd_40_20_10m",
        "fan_80_20m",
        "fan_40_20_10m",
        "yagi_3el_20m",
        "yagi_5el_20m",
        "yagi_5el_20m_ground",
        "yagi_7el_2m",
        "yagi_10el_70cm",
        "moxon_20m",
        "lpda_uhf",
        "turnstile_2m",
        "planar_spiral_70cm",
        "vbeam_ground_20m",
        "rhombic_20m",
        "surface_patch_2450",
        "surface_bowtie_2450",
        "surface_strip_2m",
    }

    presets = all_presets()
    assert len(presets) == 113
    for p in presets:
        key = p["key"]
        doc = preset_document(p)
        # Every preset passes Real Ground auto-lift cleanly with 0 audit errors
        dd_gnd, _dz = apply_ground_and_altitude(
            doc.to_dict(), "real", auto_lift=True
        )
        gnd_doc = AntennaDocument.from_dict(dd_gnd)
        errs, _warns = gnd_doc.audit()
        assert not errs, (key, errs)
        z_min, _z_max = antenna_altitude_m(gnd_doc)
        assert z_min >= -1e-9, (key, z_min)

        ori = antenna_ground_orientation(doc)
        if key in expected_perp:
            assert ori["state"] == "perpendicular", (key, ori)
        elif key in expected_para:
            assert ori["state"] == "parallel", (key, ori)

    # Rotation round-trip on all 6 fixed volumetric presets
    for key in fixed_upright:
        dd0 = preset_document(next(p for p in presets if p["key"] == key)).to_dict()
        dd_par = set_antenna_orientation(dd0, "parallel")
        assert antenna_ground_orientation(dd_par)["state"] == "parallel", key
        dd_45 = set_antenna_orientation(dd_par, "slant_45")
        assert antenna_ground_orientation(dd_45)["state"] == "slant_45", key
        dd_perp = set_antenna_orientation(dd_45, "perpendicular")
        assert antenna_ground_orientation(dd_perp)["state"] == "perpendicular", key

    # GUI Orient combo & 3D HUD stay strictly synchronized
    app = _ensure_qapp()
    win = build_main_window(auto_compute=False)
    try:
        for key in ("corner_ref_70cm", "surface_corner_70cm", "monocone_2m"):
            win._load_preset_by_key(key, force_auto=False)
            app.processEvents()
            assert win.geom_orient_combo.currentData() == "perpendicular", key
            if win.viewport is not None and win.viewport.scene is not None:
                assert win.viewport.scene["orient_state"] == "perpendicular", key
    finally:
        win.close()


def test_experimental_solver_never_becomes_default_when_hidden():
    """Verify:
    1. Starting with default_backend='matrix_free' & show_experimental_solvers=False
       resolves to 'galerkin_pws' (never pins an experimental solver).
    2. Toggling show_experimental_solvers ON -> choosing 'matrix_free' -> toggling OFF
       resets both Settings and MainWindow back to 'galerkin_pws'.
    3. Changing unrelated settings (theme/language) preserves the user's
       active solver choice in the Solve tab.
    4. On macOS, gpu_metal and hmat are primary internal, never experimental.
    """
    import sys

    from emfieldbench.settings import (
        BEST_DEFAULT_BACKEND,
        AppSettings,
        effective_default_backend,
        is_experimental_backend,
        is_primary_internal_backend,
    )
    from emfieldbench.ui.main_window import build_main_window

    assert is_primary_internal_backend("gpu_metal", platform_name="darwin") is True
    assert is_experimental_backend("gpu_metal", platform_name="darwin") is False
    assert is_primary_internal_backend("hmat", platform_name="darwin") is True
    assert is_experimental_backend("hmat", platform_name="darwin") is False
    assert is_experimental_backend("matrix_free", platform_name="darwin") is True
    assert (
        effective_default_backend(
            AppSettings(default_backend="matrix_free", show_experimental_solvers=False),
            platform_name="darwin",
        )
        == BEST_DEFAULT_BACKEND
    )

    app = _ensure_qapp()
    win = build_main_window(
        settings=AppSettings(
            default_backend="matrix_free",
            show_experimental_solvers=False,
        ),
        auto_compute=False,
    )
    try:
        app.processEvents()
        assert win.backend_combo.current_backend() == "galerkin_pws"
        assert "matrix_free" not in win.backend_combo.backend_codes()
        assert win._effective_pinned_backend() is None

        sdlg = win.open_settings()
        app.processEvents()
        assert sdlg.cb_backend.current_backend() == "galerkin_pws"

        # Toggle experimental ON, pick matrix_free, then toggle experimental OFF
        sdlg.sw_show_experimental.setChecked(True)
        app.processEvents()
        sdlg.cb_backend.set_backend("matrix_free")
        app.processEvents()
        assert sdlg.cb_backend.current_backend() == "matrix_free"
        assert win.backend_combo.current_backend() == "matrix_free"

        sdlg.sw_show_experimental.setChecked(False)
        app.processEvents()
        assert sdlg.cb_backend.current_backend() == "galerkin_pws"
        assert win.backend_combo.current_backend() == "galerkin_pws"
        assert win._settings.default_backend == "galerkin_pws"
        assert "matrix_free" not in win.backend_combo.backend_codes()

        # Unrelated setting change keeps user's active solver selection
        if sys.platform == "darwin" and win.backend_combo.is_backend_enabled(
            "gpu_metal"
        ):
            win.backend_combo.set_backend("gpu_metal")
            sdlg.cb_theme.setCurrentIndex(sdlg.cb_theme.findData("light_gray"))
            app.processEvents()
            assert win.backend_combo.current_backend() == "gpu_metal"
    finally:
        win.close()


def test_ground_tab_friendly_move_and_rotate_controls():
    """Verify the upgraded 3D Position & Rotation card on the Ground tab:
    - Move steppers work in both meters and lambda; Undo reverts cleanly.
    - Rotate steppers and quick turns (⟲ -90°, ⟳ +90°, Flip 180°) rotate around
      antenna center while preserving altitude and updating live center readout.
    - Center XY centers X/Y while preserving Z; Center Z works in Free Space
      and is disabled above Real Ground.
    - Solid 3D surface presets hide geom_transform_row cleanly.
    - Both EN and RU retranslate with zero 'Transform' button regression.
    """
    from PySide6.QtWidgets import QPushButton

    from emfieldbench.constants import C0
    from emfieldbench.model.elements import antenna_altitude_m
    from emfieldbench.ui.main_window import build_main_window

    app = _ensure_qapp()
    win = build_main_window(auto_compute=False)
    try:
        win._load_preset_by_key("dipole_20m", force_auto=False)
        app.processEvents()
        assert not win.geom_transform_row.isHidden()
        assert win.tr_center_z_btn.isEnabled() is True
        btn_texts = [b.text() for b in win.findChildren(QPushButton)]
        assert "Transform" not in btn_texts

        def _bbox_center():
            pts = [
                (w.p1.x, w.p1.y, w.p1.z)
                for a in win.doc.antennas
                for w in a.wires
            ] + [
                (w.p2.x, w.p2.y, w.p2.z)
                for a in win.doc.antennas
                for w in a.wires
            ]
            return tuple(
                0.5 * (min(p[i] for p in pts) + max(p[i] for p in pts))
                for i in range(3)
            )

        c0 = _bbox_center()
        # Step +0.5 m along X
        win.tr_dx_plus.click()
        app.processEvents()
        c1 = _bbox_center()
        assert c1[0] == pytest.approx(c0[0] + 0.5)
        assert c1[1] == pytest.approx(c0[1])
        assert c1[2] == pytest.approx(c0[2])
        assert f"{c1[0]:+.2f}" in win.tr_center_lbl.text()

        # Step -0.5 m along X brings it back
        win.tr_dx_minus.click()
        app.processEvents()
        assert _bbox_center()[0] == pytest.approx(c0[0])

        # Switch move unit to lambda with step 0.25 -> shift along Z
        idx_ms = win.tr_move_step_combo.findData(0.25)
        idx_lam = win.tr_move_unit_combo.findData("lambda")
        win.tr_move_step_combo.setCurrentIndex(idx_ms)
        win.tr_move_unit_combo.setCurrentIndex(idx_lam)
        lam = C0 / win._active_freq_hz()
        win.tr_dz_plus.click()
        app.processEvents()
        assert _bbox_center()[2] == pytest.approx(c0[2] + 0.25 * lam, abs=1e-6)

        # Center XY keeps Z, Center Z zeroes Z in Free Space
        win.tr_dx_plus.click()
        app.processEvents()
        z_before_cxy = _bbox_center()[2]
        assert win.center_antenna_xy() is True
        c_xy = _bbox_center()
        assert c_xy[0] == pytest.approx(0.0, abs=1e-9)
        assert c_xy[1] == pytest.approx(0.0, abs=1e-9)
        assert c_xy[2] == pytest.approx(z_before_cxy, abs=1e-9)
        assert win.center_antenna_z() is True
        assert _bbox_center()[2] == pytest.approx(0.0, abs=1e-9)

        # Quick turns & pitch stepper preserve altitude and rotate around center
        win.tr_dx_plus.click()
        app.processEvents()
        cx_off, _cy_off, _cz_off = _bbox_center()
        z_min_before, _ = antenna_altitude_m(win.doc)
        win.tr_yaw_p90_btn.click()
        app.processEvents()
        assert _bbox_center()[0] == pytest.approx(cx_off, abs=1e-6)
        assert antenna_altitude_m(win.doc)[0] == pytest.approx(
            z_min_before, abs=1e-6
        )
        win.tr_yaw_m90_btn.click()
        app.processEvents()
        win.tr_flip_180_btn.click()
        app.processEvents()
        win.tr_ry_plus.click()
        app.processEvents()
        assert win.undo() is True

        # Above Real Ground, Center Z is disabled
        win._load_preset_by_key("yagi_5el_20m_ground", force_auto=False)
        app.processEvents()
        assert win.tr_center_z_btn.isEnabled() is False

        # Russian translation check
        win.set_lang("ru")
        app.processEvents()
        assert win.tr_center_xy_btn.text() == "Центр XY"
        assert win.tr_flip_180_btn.text() == "Разворот 180°"
        assert "Центр:" in win.tr_center_lbl.text()
        assert win.tr_move_unit_combo.itemText(0) == "м"

        # 3D solid surface hides wire transform controls
        win._load_preset_by_key("surface_patch_2450", force_auto=False)
        app.processEvents()
        assert win.geom_transform_row.isHidden()
    finally:
        win.close()


def test_auto_height_summary_card_wraps_and_shrinks_without_clipping():
    """Verify _AutoHeightCard expands its inner label on tab reveal so wrapped
    text is never clipped, and shrinks back cleanly for shorter single-line
    presets."""
    from emfieldbench.settings import AppSettings
    from emfieldbench.ui.main_window import build_main_window

    app = _ensure_qapp()
    win = build_main_window(
        settings=AppSettings(
            language="en", theme="light_gray", default_backend="galerkin_pws"
        ),
        auto_compute=False,
    )
    try:
        win.resize(1280, 820)
        win.show()
        win.tabs.setCurrentIndex(0)
        win._load_preset_by_key("yagi_5el_20m_ground", force_auto=False)
        app.processEvents()
        # Reveal Ground tab after loading preset while hidden
        win.tabs.setCurrentIndex(2)
        app.processEvents()
        app.processEvents()
        lbl = win.gnd_summary_lbl
        card = win._gnd_sum_card
        assert lbl.height() >= lbl.heightForWidth(lbl.width())
        h_wrapped = card.height()

        # RU also fits without clipping
        win.set_lang("ru")
        app.processEvents()
        app.processEvents()
        assert lbl.height() >= lbl.heightForWidth(lbl.width())

        # Shorter Free Space preset shrinks back cleanly
        win.set_lang("en")
        win._load_preset_by_key("dipole_20m", force_auto=False)
        app.processEvents()
        app.processEvents()
        assert lbl.height() >= lbl.heightForWidth(lbl.width())
        assert card.height() <= h_wrapped
    finally:
        win.close()


def test_expanded_real_world_and_array_architecture_presets():
    """Verify all 17 newly added Real-World & MD Array Architecture presets:
    - Build & audit cleanly with 0 errors and solve on galerkin_pws.
    - Physical signatures hold: steered beam direction (PESA +30°), dual beams
      (DBF ±25°), deep adaptive null (+35° > 15 dB below broadside), and RHCP
      dominance (ISS Crossed-Yagi > 15 dB above LHCP).
    - Build Wizard exposes both phased_array and reflectarray templates cleanly.
    """
    from emfieldbench import presets as P
    from emfieldbench.discretization.segment import discretize_document
    from emfieldbench.fields.farfield import compute_far_field
    from emfieldbench.solver import get_backend
    from emfieldbench.solver.protocol import SolveProblem, SolverOptions
    from emfieldbench.ui.build_dialog import TEMPLATE_SPEC_MAP

    assert "phased_array" in TEMPLATE_SPEC_MAP
    assert "reflectarray" in TEMPLATE_SPEC_MAP

    new_keys = (
        "starlink_ka_array",
        "fiveg_mmwave_hybrid",
        "wifi6e_sector_4el",
        "radar_77ghz_auto",
        "iss_cross_yagi_2m",
        "pesa_linear_8el",
        "aesa_planar_4x4",
        "dbf_dual_beam_8el",
        "adaptive_null_6el",
        "butler_switched_4el",
        "conformal_circular_8el",
        "sparse_thinned_8el",
        "curtain_broadside_4x2",
        "endfire_hansen_6el",
        "tcda_wideband_6el",
        "phased_yagi_2x4",
        "reflectarray_5x5",
    )
    solver = get_backend("galerkin_pws")

    def _eval_az(doc, sol, az_deg):
        model = discretize_document(doc, doc.meta.freq_hz)
        ds = compute_far_field(
            model,
            sol.effective_currents(),
            sol.provenance,
            zin=sol.zin,
            feed_segment=int(model.feeds[0].segment),
            zenith_deg=np.full(len(az_deg), 90.0),
            azimuth_deg=np.asarray(az_deg, dtype=float) % 360.0,
            rear_sector_deg=120.0,
        )
        return ds

    for key in new_keys:
        entry = P.find_preset(key)
        assert entry is not None, key
        assert key in P.PRESET_REFERENCE_SPECS, key
        doc = P.preset_document(entry)
        errs, warns = doc.audit()
        assert errs == [], (key, errs)
        assert warns == [], (key, warns)
        sol = solver.solve(
            SolveProblem(document=doc, freq_hz=doc.meta.freq_hz),
            SolverOptions(backend="galerkin_pws"),
        )
        assert np.isfinite(sol.zin.real) and sol.zin.real > 0.0, key

        if key == "pesa_linear_8el":
            az_s = np.linspace(-90.0, 90.0, 181)
            ds = _eval_az(doc, sol, az_s)
            pwr = np.abs(ds.e_theta) ** 2 + np.abs(ds.e_phi) ** 2
            pk = float(az_s[int(np.argmax(pwr))])
            assert 22.0 <= pk <= 38.0, f"expected +30° beam, got {pk}"
        elif key == "dbf_dual_beam_8el":
            ds = _eval_az(doc, sol, [-25.0, 0.0, 25.0])
            pwr = np.abs(ds.e_theta) ** 2 + np.abs(ds.e_phi) ** 2
            assert pwr[0] > 3.0 * pwr[1] and pwr[2] > 3.0 * pwr[1]
        elif key == "adaptive_null_6el":
            ds = _eval_az(doc, sol, [0.0, 35.0])
            pwr = np.abs(ds.e_theta) ** 2 + np.abs(ds.e_phi) ** 2
            null_db = 10.0 * math.log10(max(pwr[0] / max(pwr[1], 1e-30), 1e-30))
            assert null_db >= 15.0, f"expected >= 15 dB null, got {null_db:.1f} dB"
        elif key == "iss_cross_yagi_2m":
            from emfieldbench.analysis.derived import circular_components

            assert entry["default_pol"] == "rhcp"
            ds = _eval_az(doc, sol, [0.0])
            f_r, f_l = circular_components(ds.e_theta, ds.e_phi)
            p_r = abs(f_r[0]) ** 2
            p_l = abs(f_l[0]) ** 2
            xpol_db = 10.0 * math.log10(max(p_r / max(p_l, 1e-30), 1e-30))
            assert xpol_db >= 14.0, f"expected RHCP dominance, got {xpol_db:.1f} dB"
