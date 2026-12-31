"""Tests for UX polish batch:
1. Reduced trackpad / wheel zoom sensitivity across canvases.
2. All 32 wire/array templates valid at HF, VHF, UHF (432.1 MHz), and SHF (2450 MHz).
3. Element wizard preserves 'Add to current antenna' when browsing 3D surfaces.
4. Surface/plate mesh subdivision controls + biquad/corner_reflector parametric controls.
5. CheckedCategoryComboBox tick + scroll + remembering last selected element.
6. In-scene RGB +X/+Y/+Z vector basis helper in main 3D viewport.
"""
from __future__ import annotations

import math

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from emfieldbench.discretization.segment import discretize_document  # noqa: E402
from emfieldbench.formulation.rwg_meshes import (  # noqa: E402
    SURFACE_TEMPLATES,
    build_surface_mesh_from_spec,
    default_surface_params,
)
from emfieldbench.model import builders  # noqa: E402
from emfieldbench.model.document import SurfaceSpec  # noqa: E402
from emfieldbench.model.parametric import (  # noqa: E402
    parametric_controls_state,
    retessellate_parametric,
)
from emfieldbench.ui.build_dialog import TEMPLATE_SPECS  # noqa: E402
from emfieldbench.ui.controls import CheckedCategoryComboBox  # noqa: E402
from emfieldbench.ui.element_preview import ElementPreviewWidget  # noqa: E402
from emfieldbench.ui.main_window import build_main_window  # noqa: E402
from emfieldbench.ui.pattern_view import PatternPlot  # noqa: E402
from emfieldbench.ui.smith_view import SmithPlot  # noqa: E402


def _make_wheel_event(pos: QPointF, *, px_y: int = 0, ang_y: int = 0) -> QWheelEvent:
    return QWheelEvent(
        pos,
        pos,
        QPoint(0, px_y),
        QPoint(0, ang_y),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )


def test_zoom_sensitivity_reduced_across_canvases():
    QApplication.instance() or QApplication([])

    # ElementPreviewWidget: small trackpad event zooms gently (< 1.06x, not 1.12x!)
    pw = ElementPreviewWidget()
    c = pw.canvas
    z0 = c._zoom
    c.wheelEvent(_make_wheel_event(QPointF(100, 100), px_y=20))
    assert z0 < c._zoom < z0 * 1.06
    # Large single spike is clamped safely
    z1 = c._zoom
    c.wheelEvent(_make_wheel_event(QPointF(100, 100), px_y=500))
    assert c._zoom <= z1 * math.exp(0.16) + 1e-9

    # PatternPlot & SmithPlot: gentle angleDelta & pixelDelta scaling
    for view in (PatternPlot(), SmithPlot()):
        zt0 = view._zoom_target
        view.wheelEvent(_make_wheel_event(QPointF(150, 150), px_y=20))
        assert zt0 < view._zoom_target < zt0 * 1.06
        zt1 = view._zoom_target
        view.wheelEvent(_make_wheel_event(QPointF(150, 150), ang_y=120))
        assert zt1 < view._zoom_target < zt1 * 1.06


@pytest.mark.parametrize("freq_hz", [14.05e6, 145.0e6, 432.1e6, 2450.0e6])
def test_all_32_templates_valid_across_hf_vhf_uhf_shf(freq_hz):
    QApplication.instance() or QApplication([])
    from emfieldbench.ui.build_dialog import AntennaBuilderWidget

    w = AntennaBuilderWidget(initial_freq_hz=freq_hz)
    bad: list[tuple[str, str]] = []
    for spec in TEMPLATE_SPECS:
        w.set_template(spec.key)
        w.set_frequency_hz(freq_hz)
        w.reset_template_defaults()
        doc = w.last_preview_doc()
        if doc is None:
            bad.append((spec.key, w.last_preview_error()))
            continue
        try:
            discretize_document(doc, freq_hz)
        except Exception as exc:  # noqa: BLE001
            bad.append((spec.key, str(exc)))
    assert not bad, f"Invalid template defaults at {freq_hz/1e6:.2f} MHz: {bad}"


def test_surface_mesh_subdivision_and_wire_reflector_parametric():
    freq = 2450.0e6
    # All solid 3D surfaces expose integer mesh density controls and grow strictly
    bumps = {
        "patch_ground": ("nx_patch", "ny_patch"),
        "bowtie": ("n_radial", "n_across"),
        "strip_dipole": ("n_along", "n_across"),
        "corner_reflector": ("n_wall_r", "n_wall_z"),
        "parabolic_dish": ("n_rings", "n_az"),
        "hex_patch_aesa": ("mesh_subdiv",),
        "stacked_patch_array": ("mesh_subdiv",),
        "sotm_phased_array": ("mesh_subdiv",),
        "isoflux_ttc": ("n_rings", "n_az"),
        "cubesat_turnstile": ("n_rod_seg", "n_body_z"),
        "offset_reflector_horn": ("n_rings", "n_az"),
        "gnss_choke_patch": ("n_az", "n_patch"),
        "vivaldi_tsa": ("n_axial", "n_fin"),
        "patch_eshaped": ("mesh_subdiv",),
        "patch_truncated_cp": ("n_patch",),
        "patch_seq_rot_array": ("mesh_subdiv",),
        "radar_series_patch": ("n_elements",),
        "conformal_cyl_patch": ("n_elements",),
        "vivaldi_eggcrate": ("n_axial",),
        "adaptive_null_array": ("n_elements",),
        "patch_corp_array": ("mesh_subdiv",),
        "corporate_power_divider": ("mesh_subdiv",),
        "patch_inset_substrate": ("nx_patch", "ny_patch"),
        "patch_stacked_substrate": ("nx_patch", "ny_patch"),
        "dielectric_dra": ("n_az", "n_z"),
    }
    for tpl in SURFACE_TEMPLATES:
        defs = default_surface_params(tpl, freq)
        v0, t0, e0, _f0, _m0 = build_surface_mesh_from_spec(
            SurfaceSpec(template=tpl, params=defs), freq
        )
        assert len(t0) > 0 and len(e0) > 0
        bumped = dict(defs)
        for k in bumps[tpl]:
            bumped[k] = float(int(bumped[k]) + 2)
        _v1, t1, e1, _f1, _m1 = build_surface_mesh_from_spec(
            SurfaceSpec(template=tpl, params=bumped), freq
        )
        assert len(t1) > len(t0), (tpl, len(t0), len(t1))
        assert len(e1) > len(e0), (tpl, len(e0), len(e1))

    # Wire-grid reflectors expose parametric wire count retessellation
    bq = builders.build_biquad(2450.0e6).to_dict()
    st_bq = parametric_controls_state(bq)
    assert st_bq is not None and st_bq["chord_param"] == "n_ref_wires"
    assert st_bq["chord_odd"] is True
    bq2 = retessellate_parametric(bq, chord_count=11)
    assert len(bq2["antennas"][0]["wires"]) > len(bq["antennas"][0]["wires"])
    # Even request rounds cleanly to odd
    bq_odd = retessellate_parametric(bq, chord_count=10)
    assert bq_odd["antennas"][0]["parametric"]["params"]["n_ref_wires"] % 2 == 1

    cr = builders.build_corner_reflector(435.0e6).to_dict()
    st_cr = parametric_controls_state(cr)
    assert st_cr is not None and st_cr["chord_param"] == "n_wires_per_wing"
    cr2 = retessellate_parametric(cr, chord_count=10)
    assert len(cr2["antennas"][0]["wires"]) > len(cr["antennas"][0]["wires"])


def test_element_wizard_mode_preservation_memory_and_checked_combo():
    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    win.show()
    app.processEvents()
    try:
        win._load_preset_by_key("yagi_10el_70cm", force_auto=False)
        dlg = win.open_add_element()
        dlg.show()
        app.processEvents()

        assert isinstance(dlg.kind_combo, CheckedCategoryComboBox)
        assert dlg.action_mode() == "append"

        # Browsing a 3D surface disables Add to current temporarily...
        dlg.select_item("surf_parabolic_dish")
        app.processEvents()
        assert dlg.act_append_btn.isEnabled() is False
        assert dlg.action_mode() == "replace"
        assert "3D" in dlg.act_append_btn.toolTip()
        assert "n_rings" in dlg._surf_spins and "n_az" in dlg._surf_spins

        # ...and picking a wire element immediately restores 'Add to current antenna'!
        dlg.select_item("inverted_v")
        app.processEvents()
        assert dlg.act_append_btn.isEnabled() is True
        assert dlg.action_mode() == "append"
        assert "Valid" in dlg.antenna_builder.preview_lbl.text()

        # Reopening remembers last selected element and ticks it in the dropdown
        dlg.select_item("yagi")
        app.processEvents()
        dlg.close()

        dlg2 = win.open_add_element()
        dlg2.show()
        app.processEvents()
        assert dlg2.current_key() == "yagi"
        assert dlg2.action_mode() == "append"
        dlg2.kind_combo.showPopup()
        app.processEvents()
        assert dlg2.kind_combo.view().currentIndex().data(Qt.ItemDataRole.UserRole) == "yagi"
        dlg2.kind_combo.hidePopup()
        dlg2.close()

        # Surface Geometry panel exposes integer mesh controls and updates mesh live
        win._load_preset_by_key("surface_dish_2450", force_auto=False)
        app.processEvents()
        assert "n_rings" in win._surface_param_spins
        assert "n_az" in win._surface_param_spins
        win._surface_param_spins["n_rings"].setValue(7)
        app.processEvents()
        assert int(round(win.doc.primary_surface.params["n_rings"])) == 7
    finally:
        win.close()


def test_3d_viewport_origin_vector_basis_helper():
    pv = pytest.importorskip("pyvista")
    from emfieldbench.ui.viewport_qt import (
        _add_origin_vector_basis,
        _add_rgb_axes_widget,
    )

    pl = pv.Plotter(off_screen=True)
    _add_origin_vector_basis(
        pl, (-1.0, 1.0, -0.5, 0.5, 0.0, 1.2), fg_txt="#ECEFF5", is_dark=True
    )
    _add_rgb_axes_widget(pl, "#ECEFF5")
    assert len(pl.actors) >= 6  # 3 shafts + 3 arrow cones (+ label actor)
    pl.close()


def test_raised_rib_ring_limits_compare_error_wrap_and_geom_summary_expand():
    app = QApplication.instance() or QApplication([])

    # 1. Raised upper bounds across parabolic, conical, spherical, and 3D dish
    pd = builders.build_parabolic(432.1e6, n_ribs=32, n_rings=12).to_dict()
    assert len(pd["antennas"][0]["wires"]) > 400
    assert parametric_controls_state(pd)["chord_max"] == 48
    assert parametric_controls_state(pd)["sec_max"] == 20

    cn = builders.build_conical(432.1e6, n_ribs=32).to_dict()
    assert len(cn["antennas"][0]["wires"]) > 60
    assert parametric_controls_state(cn)["chord_max"] == 48

    sp = builders.build_spherical(432.1e6, n_meridians=24, n_rings=10).to_dict()
    assert len(sp["antennas"][0]["wires"]) > 400
    assert parametric_controls_state(sp)["chord_max"] == 36
    assert parametric_controls_state(sp)["sec_max"] == 16

    d_params = default_surface_params("parabolic_dish", 2450.0e6)
    d_params["n_rings"] = 12.0
    d_params["n_az"] = 32.0
    _v, tris, edges, _f, _m = build_surface_mesh_from_spec(
        SurfaceSpec(template="parabolic_dish", params=d_params), 2450.0e6
    )
    assert len(tris) > 600 and len(edges) > 900

    # 2. CompareSolversDialog wraps long error messages across cols 2..8
    #    without blowing out Zin [Ω] column width, and 3. expanded summary banner
    win = build_main_window(auto_compute=False)
    win.resize(1380, 820)
    win.show()
    app.processEvents()
    try:
        # 258-seg model: Yagi (210 seg) + 16-side ellipse loop (48 seg)
        win._load_preset_by_key("yagi_10el_70cm", force_auto=False)
        from emfieldbench.model.elements import add_template_element

        merged, _ids = add_template_element(
            win.doc.to_dict(), "ellipse", 432.1e6, {"sides": 16, "seg": 3}
        )
        assert win.apply_candidate(merged, "add ellipse loop")
        dlg = win.open_compare_dialog()
        dlg.resize(1140, 520)
        dlg.show()
        rows = dlg.run_comparison_sync()
        app.processEvents()

        err_row_idx = next(
            i for i, r in enumerate(rows)
            if r["backend"] == "rwg_surface" and r["status"] == "error"
        )
        assert dlg.table.columnSpan(err_row_idx, 2) == 7
        assert dlg.table.columnWidth(2) <= 170
        assert dlg.table.rowHeight(err_row_idx) >= 34
        dlg.close()

        # Expanded 2-line Geometry summary card on 3D surface preset
        win._load_preset_by_key("surface_dish_2450", force_auto=False)
        app.processEvents()
        assert win._geom_sum_card.height() >= win.geom_summary_lbl.height() + 12
        assert win.geom_summary_lbl.height() >= 24

        # Unclipped Ground/unit/Orient combos at 1280x820 and 1380x820 (Ground tab)
        win._load_preset_by_key("dipole_20m", force_auto=False)
        assert win.set_ground_and_altitude(
            "real", altitude_m=5.33, auto_solve=False
        )
        o_idx = win.geom_orient_combo.findData("perpendicular")
        assert o_idx >= 0
        win.geom_orient_combo.setCurrentIndex(o_idx)
        win.tabs.setCurrentIndex(2)
        for rw, rh in ((1280, 820), (1380, 820)):
            win.resize(rw, rh)
            app.processEvents()
            assert win.geom_orient_combo.width() >= (
                win.geom_orient_combo.sizeHint().width() - 2
            ), (rw, win.geom_orient_combo.width(), win.geom_orient_combo.sizeHint().width())
            assert win.gnd_kind_combo.width() >= (
                win.gnd_kind_combo.sizeHint().width() - 2
            ), (rw, win.gnd_kind_combo.width(), win.gnd_kind_combo.sizeHint().width())
            assert win.gnd_alt_unit_combo.width() >= (
                win.gnd_alt_unit_combo.sizeHint().width() - 2
            ), (rw, win.gnd_alt_unit_combo.width(), win.gnd_alt_unit_combo.sizeHint().width())
            assert win.gnd_soil_combo.width() >= 150

        # Wrapped 2-line wire summary card at narrow width (1120x820)
        win.tabs.setCurrentIndex(0)
        win.resize(1120, 820)
        app.processEvents()
        win._geom_sum_card.sync_height()
        app.processEvents()
        assert win._geom_sum_card.height() >= win.geom_summary_lbl.height() + 12
        inner_w = max(80, win._geom_sum_card.width() - 22)
        br = win.geom_summary_lbl.fontMetrics().boundingRect(
            0,
            0,
            inner_w,
            10000,
            int(Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignLeft),
            win.geom_summary_lbl.text(),
        )
        assert win.geom_summary_lbl.height() >= br.height()
    finally:
        win.close()


def test_clean_combo_delegate_marks_current_solver_and_cmap_swatches():
    from PySide6.QtCore import QRect
    from PySide6.QtGui import QPainter, QPixmap
    from PySide6.QtWidgets import QStyle, QStyleOptionViewItem

    from emfieldbench.ui.controls import _CleanComboDelegate

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        win._settings.show_experimental_solvers = True
        win._rebuild_backend_combos(preferred="galerkin_pws")
        win.show()
        app.processEvents()

        cb = win.backend_combo
        delegate = cb.view().itemDelegate()
        assert isinstance(delegate, _CleanComboDelegate)
        model = cb.model()

        # Header row vs real solver rows
        assert cb.is_group_header(0) is True
        assert _CleanComboDelegate._is_group_header(model.index(0, 0)) is True
        cur_idx = cb.currentIndex()
        assert cur_idx > 0
        assert cb.current_backend() == "galerkin_pws"
        assert _CleanComboDelegate._is_group_header(model.index(cur_idx, 0)) is False

        # Paint header, current item, hovered-other item, and disabled row (if any)
        pm = QPixmap(420, 32)
        painter = QPainter(pm)
        try:
            rows_to_paint = [
                (0, QStyle.StateFlag.State_None),
                (cur_idx, QStyle.StateFlag.State_Enabled),
                (cur_idx, QStyle.StateFlag.State_Enabled | QStyle.StateFlag.State_Selected),
            ]
            for r in range(cb.count()):
                idx = model.index(r, 0)
                if not cb.is_group_header(r) and not (idx.flags() & Qt.ItemFlag.ItemIsEnabled):
                    rows_to_paint.append((r, QStyle.StateFlag.State_Selected))
                    break
            for row, state in rows_to_paint:
                opt = QStyleOptionViewItem()
                opt.widget = cb.view()
                opt.rect = QRect(0, 0, 420, 28)
                opt.state = state
                opt.palette = cb.view().palette()
                opt.font = cb.view().font()
                sz = delegate.sizeHint(opt, model.index(row, 0))
                assert sz.height() >= 26
                delegate.paint(painter, opt, model.index(row, 0))
        finally:
            painter.end()

        # Colormap combo accounts for icon swatch width + checkmark gutter
        cm_cb = win.v3d_cmap_combo
        assert isinstance(cm_cb.view().itemDelegate(), _CleanComboDelegate)
        assert cm_cb.required_popup_width() >= cm_cb.iconSize().width() + 76
        cm_model = cm_cb.model()
        assert _CleanComboDelegate._is_group_header(cm_model.index(0, 0)) is True
        assert _CleanComboDelegate._is_group_header(cm_model.index(1, 0)) is False
        pm2 = QPixmap(260, 32)
        painter2 = QPainter(pm2)
        try:
            opt2 = QStyleOptionViewItem()
            opt2.widget = cm_cb.view()
            opt2.rect = QRect(0, 0, 260, 28)
            opt2.state = QStyle.StateFlag.State_Enabled
            opt2.palette = cm_cb.view().palette()
            opt2.font = cm_cb.view().font()
            delegate_cm = cm_cb.view().itemDelegate()
            delegate_cm.paint(painter2, opt2, cm_model.index(0, 0))
            delegate_cm.paint(painter2, opt2, cm_model.index(cm_cb.currentIndex(), 0))
        finally:
            painter2.end()
    finally:
        win.close()


def test_global_no_wheel_guard_blocks_all_input_fields_and_scrolls_parent():
    from PySide6.QtWidgets import (
        QComboBox,
        QDial,
        QDoubleSpinBox,
        QScrollArea,
        QSlider,
        QSpinBox,
        QVBoxLayout,
        QWidget,
    )

    from emfieldbench.ui.controls import install_global_no_wheel_guard

    app = QApplication.instance() or QApplication([])
    install_global_no_wheel_guard(app)

    sa = QScrollArea()
    sa.setWidgetResizable(True)
    sa.resize(240, 120)
    inner = QWidget()
    lay = QVBoxLayout(inner)
    sp_d = QDoubleSpinBox()
    sp_d.setValue(14.15)
    sp_i = QSpinBox()
    sp_i.setValue(21)
    cb = QComboBox()
    cb.addItems(["A", "B", "C"])
    sl = QSlider(Qt.Orientation.Horizontal)
    sl.setValue(45)
    dl = QDial()
    dl.setValue(30)
    pad = QWidget()
    pad.setFixedHeight(500)
    for w in (sp_d, sp_i, cb, sl, dl, pad):
        lay.addWidget(w)
    sa.setWidget(inner)
    sa.show()
    sp_d.setFocus()
    app.processEvents()

    try:
        # Wheel on every field (including focused spinbox + its inner lineEdit)
        # MUST NOT change values, and MUST propagate scroll to the QScrollArea.
        for target in (sp_d, sp_d.lineEdit(), sp_i, sp_i.lineEdit(), cb, sl, dl):
            ev = _make_wheel_event(QPointF(5, 5), ang_y=-120)
            QApplication.sendEvent(target, ev)
        assert sp_d.value() == pytest.approx(14.15)
        assert sp_i.value() == 21
        assert cb.currentIndex() == 0
        assert sl.value() == 45
        assert dl.value() == 30
        assert sa.verticalScrollBar().value() > 0
    finally:
        sa.close()


def test_preset_switch_prompts_to_save_when_project_dirty(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QMessageBox

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    win._prompt_on_close = True
    try:
        win._load_preset_by_key("dipole_20m", force_auto=False)
        app.processEvents()
        assert win._project_dirty is False

        idx_yagi = win.top_preset_combo.findData("yagi_5el_20m")
        idx_dip = win.top_preset_combo.findData("dipole_20m")
        assert idx_yagi >= 0 and idx_dip >= 0

        prompted: list[str] = []

        # 1. Clean project -> no prompt when browsing presets
        monkeypatch.setattr(
            win,
            "_ask_save_before_preset",
            lambda title: (prompted.append(title), QMessageBox.StandardButton.Cancel)[1],
        )
        win._on_top_preset_activated(idx_yagi)
        while win._worker is not None:
            app.processEvents()
        assert prompted == []
        assert win._last_applied_preset_key == "yagi_5el_20m"

        # 2. Dirty project + Cancel -> keeps current project and reverts combo
        win._mark_project_dirty()
        win._on_top_preset_activated(idx_dip)
        assert len(prompted) == 1
        assert win._last_applied_preset_key == "yagi_5el_20m"
        assert win.top_preset_combo.currentData() == "yagi_5el_20m"
        assert win._project_dirty is True

        # 3. Dirty project + Save (cancelled Save As) -> stays on current project
        monkeypatch.setattr(
            win,
            "_ask_save_before_preset",
            lambda title: (prompted.append(title), QMessageBox.StandardButton.Save)[1],
        )
        monkeypatch.setattr(win, "_action_save", lambda: False)
        win._on_top_preset_activated(idx_dip)
        assert win._last_applied_preset_key == "yagi_5el_20m"

        # 4. Dirty project + Save (succeeded) -> saves and loads new preset
        saved_path = tmp_path / "saved.emfb.json"
        monkeypatch.setattr(
            win, "_action_save", lambda: win.save_project(str(saved_path))
        )
        win._on_top_preset_activated(idx_dip)
        while win._worker is not None:
            app.processEvents()
        assert saved_path.is_file()
        assert win._last_applied_preset_key == "dipole_20m"
        assert win._project_dirty is False

        # 5. Dirty project + Discard -> overwrites without saving
        win._mark_project_dirty()
        monkeypatch.setattr(
            win,
            "_ask_save_before_preset",
            lambda title: QMessageBox.StandardButton.Discard,
        )
        assert win._load_preset_by_key("yagi_5el_20m", confirm_unsaved=True) is True
        assert win._last_applied_preset_key == "yagi_5el_20m"
        assert win._project_dirty is False
    finally:
        win._prompt_on_close = False
        win.close()


def test_project_autosave_only_when_previously_saved_and_setting_enabled(tmp_path):
    from emfieldbench.io.project import load_project
    from emfieldbench.settings import AppSettings, load_settings, save_settings

    # 1. Settings persistence
    cfg = tmp_path / "settings.json"
    assert AppSettings().auto_save_project is True
    save_settings(AppSettings(auto_save_project=False), cfg)
    assert load_settings(cfg).auto_save_project is False

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        win._load_preset_by_key("dipole_20m", force_auto=False)
        app.processEvents()

        # 2. Unsaved project: marking dirty MUST NOT arm auto-save timer
        win._mark_project_dirty()
        assert win.project_path is None
        assert win._autosave_timer.isActive() is False
        assert win._run_auto_save() is False

        # 3. Once saved to disk: edits arm timer and auto-save writes to disk
        proj_path = tmp_path / "my_dipole.emfb.json"
        assert win.save_project(str(proj_path)) is True
        assert win._project_dirty is False

        orig_y = float(win.doc.antennas[0].wires[0].p2.y)
        win.doc.antennas[0].wires[0].p2.y = orig_y + 0.12
        win._mark_project_dirty()
        assert win._project_dirty is True
        assert win._autosave_timer.isActive() is True

        # Flush auto-save -> disk file reflects updated wire and dirty clears
        assert win._run_auto_save() is True
        assert win._project_dirty is False
        reloaded = load_project(proj_path)
        assert reloaded.antennas[0].wires[0].p2.y == pytest.approx(orig_y + 0.12)

        # 4. Disabling auto-save in SettingsDialog stops auto-save cleanly
        dlg = win.open_settings()
        assert dlg.sw_auto_save.isChecked() is True
        dlg.sw_auto_save.setChecked(False)
        app.processEvents()
        assert win._settings.auto_save_project is False
        dlg.close()

        win.doc.antennas[0].wires[0].p2.y = orig_y + 0.25
        win._mark_project_dirty()
        assert win._autosave_timer.isActive() is False
        assert win._run_auto_save() is False
        assert win._project_dirty is True
        reloaded2 = load_project(proj_path)
        assert reloaded2.antennas[0].wires[0].p2.y == pytest.approx(orig_y + 0.12)
    finally:
        win._cancel_auto_save()
        win.close()


def test_solver_comparison_uses_active_zin_for_multisource_arrays():
    from emfieldbench.presets import find_preset, preset_document
    from emfieldbench.ui.compare_dialog import run_solver_comparison

    doc = preset_document(find_preset("pesa_linear_8el"))
    rows = run_solver_comparison(
        doc,
        doc.meta.freq_hz,
        include_refined=False,
        include_experimental=False,
    )
    by_b = {r["backend"]: r for r in rows if r["status"] == "ok"}
    assert "galerkin_pws" in by_b
    # Active scan Zin at V1 is ~73 Ω (not solo short-circuit 1/Y11 ≈ 105 Ω)
    assert 65.0 < by_b["galerkin_pws"]["zin"].real < 82.0
    if "nec2c" in by_b:
        assert abs(by_b["galerkin_pws"]["zin"] - by_b["nec2c"]["zin"]) < 8.0
