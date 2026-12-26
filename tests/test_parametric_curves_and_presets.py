"""Tests for ParametricSpec curve storage, dynamic re-tessellation, tuned presets,
and RU Ground-row UI layout polish."""
from __future__ import annotations

import numpy as np
import pytest

from antfieldbench.analysis.derived import gain_dbi, swr_from_zin
from antfieldbench.discretization.segment import discretize_document
from antfieldbench.fields.farfield import compute_far_field
from antfieldbench.model.document import AntennaDocument, ParametricSpec
from antfieldbench.model.hashing import document_model_hash
from antfieldbench.model.parametric import retessellate_parametric
from antfieldbench.presets import find_preset, preset_document
from antfieldbench.solver import get_backend
from antfieldbench.solver.protocol import SolveProblem, SolverOptions


def test_parametric_spec_serialization_and_hash_compat() -> None:
    # Non-parametric preset omits "parametric" key cleanly
    dip = preset_document(find_preset("dipole_20m"))
    assert dip.has_parametric is False
    assert dip.primary_parametric is None
    assert "parametric" not in dip.to_dict()["antennas"][0]
    h_dip = document_model_hash(dip)
    assert document_model_hash(AntennaDocument.from_dict(dip.to_dict())) == h_dip

    # Parametric preset roundtrips with exact hash and fields
    qfh = preset_document(find_preset("qfh_noaa_137"))
    assert qfh.has_parametric is True
    par = qfh.primary_parametric
    assert isinstance(par, ParametricSpec)
    assert par.template == "qfh"
    assert par.design_freq_hz == pytest.approx(137.5e6)
    dd = qfh.to_dict()
    assert "parametric" in dd["antennas"][0]
    rt = AntennaDocument.from_dict(dd)
    assert rt.primary_parametric == par
    assert document_model_hash(rt) == document_model_hash(qfh)


def test_qfh_and_tuned_presets_galerkin_and_nec2() -> None:
    from antfieldbench.solver.nec2c.engine import find_engine

    gal = get_backend("galerkin_dense")
    nec = get_backend("nec2c") if find_engine() is not None else None

    # QFH 137.5 MHz: >= 150 segs, SWR < 1.5, RHCP, AR < 1.0 dB, F/B > 6 dB
    qfh = preset_document(find_preset("qfh_noaa_137"))
    m_qfh = discretize_document(qfh, qfh.meta.freq_hz)
    assert m_qfh.n_segments >= 150
    sg = gal.solve(SolveProblem(qfh, qfh.meta.freq_hz), SolverOptions())
    assert swr_from_zin(sg.zin, qfh.setup.zref_ohm) < 1.5
    ds = compute_far_field(
        m_qfh, sg.effective_currents(), sg.provenance, zin=sg.zin,
        feed_segment=int(m_qfh.feeds[0].segment),
        zenith_step_deg=10.0, azimuth_step_deg=10.0,
    )
    g = np.asarray(gain_dbi(ds.e_theta, ds.e_phi, ds.extras["p_acc_w"])).ravel()
    z_hat = ds.coords[:, 2]
    fb = float(g[int(np.argmax(z_hat))] - g[int(np.argmin(z_hat))])
    assert ds.extras["peak_pol_sense"] == "RHCP"
    assert ds.extras["peak_ar_db"] < 1.0
    assert fb > 6.0
    if nec is not None:
        sn = nec.solve(SolveProblem(qfh, qfh.meta.freq_hz), SolverOptions())
        assert swr_from_zin(sn.zin, qfh.setup.zref_ohm) < 1.5

    # Other tuned presets
    limits = {
        "cloverleaf_5800": 1.35,
        "spw_5800": 1.35,
        "jpole_2m": 1.5,
        "slim_jim_2m": 1.85,
        "circle_loop_2m": 3.0,
        "ellipse_loop_20m": 4.8,
    }
    for key, max_swr in limits.items():
        doc = preset_document(find_preset(key))
        assert doc.audit()[0] == [], key
        sol = gal.solve(SolveProblem(doc, doc.meta.freq_hz), SolverOptions())
        swr = swr_from_zin(sol.zin, doc.setup.zref_ohm)
        assert swr < max_swr, (key, sol.zin, swr)
        if key in ("circle_loop_2m", "ellipse_loop_20m"):
            assert abs(sol.zin.imag) < 35.0, (key, sol.zin)


def test_retessellate_parametric_curves_headless() -> None:
    cases = [
        ("qfh_noaa_137", 12, 6, None),
        ("circle_loop_2m", 32, 4, None),
        ("helix_6turn_2450", 12, 3, None),
        ("parabolic_dish_2450", 12, 3, 5),
        ("discone_vhf", 12, 6, None),
        ("spherical_cage_2m", 8, 3, 3),
    ]
    for key, chords, seg, sec in cases:
        doc = preset_document(find_preset(key))
        orig_w = len(doc.antennas[0].wires)
        orig_design_f = doc.primary_parametric.design_freq_hz
        dd = doc.to_dict()
        # Simulate user changing solve freq; design_freq_hz must stay invariant
        dd["meta"]["freq_hz"] = orig_design_f * 1.05
        # Simulate real ground altitude preservation
        dd["ground"]["mode"] = "real"
        dd["ground"]["layers"] = [{"eps": 13.0, "sigma_ms_per_m": 5.0}]
        for w in dd["antennas"][0]["wires"]:
            w["p1"]["z"] += 3.0
            w["p2"]["z"] += 3.0
        min_z_before = min(
            min(w["p1"]["z"], w["p2"]["z"]) for w in dd["antennas"][0]["wires"]
        )
        rebuilt_dd = retessellate_parametric(
            dd, chord_count=chords, seg_per_wire=seg, secondary_count=sec,
        )
        rebuilt = AntennaDocument.from_dict(rebuilt_dd)
        assert rebuilt.audit()[0] == [], key
        assert len(rebuilt.antennas[0].wires) > orig_w, key
        assert rebuilt.primary_parametric.design_freq_hz == pytest.approx(orig_design_f)
        assert rebuilt.meta.freq_hz == pytest.approx(orig_design_f * 1.05)
        min_z_after = min(
            min(w.p1.z, w.p2.z) for w in rebuilt.antennas[0].wires
        )
        assert min_z_after == pytest.approx(min_z_before, abs=1e-6), key


def test_gui_curve_resolution_bar_and_ru_ground_row_polish() -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from antfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    win.resize(1280, 800)
    win.show()
    try:
        # 1. QFH shows curve bar without secondary rings spinbox
        win._load_preset_by_key("qfh_noaa_137", force_auto=False)
        app.processEvents()
        assert win.geom_curve_bar.isHidden() is False
        assert win.curve_rings_spin.isHidden() is True
        w0 = win.wire_table.rowCount()
        assert win.curve_chords_spin.value() == 8
        assert win.curve_seg_spin.value() == 5

        win.curve_chords_spin.setValue(10)
        app.processEvents()
        w1 = win.wire_table.rowCount()
        assert w1 > w0
        assert win.undo() is True
        assert win.wire_table.rowCount() == w0
        assert win.redo() is True
        assert win.wire_table.rowCount() == w1

        # 2. Parabolic dish shows secondary Rings spinbox
        win._load_preset_by_key("parabolic_dish_2450", force_auto=False)
        app.processEvents()
        assert win.geom_curve_bar.isHidden() is False
        assert win.curve_rings_spin.isHidden() is False

        # 3. Straight wire and 3D surface hide curve bar
        win._load_preset_by_key("dipole_20m", force_auto=False)
        app.processEvents()
        assert win.geom_curve_bar.isHidden() is True
        win._load_preset_by_key("surface_dish_2450", force_auto=False)
        app.processEvents()
        assert win.geom_curve_bar.isHidden() is True

        # 4. RU Ground rows polish: no horizontal overlap in either row.
        win._load_preset_by_key("qfh_noaa_137", force_auto=False)
        win.set_lang("ru")
        ground_tab = next(
            i for i in range(win.tabs.count())
            if win.tabs.tabText(i) == win.T("tab_ground")
        )
        win.tabs.setCurrentIndex(ground_tab)
        row_groups = (
            [
                win.gnd_lbl,
                win.gnd_kind_combo,
                win.gnd_z_lbl,
                win.gnd_z_edit,
                win.gnd_alt_unit_combo,
                win.geom_orient_lbl,
                win.geom_orient_combo,
            ],
            [
                win.gnd_soil_lbl,
                win.gnd_soil_combo,
                win.gnd_eps_lbl,
                win.gnd_eps_edit,
                win.gnd_sigma_lbl,
                win.gnd_sigma_edit,
                win.gnd_sigma_unit_lbl,
            ],
        )
        for width in (1600, 1280):
            win.resize(width, 900)
            app.processEvents()
            for row_widgets in row_groups:
                for a, b in zip(row_widgets, row_widgets[1:], strict=False):
                    ra = a.geometry()
                    rb = b.geometry()
                    assert ra.right() < rb.left(), (
                        f"Overlap at {width}px between "
                        f"{a.objectName() or type(a).__name__} ({ra}) and "
                        f"{b.objectName() or type(b).__name__} ({rb})"
                    )
        win.set_lang("en")
    finally:
        win.close()
