"""Verification tests for headless multi-core CPU parallelization across
matrix assembly (RWG, PWS, Galerkin, Sommerfeld), 3D far-field / near-field /
radiation power, sweeps, S-params, parameter scrub, and Settings UI.
"""
from __future__ import annotations

import numpy as np
import pytest

from antfieldbench import presets as P
from antfieldbench.analysis.multiport import sweep_s_params
from antfieldbench.analysis.param_scrub import ParamTarget, build_parametric_cache
from antfieldbench.analysis.sweep import sweep_frequencies
from antfieldbench.core.parallel import (
    cpu_count,
    effective_cpu_workers,
    get_cpu_threads,
    in_parallel_worker,
    parallel_for_ranges,
    parallel_map,
    resolved_cpu_workers,
    set_cpu_threads,
)
from antfieldbench.discretization.segment import discretize_document
from antfieldbench.fields.farfield import compute_far_field, compute_surface_far_field
from antfieldbench.fields.nearfield import compute_near_field
from antfieldbench.model.errors import ComputeCancelled
from antfieldbench.settings import AppSettings
from antfieldbench.solver import get_backend
from antfieldbench.solver.protocol import SolveProblem, SolverOptions


@pytest.fixture(autouse=True)
def _restore_cpu_threads():
    prev = get_cpu_threads()
    try:
        yield
    finally:
        set_cpu_threads(prev)


def test_parallel_primitives_ordering_reentrancy_failfast_and_cancel():
    set_cpu_threads(0)
    assert cpu_count() >= 1
    assert resolved_cpu_workers() >= 1

    # 1. Exact index ordering & reentrancy guard (no nested oversubscription)
    nested_seen: list[tuple[bool, int]] = []

    def _work(idx: int, x: int) -> int:
        nested_seen.append((in_parallel_worker(), effective_cpu_workers(16)))
        return idx * 100 + x

    res = parallel_map(list(range(12)), _work, min_items=2)
    assert res == [i * 100 + i for i in range(12)]
    if resolved_cpu_workers() > 1:
        assert all(in_w and eff == 1 for in_w, eff in nested_seen)

    # 2. Disjoint range fill
    buf = np.zeros(257, dtype=np.int64)
    parallel_for_ranges(
        257, 32, lambda a, b: buf.__setitem__(slice(a, b), np.arange(a, b) * 3)
    )
    assert np.array_equal(buf, np.arange(257, dtype=np.int64) * 3)

    # 3. Earliest-index fail-fast exception propagation
    def _fail(idx: int, _x: int) -> int:
        if idx in (3, 7):
            raise ValueError(f"boom-{idx}")
        return idx

    with pytest.raises(ValueError, match="boom-3"):
        parallel_map(list(range(10)), _fail, min_items=2)

    # 4. Cooperative cancellation (immediate + mid-flight)
    with pytest.raises(ComputeCancelled):
        parallel_map(list(range(10)), lambda i, x: x, cancel_check=lambda: True)

    seen_count = 0

    def _cancel_mid() -> bool:
        return seen_count >= 2

    def _step_work(i: int, x: int) -> int:
        nonlocal seen_count
        seen_count += 1
        return x

    with pytest.raises(ComputeCancelled):
        parallel_map(list(range(40)), _step_work, cancel_check=_cancel_mid, max_workers_cap=2)

    # 5. Explicit 1-thread override
    set_cpu_threads(1)
    assert resolved_cpu_workers() == 1
    assert effective_cpu_workers(16) == 1


def test_rwg_pws_galerkin_and_sommerfeld_single_vs_multicore_parity():
    b_rwg = get_backend("rwg_surface")
    b_pws = get_backend("galerkin_pws")
    b_gal = get_backend("galerkin_dense")

    # RWG 3D surface (near-field Wilton + cache-tiled accumulation)
    doc_cp = P.preset_document(P.find_preset("patch_truncated_cp_915"))
    set_cpu_threads(1)
    s_rwg_1 = b_rwg.solve(
        SolveProblem(doc_cp, doc_cp.meta.freq_hz), SolverOptions(backend="rwg_surface")
    )
    set_cpu_threads(0)
    s_rwg_m = b_rwg.solve(
        SolveProblem(doc_cp, doc_cp.meta.freq_hz), SolverOptions(backend="rwg_surface")
    )
    assert abs(s_rwg_m.zin - s_rwg_1.zin) < 1e-12
    assert float(np.max(np.abs(s_rwg_m.currents - s_rwg_1.currents))) < 1e-12

    # PWS wire array (N >= 96 triggers row-striped far-field + chunked near-field)
    doc_aesa = P.preset_document(P.find_preset("aesa_planar_4x4"))
    set_cpu_threads(1)
    s_pws_1 = b_pws.solve(
        SolveProblem(doc_aesa, doc_aesa.meta.freq_hz),
        SolverOptions(backend="galerkin_pws"),
    )
    s_gal_1 = b_gal.solve(
        SolveProblem(doc_aesa, doc_aesa.meta.freq_hz),
        SolverOptions(backend="galerkin_dense"),
    )
    set_cpu_threads(0)
    s_pws_m = b_pws.solve(
        SolveProblem(doc_aesa, doc_aesa.meta.freq_hz),
        SolverOptions(backend="galerkin_pws"),
    )
    s_gal_m = b_gal.solve(
        SolveProblem(doc_aesa, doc_aesa.meta.freq_hz),
        SolverOptions(backend="galerkin_dense"),
    )
    assert abs(s_pws_m.zin - s_pws_1.zin) < 1e-12
    assert float(np.max(np.abs(s_pws_m.currents - s_pws_1.currents))) < 1e-12
    assert abs(s_gal_m.zin - s_gal_1.zin) < 1e-12
    assert float(np.max(np.abs(s_gal_m.currents - s_gal_1.currents))) < 1e-12

    # Sommerfeld real-ground parallel grid build
    doc_som = P.preset_document(P.find_preset("yagi_5el_20m_ground"))
    doc_som.setup.ground_impedance_mode = "sommerfeld"
    set_cpu_threads(1)
    s_som_1 = b_pws.solve(
        SolveProblem(doc_som, doc_som.meta.freq_hz),
        SolverOptions(backend="galerkin_pws"),
    )
    set_cpu_threads(0)
    s_som_m = b_pws.solve(
        SolveProblem(doc_som, doc_som.meta.freq_hz),
        SolverOptions(backend="galerkin_pws"),
    )
    assert abs(s_som_m.zin - s_som_1.zin) < 1e-12


def test_farfield_radiation_and_nearfield_single_vs_multicore_parity():
    b_pws = get_backend("galerkin_pws")
    b_rwg = get_backend("rwg_surface")

    # Wire far-field + 400x720 radiation_power + near-field
    doc_w = P.preset_document(P.find_preset("yagi_5el_20m"))
    sol_w = b_pws.solve(
        SolveProblem(doc_w, doc_w.meta.freq_hz), SolverOptions(backend="galerkin_pws")
    )
    m_w = discretize_document(doc_w, doc_w.meta.freq_hz)
    pts = np.column_stack(
        [np.linspace(-2.0, 2.0, 24), np.full(24, 3.5), np.linspace(0.5, 4.0, 24)]
    )

    set_cpu_threads(1)
    ff_w1 = compute_far_field(
        m_w,
        sol_w.effective_currents(),
        sol_w.provenance,
        zin=sol_w.zin,
        feed_segment=int(m_w.feeds[0].segment),
        zenith_step_deg=5.0,
        azimuth_step_deg=5.0,
    )
    nf_1 = compute_near_field(
        m_w, sol_w.effective_currents(), sol_w.provenance, points=pts
    )

    set_cpu_threads(0)
    ff_wm = compute_far_field(
        m_w,
        sol_w.effective_currents(),
        sol_w.provenance,
        zin=sol_w.zin,
        feed_segment=int(m_w.feeds[0].segment),
        zenith_step_deg=5.0,
        azimuth_step_deg=5.0,
    )
    nf_m = compute_near_field(
        m_w, sol_w.effective_currents(), sol_w.provenance, points=pts
    )

    assert float(np.max(np.abs(ff_wm.e_theta - ff_w1.e_theta))) < 1e-12
    assert float(np.max(np.abs(ff_wm.e_phi - ff_w1.e_phi))) < 1e-12
    assert abs(ff_wm.extras["p_rad_w"] - ff_w1.extras["p_rad_w"]) < 1e-12
    assert float(np.max(np.abs(nf_m.e_xyz - nf_1.e_xyz))) < 1e-12
    assert float(np.max(np.abs(nf_m.h_xyz - nf_1.h_xyz))) < 1e-12

    # 3D RWG surface far-field (chunked across cores)
    doc_s = P.preset_document(P.find_preset("patch_truncated_cp_915"))
    sol_s = b_rwg.solve(
        SolveProblem(doc_s, doc_s.meta.freq_hz), SolverOptions(backend="rwg_surface")
    )
    set_cpu_threads(1)
    ff_s1 = compute_surface_far_field(
        doc_s,
        sol_s.currents,
        sol_s.provenance,
        p_acc_w=sol_s.diagnostics["p_acc_w"],
        freq_hz=doc_s.meta.freq_hz,
        zenith_step_deg=5.0,
        azimuth_step_deg=5.0,
    )
    set_cpu_threads(0)
    ff_sm = compute_surface_far_field(
        doc_s,
        sol_s.currents,
        sol_s.provenance,
        p_acc_w=sol_s.diagnostics["p_acc_w"],
        freq_hz=doc_s.meta.freq_hz,
        zenith_step_deg=5.0,
        azimuth_step_deg=5.0,
    )
    assert float(np.max(np.abs(ff_sm.e_theta - ff_s1.e_theta))) < 1e-12
    assert float(np.max(np.abs(ff_sm.e_phi - ff_s1.e_phi))) < 1e-12


def test_sweeps_s_params_and_param_scrub_single_vs_multicore_parity():
    doc_y = P.preset_document(P.find_preset("yagi_5el_20m"))
    freqs_y = [13.9e6 + i * 0.1e6 for i in range(7)]
    prog_mt: list[float] = []

    set_cpu_threads(1)
    sw_1 = sweep_frequencies(doc_y, freqs_y, backend_name="galerkin_pws")
    set_cpu_threads(0)
    sw_m = sweep_frequencies(
        doc_y, freqs_y, backend_name="galerkin_pws", progress_cb=prog_mt.append
    )
    assert len(sw_m.points) == len(sw_1.points) == 7
    assert prog_mt and prog_mt == sorted(prog_mt) and prog_mt[-1] == pytest.approx(1.0)
    for p1, pm in zip(sw_1.points, sw_m.points, strict=True):
        assert pm.freq_hz == p1.freq_hz
        assert abs(pm.zin_ohm - p1.zin_ohm) < 1e-12

    # Multi-port S-parameter sweep parity
    doc_2v = P.preset_document(P.find_preset("phased_verticals_2el_40m"))
    freqs_2v = [6.9e6, 7.074e6, 7.2e6]
    set_cpu_threads(1)
    sp_1 = sweep_s_params(doc_2v, freqs_2v, backend_name="galerkin_pws")
    set_cpu_threads(0)
    sp_m = sweep_s_params(doc_2v, freqs_2v, backend_name="galerkin_pws")
    for r1, rm in zip(sp_1, sp_m, strict=True):
        assert rm.freq_hz == r1.freq_hz
        assert float(np.max(np.abs(rm.s_params - r1.s_params))) < 1e-12

    # Parameter scrub cache parity
    doc_dip = P.preset_document(P.find_preset("dipole_20m"))
    tgt = ParamTarget(kind="frequency")
    set_cpu_threads(1)
    c1 = build_parametric_cache(
        doc_dip, tgt, 13.8e6, 14.3e6, n_steps=7, backend_name="galerkin_pws"
    )
    set_cpu_threads(0)
    cm = build_parametric_cache(
        doc_dip, tgt, 13.8e6, 14.3e6, n_steps=7, backend_name="galerkin_pws"
    )
    assert np.allclose(cm.zin_array, c1.zin_array, atol=1e-12)
    assert np.allclose(cm.swr_array, c1.swr_array, atol=1e-12)


def test_settings_cpu_threads_roundtrip_and_dialog_en_ru():
    s = AppSettings(cpu_threads=4).normalized()
    assert s.cpu_threads == 4
    s2 = AppSettings.from_dict(s.to_dict())
    assert s2.cpu_threads == 4
    assert AppSettings(cpu_threads=-5).normalized().cpu_threads == 0
    assert AppSettings(cpu_threads=999).normalized().cpu_threads == 128

    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from antfieldbench.ui.settings_dialog import SettingsDialog

    app = QApplication.instance() or QApplication([])
    dlg = SettingsDialog(AppSettings(language="en", cpu_threads=0))
    try:
        dlg.show()
        app.processEvents()
        for lang in ("en", "ru"):
            dlg.retranslate_ui(lang)
            app.processEvents()
            cb = dlg.cb_cpu_threads
            assert cb.count() >= 2
            fm = cb.fontMetrics()
            max_txt = max(fm.horizontalAdvance(cb.itemText(i)) for i in range(cb.count()))
            assert cb.width() >= max_txt + 20, (lang, cb.width(), max_txt)
        idx_1 = dlg.cb_cpu_threads.findData(1)
        assert idx_1 >= 0
        dlg.cb_cpu_threads.setCurrentIndex(idx_1)
        assert dlg.current_settings().cpu_threads == 1
    finally:
        dlg.close()
