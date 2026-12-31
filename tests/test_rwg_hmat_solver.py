"""Parity, refusal, mixed-precision, sweep-cache & hybrid-wire tests for AFB-13."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from emfieldbench.analysis import multiport as mp_mod
from emfieldbench.analysis.multiport import compute_s_params, sweep_s_params
from emfieldbench.analysis.sweep import sweep_frequencies
from emfieldbench.core.native_rust import (
    is_native_rust_available,
    set_native_rust_enabled,
)
from emfieldbench.discretization.segment import discretize_document
from emfieldbench.fields.farfield import compute_surface_far_field
from emfieldbench.formulation import rwg_meshes as rwg_meshes_mod
from emfieldbench.formulation.pws import assemble_pws_impedance
from emfieldbench.formulation.rwg import (
    FORMULATION_RWG_ID,
    assemble_rwg_impedance,
    get_max_surface_rwg_edges,
    set_max_surface_rwg_edges,
)
from emfieldbench.formulation.rwg_meshes import build_surface_mesh_from_spec
from emfieldbench.model.document import GroundSpec
from emfieldbench.model.errors import ModelGuardError
from emfieldbench.presets import find_preset, preset_document
from emfieldbench.solver import get_backend
from emfieldbench.solver.gpu_dense.backend import solve_device_mixed_ir
from emfieldbench.solver.protocol import SolveProblem, SolverOptions


@pytest.fixture(autouse=True)
def _restore_runtime_overrides():
    prev_cap = get_max_surface_rwg_edges()
    try:
        yield
    finally:
        set_native_rust_enabled(None)
        set_max_surface_rwg_edges(prev_cap)


@pytest.mark.parametrize(
    "preset_key",
    ["leo_ku_hex_aesa_19el", "ka_sotm_array_tapered"],
)
def test_rwg_hmat_vs_dense_overlapping_parity(preset_key: str) -> None:
    """AFB-13 Stage 4 parity gate: dense rwg_surface vs hmat on 19-el AESA & Ka SOTM.

    Checks:
    - rel |ΔZin| < 1e-3
    - |ΔGmax| < 0.02 dB
    - power-balance closure matches dense closely
    - multi-level tree active, far-block compression > 1.5x, residual <= 1e-4
    """
    doc = preset_document(find_preset(preset_key))
    prob = SolveProblem(doc, doc.meta.freq_hz)

    s_ref = get_backend("rwg_surface").solve(
        prob, SolverOptions(backend="rwg_surface")
    )
    s_hmat = get_backend("hmat").solve(prob, SolverOptions(backend="hmat"))

    assert s_hmat.provenance is not None
    assert s_hmat.provenance.backend == "hmat"
    assert s_hmat.provenance.precision == "fp64-hmat"
    assert s_hmat.provenance.formulation == FORMULATION_RWG_ID
    assert s_hmat.diagnostics["is_surface"] is True
    assert s_hmat.diagnostics["solve_residual_rel"] <= 1e-4

    rel_z = abs(s_hmat.zin - s_ref.zin) / max(abs(s_ref.zin), 1e-12)
    assert rel_z < 1e-3, f"{preset_key}: rel_z={rel_z:.3e}"

    ff_ref = compute_surface_far_field(
        doc,
        s_ref.currents,
        s_ref.provenance,
        freq_hz=doc.meta.freq_hz,
        p_acc_w=float(s_ref.diagnostics["p_acc_w"]),
        zenith_step_deg=5.0,
        azimuth_step_deg=5.0,
    )
    ff_hmat = compute_surface_far_field(
        doc,
        s_hmat.currents,
        s_hmat.provenance,
        freq_hz=doc.meta.freq_hz,
        p_acc_w=float(s_hmat.diagnostics["p_acc_w"]),
        zenith_step_deg=5.0,
        azimuth_step_deg=5.0,
    )
    dg = abs(ff_hmat.extras["max_gain_dbi"] - ff_ref.extras["max_gain_dbi"])
    assert dg < 0.02, f"{preset_key}: |ΔGmax|={dg:.4f} dB"

    pb_ref = float(ff_ref.extras["power_balance_rel"])
    pb_hmat = float(ff_hmat.extras["power_balance_rel"])
    assert abs(pb_hmat - pb_ref) < 5e-3, f"{preset_key}: pb_hmat={pb_hmat}, pb_ref={pb_ref}"

    stats = s_hmat.diagnostics["solver_extra"]["approx_stats"]
    assert stats["tree_depth"] >= 2
    assert stats["n_far"] > 0
    assert stats["compression_ratio"] > 1.5


def test_rwg_hmat_ground_loss_python_fallback_and_precond_modes() -> None:
    """RWG H-Matrix supports PEC image ground, copper sheet loss, Python fallback, and SGS."""
    base = preset_document(find_preset("surface_patch_2450"))
    ant = base.antennas[0]
    assert ant.surface is not None
    doc = replace(
        base,
        ground=GroundSpec(mode="perfect"),
        setup=replace(base.setup, wire_conductivity_s_per_m=5.8e7),
        antennas=[replace(ant, surface=replace(ant.surface, offset_m=(0.0, 0.0, 0.05)))],
    )
    prob = SolveProblem(doc, doc.meta.freq_hz)
    s_ref = get_backend("rwg_surface").solve(prob, SolverOptions(backend="rwg_surface"))

    # Native Rust + near-ILU
    s_ilu = get_backend("hmat").solve(prob, SolverOptions(backend="hmat"))
    assert abs(s_ilu.zin - s_ref.zin) / abs(s_ref.zin) < 1e-3
    assert s_ilu.diagnostics["solver_extra"]["precond"] == "near_ilu"

    # Block-SGS preconditioner mode
    s_sgs = get_backend("hmat").solve(
        prob, SolverOptions(backend="hmat", extra={"precond": "sgs"})
    )
    assert abs(s_sgs.zin - s_ref.zin) / abs(s_ref.zin) < 1e-3
    assert s_sgs.diagnostics["solver_extra"]["precond"] == "sgs"

    # Pure-Python multi-level fallback (EMFB_NATIVE_RUST=0) on compact bowtie
    doc_bt = preset_document(find_preset("surface_bowtie_2450"))
    prob_bt = SolveProblem(doc_bt, doc_bt.meta.freq_hz)
    ref_bt = get_backend("rwg_surface").solve(
        prob_bt, SolverOptions(backend="rwg_surface")
    )
    set_native_rust_enabled(False)
    py_bt = get_backend("hmat").solve(
        prob_bt, SolverOptions(backend="hmat", extra={"block_size": 32, "eta": 1.5})
    )
    assert py_bt.diagnostics["solver_extra"]["approx_stats"]["native_rust"] is False
    assert abs(py_bt.zin - ref_bt.zin) / abs(ref_bt.zin) < 1e-3


def test_rwg_hmat_multiport_s_params_parity() -> None:
    """Multi-port 3D surface S-parameters via backend='hmat' match dense rwg_surface."""
    doc = preset_document(find_preset("patch_seq_rot_2x2_5800"))
    s_ref = compute_s_params(doc, doc.meta.freq_hz, backend_name="rwg_surface")
    s_hmat = compute_s_params(doc, doc.meta.freq_hz, backend_name="hmat")

    assert s_hmat.n_ports == s_ref.n_ports == 4
    assert s_hmat.provenance["backend"] == "hmat"
    max_s_err = float(np.max(np.abs(s_hmat.s_params - s_ref.s_params)))
    assert max_s_err < 1e-3, f"max |ΔS_ij|={max_s_err:.3e}"


def test_rwg_hmat_refusals_and_dense_cap_bypass() -> None:
    """Honest refusals (stall, memory cap) and lifting dense edge cap for hmat + auto."""
    doc = preset_document(find_preset("leo_ku_hex_aesa_19el"))
    prob = SolveProblem(doc, doc.meta.freq_hz)
    hmat = get_backend("hmat")

    # 1. GMRES non-convergence refusal (tampered 1-iteration budget)
    with pytest.raises(ModelGuardError, match="stalled"):
        hmat.solve(prob, SolverOptions(backend="hmat", max_iterations=1))

    # 2. Honest memory cap refusal (both Rust ABI v3 and Python fallback)
    with pytest.raises(ModelGuardError, match="exceeds host memory cap"):
        hmat.solve(
            prob, SolverOptions(backend="hmat", extra={"memory_cap_bytes": 1024})
        )
    set_native_rust_enabled(False)
    with pytest.raises(ModelGuardError, match="exceeds host memory cap"):
        hmat.solve(
            prob, SolverOptions(backend="hmat", extra={"memory_cap_bytes": 1024})
        )
    set_native_rust_enabled(None)

    # 3. Dense max_surface_rwg_edges cap blocks rwg_surface, NOT hmat, and auto routes to hmat
    doc_p = preset_document(find_preset("surface_patch_2450"))
    prob_p = SolveProblem(doc_p, doc_p.meta.freq_hz)
    # Use monkeypatch on get_max_surface_rwg_edges indirectly? set_max_surface_rwg_edges clamps
    # to MIN_SURFACE_RWG_EDGES=6000, so patch the module helper via a tiny custom cap check.
    from emfieldbench.formulation import rwg as rwg_mod
    from emfieldbench.solver.rwg_surface import backend as rwg_be_mod

    orig_fn = rwg_be_mod.get_max_surface_rwg_edges
    orig_mod_fn = rwg_mod.get_max_surface_rwg_edges
    try:
        rwg_be_mod.get_max_surface_rwg_edges = lambda: 200
        rwg_mod.get_max_surface_rwg_edges = lambda: 200
        with pytest.raises(ModelGuardError, match="exceeds dense cap"):
            get_backend("rwg_surface").solve(
                prob_p, SolverOptions(backend="rwg_surface")
            )
        # hmat lifts the dense cap cleanly
        sol_h = hmat.solve(prob_p, SolverOptions(backend="hmat"))
        assert sol_h.diagnostics["n_edges"] > 200
        # auto routes > dense cap directly to hmat
        sol_auto = get_backend("auto").solve(prob_p, SolverOptions(backend="auto"))
        assert sol_auto.diagnostics["auto_selection"]["chosen"] == "hmat"
        assert sol_auto.provenance is not None and sol_auto.provenance.backend == "hmat"
    finally:
        rwg_be_mod.get_max_surface_rwg_edges = orig_fn
        rwg_mod.get_max_surface_rwg_edges = orig_mod_fn


def test_gpu_dense_mixed_precision_ir_parity_and_ill_cond_fallback() -> None:
    """AFB-13 Stage 3A: FP32 LU + FP64 IR matches FP64 < 1e-12 with automatic fallback."""
    doc = preset_document(find_preset("leo_ku_hex_aesa_19el"))
    verts, tris, edges, feeds, _ = build_surface_mesh_from_spec(
        doc.primary_surface, doc.meta.freq_hz
    )
    z_mat, _ = assemble_rwg_impedance(
        verts, tris, edges, doc.meta.freq_hz, ground_mode="free"
    )
    m = len(edges)
    rhs = np.zeros(m, dtype=np.complex128)
    for ei, ve in feeds:
        rhs[ei] += edges[ei].length * complex(ve)

    x_fp64, meta64 = solve_device_mixed_ir(np, z_mat, rhs, solve_mode="fp64")
    x_mix, meta_mix = solve_device_mixed_ir(np, z_mat, rhs, solve_mode="mixed_ir")
    assert meta64["solve_method"] == "fp64_direct"
    assert meta_mix["solve_method"] == "fp32_lu_fp64_ir"
    assert 1 <= meta_mix["ir_steps"] <= 4
    rel_err = float(np.linalg.norm(x_mix - x_fp64) / np.linalg.norm(x_fp64))
    assert rel_err < 1e-12, f"mixed_ir single-RHS rel_err={rel_err:.3e}"

    # Multi-RHS parity
    rng = np.random.default_rng(13)
    rhs_multi = rng.standard_normal((m, 3)) + 1j * rng.standard_normal((m, 3))
    xm_64, _ = solve_device_mixed_ir(np, z_mat, rhs_multi, solve_mode="fp64")
    xm_ir, meta_m = solve_device_mixed_ir(np, z_mat, rhs_multi, solve_mode="mixed_ir")
    assert meta_m["solve_method"] == "fp32_lu_fp64_ir"
    assert float(np.linalg.norm(xm_ir - xm_64) / np.linalg.norm(xm_64)) < 1e-12

    # Ill-conditioned matrix (cond ~ 1e10): FP32 LU loses accuracy -> automatic FP64 fallback
    n_ill = 32
    a_u = rng.standard_normal((n_ill, n_ill)) + 1j * rng.standard_normal((n_ill, n_ill))
    a_v = rng.standard_normal((n_ill, n_ill)) + 1j * rng.standard_normal((n_ill, n_ill))
    u, _ = np.linalg.qr(a_u)
    v, _ = np.linalg.qr(a_v)
    sv = np.geomspace(1.0, 1.0e-10, n_ill)
    a_ill = (u * sv[None, :]) @ v.conj().T
    b_ill = rng.standard_normal(n_ill) + 1j * rng.standard_normal(n_ill)
    x_ill_ref = np.linalg.solve(a_ill, b_ill)
    x_ill_got, meta_ill = solve_device_mixed_ir(np, a_ill, b_ill, solve_mode="mixed_ir")
    assert meta_ill["solve_method"] == "fp64_fallback"
    assert float(np.linalg.norm(x_ill_got - x_ill_ref) / np.linalg.norm(x_ill_ref)) < 1e-12


def test_sweep_surface_mesh_cache_single_build_and_zero_delta(monkeypatch) -> None:
    """AFB-13 Stage 3B: sweeps build 3D RWG surface mesh ONCE with 0.000e+00 delta."""
    doc = preset_document(find_preset("surface_bowtie_2450"))
    freqs = [doc.meta.freq_hz * 0.96, doc.meta.freq_hz, doc.meta.freq_hz * 1.04]

    # Reference: uncached point-by-point solves
    rwg = get_backend("rwg_surface")
    ref_zins = [
        rwg.solve(SolveProblem(doc, f), SolverOptions(backend="rwg_surface")).zin
        for f in freqs
    ]

    orig_build = rwg_meshes_mod.build_surface_mesh_from_spec
    calls = 0

    def _counting_build(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(rwg_meshes_mod, "build_surface_mesh_from_spec", _counting_build)
    ds = sweep_frequencies(
        doc,
        freqs,
        backend_name="rwg_surface",
        far_field=True,
        zenith_step_deg=30.0,
        azimuth_step_deg=30.0,
    )
    assert calls == 1, f"expected 1 mesh build across 3-pt far-field sweep, got {calls}"
    for pt, z_ref in zip(ds.points, ref_zins, strict=True):
        assert abs(pt.zin_ohm - z_ref) == 0.0, (
            f"non-zero sweep cache delta: {pt.zin_ohm} vs {z_ref}"
        )

    # Multi-port sweep_s_params also builds surface mesh exactly once
    doc_mp = preset_document(find_preset("patch_seq_rot_2x2_5800"))
    freqs_mp = [doc_mp.meta.freq_hz * 0.98, doc_mp.meta.freq_hz * 1.02]
    calls = 0
    monkeypatch.setattr(mp_mod, "build_surface_mesh_from_spec", _counting_build)
    res_mp = sweep_s_params(doc_mp, freqs_mp, backend_name="rwg_surface")
    assert len(res_mp) == 2
    assert calls == 1, f"expected 1 mesh build across 2-pt multi-port sweep, got {calls}"


def test_hybrid_rust_pws_near_pairs_overwrite_fp64_parity() -> None:
    """AFB-13 Stage 3C: Rust near-pair overwrite matches Python near-pair loop to < 1e-13."""
    if not is_native_rust_available():
        pytest.skip("emfieldbench_native shared library not built")

    doc = preset_document(find_preset("reflectarray_5x5"))
    model = discretize_document(doc, doc.meta.freq_hz)

    # Synthetic far_z2_fn returning deterministic zeros to verify near-pair overwrite parity
    # AND realistic far field using GPU-style hook
    from emfieldbench.solver.gpu_dense.assembly import assemble_pws_far_z2_device

    def _np_far_hook(*args):
        return assemble_pws_far_z2_device(*args, xp=np)

    set_native_rust_enabled(False)
    z_py, _, _, _ = assemble_pws_impedance(model, far_z2_fn=_np_far_hook)

    set_native_rust_enabled(True)
    z_rs, _, _, _ = assemble_pws_impedance(model, far_z2_fn=_np_far_hook)

    rel = float(np.linalg.norm(z_rs - z_py) / max(np.linalg.norm(z_py), 1e-15))
    assert rel < 1e-13, f"hybrid Rust near-pair overwrite rel err={rel:.3e}"


def test_rwg_hmat_equilibrated_ilu_sweep_stability_and_retry(monkeypatch) -> None:
    """Equilibrated near-ILU stays stable across sweeps and retries unstable factors."""
    doc = preset_document(find_preset("leo_ku_hex_aesa_19el"))
    freqs = [10.5e9, 11.5128e9, 11.7e9, 12.3e9, 12.9e9]

    # Pre-solve center frequency and verify sweep_frequencies reuses it + prebuilt mesh
    prebuilt = build_surface_mesh_from_spec(doc.primary_surface, doc.meta.freq_hz)
    hmat = get_backend("hmat")
    sol_center = hmat.solve(
        SolveProblem(doc, 11.7e9),
        SolverOptions(backend="hmat", extra={"prebuilt_surface_mesh": prebuilt}),
    )
    ex = sol_center.diagnostics["solver_extra"]
    assert ex["precond"] == "near_ilu"
    assert ex["ilu_stability_err"] < 50.0
    assert ex["ilu_attempt"] == 1
    assert ex["ilu_diag_shift"] == 0.0

    # Verify adaptive retry path when stage-1 spilu throws or returns a blown-up factor
    import scipy.sparse.linalg as spla

    orig_spilu = spla.spilu
    spilu_calls = 0

    def _flaky_spilu(*args, **kwargs):
        nonlocal spilu_calls
        spilu_calls += 1
        if spilu_calls == 1:
            raise RuntimeError("Factor is exactly singular")
        return orig_spilu(*args, **kwargs)

    monkeypatch.setattr(spla, "spilu", _flaky_spilu)
    sol_retry = hmat.solve(
        SolveProblem(doc, 12.9e9),
        SolverOptions(backend="hmat", extra={"prebuilt_surface_mesh": prebuilt}),
    )
    monkeypatch.setattr(spla, "spilu", orig_spilu)
    assert spilu_calls >= 2
    assert sol_retry.diagnostics["solver_extra"]["precond"] == "near_ilu"
    assert sol_retry.diagnostics["solver_extra"]["ilu_attempt"] >= 2
    assert sol_retry.diagnostics["solve_residual_rel"] <= 1e-4

    # Full multi-frequency sweep (reusing prebuilt mesh + cached center solution)
    solve_calls = 0
    orig_solve = hmat.solve

    def _counting_solve(problem, options):
        nonlocal solve_calls
        solve_calls += 1
        return orig_solve(problem, options)

    monkeypatch.setattr(hmat, "solve", _counting_solve)
    ds = sweep_frequencies(
        doc,
        freqs,
        backend_name="hmat",
        prebuilt_surface_mesh=prebuilt,
        precomputed_solution=(11.7e9, sol_center),
    )
    assert len(ds.points) == len(freqs)
    assert solve_calls == len(freqs) - 1, (
        f"expected center frequency to be reused (4 solves), got {solve_calls}"
    )
    assert abs(ds.points[2].zin_ohm - sol_center.zin) == 0.0
    for pt in ds.points:
        assert np.isfinite(pt.zin_ohm.real) and np.isfinite(pt.zin_ohm.imag)
        assert pt.zin_ohm.real > 0.0


def test_rwg_hmat_pattern_waterfall_support_and_mesh_cache(monkeypatch) -> None:
    """Pattern Waterfall supports backend='hmat' on 3D surfaces and caches mesh once."""
    from emfieldbench.analysis.waterfall import compute_pattern_waterfall

    doc = preset_document(find_preset("surface_bowtie_2450"))
    freqs = [doc.meta.freq_hz * 0.98, doc.meta.freq_hz * 1.02]

    orig_build = rwg_meshes_mod.build_surface_mesh_from_spec
    calls = 0

    def _counting_build(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(rwg_meshes_mod, "build_surface_mesh_from_spec", _counting_build)
    wf_hmat = compute_pattern_waterfall(
        doc, freqs, cut="E", step_deg=30.0, backend_name="hmat"
    )
    assert calls == 1, f"expected 1 mesh build across 2-pt waterfall, got {calls}"
    assert wf_hmat.backend == "hmat"
    assert wf_hmat.gain_dbi.shape == (2, 12)
    assert np.all(np.isfinite(wf_hmat.gain_dbi))

    wf_ref = compute_pattern_waterfall(
        doc, freqs, cut="E", step_deg=30.0, backend_name="rwg_surface"
    )
    max_dg = float(np.max(np.abs(wf_hmat.gain_dbi - wf_ref.gain_dbi)))
    assert max_dg < 0.05, f"waterfall hmat vs rwg_surface max |ΔG|={max_dg:.4f} dB"


def test_rwg_hmat_fine_subdiv_operator_verified_k_escalation() -> None:
    """Fine patch mesh (subdiv=4) auto-escalates near-ILU k_keep via op_err and matches dense."""
    base = preset_document(find_preset("ka_sotm_array_tapered"))
    ant = base.antennas[0]
    assert ant.surface is not None
    p = dict(ant.surface.params)
    p["nx"] = 2.0
    p["ny"] = 2.0
    p["mesh_subdiv"] = 4.0
    doc = replace(base, antennas=[replace(ant, surface=replace(ant.surface, params=p))])

    prob = SolveProblem(doc, doc.meta.freq_hz)
    s_ref = get_backend("rwg_surface").solve(prob, SolverOptions(backend="rwg_surface"))
    s_hmat = get_backend("hmat").solve(prob, SolverOptions(backend="hmat"))

    ex = s_hmat.diagnostics["solver_extra"]
    assert ex["precond"] == "near_ilu"
    assert ex["ilu_k_used"] >= 48
    assert np.isfinite(ex["ilu_op_err"]) and ex["ilu_op_err"] < 10.0
    assert s_hmat.diagnostics["solve_residual_rel"] <= 1e-4
    rel_z = abs(s_hmat.zin - s_ref.zin) / max(abs(s_ref.zin), 1e-12)
    assert rel_z < 1e-3, f"ka_sotm 2x2 subdiv=4 rel_z={rel_z:.3e}"



