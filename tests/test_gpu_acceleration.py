"""Tests for full-GPU 3D RWG assembly, PWS kernels, and GPU 3D far-field
acceleration on both Apple Silicon Metal (``gpu_metal``) and NVIDIA CUDA FP64
(``gpu_dense``).
"""
from __future__ import annotations

import copy
import sys

import numpy as np
import pytest

from antfieldbench.analysis.derived import swr_from_zin
from antfieldbench.discretization.segment import discretize_document
from antfieldbench.fields.farfield import (
    compute_far_field,
    compute_surface_far_field,
)
from antfieldbench.formulation.conductor import surface_sheet_impedance
from antfieldbench.formulation.rwg import _add_rwg_sheet_loss
from antfieldbench.formulation.rwg_meshes import build_surface_mesh_from_spec
from antfieldbench.model.document import AntennaDocument
from antfieldbench.presets import find_preset, preset_document
from antfieldbench.solver import get_backend
from antfieldbench.solver.gpu_dense.assembly import _sparse_rwg_sheet_loss_triplets
from antfieldbench.solver.gpu_dense.device import get_cupy
from antfieldbench.solver.gpu_dense.kernels import (
    _CUDA_SOURCE,
    cuda_rwg_far_field_nvec,
    cuda_wire_far_field_nvec,
    has_cuda_raw_kernel,
)
from antfieldbench.solver.protocol import SolveProblem, SolverOptions

CUPY = get_cupy()


# ---------------------------------------------------------------------------
# Hermetic CUDA kernel & sparse sheet-loss checks (run on every OS)
# ---------------------------------------------------------------------------


def test_cuda_kernels_hermetic_contracts():
    """Verify CUDA kernel source definitions, RawKernel detection, clean
    no-CuPy behavior, and exact sparse sheet-loss triplet equivalence."""
    assert has_cuda_raw_kernel(np) is False
    assert has_cuda_raw_kernel(None) is False

    for sym in (
        "afb_cuda_pws_far_z2",
        "afb_cuda_rwg_far_and_near",
        "afb_cuda_rwg_near_wilton",
        "afb_cuda_rwg_accumulate_z",
        "afb_cuda_rwg_far_field_nvec",
        "afb_cuda_wire_far_field_nvec",
    ):
        assert f"void {sym}(" in _CUDA_SOURCE

    if CUPY is None:
        r_hat = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
        cents = np.zeros((2, 3), dtype=np.float64)
        mom = np.ones((2, 3), dtype=np.complex128)
        assert cuda_rwg_far_field_nvec(r_hat, cents, mom, 1.0) is None
        assert (
            cuda_wire_far_field_nvec(
                r_hat,
                cents,
                np.ones((2, 3)),
                np.ones(2),
                mom,
                1.0,
            )
            is None
        )

    # Sparse sheet-loss triplets must match dense _add_rwg_sheet_loss bit-accurately
    doc = preset_document(find_preset("surface_bowtie_2450"))
    verts, tris, edges, _feeds, _meta = build_surface_mesh_from_spec(
        doc.primary_surface, doc.meta.freq_hz
    )
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=-1)
    omega = 2.0 * np.pi * doc.meta.freq_hz
    z_s = surface_sheet_impedance(omega, 5.8e7)
    m = len(edges)
    z_dense = np.zeros((m, m), dtype=np.complex128)
    _add_rwg_sheet_loss(z_dense, edges, verts, tris, areas, z_s)

    rows, cols, vals = _sparse_rwg_sheet_loss_triplets(edges, verts, tris, areas, z_s)
    z_sparse = np.zeros((m, m), dtype=np.complex128)
    z_sparse[rows, cols] += vals
    assert np.allclose(z_sparse, z_dense, rtol=1e-14, atol=1e-16)


# ---------------------------------------------------------------------------
# Apple Silicon Metal full-GPU RWG + far-field parity tests (macOS)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Metal GPU test")
def test_metal_full_gpu_rwg_parity_free_pec_and_lossy():
    """Full-GPU Metal RWG assembly matches CPU FP64 across diverse 3D presets,
    elevated PEC ground, and finite copper conductivity."""
    metal = get_backend("gpu_metal")
    rwg = get_backend("rwg_surface")

    for key in (
        "surface_patch_2450",
        "surface_corner_70cm",
        "leo_ku_hex_aesa_19el",
        "patch_seq_rot_2x2_5800",
        "radar_series_patch_1x8_77g",
    ):
        doc = preset_document(find_preset(key))
        prob = SolveProblem(doc, doc.meta.freq_hz)
        ref = rwg.solve(prob, SolverOptions(backend="rwg_surface"))
        got = metal.solve(prob, SolverOptions(backend="gpu_metal"))

        rel_z = abs(got.zin - ref.zin) / abs(ref.zin)
        swr_ref = swr_from_zin(ref.zin, 50.0)
        swr_got = swr_from_zin(got.zin, 50.0)
        assert got.diagnostics["metal"]["rwg_assembly_mode"] == "metal_full_gpu"
        assert got.diagnostics["solve_residual_rel"] <= 1e-6
        assert rel_z < 1e-4, f"{key}: rel_z={rel_z:.3e}"
        assert abs(swr_got - swr_ref) / swr_ref < 1e-4

    # Elevated PEC ground + finite copper sheet loss
    raw = copy.deepcopy(preset_document(find_preset("surface_patch_2450")).to_dict())
    raw["ground"] = {"mode": "perfect", "layers": []}
    raw["setup"]["wire_conductivity_s_per_m"] = 5.8e7
    raw["antennas"][0]["surface"]["offset_m"] = [0.0, 0.0, 5.0]
    doc_g = AntennaDocument.from_dict(raw)
    prob_g = SolveProblem(doc_g, doc_g.meta.freq_hz)
    ref_g = rwg.solve(prob_g, SolverOptions(backend="rwg_surface"))
    got_g = metal.solve(prob_g, SolverOptions(backend="gpu_metal"))
    assert got_g.diagnostics["metal"]["rwg_assembly_mode"] == "metal_full_gpu"
    assert got_g.diagnostics["metal"]["metal_kernel_calls"] == 2
    assert abs(got_g.zin - ref_g.zin) / abs(ref_g.zin) < 1e-4


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Metal GPU test")
def test_metal_gpu_farfield_parity_and_cpu_isolation(monkeypatch):
    """GPU far-field accelerates gpu_metal solutions cleanly and never alters
    CPU-backend far-field evaluation."""
    metal = get_backend("gpu_metal")
    rwg = get_backend("rwg_surface")
    pws = get_backend("galerkin_pws")

    # 1. Surface far-field (free space + real ground) at 2 deg (16,380 dirs x 380 tris > 250k)
    doc_s = preset_document(find_preset("surface_patch_2450"))
    prob_s = SolveProblem(doc_s, doc_s.meta.freq_hz)
    s_cpu = rwg.solve(prob_s, SolverOptions(backend="rwg_surface"))
    s_mtl = metal.solve(prob_s, SolverOptions(backend="gpu_metal"))

    ff_cpu = compute_surface_far_field(
        doc_s,
        s_cpu.currents,
        s_cpu.provenance,
        freq_hz=doc_s.meta.freq_hz,
        p_acc_w=float(s_cpu.diagnostics["p_acc_w"]),
        zenith_step_deg=2.0,
        azimuth_step_deg=2.0,
    )
    ff_mtl = compute_surface_far_field(
        doc_s,
        s_mtl.currents,
        s_mtl.provenance,
        freq_hz=doc_s.meta.freq_hz,
        p_acc_w=float(s_mtl.diagnostics["p_acc_w"]),
        zenith_step_deg=2.0,
        azimuth_step_deg=2.0,
    )
    assert abs(ff_mtl.extras["max_gain_dbi"] - ff_cpu.extras["max_gain_dbi"]) < 5e-3
    rel_et = np.linalg.norm(ff_mtl.e_theta - ff_cpu.e_theta) / max(
        float(np.linalg.norm(ff_cpu.e_theta)), 1e-12
    )
    assert rel_et < 5e-4

    # 2. Wire far-field at 2 deg (16,380 dirs x 210 segs > 250k)
    doc_w = preset_document(find_preset("yagi_10el_70cm"))
    prob_w = SolveProblem(doc_w, doc_w.meta.freq_hz)
    w_cpu = pws.solve(prob_w, SolverOptions(backend="galerkin_pws"))
    w_mtl = metal.solve(prob_w, SolverOptions(backend="gpu_metal"))
    mod_w = discretize_document(doc_w, doc_w.meta.freq_hz)
    ff_w_cpu = compute_far_field(
        mod_w,
        w_cpu.effective_currents(),
        w_cpu.provenance,
        zin=w_cpu.zin,
        feed_segment=int(w_cpu.diagnostics["feed_segments"][0]),
        zenith_step_deg=2.0,
        azimuth_step_deg=2.0,
    )
    ff_w_mtl = compute_far_field(
        mod_w,
        w_mtl.effective_currents(),
        w_mtl.provenance,
        zin=w_mtl.zin,
        feed_segment=int(w_mtl.diagnostics["feed_segments"][0]),
        zenith_step_deg=2.0,
        azimuth_step_deg=2.0,
    )
    assert abs(ff_w_mtl.extras["max_gain_dbi"] - ff_w_cpu.extras["max_gain_dbi"]) < 5e-3

    # 3. CPU provenance must NEVER touch Metal far-field helpers
    from antfieldbench.solver.gpu_metal import metal_bridge

    def _boom(*_a, **_kw):
        raise AssertionError("CPU provenance unexpectedly invoked Metal far-field")

    monkeypatch.setattr(metal_bridge, "metal_rwg_far_field_nvec", _boom)
    monkeypatch.setattr(metal_bridge, "metal_wire_far_field_nvec", _boom)
    compute_surface_far_field(
        doc_s,
        s_cpu.currents,
        s_cpu.provenance,
        freq_hz=doc_s.meta.freq_hz,
        p_acc_w=float(s_cpu.diagnostics["p_acc_w"]),
        zenith_step_deg=5.0,
        azimuth_step_deg=5.0,
    )


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Metal fallback test")
def test_metal_rwg_full_gpu_fallback_to_far_s0(monkeypatch):
    """If metal_rwg_assemble_z returns None, GpuMetalBackend falls back cleanly."""
    from antfieldbench.solver.gpu_metal import backend as mtl_backend

    monkeypatch.setattr(mtl_backend, "metal_rwg_assemble_z", lambda *a, **kw: None)
    doc = preset_document(find_preset("surface_bowtie_2450"))
    prob = SolveProblem(doc, doc.meta.freq_hz)
    ref = get_backend("rwg_surface").solve(prob, SolverOptions(backend="rwg_surface"))
    got = get_backend("gpu_metal").solve(prob, SolverOptions(backend="gpu_metal"))
    assert got.diagnostics["metal"]["rwg_assembly_mode"] == "metal_far_s0"
    assert abs(got.zin - ref.zin) / abs(ref.zin) < 1e-3


# ---------------------------------------------------------------------------
# Live NVIDIA CUDA FP64 full-GPU RWG + PWS + far-field tests (CUDA hosts)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(CUPY is None, reason="requires live NVIDIA CUDA + CuPy")
def test_cuda_full_gpu_fp64_rwg_pws_and_farfield_parity():
    """Live RTX/CUDA FP64 full-GPU RWG, fused PWS, and GPU far-field parity."""
    cuda = get_backend("gpu_dense")
    rwg = get_backend("rwg_surface")
    pws = get_backend("galerkin_pws")

    for key in ("surface_patch_2450", "surface_corner_70cm", "leo_ku_hex_aesa_19el"):
        doc = preset_document(find_preset(key))
        prob = SolveProblem(doc, doc.meta.freq_hz)
        ref = rwg.solve(prob, SolverOptions(backend="rwg_surface"))
        got = cuda.solve(prob, SolverOptions(backend="gpu_dense"))
        assert got.diagnostics["gpu"]["rwg_assembly_mode"] == "cuda_full_gpu_fp64"
        assert got.diagnostics["solve_residual_rel"] <= 1e-6
        assert abs(got.zin - ref.zin) / abs(ref.zin) < 1e-9

    # PEC ground + finite copper sheet loss on CUDA FP64
    raw = copy.deepcopy(preset_document(find_preset("surface_patch_2450")).to_dict())
    raw["ground"] = {"mode": "perfect", "layers": []}
    raw["setup"]["wire_conductivity_s_per_m"] = 5.8e7
    raw["antennas"][0]["surface"]["offset_m"] = [0.0, 0.0, 5.0]
    doc_g = AntennaDocument.from_dict(raw)
    prob_g = SolveProblem(doc_g, doc_g.meta.freq_hz)
    ref_g = rwg.solve(prob_g, SolverOptions(backend="rwg_surface"))
    got_g = cuda.solve(prob_g, SolverOptions(backend="gpu_dense"))
    assert got_g.diagnostics["gpu"]["rwg_assembly_mode"] == "cuda_full_gpu_fp64"
    assert abs(got_g.zin - ref_g.zin) / abs(ref_g.zin) < 1e-9

    # Fused CUDA FP64 PWS + GPU far-field parity
    doc_w = preset_document(find_preset("yagi_10el_70cm"))
    prob_w = SolveProblem(doc_w, doc_w.meta.freq_hz)
    ref_w = pws.solve(prob_w, SolverOptions(backend="galerkin_pws"))
    got_w = cuda.solve(prob_w, SolverOptions(backend="gpu_dense"))
    assert abs(got_w.zin - ref_w.zin) / abs(ref_w.zin) < 1e-9

    # Surface 2-deg far-field parity on CUDA FP64
    doc_s = preset_document(find_preset("surface_patch_2450"))
    prob_s = SolveProblem(doc_s, doc_s.meta.freq_hz)
    s_cpu = rwg.solve(prob_s, SolverOptions(backend="rwg_surface"))
    s_gpu = cuda.solve(prob_s, SolverOptions(backend="gpu_dense"))
    ff_cpu = compute_surface_far_field(
        doc_s,
        s_cpu.currents,
        s_cpu.provenance,
        freq_hz=doc_s.meta.freq_hz,
        p_acc_w=float(s_cpu.diagnostics["p_acc_w"]),
        zenith_step_deg=2.0,
        azimuth_step_deg=2.0,
    )
    ff_gpu = compute_surface_far_field(
        doc_s,
        s_gpu.currents,
        s_gpu.provenance,
        freq_hz=doc_s.meta.freq_hz,
        p_acc_w=float(s_gpu.diagnostics["p_acc_w"]),
        zenith_step_deg=2.0,
        azimuth_step_deg=2.0,
    )
    rel_et = np.linalg.norm(ff_gpu.e_theta - ff_cpu.e_theta) / max(
        float(np.linalg.norm(ff_cpu.e_theta)), 1e-12
    )
    assert rel_et < 1e-9
