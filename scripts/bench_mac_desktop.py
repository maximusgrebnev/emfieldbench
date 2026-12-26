"""Unified Mac (Apple M5 + Metal) & Desktop (Windows/Linux + CUDA) table benchmark.

Runs the exact benchmark table from ``README.md`` / ``docs/GPU_BASELINE.md``
comparing:
  1. 1T Python (pure NumPy/SciPy, ``AFB_NATIVE_RUST=0``, 1 thread)
  2. All-CPU Python (multi-core NumPy/SciPy, ``AFB_NATIVE_RUST=0``)
  3. All-CPU Rust (``AFB-12`` ``antfieldbench_native`` ABI v2, multi-core FP64)
  4. Full GPU (``gpu_metal`` on macOS Apple Silicon or ``gpu_dense`` on NVIDIA CUDA)

Outputs a Markdown summary table and optional JSON report (``--json <path>``).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from antfieldbench.analysis.sweep import sweep_frequencies
from antfieldbench.constants import EPS0
from antfieldbench.core.native_rust import (
    is_native_rust_available,
    native_rust_status,
    set_native_rust_enabled,
)
from antfieldbench.core.parallel import cpu_count, resolved_cpu_workers, set_cpu_threads
from antfieldbench.discretization.segment import discretize_document
from antfieldbench.fields.farfield import compute_far_field, compute_surface_far_field
from antfieldbench.formulation.ground import eps_tilde
from antfieldbench.formulation.sommerfeld import (
    SommerfeldGrid,
    assemble_sommerfeld_remainder_pws,
    max_image_distance,
)
from antfieldbench.model.document import GroundSpec
from antfieldbench.presets import find_preset, preset_document
from antfieldbench.solver import get_backend
from antfieldbench.solver.protocol import SolveProblem, SolverOptions


def _detect_gpu_backend() -> tuple[str | None, Any | None, str]:
    """Return ``(backend_name, backend_instance, gpu_label)`` for this host."""
    if sys.platform == "darwin":
        try:
            be = get_backend("gpu_metal")
            if getattr(be, "is_available", lambda: True)():
                return "gpu_metal", be, "Metal Full-GPU"
        except Exception:
            pass
    try:
        from antfieldbench.solver.gpu_dense.device import device_report, get_cupy

        xp = get_cupy()
        if xp is not None:
            rep = device_report(xp)
            if not rep.get("device_error"):
                be = get_backend("gpu_dense")
                name = str(rep.get("name") or "CUDA GPU")
                return "gpu_dense", be, name
    except Exception:
        pass
    return None, None, "None"


def _fmt_s(val: float | None) -> str:
    if val is None:
        return "  -   "
    if val < 0.1:
        return f"{val * 1000.0:5.1f} ms"
    return f"{val:6.3f} s"


def _fmt_x(a: float | None, b: float | None) -> str:
    if a is None or b is None or b <= 0.0:
        return "  -  "
    return f"{a / b:5.1f}x"


def run_table_benchmark() -> dict[str, Any]:
    set_cpu_threads(0)
    n_logical = cpu_count()
    n_workers = resolved_cpu_workers()
    rust_st = native_rust_status()
    has_rust = is_native_rust_available()
    gpu_name, gpu_be, gpu_label = _detect_gpu_backend()

    print(f"Host       : {platform.node()} ({platform.system()} {platform.machine()})")
    print(f"CPU cores  : {n_logical} logical (resolved Auto workers: {n_workers})")
    print(f"Rust native: {rust_st}")
    print(f"GPU backend: {gpu_name} ({gpu_label})")
    print()

    # Warmup GPU & Rust kernels
    if gpu_be is not None and gpu_name is not None:
        d0 = preset_document(find_preset("surface_bowtie_2450"))
        gpu_be.solve(SolveProblem(d0, d0.meta.freq_hz), SolverOptions(backend=gpu_name))
        d1 = preset_document(find_preset("dipole_20m"))
        gpu_be.solve(SolveProblem(d1, d1.meta.freq_hz), SolverOptions(backend=gpu_name))

    if has_rust:
        set_native_rust_enabled(True)
        set_cpu_threads(0)
        d0 = preset_document(find_preset("surface_bowtie_2450"))
        get_backend("rwg_surface").solve(SolveProblem(d0, d0.meta.freq_hz), SolverOptions())
        d1 = preset_document(find_preset("dipole_20m"))
        get_backend("galerkin_pws").solve(SolveProblem(d1, d1.meta.freq_hz), SolverOptions())

    rows: list[dict[str, Any]] = []

    # --- 1..4: End-to-end single-frequency solves ---
    core_presets = [
        ("leo_ku_hex_aesa_19el", "leo_ku_hex_aesa_19el (M=1,600 RWG)"),
        ("ka_sotm_array_tapered", "ka_sotm_array_tapered (M=2,657 RWG)"),
        ("spacecraft_leo_dra_37el", "spacecraft_leo_dra_37el (M=3,250 RWG)"),
        ("reflectarray_5x5", "reflectarray_5x5 (N=272 wire)"),
    ]
    for pid, label in core_presets:
        doc = preset_document(find_preset(pid))
        prob = SolveProblem(doc, doc.meta.freq_hz)
        be_name = "rwg_surface" if doc.has_surface else "galerkin_pws"
        cpu_b = get_backend(be_name)

        set_native_rust_enabled(False)
        set_cpu_threads(1)
        t0 = time.perf_counter()
        s_1t = cpu_b.solve(prob, SolverOptions())
        t_1t = time.perf_counter() - t0

        set_cpu_threads(0)
        t0 = time.perf_counter()
        s_py = cpu_b.solve(prob, SolverOptions())
        t_py = time.perf_counter() - t0

        t_rs: float | None = None
        rel_rs: float | None = None
        if has_rust:
            set_native_rust_enabled(True)
            set_cpu_threads(0)
            t0 = time.perf_counter()
            s_rs = cpu_b.solve(prob, SolverOptions())
            t_rs = time.perf_counter() - t0
            rel_rs = abs(s_rs.zin - s_py.zin) / max(abs(s_py.zin), 1e-12)

        t_gpu: float | None = None
        rel_gpu: float | None = None
        if gpu_be is not None and gpu_name is not None:
            t0 = time.perf_counter()
            s_gpu = gpu_be.solve(prob, SolverOptions(backend=gpu_name))
            t_gpu = time.perf_counter() - t0
            rel_gpu = abs(s_gpu.zin - s_py.zin) / max(abs(s_py.zin), 1e-12)

        row = {
            "workload": label,
            "t_1t_py": t_1t,
            "t_nt_py": t_py,
            "t_nt_rust": t_rs,
            "t_gpu": t_gpu,
            "rel_rust": rel_rs,
            "rel_gpu": rel_gpu,
            "zin_ref": [float(s_1t.zin.real), float(s_1t.zin.imag)],
        }
        rows.append(row)
        print(
            f"{label:38s} | 1T Py: {_fmt_s(t_1t)} | All Py: {_fmt_s(t_py)} "
            f"| Rust: {_fmt_s(t_rs)} ({_fmt_x(t_1t, t_rs)}/1T, {_fmt_x(t_py, t_rs)}/All) "
            f"| GPU: {_fmt_s(t_gpu)} | dZ_rs={rel_rs:.2e} dZ_gpu={rel_gpu:.2e}"
            if rel_rs is not None and rel_gpu is not None
            else f"{label:38s} | 1T Py: {_fmt_s(t_1t)} | All Py: {_fmt_s(t_py)} "
            f"| Rust: {_fmt_s(t_rs)} | GPU: {_fmt_s(t_gpu)}"
        )

    # --- 5: 1-deg 3D Surface Far-Field (37-el DRA, 65,160 dirs) ---
    doc_dra = preset_document(find_preset("spacecraft_leo_dra_37el"))
    prob_dra = SolveProblem(doc_dra, doc_dra.meta.freq_hz)
    set_native_rust_enabled(has_rust)
    set_cpu_threads(0)
    s_dra = get_backend("rwg_surface").solve(prob_dra, SolverOptions())
    p_acc_cpu = float(s_dra.diagnostics["p_acc_w"])

    set_native_rust_enabled(False)
    set_cpu_threads(1)
    t0 = time.perf_counter()
    ff_1t = compute_surface_far_field(
        doc_dra, s_dra.currents, s_dra.provenance,
        freq_hz=doc_dra.meta.freq_hz, p_acc_w=p_acc_cpu,
        zenith_step_deg=1.0, azimuth_step_deg=1.0,
    )
    t_ff1 = time.perf_counter() - t0

    set_cpu_threads(0)
    t0 = time.perf_counter()
    ff_py = compute_surface_far_field(
        doc_dra, s_dra.currents, s_dra.provenance,
        freq_hz=doc_dra.meta.freq_hz, p_acc_w=p_acc_cpu,
        zenith_step_deg=1.0, azimuth_step_deg=1.0,
    )
    t_ffpy = time.perf_counter() - t0

    t_ffrs: float | None = None
    rel_ffrs: float | None = None
    if has_rust:
        set_native_rust_enabled(True)
        set_cpu_threads(0)
        t0 = time.perf_counter()
        ff_rs = compute_surface_far_field(
            doc_dra, s_dra.currents, s_dra.provenance,
            freq_hz=doc_dra.meta.freq_hz, p_acc_w=p_acc_cpu,
            zenith_step_deg=1.0, azimuth_step_deg=1.0,
        )
        t_ffrs = time.perf_counter() - t0
        rel_ffrs = float(
            np.linalg.norm(ff_rs.e_theta - ff_py.e_theta)
            / max(np.linalg.norm(ff_py.e_theta), 1e-15)
        )

    t_ffgpu: float | None = None
    rel_ffgpu: float | None = None
    if gpu_be is not None and gpu_name is not None:
        s_dra_g = gpu_be.solve(prob_dra, SolverOptions(backend=gpu_name))
        p_acc_g = float(s_dra_g.diagnostics["p_acc_w"])
        # Warmup GPU FF kernel
        compute_surface_far_field(
            doc_dra, s_dra_g.currents, s_dra_g.provenance,
            freq_hz=doc_dra.meta.freq_hz, p_acc_w=p_acc_g,
            zenith_step_deg=5.0, azimuth_step_deg=5.0,
        )
        t0 = time.perf_counter()
        ff_g = compute_surface_far_field(
            doc_dra, s_dra_g.currents, s_dra_g.provenance,
            freq_hz=doc_dra.meta.freq_hz, p_acc_w=p_acc_g,
            zenith_step_deg=1.0, azimuth_step_deg=1.0,
        )
        t_ffgpu = time.perf_counter() - t0
        rel_ffgpu = float(
            np.linalg.norm(ff_g.e_theta - ff_py.e_theta)
            / max(np.linalg.norm(ff_py.e_theta), 1e-15)
        )

    rows.append(
        {
            "workload": "1° 3D Far-Field (37-el DRA, 65k dirs)",
            "t_1t_py": t_ff1,
            "t_nt_py": t_ffpy,
            "t_nt_rust": t_ffrs,
            "t_gpu": t_ffgpu,
            "rel_rust": rel_ffrs,
            "rel_gpu": rel_ffgpu,
            "gmax_ref": float(ff_1t.extras["max_gain_dbi"]),
        }
    )
    print(
        f"{'1-deg 3D Far-Field (37-el DRA, 65k dirs)':40s} | 1T Py: {_fmt_s(t_ff1)} "
        f"| All Py: {_fmt_s(t_ffpy)} | Rust: {_fmt_s(t_ffrs)} "
        f"| GPU: {_fmt_s(t_ffgpu)}"
    )

    # --- 6: 11-pt RWG Sweep (patch_seq_rot_2x2_5800, M=1,200) ---
    doc_sw = preset_document(find_preset("patch_seq_rot_2x2_5800"))
    freqs = np.linspace(5.5e9, 6.1e9, 11)

    set_native_rust_enabled(False)
    set_cpu_threads(1)
    t0 = time.perf_counter()
    sw_1t = sweep_frequencies(doc_sw, freqs, backend_name="rwg_surface")
    t_sw1 = time.perf_counter() - t0

    set_cpu_threads(0)
    t0 = time.perf_counter()
    sw_py = sweep_frequencies(doc_sw, freqs, backend_name="rwg_surface")
    t_swpy = time.perf_counter() - t0

    t_swrs: float | None = None
    rel_swrs: float | None = None
    if has_rust:
        set_native_rust_enabled(True)
        set_cpu_threads(0)
        t0 = time.perf_counter()
        sw_rs = sweep_frequencies(doc_sw, freqs, backend_name="rwg_surface")
        t_swrs = time.perf_counter() - t0
        rel_swrs = max(
            abs(a.zin_ohm - b.zin_ohm) / max(abs(b.zin_ohm), 1e-12)
            for a, b in zip(sw_rs.points, sw_py.points, strict=True)
        )

    t_swgpu: float | None = None
    rel_swgpu: float | None = None
    if gpu_be is not None and gpu_name is not None:
        t0 = time.perf_counter()
        sw_g = sweep_frequencies(doc_sw, freqs, backend_name=gpu_name)
        t_swgpu = time.perf_counter() - t0
        rel_swgpu = max(
            abs(a.zin_ohm - b.zin_ohm) / max(abs(b.zin_ohm), 1e-12)
            for a, b in zip(sw_g.points, sw_py.points, strict=True)
        )

    rows.append(
        {
            "workload": "11-pt RWG Sweep (2×2 CP Array, M=1,200)",
            "t_1t_py": t_sw1,
            "t_nt_py": t_swpy,
            "t_nt_rust": t_swrs,
            "t_gpu": t_swgpu,
            "rel_rust": rel_swrs,
            "rel_gpu": rel_swgpu,
            "n_pts": len(sw_1t.points),
        }
    )
    print(
        f"{'11-pt RWG Sweep (2x2 CP Array, M=1,200)':40s} | 1T Py: {_fmt_s(t_sw1)} "
        f"| All Py: {_fmt_s(t_swpy)} | Rust: {_fmt_s(t_swrs)} "
        f"| GPU: {_fmt_s(t_swgpu)}"
    )

    # --- 7..10: Extended AFB-12 Stage 4 Workloads (Sommerfeld Q, hmat, matrix_free, Wire FF) ---
    doc_r = preset_document(find_preset("reflectarray_5x5"))
    ant_r = doc_r.antennas[0]
    zmin = min(min(w.p1.z, w.p2.z) for w in ant_r.wires)
    shift_z = -zmin + 0.02
    elev_w = [
        replace(
            w,
            p1=replace(w.p1, z=w.p1.z + shift_z),
            p2=replace(w.p2, z=w.p2.z + shift_z),
        )
        for w in ant_r.wires
    ]
    gdoc = replace(
        doc_r,
        ground=GroundSpec(mode="real", layers=[{"eps": 13.0, "sigma_ms_per_m": 5.0}]),
        antennas=[replace(ant_r, wires=elev_w)],
    )
    m_g = discretize_document(gdoc, gdoc.meta.freq_hz)
    eps_t = eps_tilde(13.0, 0.005, m_g.omega, EPS0)
    r1m = max_image_distance(m_g.los, m_g.his, 0.0)
    set_cpu_threads(0)
    grid = SommerfeldGrid(eps_t, m_g.k, r1m, rtol=1e-6, omega=m_g.omega)

    set_native_rust_enabled(False)
    set_cpu_threads(0)
    t0 = time.perf_counter()
    q_py = assemble_sommerfeld_remainder_pws(
        m_g.los, m_g.his, m_g.tangents, 0.0, eps_t, m_g.k, omega=m_g.omega, q=8, grid=grid
    )
    t_qpy = time.perf_counter() - t0

    t_qrs: float | None = None
    rel_qrs: float | None = None
    if has_rust:
        set_native_rust_enabled(True)
        t0 = time.perf_counter()
        q_rs = assemble_sommerfeld_remainder_pws(
            m_g.los, m_g.his, m_g.tangents, 0.0, eps_t, m_g.k, omega=m_g.omega, q=8, grid=grid
        )
        t_qrs = time.perf_counter() - t0
        rel_qrs = float(np.linalg.norm(q_rs - q_py) / max(np.linalg.norm(q_py), 1e-15))

    rows.append(
        {
            "workload": "Sommerfeld Q (reflectarray_5x5, N=272)",
            "t_1t_py": t_qpy,
            "t_nt_py": t_qpy,
            "t_nt_rust": t_qrs,
            "t_gpu": None,
            "rel_rust": rel_qrs,
            "rel_gpu": None,
        }
    )
    print(
        f"{'Sommerfeld Q (reflectarray_5x5, N=272)':38s} | All Py: {_fmt_s(t_qpy)} "
        f"| Rust: {_fmt_s(t_qrs)} ({_fmt_x(t_qpy, t_qrs)})"
    )

    # hmat & matrix_free
    prob_r = SolveProblem(doc_r, doc_r.meta.freq_hz)
    for bn, label in (
        ("hmat", "hmat ACA (reflectarray_5x5, N=272)"),
        ("matrix_free", "matrix_free GMRES (reflectarray_5x5)"),
    ):
        be = get_backend(bn)
        set_native_rust_enabled(False)
        set_cpu_threads(0)
        t0 = time.perf_counter()
        s_py = be.solve(prob_r, SolverOptions())
        t_py = time.perf_counter() - t0

        t_rs = None
        rel_rs = None
        if has_rust:
            set_native_rust_enabled(True)
            t0 = time.perf_counter()
            s_rs = be.solve(prob_r, SolverOptions())
            t_rs = time.perf_counter() - t0
            rel_rs = abs(s_rs.zin - s_py.zin) / max(abs(s_py.zin), 1e-12)

        rows.append(
            {
                "workload": label,
                "t_1t_py": None,
                "t_nt_py": t_py,
                "t_nt_rust": t_rs,
                "t_gpu": None,
                "rel_rust": rel_rs,
                "rel_gpu": None,
            }
        )
        print(
            f"{label:38s} | All Py: {_fmt_s(t_py)} "
            f"| Rust: {_fmt_s(t_rs)} ({_fmt_x(t_py, t_rs)})"
        )

    # 1-deg 3D Wire FF (65k + 288k radiation_power)
    m_r = discretize_document(doc_r, doc_r.meta.freq_hz)
    set_native_rust_enabled(has_rust)
    sol_r = get_backend("galerkin_pws").solve(prob_r, SolverOptions())
    feed_seg = int(sol_r.diagnostics["feed_segments"][0])

    set_native_rust_enabled(False)
    set_cpu_threads(0)
    t0 = time.perf_counter()
    ffw_py = compute_far_field(
        m_r, sol_r.currents, sol_r.provenance,
        zin=sol_r.zin, feed_segment=feed_seg,
        zenith_step_deg=1.0, azimuth_step_deg=1.0,
    )
    t_ffw_py = time.perf_counter() - t0

    t_ffw_rs = None
    rel_ffw_rs = None
    if has_rust:
        set_native_rust_enabled(True)
        t0 = time.perf_counter()
        ffw_rs = compute_far_field(
            m_r, sol_r.currents, sol_r.provenance,
            zin=sol_r.zin, feed_segment=feed_seg,
            zenith_step_deg=1.0, azimuth_step_deg=1.0,
        )
        t_ffw_rs = time.perf_counter() - t0
        rel_ffw_rs = abs(
            ffw_rs.extras["max_gain_dbi"] - ffw_py.extras["max_gain_dbi"]
        )

    rows.append(
        {
            "workload": "1° 3D Wire FF (65k+288k, 5×5 RA)",
            "t_1t_py": None,
            "t_nt_py": t_ffw_py,
            "t_nt_rust": t_ffw_rs,
            "t_gpu": None,
            "rel_rust": rel_ffw_rs,
            "rel_gpu": None,
        }
    )
    print(
        f"{'1-deg 3D Wire FF (65k+288k, 5x5 RA)':40s} | All Py: {_fmt_s(t_ffw_py)} "
        f"| Rust: {_fmt_s(t_ffw_rs)} ({_fmt_x(t_ffw_py, t_ffw_rs)})"
    )

    return {
        "host": platform.node(),
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "logical_cpus": n_logical,
        "resolved_workers": n_workers,
        "rust_status": rust_st,
        "gpu_backend": gpu_name,
        "gpu_label": gpu_label,
        "rows": rows,
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="AntFieldBench Mac / Desktop table benchmark")
    ap.add_argument("--json", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    res = run_table_benchmark()
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
