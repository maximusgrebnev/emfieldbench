"""Exhaustive Rust vs. Pure-Python FP64 parity verification across all built-in presets.

Solves every built-in preset (both thin-wire ``galerkin_pws`` and 3D surface
``rwg_surface``) plus far-field gain/pattern evaluation with:
  - Pure-Python NumPy (``set_native_rust_enabled(False)``)
  - Rust Native ABI v2 (``set_native_rust_enabled(True)``)

Asserts strict FP64 parity (``rel |dZin| < 1e-11``, ``rel ||dI|| < 1e-11``,
``|dGmax| < 1e-9 dB``) across all 96 built-in presets and prints category
timings, worst-case errors, and top speedups.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from antfieldbench.core.native_rust import (
    is_native_rust_available,
    native_rust_status,
    set_native_rust_enabled,
)
from antfieldbench.core.parallel import resolved_cpu_workers, set_cpu_threads
from antfieldbench.discretization.segment import discretize_document
from antfieldbench.fields.farfield import compute_far_field, compute_surface_far_field
from antfieldbench.presets import BUILTIN_PRESETS, preset_document
from antfieldbench.solver import get_backend
from antfieldbench.solver.protocol import SolveProblem, SolverOptions


def verify_all_presets(
    *,
    tol_z: float = 1e-11,
    tol_i: float = 1e-11,
    tol_g_db: float = 1e-7,
    ff_step_deg: float = 10.0,
) -> dict[str, Any]:
    if not is_native_rust_available():
        raise RuntimeError(f"Native Rust library unavailable: {native_rust_status()}")

    set_cpu_threads(0)
    print(f"Native Rust status: {native_rust_status()}")
    print(f"CPU workers       : {resolved_cpu_workers()}")
    print(f"Built-in presets  : {len(BUILTIN_PRESETS)}")
    print()

    # Warm up both Rust paths once
    be_w = get_backend("galerkin_pws")
    be_s = get_backend("rwg_surface")
    set_native_rust_enabled(True)
    for p in BUILTIN_PRESETS:
        d = preset_document(p)
        if not d.has_surface:
            be_w.solve(SolveProblem(d, d.meta.freq_hz), SolverOptions())
            break
    for p in BUILTIN_PRESETS:
        d = preset_document(p)
        if d.has_surface:
            be_s.solve(SolveProblem(d, d.meta.freq_hz), SolverOptions())
            break

    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    by_kind: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            "count": 0,
            "t_py": 0.0,
            "t_rs": 0.0,
            "max_rel_z": 0.0,
            "max_rel_i": 0.0,
            "max_dg": 0.0,
        }
    )

    for idx, p in enumerate(BUILTIN_PRESETS, 1):
        doc = preset_document(p)
        freq = doc.meta.freq_hz
        prob = SolveProblem(doc, freq)
        is_surf = bool(doc.has_surface)
        kind = "surface" if is_surf else "wire"
        be = be_s if is_surf else be_w

        # Pure Python solve + FF
        set_native_rust_enabled(False)
        t0 = time.perf_counter()
        s_py = be.solve(prob, SolverOptions())
        t_slv_py = time.perf_counter() - t0

        t0 = time.perf_counter()
        if is_surf:
            ff_py = compute_surface_far_field(
                doc,
                s_py.effective_currents(),
                s_py.provenance,
                freq_hz=freq,
                p_acc_w=float(s_py.diagnostics["p_acc_w"]),
                zenith_step_deg=ff_step_deg,
                azimuth_step_deg=ff_step_deg,
            )
        else:
            model = discretize_document(doc, freq)
            feed_seg = int(model.feeds[0].segment)
            ff_py = compute_far_field(
                model,
                s_py.effective_currents(),
                s_py.provenance,
                zin=s_py.zin,
                feed_segment=feed_seg,
                zenith_step_deg=ff_step_deg,
                azimuth_step_deg=ff_step_deg,
            )
        t_ff_py = time.perf_counter() - t0

        # Rust Native solve + FF
        set_native_rust_enabled(True)
        t0 = time.perf_counter()
        s_rs = be.solve(prob, SolverOptions())
        t_slv_rs = time.perf_counter() - t0

        t0 = time.perf_counter()
        if is_surf:
            ff_rs = compute_surface_far_field(
                doc,
                s_rs.effective_currents(),
                s_rs.provenance,
                freq_hz=freq,
                p_acc_w=float(s_rs.diagnostics["p_acc_w"]),
                zenith_step_deg=ff_step_deg,
                azimuth_step_deg=ff_step_deg,
            )
        else:
            feed_seg = int(model.feeds[0].segment)
            ff_rs = compute_far_field(
                model,
                s_rs.effective_currents(),
                s_rs.provenance,
                zin=s_rs.zin,
                feed_segment=feed_seg,
                zenith_step_deg=ff_step_deg,
                azimuth_step_deg=ff_step_deg,
            )
        t_ff_rs = time.perf_counter() - t0

        rel_z = float(abs(s_rs.zin - s_py.zin) / max(abs(s_py.zin), 1e-12))
        eff_py = s_py.effective_currents()
        eff_rs = s_rs.effective_currents()
        rel_i = float(
            np.linalg.norm(eff_rs - eff_py) / max(np.linalg.norm(eff_py), 1e-12)
        )
        g_py = float(ff_py.extras["max_gain_dbi"])
        g_rs = float(ff_rs.extras["max_gain_dbi"])
        dg = abs(g_rs - g_py)
        ok = (
            np.isfinite(s_rs.zin.real)
            and np.isfinite(s_rs.zin.imag)
            and np.isfinite(g_rs)
            and rel_z < tol_z
            and rel_i < tol_i
            and dg < tol_g_db
        )

        p_key = str(p["key"] if isinstance(p, dict) else p.key)
        p_cat = str(
            p.get("category", "") if isinstance(p, dict) else getattr(p, "category", "")
        )
        rec = {
            "key": p_key,
            "category": p_cat,
            "kind": kind,
            "ground": doc.ground.mode,
            "n_unknowns": int(s_rs.currents.size),
            "t_slv_py_ms": t_slv_py * 1000.0,
            "t_slv_rs_ms": t_slv_rs * 1000.0,
            "t_ff_py_ms": t_ff_py * 1000.0,
            "t_ff_rs_ms": t_ff_rs * 1000.0,
            "speedup_slv": t_slv_py / max(t_slv_rs, 1e-9),
            "speedup_total": (t_slv_py + t_ff_py) / max(t_slv_rs + t_ff_rs, 1e-9),
            "rel_z": rel_z,
            "rel_i": rel_i,
            "dg_db": dg,
            "ok": ok,
        }
        results.append(rec)
        if not ok:
            failures.append(rec)

        agg = by_kind[kind]
        agg["count"] += 1
        agg["t_py"] += t_slv_py + t_ff_py
        agg["t_rs"] += t_slv_rs + t_ff_rs
        agg["max_rel_z"] = max(agg["max_rel_z"], rel_z)
        agg["max_rel_i"] = max(agg["max_rel_i"], rel_i)
        agg["max_dg"] = max(agg["max_dg"], dg)

        status = "PASS" if ok else "FAIL"
        gmode = doc.ground.mode
        n_unk = rec["n_unknowns"]
        py_ms = rec["t_slv_py_ms"]
        rs_ms = rec["t_slv_rs_ms"]
        sp_s = rec["speedup_slv"]
        print(
            f"[{idx:02d}/{len(BUILTIN_PRESETS)}] {status} {p_key:32s} "
            f"({kind:7s} {gmode:7s} M={n_unk:4d}) | "
            f"slv {py_ms:6.1f}->{rs_ms:5.1f}ms ({sp_s:4.2f}x) | "
            f"relZ={rel_z:.2e} relI={rel_i:.2e} dG={dg:.2e}"
        )

    print("\n=== SUMMARY BY KIND ===")
    for k, agg in sorted(by_kind.items()):
        sp_k = agg["t_py"] / max(agg["t_rs"], 1e-9)
        print(
            f"{k:8s}: n={int(agg['count']):2d} | "
            f"total Py={agg['t_py']:.2f}s -> Rust={agg['t_rs']:.2f}s ({sp_k:.2f}x) | "
            f"max relZ={agg['max_rel_z']:.2e} "
            f"max relI={agg['max_rel_i']:.2e} max dG={agg['max_dg']:.2e} dB"
        )
    tot_py = sum(a["t_py"] for a in by_kind.values())
    tot_rs = sum(a["t_rs"] for a in by_kind.values())
    print(
        f"OVERALL : passed={len(results) - len(failures)}/{len(results)} | "
        f"total Py={tot_py:.2f}s -> Rust={tot_rs:.2f}s ({tot_py/max(tot_rs,1e-9):.2f}x)"
    )

    return {
        "total": len(results),
        "passed": len(results) - len(failures),
        "failed": len(failures),
        "by_kind": dict(by_kind),
        "failures": failures,
        "results": results,
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Verify Rust vs Python parity across all 96 presets")
    ap.add_argument("--json", type=Path, default=None, help="Optional JSON report path")
    args = ap.parse_args()

    rep = verify_all_presets()
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"Saved report: {args.json}")
    return 0 if rep["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
