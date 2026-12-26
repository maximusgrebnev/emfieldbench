"""Cross-platform CUDA verification & N-scaling benchmark for AntFieldBench.

Always exits 0 under ``--check-only`` even on non-CUDA hosts (e.g., macOS),
printing platform, Python version, ``cuda_status()``, and ``device_report()``
(when CuPy is installed). On an NVIDIA CUDA host without ``--check-only``:

1. Runs live FP64 parity checks against ``galerkin_pws`` (``AFB-EFIE-PWS-3.0``)
   on free-space, perfect-ground, and real-ground (Fresnel) half-wave dipoles
   (``rel_zin < 1e-9``, ``rel_currents < 1e-10``).
2. Benchmarks ``galerkin_pws``, ``gpu_dense`` (``full``), and ``gpu_dense``
   (``tiled``) across ``--sizes``.
3. Prints a Markdown summary table and optionally writes JSON (``--out-json``).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from antfieldbench import __version__
from antfieldbench.model.document import AntennaDocument
from antfieldbench.model.errors import ModelGuardError
from antfieldbench.solver import get_backend
from antfieldbench.solver.gpu_dense import cuda_status, device_report, get_cupy
from antfieldbench.solver.protocol import SolveProblem, SolverOptions

FREQ_HZ = 14.05e6
_PARITY_ZIN_TOL = 1e-9
_PARITY_CUR_TOL = 1e-10


def _dipole_doc(
    *,
    seg: int,
    ground: dict[str, Any],
    z_height: float = 0.0,
    gim: str = "pec",
    half_len_m: float = 5.0,
) -> AntennaDocument:
    project = {
        "schema": "antfieldbench/project@0.1",
        "meta": {"name": f"cuda_bench_n{seg}", "unit_mode": "m", "freq_hz": FREQ_HZ},
        "ground": ground,
        "setup": {"zref_ohm": 50.0, "ground_impedance_mode": gim},
        "antennas": [
            {
                "name": "A1",
                "wires": [
                    {
                        "id": 1,
                        "p1": {"x": -float(half_len_m), "y": 0.0, "z": z_height},
                        "p2": {"x": float(half_len_m), "y": 0.0, "z": z_height},
                        "radius_mm": 1.0,
                        "seg": int(seg),
                    }
                ],
                "sources": [
                    {
                        "wire": 1,
                        "pulse": "C0",
                        "voltage_v": 1.0,
                        "phase_deg": 0.0,
                    }
                ],
                "loads": [],
            }
        ],
    }
    return AntennaDocument.from_dict(project)


def _scaling_doc(n_seg: int) -> AntennaDocument:
    """Build a valid multi-wire parallel array totaling ``n_seg`` segments.

    Keeps every segment well inside the segmentation validity envelope
    (``lambda / 1000 < delta < lambda / 8`` and ``delta >= 4 * a``) for any
    target ``n_seg`` from 45 up to 16000+.
    """
    seg_per_wire = 45 if n_seg >= 90 else n_seg
    n_wires = max(1, (n_seg + seg_per_wire - 1) // seg_per_wire)
    rem = n_seg
    wires = []
    for wi in range(1, n_wires + 1):
        seg_i = min(seg_per_wire, rem) if wi < n_wires else max(5, rem)
        if wi == 1 and seg_i % 2 == 0:
            seg_i += 1
        rem = max(0, rem - seg_i)
        y_off = (wi - 1) * 2.5
        wires.append(
            {
                "id": wi,
                "p1": {"x": -5.0, "y": y_off, "z": 0.0},
                "p2": {"x": 5.0, "y": y_off, "z": 0.0},
                "radius_mm": 1.0,
                "seg": int(seg_i),
            }
        )
        if rem == 0:
            break
    project = {
        "schema": "antfieldbench/project@0.1",
        "meta": {"name": f"cuda_scale_n{n_seg}", "unit_mode": "m", "freq_hz": FREQ_HZ},
        "ground": {"mode": "free", "layers": []},
        "setup": {"zref_ohm": 50.0, "ground_impedance_mode": "pec"},
        "antennas": [
            {
                "name": "A1",
                "wires": wires,
                "sources": [
                    {
                        "wire": 1,
                        "pulse": "C0",
                        "voltage_v": 1.0,
                        "phase_deg": 0.0,
                    }
                ],
                "loads": [],
            }
        ],
    }
    return AntennaDocument.from_dict(project)


def _parity_cases() -> list[tuple[str, AntennaDocument]]:
    return [
        (
            "free_space",
            _dipole_doc(seg=41, ground={"mode": "free", "layers": []}, z_height=0.0),
        ),
        (
            "perfect_ground",
            _dipole_doc(seg=41, ground={"mode": "perfect", "layers": []}, z_height=2.0),
        ),
        (
            "real_ground_fresnel",
            _dipole_doc(
                seg=45,
                ground={
                    "mode": "real",
                    "layers": [{"eps": 13.0, "sigma_ms_per_m": 5.0}],
                },
                z_height=2.0,
                gim="pec",
            ),
        ),
    ]


def _run_parity() -> list[dict[str, Any]]:
    ref_b = get_backend("galerkin_pws")
    gpu_b = get_backend("gpu_dense")
    results: list[dict[str, Any]] = []
    for label, doc in _parity_cases():
        prob = SolveProblem(document=doc, freq_hz=FREQ_HZ, outputs=("zin", "currents"))
        ref = ref_b.solve(prob, SolverOptions(backend="galerkin_pws"))
        gpu = gpu_b.solve(prob, SolverOptions(backend="gpu_dense"))
        rel_zin = abs(gpu.zin - ref.zin) / abs(ref.zin)
        scale = float(np.max(np.abs(ref.currents)))
        rel_cur = float(np.max(np.abs(gpu.currents - ref.currents))) / scale
        residual = float(gpu.diagnostics.get("solve_residual_rel", float("nan")))
        passed = bool(rel_zin < _PARITY_ZIN_TOL and rel_cur < _PARITY_CUR_TOL)
        results.append(
            {
                "case": label,
                "n_segments": int(gpu.diagnostics.get("n_segments", 0)),
                "ref_zin_ohm": [float(ref.zin.real), float(ref.zin.imag)],
                "gpu_zin_ohm": [float(gpu.zin.real), float(gpu.zin.imag)],
                "rel_zin": float(rel_zin),
                "rel_currents": float(rel_cur),
                "solve_residual_rel": residual,
                "pass": passed,
            }
        )
    return results


def _run_one(
    backend_name: str,
    doc: AntennaDocument,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    backend = get_backend(backend_name)
    prob = SolveProblem(document=doc, freq_hz=FREQ_HZ, outputs=("zin", "currents"))
    opts = SolverOptions(backend=backend_name, extra=extra or {})
    t0 = time.perf_counter()
    sol = backend.solve(prob, opts)
    wall_s = time.perf_counter() - t0
    timings = sol.diagnostics.get("timings_s", {})
    gpu_info = sol.diagnostics.get("gpu", {})
    row: dict[str, Any] = {
        "backend": backend_name,
        "mode": (extra or {}).get("assembly", "cpu"),
        "zin_ohm": [float(sol.zin.real), float(sol.zin.imag)],
        "assemble_s": float(timings.get("assemble", 0.0)),
        "solve_s": float(timings.get("solve", 0.0)),
        "total_s": float(wall_s),
        "solve_residual_rel": float(sol.diagnostics.get("solve_residual_rel", 0.0)),
    }
    if gpu_info:
        row["h2d_bytes"] = int(gpu_info.get("transfer_bytes_h2d", 0))
        row["d2h_bytes"] = int(gpu_info.get("transfer_bytes_d2h", 0))
        row["vram_free_after"] = int(gpu_info.get("vram_free_bytes_after", 0))
        row["z_matrix_bytes"] = int(gpu_info.get("z_matrix_bytes", 0))
    return row


def _run_scaling(sizes: list[int], tile_rows: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    specs = [
        ("galerkin_pws", None),
        ("gpu_dense", {"assembly": "full"}),
        ("gpu_dense", {"assembly": "tiled", "tile_rows": int(tile_rows)}),
    ]
    for n in sizes:
        doc = _scaling_doc(n)
        actual_n = sum(w.seg for w in doc.antennas[0].wires)
        ref_total: float | None = None
        for bname, extra in specs:
            mode = (extra or {}).get("assembly", "cpu")
            # Keep CPU reference quick on very large N.
            if bname == "galerkin_pws" and actual_n > 2050:
                rows.append(
                    {
                        "n_segments": int(actual_n),
                        "backend": bname,
                        "mode": mode,
                        "skipped": "skipped CPU backend for N > 2050",
                    }
                )
                continue
            try:
                res = _run_one(bname, doc, extra=extra)
                res["n_segments"] = int(actual_n)
                if bname == "galerkin_pws":
                    ref_total = res["total_s"]
                if ref_total and ref_total > 0 and res["total_s"] > 0:
                    res["speedup_vs_ref"] = round(ref_total / res["total_s"], 3)
                rows.append(res)
            except (ModelGuardError, NotImplementedError) as exc:
                rows.append(
                    {
                        "n_segments": int(n),
                        "backend": bname,
                        "mode": mode,
                        "error": str(exc),
                    }
                )
    return rows


def _parse_sizes(raw: str) -> list[int]:
    out: list[int] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        val = int(tok)
        if val < 5:
            raise ValueError(f"size must be >= 5, got {val}")
        out.append(val)
    return out


def _print_markdown(report: dict[str, Any]) -> None:
    print(f"# AntFieldBench CUDA Report (v{report['version']})")
    print()
    print(f"- Platform: `{report['platform']}`")
    print(f"- Python: `{report['python']}`")
    st = report["cuda_status"]
    print(f"- CUDA available: `{st['available']}` ({st['device'] or st['reason']})")
    dev = report.get("device_report")
    if dev:
        print(
            f"- Device: `{dev.get('name', 'unknown')}` "
            f"(CC `{dev.get('capability', '?.?')}`, "
            f"CuPy `{dev.get('cupy_version', 'unknown')}`, "
            f"CUDA RT `{dev.get('cuda_runtime_version', '?')}`, "
            f"Driver `{dev.get('cuda_driver_version', '?')}`)"
        )
        total_b = dev.get("vram_total_bytes")
        free_b = dev.get("vram_free_bytes_at_entry")
        if total_b and free_b is not None:
            print(
                f"- VRAM: `{free_b / 1024**3:.2f} / {total_b / 1024**3:.2f} GiB free`"
            )
    parity = report.get("parity") or []
    if parity:
        print()
        print("## Parity vs `galerkin_pws` (`AFB-EFIE-PWS-3.0`, FP64)")
        print()
        print("| Case | N | rel |Zin| | rel |I| | Residual | Pass |")
        print("|---|---:|---:|---:|---:|:---:|")
        for p in parity:
            print(
                f"| `{p['case']}` | {p['n_segments']} | {p['rel_zin']:.3e} | "
                f"{p['rel_currents']:.3e} | {p['solve_residual_rel']:.3e} | "
                f"{'PASS' if p['pass'] else 'FAIL'} |"
            )
    bench = report.get("scaling") or []
    if bench:
        print()
        print("## N-Scaling Benchmark")
        print()
        print("| N | Backend | Mode | Assemble [s] | Solve [s] | Total [s] | Speedup | H2D / D2H |")
        print("|---:|---|---|---:|---:|---:|---:|---|")
        for r in bench:
            if "error" in r:
                print(
                    f"| {r['n_segments']} | `{r['backend']}` | `{r['mode']}` | "
                    f"ERR | — | — | — | {r['error'][:60]} |"
                )
            elif "skipped" in r:
                print(
                    f"| {r['n_segments']} | `{r['backend']}` | `{r['mode']}` | "
                    f"SKIP | — | — | — | {r['skipped']} |"
                )
            else:
                sp = f"{r['speedup_vs_ref']:.2f}x" if "speedup_vs_ref" in r else "—"
                if "h2d_bytes" in r:
                    xfer = (
                        f"{r['h2d_bytes'] / 1024:.1f} / "
                        f"{r['d2h_bytes'] / 1024:.1f} KiB"
                    )
                else:
                    xfer = "—"
                print(
                    f"| {r['n_segments']} | `{r['backend']}` | `{r['mode']}` | "
                    f"{r['assemble_s']:.4f} | {r['solve_s']:.4f} | {r['total_s']:.4f} | "
                    f"{sp} | {xfer} |"
                )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify NVIDIA CUDA support and benchmark AntFieldBench gpu_dense."
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="only inspect platform and CUDA status (always exits 0)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="run compact scaling ladder (45,201,501)",
    )
    parser.add_argument(
        "--sizes",
        default="45,201,501,1001,2001",
        help="comma-separated segment counts N (default: 45,201,501,1001,2001)",
    )
    parser.add_argument(
        "--tile-rows",
        type=int,
        default=512,
        help="row tile size for gpu_dense tiled mode (default: 512)",
    )
    parser.add_argument(
        "--out-json",
        default=None,
        help="optional path to write structured JSON report",
    )
    args = parser.parse_args(argv)

    st = cuda_status()
    xp = get_cupy()
    dev = device_report(xp) if xp is not None else None
    report: dict[str, Any] = {
        "version": __version__,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cuda_status": st,
        "device_report": dev,
        "parity": [],
        "scaling": [],
    }

    if args.check_only:
        _print_markdown(report)
        if args.out_json:
            dest = Path(args.out_json)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 0

    if not st["available"]:
        _print_markdown(report)
        print(
            "\nCUDA unavailable — skipping live parity and scaling runs.",
            file=sys.stderr,
        )
        if args.out_json:
            dest = Path(args.out_json)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 3

    sizes = [45, 201, 501] if args.quick else _parse_sizes(args.sizes)
    report["parity"] = _run_parity()
    report["scaling"] = _run_scaling(sizes, tile_rows=args.tile_rows)
    _print_markdown(report)

    if args.out_json:
        dest = Path(args.out_json)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if not all(p["pass"] for p in report["parity"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
