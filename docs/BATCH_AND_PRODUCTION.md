# AntFieldBench — Batch CLI & Production Engineering Guide

This guide explains how to run **AntFieldBench** headlessly in **batch mode**, automate multi-antenna sweeps and verification pipelines, scale across CPU cores or NVIDIA CUDA GPUs, and wire `.afb.json` checks into CI/CD.

---

## 1. Headless Execution & Runtime Environment

AntFieldBench's modeling, discretization, EFIE/PWS/RWG solvers, far-field/near-field engines, sweeps, matching, optimization, and PDF reporting have **zero GUI dependencies** (`PySide6`, `pyvista`, and `vtk` live strictly in the `[gui]` extra). For servers, containers, SSH sessions, and CI runners:

```bash
# Install headless core only (numpy, scipy, matplotlib)
uv sync --group dev
# Or with NVIDIA CUDA FP64 acceleration on Windows / Linux:
uv sync --group dev --extra gpu

# Always force non-interactive Matplotlib backend in headless jobs
export MPLBACKEND=Agg

# Pin BLAS/OpenBLAS threads to 1 when fanning out across CPU workers
# (prevents thread oversubscription during parallel batch runs)
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
```

> **Solver selection tip for batch runs:**
> - For **`N ≤ 300` segments** (dipoles, Yagis, verticals, loops): run multiple independent `--backend galerkin_pws` processes in parallel across CPU cores (`OMP_NUM_THREADS=1`).
> - For **`N ≥ 300–4000` segments** or dense 3D surface meshes on an NVIDIA RTX host: serialize GPU jobs with `--backend gpu_dense` (full FP64 `AFB-EFIE-PWS-3.0` / `AFB-EFIE-RWG-3D-1.0`) to maximize VRAM bandwidth without GPU contention.

---

## 2. Shell Batch Pipelines

### 2.1 Single-Antenna End-to-End Pipeline

```bash
mkdir -p out/yagi5
uv run antfieldbench presets build yagi_5el_20m out/yagi5/model.afb.json --force
uv run antfieldbench check out/yagi5/model.afb.json
uv run antfieldbench solve out/yagi5/model.afb.json --backend galerkin_pws --json > out/yagi5/solve.json
uv run antfieldbench sweep out/yagi5/model.afb.json --backend galerkin_pws \
  --range 13.8e6 14.5e6 29 --out out/yagi5/sweep.csv
uv run antfieldbench farfield out/yagi5/model.afb.json --backend galerkin_pws --out out/yagi5/pattern
uv run antfieldbench report out/yagi5/model.afb.json --backend galerkin_pws \
  --out out/yagi5/report.pdf --figs out/yagi5/figs
```

Every `antfieldbench` command exits with a **non-zero exit code** (`2` on guard/input error, `3` on missing optional backend) if geometry violates segmentation bounds, ground clearance, or residual gates (`≤ 1e-6`).

### 2.2 Parallel Shell Sweep Across Presets or `.afb.json` Files (`xargs -P`)

```bash
mkdir -p build/batch_out

printf "%s\n" dipole_20m yagi_5el_20m moxon_20m invv_20m surface_patch_2450 | \
  MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  xargs -P 4 -I {} bash -c '
    key="$1"
    proj="build/batch_out/${key}.afb.json"
    uv run antfieldbench presets build "$key" "$proj" --force || exit 1
    uv run antfieldbench check "$proj" || exit 1
    uv run antfieldbench solve "$proj" --backend galerkin_pws --json \
      > "build/batch_out/${key}_solve.json" 2> "build/batch_out/${key}.err" || {
        # 3D surface presets automatically use rwg_surface
        uv run antfieldbench solve "$proj" --backend rwg_surface --json \
          > "build/batch_out/${key}_solve.json" 2>> "build/batch_out/${key}.err" || exit 1
      }
    echo "OK: $key"
  ' _ {}
```

---

## 3. High-Throughput Python `ProcessPoolExecutor` Orchestrator

For programmatic design-of-experiments (DOE) across hundreds of parameter sets, call AntFieldBench's headless Python API directly:

```python
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from antfieldbench.analysis.derived import swr_from_zin
from antfieldbench.model.builders import build_dipole
from antfieldbench.solver import get_backend
from antfieldbench.solver.protocol import SolveProblem, SolverOptions


def _eval_half_length(half_len_m: float) -> dict:
    doc = build_dipole(freq_hz=14.15e6, half_len_m=half_len_m, seg=41)
    sol = get_backend("galerkin_pws").solve(
        SolveProblem(document=doc, freq_hz=14.15e6, outputs=("zin", "currents")),
        SolverOptions(backend="galerkin_pws"),
    )
    return {
        "half_len_m": half_len_m,
        "r_ohm": round(sol.zin.real, 4),
        "x_ohm": round(sol.zin.imag, 4),
        "swr": round(swr_from_zin(sol.zin, 50.0), 4),
        "residual": sol.diagnostics["solve_residual_rel"],
    }


if __name__ == "__main__":
    grid = [4.80 + 0.02 * k for k in range(21)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(_eval_half_length, grid))
    Path("dipole_doe.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
```

---

## 4. NVIDIA CUDA Batch Runs & Benchmarking

On Windows/Linux hosts with an NVIDIA GPU + `[gpu]` extra (or `-HostCuda`/`-BundleCuda` portable build):

```bash
# Inspect CUDA status (exits 0 even without GPU)
uv run python scripts/cuda_bench.py --check-only

# Run live FP64 parity vs galerkin_pws + N-scaling benchmark
uv run python scripts/cuda_bench.py --sizes 45,201,501,1001,2001 --out-json dist/cuda_report.json
```

For large array batch jobs (`N ≥ 500`), run a single worker per GPU with `--backend gpu_dense` (avoid spawning multiple processes onto the same GPU simultaneously so cuSOLVER workspace VRAM is not fragmented).

---

## 5. CI/CD Quality Gates (GitHub Actions Example)

Validate checked-in `.afb.json` antenna models and benchmark cards automatically on every push:

```yaml
name: Antenna Verification
on: [push, pull_request]
jobs:
  verify:
    runs-on: ubuntu-latest
    env:
      MPLBACKEND: Agg
      QT_QPA_PLATFORM: offscreen
      OMP_NUM_THREADS: "1"
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5
      - run: uv sync --group dev
      - run: uv run ruff check src tests scripts
      - run: uv run antfieldbench bench benchmarks/cards/*-v2.json
      - run: uv run pytest -q
```

See [docs/CLI_REFERENCE.md](CLI_REFERENCE.md) for all 18 CLI subcommands and [docs/RELEASE.md](RELEASE.md) for full release rehearsal gates.
