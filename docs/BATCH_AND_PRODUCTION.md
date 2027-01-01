# EMFieldBench — Batch CLI & Production Engineering Guide

This guide explains how to run **EMFieldBench** headlessly in **batch mode**, automate multi-antenna sweeps and verification pipelines, scale across CPU cores or NVIDIA CUDA GPUs, and wire `.emfb.json` checks into CI/CD.

---

## 1. Headless Execution & Runtime Environment

EMFieldBench's modeling, discretization, EFIE/PWS/RWG solvers, far-field/near-field engines, sweeps, matching, optimization, and PDF reporting have **zero GUI dependencies** (`PySide6`, `pyvista`, and `vtk` live strictly in the `[gui]` extra). For servers, containers, SSH sessions, and CI runners:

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
# Optional: tune internal worker pool or toggle Rust native fallback
export EMFB_CPU_THREADS=0        # 0 = Auto (capped at 16 on Windows)
# export EMFB_NATIVE_RUST=0      # uncomment to force pure-Python NumPy fallback
```

> **Solver selection tip for batch runs:**
> - For **`N ≤ 300` segments** (dipoles, Yagis, verticals, loops): run multiple independent `--backend galerkin_pws` processes in parallel across CPU cores (`OMP_NUM_THREADS=1`, accelerated by Rust native kernels).
> - For **`N ≥ 300–4000` segments** or dense 3D surface meshes: use `--backend gpu_metal` on Apple Silicon or serialize jobs with `--backend gpu_dense` (NVIDIA CUDA FP64 / Mixed-IR) to maximize VRAM bandwidth.
> - For **20k–40k+ edge 3D RWG arrays**, **grounded PCB stackups**, or **3D dielectrics**: pass `--backend auto` (routes cleanly to `hmat`, `multilayer_25d_mom`, or `pmchwt_rwg`).

---

## 2. Shell Batch Pipelines

### 2.1 Single-Antenna End-to-End Pipeline

```bash
mkdir -p out/yagi5
uv run emfieldbench presets build yagi_5el_20m out/yagi5/model.emfb.json --force
uv run emfieldbench check out/yagi5/model.emfb.json
uv run emfieldbench solve out/yagi5/model.emfb.json --backend galerkin_pws --json > out/yagi5/solve.json
uv run emfieldbench sweep out/yagi5/model.emfb.json --backend galerkin_pws \
  --range 13.8e6 14.5e6 29 --out out/yagi5/sweep.csv
uv run emfieldbench farfield out/yagi5/model.emfb.json --backend galerkin_pws --out out/yagi5/pattern
uv run emfieldbench report out/yagi5/model.emfb.json --backend galerkin_pws \
  --out out/yagi5/report.pdf --figs out/yagi5/figs
```

Every `emfieldbench` command exits with a **non-zero exit code** (`2` on guard/input error, `3` on missing optional backend) if geometry violates segmentation bounds, ground clearance, or residual gates (`≤ 1e-6`).

### 2.2 Parallel Shell Sweep Across Presets or `.emfb.json` Files (`xargs -P`)

```bash
mkdir -p build/batch_out

printf "%s\n" dipole_20m yagi_5el_20m moxon_20m invv_20m surface_patch_2450 | \
  MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  xargs -P 4 -I {} bash -c '
    key="$1"
    proj="build/batch_out/${key}.emfb.json"
    uv run emfieldbench presets build "$key" "$proj" --force || exit 1
    uv run emfieldbench check "$proj" || exit 1
    uv run emfieldbench solve "$proj" --backend galerkin_pws --json \
      > "build/batch_out/${key}_solve.json" 2> "build/batch_out/${key}.err" || {
        # 3D surface presets automatically use rwg_surface
        uv run emfieldbench solve "$proj" --backend rwg_surface --json \
          > "build/batch_out/${key}_solve.json" 2>> "build/batch_out/${key}.err" || exit 1
      }
    echo "OK: $key"
  ' _ {}
```

---

## 3. High-Throughput Python `ProcessPoolExecutor` Orchestrator

For programmatic design-of-experiments (DOE) across hundreds of parameter sets, call EMFieldBench's headless Python API directly:

```python
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from emfieldbench.analysis.derived import swr_from_zin
from emfieldbench.model.builders import build_dipole
from emfieldbench.solver import get_backend
from emfieldbench.solver.protocol import SolveProblem, SolverOptions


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

Validate checked-in `.emfb.json` antenna models and benchmark cards automatically on every push:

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
      - run: uv run emfieldbench bench benchmarks/cards/*-v2.json
      - run: uv run emfieldbench hw-bench
      - run: uv run pytest -q
```

See [docs/CLI_REFERENCE.md](CLI_REFERENCE.md) for all 35 CLI subcommands and [docs/RELEASE.md](RELEASE.md) for full release rehearsal gates.
