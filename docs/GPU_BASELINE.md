# AntFieldBench — GPU Baseline (M3, Strategy B)

Status: **code + gates landed M3; the full RTX 4090 acceptance runbook remains
open** — this repo is developed on macOS/arm64 (no CUDA). Everything that can
be verified without an NVIDIA device IS verified here (bitwise gates, below);
everything that needs the RTX 4090 ships as gated live tests that skip with a
named reason until a CUDA host runs them. A portable CUDA smoke result is
recorded separately below and does not waive the pinned checksum or parity
gates. No number in this document is fabricated; the measurement protocol is
a runbook.

## 1. What landed

`src/antfieldbench/solver/gpu_dense/` — Strategy B dense FP64 backend:

| Piece | What it does |
|---|---|
| `device.py` | lazy CuPy import + device report; **no silent CPU fallback** — a "GPU solve" that secretly ran on CPU would poison exactly the measurements this backend exists to make |
| `assembly.py` | GPU impedance assembly, **full** and **tiled** (row tiles, bounded workspace), explicit host→device transfer accounting |
| `backend.py` | `GpuDenseBackend` behind the canonical contract: VRAM preflight, cuBLAS/cuSOLVER path, the same frozen invariants as the CPU reference (residual gate 1e-6, Z-symmetry, junction KCL, load diagonals), diagnostics with `transfer_bytes_h2d/d2h`, timings and VRAM stats |

Frozen-formulation guarantee (the load-bearing part of M3): the GPU
path does NOT re-implement the kernel. The M1 frozen composition was
refactored into xp-parameterized block helpers (`free_z_block` /
`image_z_block` in `formulation/efie.py`, `xp=` on `kernels.psi_mat`);
`xp=numpy` full-row output is **bit-identical** to the pre-M3
implementation — pinned by the `FROZEN_Z_SHA256` raw-Z-byte checksum
gate (`tests/test_m3_gpu_dense.py`, hashes captured from the pre-refactor
code 2026-12-20). Tiled == full is likewise pinned byte-for-byte under
`xp=numpy`: tiling is a memory strategy, not a numerical change.

## 2. Verified on this machine (no GPU needed)

- 4 frozen-Z sha256 checksum gates (free / PEC image / real+pec /
  real+sommerfeld decks): refactor moved zero bytes;
- tiled vs full assembly bitwise identity (tile_rows = 1, 7, 13, 40 ×
  3 ground decks);
- transfer accounting counts the geometry payload exactly;
- honest refusals: no CUDA stack (names `cupy-cuda12x`, `rc 3`),
  fp32/tf32/mixed (names M4), outputs beyond zin/currents,
  `ground_impedance_mode: "sommerfeld"` (see §4);
- VRAM preflight refuses with explicit numbers before touching a device.

## 3. The RTX 4090 runbook (what "M3 done" requires on hardware)

Environment: `uv sync --extra gpu` (`cupy-cuda12x >= 13.0`), stock driver,
stock clocks.

- **Windows CUDA 12 runtime DLLs:** `cupy-cuda12x` wheels on Windows require
  either the NVIDIA CUDA Toolkit 12.x (`CUDA_PATH` set) or the PyPI runtime
  wheels installed into the same venv:
  `uv pip install nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 nvidia-cusolver-cu12 nvidia-cuda-nvrtc-cu12`.
- **Portable CUDA bundle:** on Windows run
  `.\packaging\build_windows_portable.ps1 -Mode both -BundleCuda`. The option
  installs `cuda-toolkit` 12.9.2.0 and its CUDA 12 runtime/math wheels into the
  ignored, build-only `.build/cuda12/` target (not the application venv), then
  freezes those DLLs and headers with a runtime loader hook. The resulting
  onefile/onedir bundles need an NVIDIA driver, but no host CUDA toolkit or
  `CUDA_PATH`; the ordinary CPU-only build and `[gpu]` extra are unchanged.
- **Portable smoke evidence (2026-12-24):** the actual
  `packaging/build_windows_portable.ps1 -BundleCuda -SkipTests` workflow
  completed for onefile and onedir in the isolated Windows clone. On an NVIDIA
  GeForce RTX 4090 (driver 13.5, CC 8.9; CuPy 14.3.0 / CUDA RT 12.9), both
  scripted artifacts completed `gpu_dense` with `CUDA_PATH` and `CUDA_HOME`
  pointing to a nonexistent host toolkit. The solve returned
  `Zin = +1.703090 -2218.806270j ohm`, residual `6.68e-15`, and zero
  Z-symmetry error. The onedir executable also opened its native GUI in
  interactive Windows session 1. The preserved scripted EXE/ZIP SHA-256 values
  are `44f088fc05fd2a563baad9daa4fdcd70eaf7a405bb753dee206db43153b41e81` and
  `ab989712667035095e096d9849ae76016352735c42b0af5fff60bcbac21c21f0`.
  This is a smoke result, not the full acceptance ladder.
- **CPU-only compatibility (2026-12-24):** the actual no-`-BundleCuda`
  onedir workflow completed. Its bundle audit found no CuPy/CUDA/NVIDIA
  package directories, CUDA `.libs` directories, or root-level CUDA DLLs;
  the default `solve` returned 0, while `gpu_dense` returned 3 with the
  documented no-CUDA refusal.
- **Open acceptance failures:** the Windows `tests/test_m3_gpu_dense.py` run
  was **25 passed, 3 failed**: frozen-Z keys 1–3 remain failing; their pinned
  hashes were not changed. The native
  `tests/test_windows_fullscreen.py::test_detached_fullscreen_controls_and_win_id_workaround`
  also fails in interactive session 1 (`inferno` instead of expected `plasma`);
  diagnostics did not establish a focus versus product cause, and no UI code
  was changed. The full verification script and full Windows suite were not
  completed.
- **Turnkey Windows verification script:** run
  `.\scripts\verify_win_cuda.ps1 -Quick` (or omit `-Quick` for the full
  `45,201,501,1001,2001` ladder). It checks `nvidia-smi`, verifies CuPy DLL
  loading, runs `tests/test_m3_gpu_dense.py`, runs packaging + offscreen GUI
  smoke tests, and saves `dist/cuda_report_win.json`.
- **Cross-platform benchmark script:** `python scripts/cuda_bench.py --check-only`
  inspects CUDA metadata on any host (exits `0` without a GPU); dropping
  `--check-only` on an NVIDIA host runs live FP64 parity and `full` vs `tiled`
  scaling benchmarks.

Manual checklist:

1. **Parity gates** — run the skip-cleared suite:
   `pytest tests/test_m3_gpu_dense.py` → CPU/GPU Zin parity rel < 1e-9,
   currents 1e-10, residual ≤ 1e-6, tiled-vs-full device parity
   (`test_live_*`). These gates are the M3 acceptance line in PLAN.md
   §7 ("CPU/GPU FP64 parity"); they must pass before ANY speed claim.
2. **Time/VRAM curves** — for the bench-card family and dipole ladders
   N = 45 … ~16k: `solve --backend gpu_dense --json` in both assembly
   modes; record `timings_s.assemble/solve`,
   `gpu.transfer_bytes_h2d/d2h`, `gpu.vram_*` into a curve (this is the
   "stock vs unlocked profile report" baseline: repeat with
   `nvidia-smi -lgc` locked clocks — AFB never depends on modified
   firmware, unlocked numbers are supplementary only).
3. **Tiled vs full crossover** — the tiled mode trades extra kernel
   launches for bounded workspace: the measured crossover (where tiled
   starts winning on wall time / where full exceeds VRAM) becomes the
   default-policy rule recorded back into this document as a frozen
   measurement.

Note: `device_report()` queries `xp.cuda.runtime.getDeviceProperties(dev.id)["name"]`
and `dev.compute_capability` (with fallback to unspaced `ComputeCapabilityMajor` /
`ComputeCapabilityMinor` attributes) for CuPy 13+ compatibility, and
`gpu_dense` synchronizes the default CUDA stream before recording
`timings_s.assemble` and `timings_s.solve`.

Until step 1–3 are executed on the device, this milestone reports
**"delivered code, measured nothing"** — PLAN.md §12.2: every
performance claim names its hardware, driver and clock state.

## 4. Honest envelope (M3 refusals)

- `ground_impedance_mode: "sommerfeld"` → CPU-only (the surface-integral
  remainder Q is scipy quadrature; GPU port is a post-M3 experiment —
  the Z-compose itself is device-compatible).
- fp32/TF32/bf16/mixed-precision → M4 (PLAN.md §4 C: Tensor Core +
  FP64 refinement experiments with the same parity discipline). CPU
  side landed: `mixed_dense` with the measured envelope
  (docs/MIXED_PRECISION.md); the GPU accumulation modes still await
  this hardware.
- matrix-free iterative (Strategy D) landed on CPU at M5
  (`--backend matrix_free`, docs/MATRIX_FREE.md); the GPU port path is
  M7 — the tiled operator consumes the SAME xp-parameterized frozen
  blocks this backend assembles, so device matvec is the mechanical
  step; the CPU iteration law (MATRIX_FREE §3) is the prediction the
  device run must confirm or refute before any throughput claim.
- outputs beyond `zin`/`currents`: field evaluation is backend-agnostic
  AFB code — run it on the `reference_dense` solution.
- No CuPy/CUDA: `NotImplementedError` rc 3 naming the `[gpu]` extra —
  never a hidden CPU fallback.
