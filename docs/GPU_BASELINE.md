# AntFieldBench — GPU Acceleration Baseline & Live Measurements (Metal + CUDA FP64)

Status: **Full-GPU 3D RWG assembly, fused PWS far-field, and 3D far-field
acceleration landed and live-measured on BOTH Apple Silicon M5 (Metal) and
NVIDIA GeForce RTX 4090 (CUDA FP64, Windows 11, CuPy 14.3.0 / CUDA 12.9,
2026-12-26).** All hermetic gates remain enforced on CPU-only hosts; live CUDA
gates execute on NVIDIA hosts (`37 passed, 3 skipped` on RTX 4090 across
`tests/test_gpu_acceleration.py` and `tests/test_m3_gpu_dense.py -k 'not frozen_z_checksum'`).
A portable CUDA smoke result and remaining open Windows x86-64 libm checksum
items are documented honestly below.

## 1. What landed

### A. NVIDIA CUDA FP64 (`src/antfieldbench/solver/gpu_dense/`)

Upgraded to full native IEEE FP64 (`double` / `double2`) CUDA C++ `RawKernel`s
for `AFB-EFIE-PWS-3.0` (wires), `AFB-EFIE-RWG-3D-1.0` (native 3D solid
surfaces), and dense 3D far-field grids (original M3 `assemble_impedance_device()`
and `FROZEN_Z_SHA256` gates remain intact):

| Piece | What it does |
|---|---|
| `device.py` | lazy CuPy import, `detect_nvidia_gpu()`, `find_host_cuda_12()`, `cuda_setup_diagnosis()`, `trigger_cuda_install()`, device report; **no silent CPU fallback** |
| `kernels.py` | compiled NVRTC FP64 CUDA C++ `RawKernel`s: `afb_cuda_pws_far_z2` (fused PWS far-field), `afb_cuda_rwg_far_and_near` + `afb_cuda_rwg_near_wilton` + `afb_cuda_rwg_accumulate_z` (full on-device 3D RWG assembly), and `afb_cuda_rwg_far_field_nvec` / `afb_cuda_wire_far_field_nvec` |
| `assembly.py` | `assemble_rwg_impedance_device` (zero `(M, M)` host round-trip — assembles far-field, exact FP64 Wilton `1/R` near-field, PEC image ground, sparse sheet loss, and symmetrization directly in VRAM), fused/tiled `assemble_pws_far_z2_device`, plus legacy `assemble_rwg_far_s0_device` & M3 `assemble_impedance_device` for hermetic `xp=numpy` gates |
| `backend.py` | `GpuDenseBackend` behind the canonical contract: VRAM preflight, full-GPU RWG + fused PWS assembly, cuSOLVER FP64 LU solve, on-device residual verification (`≤ 1e-6`), explicit `transfer_bytes_h2d/d2h`, timings, and VRAM stats |

### B. Apple Silicon Metal (`src/antfieldbench/solver/gpu_metal/`)

Unified-memory Objective-C/MSL compute bridge (`metal_bridge.py`, compiled once
via `clang` with IEEE strict `fastMathEnabled = NO`) + Apple Accelerate AMX:

- **End-to-end 3D RWG assembly (`metal_rwg_assemble_z`):** 3-kernel pipeline
  (`rwg_far_and_near` → `rwg_near_wilton` → `rwg_accumulate_z`) using
  centroid-shifted local coordinates, compact `near_slot` buffers (~4× less
  memory), direct 7-point Dunavant quadrature for well-separated source
  triangles (`r > 2.5 · diam_s`), cancellation-free `-2 sin²(kR/2)` smooth
  Green's evaluation, and safe `atan2` guards (`rel |ΔZin| ≤ 5.0e-5` across all
  18 3D surface presets).
- **Coalesced PWS far-field & GPU 3D far-field:** coalesced `pws_far_z2`,
  tuned mixed-IR crossover `_MIXED_MIN_DOFS = 512`, and `metal_rwg_far_field_nvec`
  / `metal_wire_far_field_nvec` (routed automatically from `fields/farfield.py`
  only for `gpu_metal` solutions).

## 1.5. Live Measured Benchmarks (2026-12-26)

All timings are **end-to-end wall time** (discretization + assembly + linear
solve, or full far-field / 11-point sweep) measured against verified CPU FP64
references after one kernel warmup.

### Apple M5 (10-Core Apple Silicon, 26 GB Unified Memory, macOS)

| Workload | 1T CPU | 10T CPU | Metal Full-GPU | Speedup vs 1T | Speedup vs 10T | Accuracy vs FP64 |
|---|---:|---:|---:|---:|---:|---:|
| `leo_ku_hex_aesa_19el` (`M=1,600` RWG) | 2.767 s | 0.694 s | **0.076 s** | **36.5×** | **9.2×** | `6.16e-06` |
| `ka_sotm_array_tapered` (`M=2,657` RWG) | 4.878 s | 1.355 s | **0.178 s** | **27.5×** | **7.6×** | `1.17e-06` |
| `spacecraft_leo_dra_37el` (`M=3,250` RWG) | 7.614 s | 2.206 s | **0.281 s** | **27.1×** | **7.8×** | `8.23e-06` |
| `reflectarray_5x5` (`N=272` wire) | 0.070 s | 0.043 s | **0.034 s** | **2.1×** | **1.3×** | `7.49e-08` |
| `1° 3D Far-Field` (37-el DRA, 65k dirs) | 1.608 s | 0.409 s | **0.037 s** | **43.6×** | **11.1×** | `ΔGmax = 0.0000 dB` |
| `11-pt RWG Sweep` (2×2 CP Array, `M=1,200`) | 16.087 s | 4.221 s | **0.412 s** | **39.0×** | **10.2×** | `1.05e-05` |

### NVIDIA GeForce RTX 4090 (24 GB VRAM, Stock Clocks, Windows 11 32-Thread CPU, CuPy 14.3.0 / CUDA 12.9)

| Workload | 1T CPU | 32T CPU | RTX 4090 FP64 | Speedup vs 1T | Speedup vs 32T | Accuracy vs FP64 | PCIe H2D / D2H |
|---|---:|---:|---:|---:|---:|---:|---:|
| `leo_ku_hex_aesa_19el` (`M=1,600` RWG) | 5.809 s | 1.974 s | **0.070 s** | **83.3×** | **28.3×** | `2.59e-14` | 266 KB / 25 KB |
| `ka_sotm_array_tapered` (`M=2,657` RWG) | 10.600 s | 3.771 s | **0.139 s** | **76.2×** | **27.1×** | `4.04e-14` | 446 KB / 42 KB |
| `spacecraft_leo_dra_37el` (`M=3,250` RWG) | 16.295 s | 5.931 s | **0.183 s** | **89.2×** | **32.5×** | `1.81e-14` | 539 KB / 51 KB |
| `reflectarray_5x5` (`N=272` wire) | 0.243 s | 0.163 s | **0.132 s** | **1.8×** | **1.2×** | `5.73e-15` | 1.6 MB / 4.6 MB |
| `1° 3D Far-Field` (37-el DRA, 65k dirs) | 4.962 s | 1.025 s | **0.089 s** | **55.9×** | **11.5×** | `3.02e-14` | — |
| `11-pt RWG Sweep` (2×2 CP Array, `M=1,200`) | — | 11.213 s | **0.344 s** | — | **32.6×** | `1.08e-13` | — |

*Note:* Small thin-wire problems (`N < 300`) are dominated by kernel launch
latency so multi-core CPU `galerkin_pws` remains competitive; 3D RWG surfaces,
sweeps, and 1° far-field grids scale massively on both Metal and CUDA. On
Windows hosts with > 24 logical threads, `core/parallel.py` caps CPU Auto
workers to `16` to stay below precompiled OpenBLAS 24-thread metadata limits.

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

Live parity gates (`tests/test_gpu_acceleration.py` + `tests/test_m3_gpu_dense.py`
`test_live_*`) and the 3D RWG / 1° far-field / 11-point sweep benchmarks above
were verified on the RTX 4090 (2026-12-26). Remaining M3/M11 open items: large-N
wire ladder (`N = 45 … 16k`) stock-vs-unlocked clock curve and `full` vs `tiled`
VRAM crossover table.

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
