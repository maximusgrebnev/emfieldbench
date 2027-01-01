# EMFieldBench — GPU Acceleration Baseline & Live Measurements (Metal + CUDA FP64)

Status: **Full-GPU 3D RWG assembly, fused PWS far-field, and 3D far-field
acceleration landed and live-measured on BOTH Apple Silicon M5 (Metal) and
NVIDIA GeForce RTX 4090 (CUDA FP64, Windows 11, CuPy 14.3.0 / CUDA 12.9,
2026-12-26).** All hermetic gates remain enforced on CPU-only hosts; live CUDA
gates execute on NVIDIA hosts (`37 passed, 3 skipped` on RTX 4090 across
`tests/test_gpu_acceleration.py` and `tests/test_m3_gpu_dense.py -k 'not frozen_z_checksum'`).
A portable CUDA smoke result and remaining open Windows x86-64 libm checksum
items are documented honestly below.

## 1. What landed

### A. NVIDIA CUDA FP64 (`src/emfieldbench/solver/gpu_dense/`)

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

### B. Apple Silicon Metal (`src/emfieldbench/solver/gpu_metal/`)

Unified-memory Objective-C/MSL compute bridge (`metal_bridge.py`, compiled once
via `clang` with IEEE strict `fastMathEnabled = NO`) + Apple Accelerate AMX:

- **End-to-end 3D RWG assembly (`metal_rwg_assemble_z`):** 3-kernel pipeline
  (`rwg_far_and_near` → `rwg_near_wilton` → `rwg_accumulate_z`) using
  centroid-shifted local coordinates, compact `near_slot` buffers (~4× less
  memory), direct 7-point Dunavant quadrature for well-separated source
  triangles (`r > 2.5 · diam_s`), cancellation-free `-2 sin²(kR/2)` smooth
  Green's evaluation, and safe `atan2` guards (`rel |ΔZin| ≤ 5.0e-5` across all
  18 metallic 3D surface presets at the 2026-12-26 audit; `v0.3.0` ships 25 3D
  templates including dielectric/PCB models).
- **Coalesced PWS far-field & GPU 3D far-field:** coalesced `pws_far_z2`,
  tuned mixed-IR crossover `_MIXED_MIN_DOFS = 512`, and `metal_rwg_far_field_nvec`
  / `metal_wire_far_field_nvec` (routed automatically from `fields/farfield.py`
  only for `gpu_metal` solutions).

## 1.5. Live Measured Benchmarks (2026-12-27 — `scripts/bench_mac_desktop.py`)

All timings are **end-to-end wall time** (discretization + assembly + linear
solve, or full far-field / 11-point sweep) measured against verified CPU FP64
references after one kernel warmup. Both hosts ran `AFB-12` Rust native ABI v2
during the 2026-12-27 run (`v0.3.0` ships ABI v3 adding 3D RWG H-Matrix &
hybrid PWS near-pair overwrite — see §5 below).

### Apple M5 (10-Core Apple Silicon, 26 GB Unified Memory, macOS `arm64`)

| Workload | 1T Python | 10T Python | 10T Rust (`AFB-12`) | Metal Full-GPU | Rust vs 1T / 10T | Metal vs 1T / 10T | Rust / Metal Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| `leo_ku_hex_aesa_19el` (`M=1,600` RWG) | 2.708 s | 0.692 s | **0.177 s** | **0.075 s** | **15.3× / 3.9×** | **36.3× / 9.3×** | `3.09e-14` / `6.16e-06` |
| `ka_sotm_array_tapered` (`M=2,657` RWG) | 4.845 s | 1.377 s | **0.391 s** | **0.183 s** | **12.4× / 3.5×** | **26.4× / 7.5×** | `4.76e-15` / `1.17e-06` |
| `spacecraft_leo_dra_37el` (`M=3,250` RWG) | 7.612 s | 2.189 s | **0.625 s** | **0.274 s** | **12.2× / 3.5×** | **27.8× / 8.0×** | `1.26e-14` / `8.23e-06` |
| `reflectarray_5x5` (`N=272` wire) | 0.087 s | 0.043 s | **0.016 s** | 0.034 s | **5.4× / 2.6×** | **2.6× / 1.3×** | `5.78e-15` / `7.49e-08` |
| `1° 3D Far-Field` (37-el DRA, 65k dirs) | 1.558 s | 0.384 s | **0.175 s** | **0.032 s** | **8.9× / 2.2×** | **48.0× / 11.8×** | `2.80e-15` / `8.07e-06` |
| `11-pt RWG Sweep` (2×2 CP Array, `M=1,200`) | 15.380 s | 3.826 s | **0.991 s** | **0.383 s** | **15.5× / 3.9×** | **40.1× / 10.0×** | `2.28e-14` / `1.05e-05` |
| `Sommerfeld Q` (`reflectarray_5x5`, `N=272`) | 2.640 s | 2.640 s | **0.038 s** | — | **70.1×** | — | `1.22e-16` |
| `hmat` ACA (`reflectarray_5x5`, `N=272`) | — | 0.216 s | **0.034 s** | — | **6.4×** (vs 10T) | — | `3.25e-15` |
| `matrix_free` GMRES (`reflectarray_5x5`) | — | 2.195 s | **0.116 s** | — | **19.0×** (vs 10T) | — | `4.49e-15` |
| `1° 3D Wire FF` (65k+288k, 5×5 RA) | — | 0.281 s | **0.140 s** | — | **2.0×** (vs 10T) | — | `ΔG = 7.11e-15 dB` |

### Windows 11 Desktop (32-Thread CPU [16T Auto] + NVIDIA GeForce RTX 4090 24 GB, CuPy 14.3.0 / CUDA 12.9)

| Workload | 1T Python | 16T Python | 16T Rust (`AFB-12`) | RTX 4090 FP64 | Rust vs 1T / 16T | RTX 4090 vs 1T / 16T | Rust / CUDA Accuracy | PCIe H2D / D2H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `leo_ku_hex_aesa_19el` (`M=1,600` RWG) | 5.727 s | 2.167 s | **0.253 s** | **0.072 s** | **22.6× / 8.6×** | **79.5× / 30.1×** | `3.33e-14` / `2.59e-14` | 266 KB / 25 KB |
| `ka_sotm_array_tapered` (`M=2,657` RWG) | 10.376 s | 3.540 s | **0.529 s** | **0.128 s** | **19.6× / 6.7×** | **81.1× / 27.7×** | `2.11e-14` / `4.04e-14` | 446 KB / 42 KB |
| `spacecraft_leo_dra_37el` (`M=3,250` RWG) | 16.003 s | 5.712 s | **0.797 s** | **0.184 s** | **20.1× / 7.2×** | **87.0× / 31.0×** | `4.92e-15` / `1.81e-14` | 539 KB / 51 KB |
| `reflectarray_5x5` (`N=272` wire) | 0.242 s | 0.168 s | **0.110 s** | 0.150 s | **2.2× / 1.5×** | **1.6× / 1.1×** | `3.36e-15` / `5.73e-15` | 1.6 MB / 4.6 MB |
| `1° 3D Far-Field` (37-el DRA, 65k dirs) | 4.879 s | 1.042 s | **0.226 s** | **0.073 s** | **21.6× / 4.6×** | **66.8× / 14.3×** | `2.06e-15` / `3.02e-14` | — |
| `11-pt RWG Sweep` (2×2 CP Array, `M=1,200`) | 31.483 s | 10.191 s | **1.538 s** | **0.356 s** | **20.5× / 6.6×** | **88.4× / 28.6×** | `4.41e-14` / `1.08e-13` | — |
| `Sommerfeld Q` (`reflectarray_5x5`, `N=272`) | 5.598 s | 5.598 s | **0.035 s** | — | **161.5×** | — | `1.25e-16` | — |
| `hmat` ACA (`reflectarray_5x5`, `N=272`) | — | 0.564 s | **0.147 s** | — | **3.8×** (vs 16T) | — | `6.09e-15` | — |
| `matrix_free` GMRES (`reflectarray_5x5`) | — | 5.705 s | **0.250 s** | — | **22.8×** (vs 16T) | — | `4.77e-15` | — |
| `1° 3D Wire FF` (65k+288k, 5×5 RA) | — | 1.060 s | **0.130 s** | — | **8.2×** (vs 16T) | — | `ΔG = 1.78e-15 dB` | — |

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
- fp32/TF32/bf16/mixed-precision → CPU `mixed_dense` landed at M4
  (`docs/MIXED_PRECISION.md`), and CUDA `complex64` LU + `FP64` iterative
  refinement (`solve_device_mixed_ir`, $M \ge 2{,}048$) landed in `AFB-13`
  (see §5 below); TF32/BF16 Tensor Core matmul accumulation modes remain open.
- matrix-free iterative (Strategy D) landed on CPU at M5
  (`--backend matrix_free`, docs/MATRIX_FREE.md; Rust accelerated `19×–23×` in
  `AFB-12`, §1.5); device matvec remains an optional future port.
- outputs beyond `zin`/`currents`: 2D/3D far-field evaluation is accelerated
  directly on Metal (`metal_rwg_far_field_nvec` / `metal_wire_far_field_nvec`)
  and CUDA (`fields/farfield.py`, §1.5), with backend-agnostic CPU fallback.
- No CuPy/CUDA: `NotImplementedError` rc 3 naming the `[gpu]` extra —
  never a hidden CPU fallback.

## 5. `AFB-13` GPU Mixed-Precision IR, Sweep Mesh Caching & Hybrid Wire Path (2026-12-31)

- **CUDA Mixed-Precision Iterative Refinement (`solve_device_mixed_ir` in `solver/gpu_dense/backend.py`):**
  For $M \ge 2{,}048$ (configurable via `options.extra["solve_precision"]` in
  `{"auto", "mixed_ir", "fp64"}`), `gpu_dense` factors an on-device `complex64`
  copy (`cupyx.scipy.linalg.lu_factor` / cuSOLVER `cgetrf`) and executes up to
  5 scaled `FP64` residual refinement steps against the on-device `FP64` matrix,
  automatically falling back to pure `FP64` LU if VRAM is tight (`< 12 M^2`
  bytes free) or if the `FP64` residual exceeds `1e-11`. Hermetic parity on
  `leo_ku_hex_aesa_19el` (`M = 1,600`): **`2` IR steps, `rel_err = 2.89e-14`**
  vs pure FP64 (`< 1e-12` gate).
- **Sweep Mesh/Basis Caching (`analysis/sweep.py`, `analysis/multiport.py`, `fields/farfield.py`):**
  Multi-frequency 3D RWG sweeps (`sweep_frequencies` and `sweep_s_params`) now
  build `(verts, tris, edges, feeds, meta)` **once** per sweep and thread it via
  `prebuilt_surface_mesh` / `surface_mesh` across `rwg_surface`, `gpu_metal`,
  `gpu_dense`, `hmat`, and `compute_surface_far_field`, verified at **`0.000e+00`**
  delta against uncached point-by-point solves.
- **Hybrid GPU + Rust Thin-Wire Near-Pairs (`emfb_pws_near_pairs_overwrite`, ABI v3):**
  When `gpu_metal` or `gpu_dense` evaluates far-field PWS blocks on GPU, the
  8×8 exact cylindrical-surface near pairs in `formulation/pws.py` are now
  overwritten in-place by multi-threaded FP64 Rust instead of the Python loop.
  Live Apple M5 measurement on `reflectarray_5x5` (`N = 272`): `gpu_metal`
  dropped from **`36.2 ms` → `16.9 ms` (`2.14×` faster**, matching 10-core Rust
  CPU `16.2 ms`, with `3.63e-15` FP64 near-pair parity).
