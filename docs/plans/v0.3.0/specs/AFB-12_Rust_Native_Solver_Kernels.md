# AFB-12 — Rust Native Solver Kernels (`antfieldbench_native`)

> **Track:** `v0.3.0` · **Status:** ✅ Complete (Stages 1–5 verified, ABI v2)
> **Architecture:** Zero-dependency `std` Rust `cdylib` (`native/antfieldbench_native/`) loaded via zero-copy `ctypes` bridge (`src/antfieldbench/core/native_rust.py`) with 100% automatic pure-Python NumPy fallback.

---

## 1. Motivation & Measured Bottlenecks

Live CPU profiling on 10-core Apple Silicon (`2026-12-26`) shows where solver wall time actually goes:

| Workload | Assembly | Linear Solve | Total (Python/NumPy) | Rust Target |
|---|---:|---:|---:|---|
| `reflectarray_5x5` (`galerkin_pws`, $N=310$) | **41.4 ms (90%)** | 1.0 ms (2%) | 45.8 ms | **~4–8 ms** (5–10×) |
| `leo_ku_hex_aesa_19el` (`rwg_surface`, $M=1{,}600$) | **666 ms (92%)** | 46.5 ms (6%) | 723 ms | **~130–200 ms** (4–6×) |
| `ka_sotm_array_tapered` (`rwg_surface`, $M=2{,}657$) | **1,165 ms (87%)** | 162 ms (12%) | 1,336 ms | **~320–420 ms** (3–4×) |
| `reflectarray_5x5` (`hmat`, $N=310$) | 87 ms (build) | 59 ms (GMRES) | 229 ms | **~10–25 ms** (10–20×) |
| `reflectarray_5x5` (`matrix_free`, $N=310$) | 38 ms (precond) | **2,021 ms (96%)** | 2,112 ms | **~80–150 ms** (15–25×) |

**Design Principle (Honest Acceleration):**
- **Accelerate in Rust:** CPU matrix assembly (`rwg`, `pws`, `sommerfeld`), CPU 3D far-field / near-field radiation integrals, and large-$N$ H-Matrix/ACA & matrix-free operators (unlocking 20k–100k+ DOFs beyond the dense RAM cap).
- **Keep in native BLAS/LAPACK & GPU:** Dense LU (`np.linalg.solve` via Apple Accelerate AMX / OpenBLAS / MKL / cuSOLVER) and existing Metal/CUDA GPU kernels (`gpu_metal`, `gpu_dense`) stay untouched.

---

## 2. ABI & Build Architecture (`cdylib` + `ctypes`)

Using a pure-`std` Rust `cdylib` crate (`native/antfieldbench_native/`) instead of CPython-ABI-coupled C extensions gives:
1. **Zero external crate dependencies** — compiles 100% offline in ~1.5 s via `cargo build --release`, using `std::thread::scope` + lock-free `AtomicUsize` dynamic work stealing and Gauss AGM `ellipk(m)` (`~1e-16` accuracy).
2. **Zero CPython ABI lock-in** — one `.dylib` / `.dll` / `.so` works across Python 3.12+, venvs, and PyInstaller portable bundles.
3. **Zero-copy NumPy interop & GIL release** — `ctypes.CDLL` automatically releases the GIL while Rust reads/writes contiguous `float64` / `complex128` buffers directly.
4. **Honest controls & deterministic fallback:**
   - Honors `AFB_CPU_THREADS` / Settings **CPU Parallel Threads** (`resolved_cpu_workers()`).
   - `AFB_NATIVE_RUST=0` (or `set_native_rust_enabled(False)`) forces pure-Python NumPy for A/B parity & benchmarks.
   - Missing binary falls back transparently to pure-Python NumPy (zero errors, zero behavior drift).
   - Pure headless boundary: `src/antfieldbench/core/native_rust.py` has zero Qt/VTK imports.

---

## 3. Phased Implementation Plan

### Stage 1 (`afb12-1`) — Crate Scaffold, Build Helper & Python Bridge
- Create `native/antfieldbench_native/` (`Cargo.toml`, `src/lib.rs`, `src/pool.rs`, `src/rwg.rs`, `src/pws.rs`, `src/farfield.rs`) with `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`.
- Create `src/antfieldbench/core/native_rust.py`: ABI version check (`afb_native_abi_version`), discovery across `src/antfieldbench/_native/` and `native/antfieldbench_native/target/release/`, runtime toggle (`AFB_NATIVE_RUST`), status telemetry (`native_rust_status()`), and zero-copy NumPy wrappers.
- Create `scripts/build_native_rust.py` to compile and install the platform library into `src/antfieldbench/_native/` (ignored from git or bundled during packaging).

### Stage 2 (`afb12-2`) — Rust 3D RWG CPU Assembly Kernel (`src/rwg.rs`)
- Fused multi-threaded FP64 `afb_rwg_assemble_z`:
  - Computes far-field centroid moments + near-pair 7-point Dunavant quadrature + exact Wilton (1984) analytic `1/R` scalar & vector triangle integrals in thread-local L2 buffers (`O(T)` scratch instead of `O(T²)` — eliminates ~2 GB of temporary `(T, T, 3)` RAM!).
  - Scatters incident edge contributions directly into `(M, M)` complex128 `Z` with exact IEEE-754 commutative determinism (`t_plus` + `t_minus`, independent of thread scheduling).
  - Supports free space, PEC/real ground image reflection (`ground_mode in ("perfect", "real")`), half-RWG grounded edges (`t_minus == -1`), and exact sparse metallic sheet loss (`Z_s`).
- Hook into `formulation/rwg.py:assemble_rwg_impedance` when `far_s0_fn is None` and native Rust is active.

### Stage 3 (`afb12-3`) — Rust PWS Wire Assembly & 3D Far-Field Kernels (`src/pws.rs`, `src/farfield.rs`)
- `afb_pws_segment_blocks`: fused 2×2 far-field GL + 8×8 near-pair GL + closed-form `analytic_inner_static` + exact coaxial cylindrical `ellipk` (Gauss AGM) & split-interval smooth remainder, parallelized over observation rows `0..N` with zero `(N, N)` scratch arrays.
- `afb_far_field_nvec`: fused SIMD + multi-threaded CPU radiation integral `N(r̂) = Σ_t exp(j k r̂·r_t) M_t` for both 3D RWG surfaces and wire segments (wired into `rwg_far_field` and `fields/farfield.py` when no GPU `nvec_fn` is passed).

### Stage 4 (`afb12-4`) — Rust Sommerfeld Real-Ground, Radiation Power & H-Matrix/ACA Engine (ABI v2) ✅
- **`src/sommerfeld.rs` (`afb_sommerfeld_assemble_q`):** Fused multi-threaded FP64 4×4 bivariate cubic Lagrange interpolation + NEC-2 azimuth remainder projection + `(q × q)` basis contraction for `assemble_sommerfeld_remainder`, `_galerkin`, and `_pws` (returns `rc = 1` if any `r1 > r1_max` so Python's large-`R1` asymptotic continuation runs seamlessly).
- **`src/radiation.rs` (`afb_wire_radiation_power_sum`):** Fused multi-threaded FP64 400×720 (`288,000` directions) radiation power integral accumulating `Σ w |N_perp|²` in stack registers with zero 14 MB output allocation; wired into `formulation/radiation.py` alongside `rust_wire_far_field_nvec` for `radiation_power_real_ground`.
- **`src/pws.rs` (`afb_pws_rect_blocks`) & parallel `PwsHierarchicalOperator`:** Rectangular `(2M, 2S)` PWS block kernel accelerating `matrix_free`, `PwsBandPreconditioner`, and `hmat`, paired with parallel `(bi, bj)` block construction and nested-worker thread-budget guarding (`_rust_threads()`).
- **`src/rwg.rs` (`afb_rwg_eval_block`) & `RwgHierarchicalOperator` (`solver/hmat/rwg_operator.py`):** Triangle-grouped, exact-symmetrized arbitrary `(nr, nc)` 3D RWG sub-block evaluator (zero full `(M, M)` or `(T, T)` allocations) driving weak-ACA compression for large-$M$ 3D surfaces.

### Stage 5 (`afb12-5`) — Verification Pyramid, Parity Gates & Packaging ✅
- `tests/test_native_rust.py` (**19 tests**):
  - FP64 parity `< 1e-12` vs pure-Python (`AFB_NATIVE_RUST=0`) across wire PWS (`dipole_20m`, `yagi_5el_20m`, `four_square_20m`, `reflectarray_5x5`), 3D RWG surfaces (free, PEC image, sheet loss, 19-el AESA), 3D far-field & 400×720 `radiation_power` / `radiation_power_real_ground`, Sommerfeld pulse/galerkin/PWS + `r1 > r1_max` asymptotic fallback, `hmat` / `matrix_free`, and `RwgHierarchicalOperator` sub-block exact parity + ACA compression.
  - Thread-count determinism (`1T == NT` to `< 1e-14`), graceful fallback when disabled/absent, and headless purity check (`0` violations).
- Packaging hooks in `packaging/antfieldbench_{macos,win_portable,linux}.spec` (with `lipo` arch validation on macOS) and optional `scripts/build_native_rust.py` invocation in `packaging/build_{macos_dmg.sh,linux.sh,windows_portable.ps1}`.

---

## 4. Measured Live Speedups (Apple Silicon 10-Core, 2026-12-26)

| Workload | Backend / Kernel | 1T Python | 10T Python | 10T Rust | Speedup vs 1T | Speedup vs 10T | FP64 Parity (`rel` / `ΔG`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `four_square_20m` | `galerkin_pws` | 7.3 ms | 6.4 ms | **1.3 ms** | **5.6×** | **5.01×** | `1.13e-13` |
| `yagi_10el_70cm` | `galerkin_pws` | 20.5 ms | 21.9 ms | **4.5 ms** | **4.5×** | **4.82×** | `6.35e-14` |
| `reflectarray_5x5` ($N=310$) | `galerkin_pws` | 71.3 ms | 43.9 ms | **16.2 ms** | **4.4×** | **2.72×** | `5.78e-15` |
| `surface_patch_2450` | `rwg_surface` | 417.4 ms | 114.9 ms | **22.3 ms** | **18.8×** | **5.16×** | `3.01e-14` |
| `leo_ku_hex_aesa_19el` ($M=1{,}600$) | `rwg_surface` | 2,809 ms | 707.5 ms | **178.1 ms** | **15.8×** | **3.97×** | `3.09e-14` |
| `ka_sotm_array_tapered` ($M=2{,}657$) | `rwg_surface` | 4,955 ms | 1,394 ms | **394.2 ms** | **12.6×** | **3.54×** | `4.76e-15` |
| `spacecraft_leo_dra_37el` ($M=3{,}250$) | `rwg_surface` | 7,789 ms | 2,200 ms | **652.8 ms** | **11.9×** | **3.37×** | `1.26e-14` |
| `1° 3D Surface FF` (65k dirs, 37-el DRA) | `rwg_surface` | — | 388.5 ms | **174.2 ms** | — | **2.23×** | `3.55e-15 dB` |
| `Wire radiation_power` (288k dirs, 5×5 RA) | `radiation.py` | — | 212.8 ms | **110.2 ms** | — | **1.93×** | `4.31e-16` |
| `1° 3D Wire FF` (65k+288k dirs, 5×5 RA) | `galerkin_pws` | — | 261.8 ms | **147.7 ms** | — | **1.77×** | `7.11e-15 dB` |
| `Sommerfeld Q` (`yagi_5el_20m`, $N=95$) | `sommerfeld.py` | 362.5 ms | 362.5 ms | **5.3 ms** | **68.7×** | **68.7×** | `1.25e-16` |
| `Sommerfeld Q` (`reflectarray_5x5`, $N=272$) | `sommerfeld.py` | 2,744 ms | 2,744 ms | **41.6 ms** | **66.0×** | **66.0×** | `1.22e-16` |
| `reflectarray_5x5` ($N=310$) | `hmat` | — | 234.5 ms | **37.1 ms** | — | **6.33×** | `3.25e-15` |
| `reflectarray_5x5` ($N=310$) | `matrix_free` | — | 2,192 ms | **118.0 ms** | — | **18.59×** | `4.49e-15` |
| `ka_sotm_array_tapered` ($M=2{,}657$) | `RwgHierarchicalOperator` | — | — | `1.69×` RAM comp (`588/1024` far, `r̄=12.1`) | — | sub-block `< 1e-12` | `mv_err=6.86e-3` |

### Cross-Platform Windows 11 Desktop Verification (`VAULT`, 32T CPU [16T Auto] + RTX 4090, `2026-12-27`)

Compiled cleanly via MSVC (`antfieldbench_native.dll`, `251.0 KiB`, `3.06 s`), `19/19` passed in `tests/test_native_rust.py`, reproducible via `scripts/bench_mac_desktop.py`:

| Workload | 1T Python | 16T Python | 16T Rust | RTX 4090 FP64 | Rust vs 1T / 16T | Rust FP64 Parity |
|---|---:|---:|---:|---:|---:|---:|
| `leo_ku_hex_aesa_19el` ($M=1{,}600$) | 5.727 s | 2.167 s | **0.253 s** | **0.072 s** | **22.6× / 8.6×** | `3.33e-14` |
| `ka_sotm_array_tapered` ($M=2{,}657$) | 10.376 s | 3.540 s | **0.529 s** | **0.128 s** | **19.6× / 6.7×** | `2.11e-14` |
| `spacecraft_leo_dra_37el` ($M=3{,}250$) | 16.003 s | 5.712 s | **0.797 s** | **0.184 s** | **20.1× / 7.2×** | `4.92e-15` |
| `reflectarray_5x5` ($N=272$ wire) | 0.242 s | 0.168 s | **0.110 s** | 0.150 s | **2.2× / 1.5×** | `3.36e-15` |
| `1° 3D Far-Field` (37-el DRA, 65k dirs) | 4.879 s | 1.042 s | **0.226 s** | **0.073 s** | **21.6× / 4.6×** | `2.06e-15` |
| `11-pt RWG Sweep` (2×2 CP Array, $M=1{,}200$) | 31.483 s | 10.191 s | **1.538 s** | **0.356 s** | **20.5× / 6.6×** | `4.41e-14` |
| `Sommerfeld Q` (`reflectarray_5x5`, $N=272$) | 5.598 s | 5.598 s | **0.035 s** | — | **161.5×** | `1.25e-16` |
| `hmat` ACA (`reflectarray_5x5`, $N=272$) | — | 0.564 s | **0.147 s** | — | **3.8×** (vs 16T) | `6.09e-15` |
| `matrix_free` GMRES (`reflectarray_5x5`) | — | 5.705 s | **0.250 s** | — | **22.8×** (vs 16T) | `4.77e-15` |
| `1° 3D Wire FF` (65k+288k, 5×5 RA) | — | 1.060 s | **0.130 s** | — | **8.2×** (vs 16T) | `ΔG = 1.78e-15 dB` |

