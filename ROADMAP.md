# EMFieldBench — Living Roadmap

> A crisp, scannable view of what has shipped and what is in flight.
> This is a living document: items move from **Next / Active** to
> **Shipped / Verified** only with the same evidence discipline as
> PLAN.md §6 (verification pyramid) — no unverified claims.
> Governing plan: [PLAN.md](PLAN.md) · History: [CHANGELOG.md](CHANGELOG.md)

---

## ✅ Shipped / Verified

### Solver core & portfolio (M0–M7)

- **M0–M2** — Project foundation, frozen EFIE formulation
  (`AFB-EFIE-PULSE-1.0`), dense CPU FP64 reference solver, field engine,
  frequency sweeps, tapered wire segmentation, signed pulse offsets + four load kinds,
  real-ground (Fresnel) and Sommerfeld compose ground (NEC-2 gn-2 semantics),
  external **nec2c** adapter (subprocess-only, user-installed).
- **M3–M5** — GPU baselines and scalable strategies: `gpu_dense`
  (CUDA FP64, honest refusal without a CUDA stack), `mixed_dense`
  (FP32/TF32/FP16/BF16 + FP64 residuals & iterative refinement),
  `matrix_free` (tiled GMRES operator, never materializes Z).
- **M6** — Hierarchical low-rank `hmat` backend (single-level H-matrix,
  weak-ACA far blocks, exact-operator polish + residual gate).
- **M7** — Algorithm bake-off + frozen `--backend auto` selection policy
  with a full audit trail (`diagnostics['auto_selection']`), reproducible
  bake-off dashboards, decision report `docs/SOLVER_SELECTION.md`.

### Solver portfolio (current, verified 2026-12-26)

- **`[CPU] PWS Exact-Kernel MoM (FP64)` (`galerkin_pws`) — default wire solver**
  (formulation `AFB-EFIE-PWS-3.0`): Piecewise-Sinusoidal Galerkin basis + exact
  elliptic-integral cylindrical kernel + closed-form singularity extraction;
  multi-core CPU parallelized (`core/parallel.py`, configurable via Settings
  **CPU Parallel Threads** or `EMFB_CPU_THREADS`); single Settings default
  applied on startup, New Project, and Preset load.
- **`[CPU] Full-Wave 3D Surface MoM — RWG (FP64)` (`rwg_surface`)**
  (formulation `AFB-EFIE-RWG-3D-1.0`): Rao–Wilton–Glisson triangular-patch EFIE
  with exact Wilton `1/R` singularity extraction, PEC image ground, sheet loss,
  and multi-core CPU parallel assembly/accumulation (`3.6×–4.1×` on 10-core
  Apple Silicon) — **20 solid 3D templates** (patches, E-shaped & truncated-corner
  CP patches, 2×2 sequential-rotation CP array, 77 GHz 1×8 series-fed radar array,
  Vivaldi 4-el TSA & dual-pol egg-crate UWB array, airborne conformal cylindrical
  & adaptive nulling arrays, LEO 19-el hex AESA & 37-el DRA, stacked 4×4 satcom
  patch, Taylor-tapered Ka-band SOTM array, S-band isoflux TT&C, 3U CubeSat
  turnstile, offset dish+horn, GNSS choke-ring, bowtie, strip dipole, 90° corner
  reflector, and parabolic dish), plus hardware-aware configurable RWG dense
  edge cap (`6,000–32,000`, default `8,500`).
- **`[CPU] Galerkin MoM — Linear Rooftop (FP64)` (`galerkin_dense`)**
  (`AFB-EFIE-GALERKIN-2.0`): fast multi-core linear-rooftop wire solver.
- **`[GPU] Dense MoM — CUDA (FP64)` (`gpu_dense`) — primary NVIDIA CUDA solver**:
  full-GPU native IEEE FP64 CUDA C++ `RawKernel`s (`solver/gpu_dense/kernels.py`)
  for `AFB-EFIE-PWS-3.0` (fused far-field), `AFB-EFIE-RWG-3D-1.0` (zero-round-trip
  on-device far-field + exact Wilton `1/R` + edge accumulation + cuSOLVER), and
  dense 3D far-field evaluation. Verified live on Windows 11 + RTX 4090:
  **`55.9×–89.2×`** vs 1T CPU (**`11.5×–32.6×`** vs 32-thread desktop CPU),
  **`rel |ΔZin| ~ 1.8e-14`**, plus guided startup `CudaSetupDialog` and
  `-HostCuda` / `-BundleCuda` portable builds ([docs/GPU_BASELINE.md](docs/GPU_BASELINE.md)).
- **`[GPU] Dense MoM — Metal (MPS / Accelerate)` (`gpu_metal`) — primary macOS
  Apple Silicon GPU backend**: full-GPU Metal 3-kernel 3D RWG assembly
  (centroid-shifted local moments, exact Wilton `1/R` + direct-quad rule,
  strict IEEE `fastMathEnabled = NO`), coalesced PWS far-field, Apple Accelerate
  LU/IR solve, and GPU 3D far-field evaluation. Verified on Apple M5:
  **`27.1×–43.6×`** vs 1T CPU (**`7.6×–11.1×`** vs 10-core CPU),
  **`rel |ΔZin| ≤ 5.0e-5`** across all 18 3D surface presets, with transparent
  Accelerate CPU fallback.
- **Experimental (Settings toggle)**: `matrix_free`, `hmat` (`AFB-EFIE-PWS-3.0`);
  **external**: `nec2c` (user-installed subprocess).
- **Packaging**: macOS `.dmg` installer (`packaging/build_macos_dmg.sh`) and
  Windows portable `.exe`/`.zip` (`-HostCuda`, `-BundleCuda`, CPU-only).

### Presets & parametric builders

- **96 built-in presets across 10 engineering categories**, every built-in
  CLI-replay verified to the same model hash, including:
  - **Satcom, Spacecraft & Airborne / Radar AESAs (15 presets, 10 native 3D RWG templates):** LEO 19-el
    hex AESA, 4×4 stacked satcom patch, Taylor-tapered Ka-band SOTM array,
    37-el LEO multi-beam DRA, Airborne X-band fire-control fighter AESA,
    Maritime S-band planar AESA, UAV conformal cylindrical patch array, UWB
    Vivaldi egg-crate AESA, adaptive nulling AESA, S-band isoflux TT&C, 3U
    CubeSat turnstile, S-band QFH, X-band offset dish+horn, GNSS L1/L2 choke-ring.
  - **Driven & Phased Arrays (18 presets):** 2-el phased verticals (40m),
    4-Square (20m), 4-el collinear UHF, 4-el UWB Vivaldi TSA, PESA, AESA, DBF
    Dual-Beam, Hybrid 5G mmWave, Switched-Beam Butler, Adaptive Nulling,
    Conformal Circular Ring, Sparse/Thinned, Curtain HR 4/2, End-Fire
    Hansen-Woodyard, TCDA, Phased Stacked Yagi, Crossed-Yagi RHCP, Reflectarray.
  - **Microstrip & Patch (7 presets):** 2.45 GHz Wi-Fi patch, E-shaped 5.8 GHz
    wideband patch, 915 MHz truncated-corner CP patch, 2×2 sequential-rotation
    5.8 GHz CP array, 77 GHz 1×8 automotive radar series-fed array, bowtie, strip.

### Ground models

- **10 ITU-R P.527 real-world ground terrains** (Average, Sea, Fresh
  Water, Farmland, Forest, Suburban, City, Rocky, Desert, Ice).
- Dedicated **Ground tab** with interactive 3D Move/Rotate steppers and
  Center XY/Z controls.

### Desktop workbench & CLI/GUI parity (M8–M9)

- **Interactive Circuit Schematic** + 9-column **Lumped Loads** table.
- **Hybrid 2D/3D Wire Editor** (orbit/drag, axis lock, snapping,
  wire-ID badges, bidirectional table sync).
- Unified **Add/Build Wizard** (typed fields, live 3D preview, zero JSON).
- **Excel/CSV Wire Table I/O** + multi-select scaling.
- **Compare Solvers** dialog with literature reference targets.
- **Detachable multi-monitor** results window & **Full-Screen** viewport.
- **Left Context Help sidebar** (`Shift+F1`) & **Right AI Copilot sidebar** (factory defaults; swappable in Settings).
- Upgraded **6-tab EN/RU Documentation** dialog (`F1`).
- Bilingual (EN/RU) UI, reports, and docs; every GUI action mirrors an
  exact CLI command (parity log).

---

## 🚧 Active Track — `v0.2.0` Design-Iteration Workbench (`AFB-01`…`AFB-10`)

> **Master Agent Plan & Audited Specs:** [docs/plans/v0.2.0/README.md](docs/plans/v0.2.0/README.md)
> Turns EMFieldBench from a solver workbench into a full design-iteration
> workbench with **zero solver kernel changes** — all 10 phases are headless
> core/analysis, I/O, UI, or orchestration on top of the verified MoM core.

| Phase | Feature | Audited Spec | Depends on | New Core / UI | New CLI | Effort |
|---|---|---|---|---|---|---|
| **AFB-01** | Git-like revisions, History tree, compare overlays ✅ | [AFB-01](docs/plans/v0.2.0/specs/AFB-01_Revisions_History.md) | — | `core/revisions.py`, `ui/history_tab.py` | `rev log/commit/branch/checkout/diff` | 4–6 d |
| **AFB-02** | Pass/fail limit masks (`setup.limits`) ✅ | [AFB-02](docs/plans/v0.2.0/specs/AFB-02_Limit_Masks.md) | — | `analysis/limits.py` | `check-limits` | 2–3 d |
| **AFB-03** | Post-proc trio: feedline/balun, 3D phase anim, I/Q hotspots ✅ | [AFB-03](docs/plans/v0.2.0/specs/AFB-03_Postproc_Trio.md) | AFB-01 (schema discipline) | `analysis/feedline.py`, `analysis/hotspots.py` | `feedline` | 4–5 d |
| **AFB-04** | Dynamic parameter scrub (precomputed grid + wheel) ✅ | [AFB-04](docs/plans/v0.2.0/specs/AFB-04_Dynamic_Scrub.md) | **AFB-01** | `analysis/param_scrub.py`, `ui/param_scrub_bar.py` | `param-sweep` | 5–7 d |
| **AFB-05** | N-port `Y`/`Z`/`S` matrix, isolation, MIMO ECC/DG/TARC (**M10 pt 1** ✅) | [AFB-05](docs/plans/v0.2.0/specs/AFB-05_Multiport_MIMO.md) | — | `analysis/multiport.py`, `ui/multiport_tab.py` | `s-params` | 5–7 d |
| **AFB-06** | Tolerance sensitivity tornado + Monte Carlo yield ✅ | [AFB-06](docs/plans/v0.2.0/specs/AFB-06_Tolerance_MonteCarlo.md) | **AFB-02** | `analysis/tolerance.py`, `ui/tolerance_dialog.py` | `tolerance` | 4–5 d |
| **AFB-07** | TDR impedance profile from wideband sweep ✅ | [AFB-07](docs/plans/v0.2.0/specs/AFB-07_TDR.md) | — | `analysis/tdr.py`, `ui/tdr_view.py` | `tdr` | 2–3 d |
| **AFB-08** | Interactive chart UI: crosshair legend, band strip, load cards, waterfall ✅ | [AFB-08](docs/plans/v0.2.0/specs/AFB-08_REW_UI.md) | AFB-01, AFB-02 | `analysis/band_strip.py`, `analysis/waterfall.py`, `ui/chart_legend_strip.py`, `ui/load_cards.py`, `ui/waterfall_view.py` | `pattern-waterfall` | 4–5 d |
| **AFB-09** | VNA `.s1p` live overlay, vector phasing, trace math ✅ | [AFB-09](docs/plans/v0.2.0/specs/AFB-09_VNA_Alignment.md) | **AFB-05** | `io/touchstone.py`, `analysis/alignment.py`, `analysis/trace_math.py` | `vna-import`, `align` | 4–5 d |
| **AFB-10** | AI Copilot sidebar (slash commands, live context meter, auto-compaction, permissions) + MCP AI connector (`emfieldbench mcp`, 19 tools, 3 live guides, 7 prompts) ✅ | [AFB-10](docs/plans/v0.2.0/specs/AFB-10_MCP_AI_Connector.md) | **AFB-01, AFB-02, AFB-04** (LAST) | `ai/*`, `mcp_server.py`, `ui/copilot_panel.py` (`[ai]` extra) | `mcp` | 3–4 d |

- **Schema evolution (additive at major 0, legacy-compatible):** `AFB-01` adds
  optional top-level `head`, `branches`, `revisions`; `AFB-02` adds optional
  `setup.limits` (excluded from `document_model_hash` so mask edits don't
  invalidate EM solves).
- **Release gate:** version bumps `0.1.1 → 0.2.0` only after `AFB-10` with full
  `pytest`, `ruff`, headless-purity, and `test_m9c_i18n.py` green.

---

## 🚧 Next Track — `v0.3.0` (`AFB-11`), M10 Remainder & M11

### `AFB-11` — CAD Mesh Import (`.stl`/`.obj`) & Parametric Arbitrary-Ring Custom AESA

- **Audited Spec:** [AFB-11_CAD_Mesh_Import_Custom_AESA.md](docs/plans/v0.3.0/specs/AFB-11_CAD_Mesh_Import_Custom_AESA.md)
- **Module A (CAD Mesh Import):** Pure headless ASCII/binary `.stl` & `.obj` parser (`io/cad_mesh.py`), spatial vertex welding, 4-gate `validate_rwg_mesh` (`MeshValidationError`), `imported_mesh` `SurfaceSpec` (+ `zlib+base64` option for `>5k` triangles), `--feed-xyz` / 3D edge-pick / `.obj` two-group bridge feeds, CLI `import-mesh`, and GUI import preview dialog.
- **Module B (Custom AESA Engine):** Consolidate `rwg_airborne.py:circular_taylor_weights` + `_taylor_weights` into `analysis/array_taper.py` alongside Chebyshev & cosine-on-pedestal tapers; unlock `rings` `1..12` across `hex`/`rect`/`circular_rings` lattices, live element/edge/RAM + grating-lobe readout, `port_mode` (`superposed_single` / `multiport_per_element`), and CLI `build aesa-custom`.

### `AFB-12` — Rust Native Solver Kernels (`emfieldbench_native`) ✅

- **Audited Spec:** [AFB-12_Rust_Native_Solver_Kernels.md](docs/plans/v0.3.0/specs/AFB-12_Rust_Native_Solver_Kernels.md)
- **Zero-Dependency Rust `cdylib` (`native/emfieldbench_native/`, ABI v2) + Zero-Copy `ctypes` Bridge (`core/native_rust.py`):** Compiles offline in ~2 s via `scripts/build_native_rust.py` with automatic pure-Python NumPy fallback (`EMFB_NATIVE_RUST=0`), honors `EMFB_CPU_THREADS` without nested thread oversubscription, and bundles optionally in macOS/Windows/Linux PyInstaller specs & build scripts.
- **Verified Stages 1–5 (`tests/test_native_rust.py`, 19 tests, `< 1e-12` FP64 parity):** Fused L2-resident 3D RWG assembly (**11.9×–18.8× vs 1T / 3.4×–5.2× vs 10T**), PWS wire square & rectangular blocks (`galerkin_pws` **4.4×–5.6×**, `hmat` **6.3×**, `matrix_free` **18.6×**), Sommerfeld real-ground `Q` assembly (**66×–69×**), 3D far-field & fused 288k-dir `radiation_power` (**1.8×–2.2× vs 10T**), and `RwgHierarchicalOperator` (`solver/hmat/rwg_operator.py`) for large-$M$ 3D surface ACA compression.

### `AFB-13` — Large-Scale 3D RWG H-Matrix Solver & GPU Mixed-Precision Acceleration

- **Audited Spec:** [AFB-13_RWG_HMat_and_GPU_Mixed_Precision.md](docs/plans/v0.3.0/specs/AFB-13_RWG_HMat_and_GPU_Mixed_Precision.md)
- **3D Surface H-Matrix Backend (`20k–60k+` edges):** Wire `RwgHierarchicalOperator` + block-Jacobi / near-block ILU preconditioned GMRES into `HmatBackend`, plus multi-level cluster tree & native Rust ABI v3 ACA/matvec to unlock 12-ring 469-element AESAs and fine CAD meshes beyond the dense RAM/VRAM ceiling.
- **GPU Mixed-Precision & Hybrid Speedups:** RTX 4090 `FP32` LU + `FP64` iterative refinement (exploiting 64× FP32/FP64 TFLOPS while preserving `< 1e-12` accuracy), RWG sweep mesh/basis caching, and Rust PWS near-pair offload inside `gpu_metal` / `gpu_dense`.

### M10 — Multi-port arrays & matching networks

- **Part 1 (✅ done — delivered by `AFB-05` in `v0.2.0`):** Multi-port `Y`/`Z`/`S`
  matrix (reciprocity-gated `S_ij = S_ji`, passivity `I − SᴴS > 0`, radiation
  power balance `P_rad = ½ aᴴ(I − SᴴS)a`, IEEE `Z0`-terminated MIMO ECC/DG/TARC,
  Touchstone `.sNp` export, `s-params` CLI, and Multi-Port / MIMO GUI tab).
- **Part 2 (post-`v0.2.0`):** External **2-port L / Pi / T / stub ABCD matching
  network** synthesizer with component Q/loss efficiency and live Smith/SWR
  overlay; exact cascade & energy-conservation gates. Do not mark M10 complete
  until Part 2 lands.

### M11 — 3D full-wave EM & scale

- **Track J1** — external **3D Volumetric FEM/FDTD adapter**
  (Palace/MFEM + Gmsh; optional openEMS): subprocess-only, honest
  refusal when the external solver/mesher is absent, full provenance.
- **Wire-to-surface junctions** (attachment basis coupling native RWG
  surfaces to the wire engine).
- **MLFMA/FMM large-N acceleration** (thin-wire-compatible fast
  multipole path, benchmarked against dense on overlapping sizes).
- **RTX 4090 CUDA FP64 / mixed-precision benchmark publication**
  (stock vs unlocked profiles reported separately; accuracy always
  paired with performance).
- **Native desktop installers**: Windows MSI · Linux AppImage
  *(macOS DMG and Windows portable `-HostCuda`/`-BundleCuda` already landed)*.

---

## Ground rules

1. Nothing enters **Shipped / Verified** without passing the PLAN.md §6
   verification pyramid and the honest-reporting contract (PLAN §12).
2. Every solver result carries provenance; every capability claim is
   backed by a benchmark card or an independent reference.
3. Negative results are documented, not hidden.