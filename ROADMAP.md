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

### Solver portfolio (current, verified 2027-01-01 — `v0.3.0`)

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
  Apple Silicon) — **25 solid 3D templates** (patches, inset & stacked Dual-PCB
  substrate patches, dielectric DRAs, corporate-feed arrays, E-shaped & truncated-corner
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

- **113 built-in presets across 11 engineering categories**, every built-in
  CLI-replay verified to the same model hash, including:
  - **Dielectric & PCB Substrates (14 `Trusted` presets — `v0.3.0`):** Single-layer
    Rogers RT/duroid 5880 (2.45 GHz), FR-4 (5.8 GHz), RO3003 mmWave (28 GHz),
    RO3010 GPS L1 (1.575 GHz), GOST FAF-4D X-Band (10 GHz), Alumina 3.5 GHz DRA
    (`pmchwt_rwg`), plus 8 multi-layer / Dual-PCB stackups (2-layer embedded
    RO4003C+ABS radome, 3-layer Dual-PCB 5.8 GHz, Ku-Band 12 GHz & Ka-Band 20 GHz
    2×2 RHCP Satcom SOTM arrays, L-Band 1.62 GHz Iridium Dual-PCB CP patch, FPV
    5.8 GHz 2×2 Seq-Rot RHCP array & radome patch, UAV 915 MHz ELRS Dual-PCB CP).
  - **Phased, Airborne, Radar & Satcom Arrays (18 presets):** LEO 19-el hex
    AESA, Taylor-tapered Ka-band SOTM array, 37-el LEO multi-beam DRA, X-band
    airborne weather radar circular AESA, airborne Ku-band fuselage satcom AESA,
    X-band monopulse Σ/Δ circular radar AESA, adaptive null-steering array,
    12 GHz Ku-band 4×4 planar AESA, 28 GHz 5G mmWave hybrid subarray, 77 GHz
    automotive ADAS linear array, PESA, AESA, DBF dual-beam, smart/adaptive
    null, Butler matrix, conformal circular ring, sparse/thinned, and phased
    stacked Yagi (2×4).
  - **Driven Arrays (9 presets):** UWB dual-pol Vivaldi egg-crate notch array,
    4-el UWB Vivaldi TSA, 6-el TCDA, 5.8 GHz 4-el sector, Curtain HR 4/2,
    End-Fire Hansen-Woodyard, 2-el phased verticals (40m), 4-Square (20m), and
    4-el collinear UHF.
  - **Microstrip & Patch (12 presets):** 4×4 stacked Ku/Ka satcom patch
    subarray, spacecraft S-band isoflux TT&C, spacecraft GNSS POD choke-ring
    patch, 4-el conformal cylindrical UAV patch array, 2×2 sequential-rotation
    5.8 GHz CP array, 77 GHz 1×8 automotive radar series-fed array, 1×4
    corporate-fed patch array, 1-to-2 & 1-to-4 corporate power dividers,
    E-shaped 5.8 GHz wideband patch, 915 MHz truncated-corner CP patch, and
    2.45 GHz finite-ground patch.
  - **Dipoles, Verticals, Loops, Yagis, Reflectors, Helical & Broadband (60
    presets across 7 groups):** Dipoles (13, incl. 3U/6U CubeSat turnstile &
    solid strip), Monopoles & Verticals (8), Loops (8), Yagi-Uda & Parasitic
    (8, incl. ISS crossed-Yagi RHCP), Reflector & Aperture (7, incl. spacecraft
    X/Ka offset dish+horn & 5×5 planar reflectarray), Helical & Spiral (6, incl.
    spacecraft S-band QFH), and Broadband & Traveling-Wave (10, incl. solid
    bowtie).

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

## ✅ Shipped — `v0.2.0` Design-Iteration Workbench (`AFB-01`…`AFB-10`, 10/10 Shipped)

> **Master Agent Plan & Audited Specs:** [docs/plans/v0.2.0/README.md](docs/plans/v0.2.0/README.md)
> Turned EMFieldBench from a solver workbench into a full design-iteration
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
- **Shipped release gate:** `v0.2.0` shipped with full `pytest`, `ruff`,
  headless-purity, and `test_m9c_i18n.py` green, plus macOS Homebrew cask /
  `.dmg`, Windows portable `.exe`/`.zip` (`-HostCuda`), and Linux `.AppImage` / `.tar.gz`.

---

## ✅ Shipped — `v0.3.0` Scale, Native Kernels, Trust & Dielectric MoM (`AFB-11`…`AFB-15`, 5/5 Shipped)

### `AFB-11` — CAD Mesh Import (`.stl`/`.obj`) & Parametric Arbitrary-Ring Custom AESA ✅

- **Audited Spec:** [AFB-11_CAD_Mesh_Import_Custom_AESA.md](docs/plans/v0.3.0/specs/AFB-11_CAD_Mesh_Import_Custom_AESA.md)
- **Module A (CAD Mesh Import):** Pure headless ASCII/binary `.stl` & `.obj` parser (`io/cad_mesh.py`), spatial vertex welding, 4-gate `validate_rwg_mesh` (`MeshValidationError`), `imported_mesh` `SurfaceSpec` (+ `zlib+base64` option for `>5k` triangles), `--feed-xyz` / edge-index / `.obj` two-group bridge feeds, connected-slit port grouping with `< 1e-12` FP64 solver round-trip parity, CLI `import-mesh`, and bilingual themed GUI preview dialog (`ui/cad_import_dialog.py`, `File ▸ Import 3D Surface Mesh`).
- **Module B (Custom AESA Engine):** Consolidated `analysis/array_taper.py` (exact circular Taylor, 1D Taylor, Dolph–Chebyshev, cosine-on-pedestal, phase steering, grating-lobe bounds, footprint estimator), unlocked `rings` `1..12` across `hex`/`rect`/`circular_rings` lattices, live element/edge/RAM + grating-lobe readout and `Export Elements to Multi-Port` action in the 3D Surface inspector, CLI `build aesa-custom`, and full verification suites (`tests/test_array_taper.py`, `tests/test_cad_mesh_import.py`).

### `AFB-12` — Rust Native Solver Kernels (`emfieldbench_native`) ✅

- **Audited Spec:** [AFB-12_Rust_Native_Solver_Kernels.md](docs/plans/v0.3.0/specs/AFB-12_Rust_Native_Solver_Kernels.md)
- **Zero-Dependency Rust `cdylib` (`native/emfieldbench_native/`, ABI v2) + Zero-Copy `ctypes` Bridge (`core/native_rust.py`):** Compiles offline in ~2 s via `scripts/build_native_rust.py` with automatic pure-Python NumPy fallback (`EMFB_NATIVE_RUST=0`), honors `EMFB_CPU_THREADS` without nested thread oversubscription, and bundles optionally in macOS/Windows/Linux PyInstaller specs & build scripts.
- **Verified Stages 1–5 (`tests/test_native_rust.py`, 19 tests, `< 1e-12` FP64 parity):** Fused L2-resident 3D RWG assembly (**11.9×–18.8× vs 1T / 3.4×–5.2× vs 10T**), PWS wire square & rectangular blocks (`galerkin_pws` **4.4×–5.6×**, `hmat` **6.3×**, `matrix_free` **18.6×**), Sommerfeld real-ground `Q` assembly (**66×–69×**), 3D far-field & fused 288k-dir `radiation_power` (**1.8×–2.2× vs 10T**), and `RwgHierarchicalOperator` (`solver/hmat/rwg_operator.py`) for large-$M$ 3D surface ACA compression.

### `AFB-13` — Large-Scale 3D RWG H-Matrix Solver & GPU Mixed-Precision Acceleration ✅

- **Audited Spec:** [AFB-13_RWG_HMat_and_GPU_Mixed_Precision.md](docs/plans/v0.3.0/specs/AFB-13_RWG_HMat_and_GPU_Mixed_Precision.md)
- **Multi-Level 3D Surface H-Matrix Backend (`20k–40k+` edges, Rust ABI v3):** Wired multi-level `RwgHierarchicalOperator` (`solver/hmat/rwg_operator.py` + `native/emfieldbench_native/src/rwg_hmat.rs`) exploiting complex reciprocity ($Z = Z^T$) and zero-extra-eval sparse near-block ILU / Block-SGS preconditioned GMRES into `HmatBackend` (`--backend hmat`, single-RHS + multi-port `S_ij`, honest RAM-cap refusal, automatic `AutoBackend` overflow routing). Verified live on Apple M5 (`tests/test_rwg_hmat_solver.py`): `leo_ku_hex_aesa_19el` (`M=1,600`, `rel |ΔZin|=1.37e-4`, `|ΔGmax|=0.0004 dB`, `0.31 s`), `ka_sotm_array_tapered` (`M=2,657`, `rel |ΔZin|=1.46e-4`, `|ΔGmax|=0.0012 dB`, `0.78 s`), and **12-ring 469-element AESA (`M=39,790` edges) solved in `35.6 s` using `2.71 GB` vs `25.33 GB` dense (`9.35×` compression, 76 GMRES iters, `8.94e-6` residual)**.
- **GPU Mixed-Precision IR, Sweep Mesh Caching & Hybrid Wire Offload:** Added `solve_device_mixed_ir` (`FP32` cuSOLVER LU + `FP64` iterative refinement, `< 1e-12` parity with automatic FP64 fallback) to `gpu_dense`, single-build invariant 3D surface mesh reuse across `sweep_frequencies` / `sweep_s_params` / `compute_surface_far_field` (`0.000e+00` delta), and Rust ABI v3 `emfb_pws_near_pairs_overwrite` inside `formulation/pws.py` speeding up `gpu_metal` thin-wire solves by **2.14×** (`36.2 ms → 16.9 ms` on `reflectarray_5x5`).

### `AFB-14` — Engineering Trust, 1-Click Mesh Convergence & Measured Hardware Benchmarks ✅

- **Audited Spec:** [AFB-14_Trust_Convergence_Benchmarks.md](docs/plans/v0.3.0/specs/AFB-14_Trust_Convergence_Benchmarks.md) · **Benchmarks:** [docs/HARDWARE_BENCHMARKS.md](docs/HARDWARE_BENCHMARKS.md)
- **1-Click Mesh Convergence Verification (`analysis/convergence.py`, CLI `emfieldbench verify-mesh`, MCP `em_verify_mesh`, GUI `Verify Mesh`):** Automatically refines thin-wire segments, 3D parametric RWG templates, or imported CAD meshes (conformal 1-to-4 midpoint subdivision preserving connected feed slits) by `~1.4×`, re-solves baseline vs refined models (auto-routing dense RWG overflow to `hmat`), and stamps `Δ|S11|`, `|ΔΓ|`, `ΔZin`, `ΔGain`, `ΔAR`, power-balance residual, and `CONVERGED / MARGINAL / NOT CONVERGED` verdict into the `Solve Results` card, live banner, and vector PDF dossier (`report --verify-mesh`).
- **Explicit Validity Envelope & Physics-Regime Audit (`analysis/trust.py`, CLI `emfieldbench trust-audit`, GUI Trust Pill):** Deterministic pre- and post-solve audit across thin-wire (`Δ/λ`, `a/Δ`, `a/λ`, wire proximity, low-height Fresnel ground) and 3D RWG surfaces (`median`/`max` edge/λ, sliver angles, explicit PEC-in-air substrate disclosure citing `AFB-15`, lossless power balance, linear residual, passivity), wired into `em_solve`, PDF dossiers, and the clickable theme-aware banner Trust pill (`TRUSTED / CAUTION / WARNING`).
- **Public Measured-Hardware & Cross-Solver Benchmark Suite (`benchmarks/hardware/`, `benchmarks/hardware.py`, CLI `emfieldbench hw-bench`):** 9 versioned, SHA-256 hash-verified `emfieldbench/hardware-benchmark@0.1` cards — 8 runnable IEEE/NBS/Kraus/Balanis/Yang/Hall/Mie/Rogers wire, 3D RWG & dielectric benchmarks passing within published ± error bars with live `nec2c` & Mie cross-validation and Matplotlib overlay plot export, plus 1 honest-refusal volumetric inhomogeneous card (`hw-009`) awaiting `AFB-16` (`tests/test_afb14_trust_convergence_benchmarks.py`, `tests/test_afb15_dielectric_mom.py`).

### `AFB-15` — Native Dielectric & Planar Substrate MoM (PMCHWT & 2.5D Multilayer) ✅

- **Audited Spec:** [AFB-15_Dielectric_PMCHWT_and_25D_Substrate_MoM.md](docs/plans/v0.3.0/specs/AFB-15_Dielectric_PMCHWT_and_25D_Substrate_MoM.md)
- **Track A — PMCHWT Homogeneous 3D Dielectric RWG MoM (`formulation/pmchwt.py`, `--backend pmchwt_rwg`, `AFB-PMCHWT-RWG-3D-1.0`):** Coupled electric + magnetic surface currents `(J_s, M_s)` on closed triangular meshes with exact Wilton `1/R` + Graglia `∇(1/R)` + cubic Duffy edge-clustered singularity extraction, coupled PEC+dielectric DRA excitation over PEC ground (`dielectric_dra` template + `alumina_dra_3500` preset), closed-form analytical Mie (1908) series oracle (`emfieldbench mie-rcs`), and `hw-007-mie-dielectric-sphere-ref` PASS (`-29.99` vs `-30.11 dBsm` monostatic, `-15.80` vs `-15.89 dBsm` forward).
- **Track B — 2.5D Multilayer & Dual-PCB Planar Grounded-Substrate MPIE MoM (`formulation/substrate_25d.py`, `--backend multilayer_25d_mom`, `AFB-MPIE-25D-SUBSTRATE-1.0`):** Arbitrary $L$-layer grounded dielectric stackups and exact multi-elevation embedded/stacked conductors (Michalski–Zheng Formulation C `with_conductor_elevations`, bounded Fresnel `_tl_cascade`, 1st-quadrant deformed Sommerfeld contour avoiding $\text{TM}_0/\text{TE}_1$ poles, quasi-static multi-image + Wilton `1/R` extraction, multi-elevation reciprocity far-field & $\text{TM}_0$ surface-wave power balance `0.16%`, and multi-port edge-group preservation) backed by a **22-material commercial & GOST RF substrate library** (`formulation/materials.py`: Rogers RT/duroid 5880, RO3003/RO3006/RO3010/TMM10i, RO4003C/RO4350B, Taconic TLY-5, Isola I-Tera MT40, Panasonic Megtron 6, GOST FAF-4D / FLAN-5 / FLAN-10, FR-4 Standard & High-Freq, PTFE, Alumina 99.6%, Polycor 99.7%, Quartz, High-K DRA, ABS/PC, Air; CLI `emfieldbench materials` & `--substrate-layer`, MCP `em_list_materials`), `patch_inset_substrate` & `patch_stacked_substrate` templates, **14 verified `Trusted` presets** in the dedicated `Dielectric & PCB Substrates` group (single-layer, radome, Dual-PCB Ku/Ka/L-band Satcom, FPV 5.8 GHz, and UAV 915 MHz ELRS), `hw-008-rogers-patch-substrate-ref` PASS (`SWR 1.11`, `7.08 dBi` vs Balanis `1.15 ± 0.25`, `7.20 ± 0.60 dBi`), Trust audit integration, and interactive GUI multi-layer Stackup editor.

### 🚧 Active Next (`v0.3.x`) — M10 Part 2: External Matching / Circuit Cascade

- **Part 1 (✅ shipped — delivered by `AFB-05` in `v0.2.0`):** Multi-port `Y`/`Z`/`S`
  matrix (reciprocity-gated `S_ij = S_ji`, passivity `I − SᴴS > 0`, radiation
  power balance `P_rad = ½ aᴴ(I − SᴴS)a`, IEEE `Z0`-terminated MIMO ECC/DG/TARC,
  Touchstone `.sNp` export, `s-params` CLI, and horizontal sub-tab Multi-Port / MIMO GUI).
- **Part 2 (active `v0.3.x`):** External **2-port L / Pi / T / stub ABCD matching
  network** & RF front-end cascade synthesizer with finite component `Q`/loss
  efficiency, vendor Touchstone `.s2p` SMD part insertion, and live Smith/SWR
  overlay; exact cascade & energy-conservation gates.

---

## 🔭 Next Track — `v0.4.0` (M11) External Volumetric 3D Solvers (Palace FEM & openEMS FDTD) + Commercial PCB, Dielectric, Enclosure & Chip-Routing Ecosystem

> **Goal:** Expand EMFieldBench from an open-boundary metal antenna MoM workbench into a **multi-physics commercial RF engineering platform** covering multilayer PCBs, inhomogeneous dielectrics, metallic/plastic device enclosures, and IC/package routing — using battle-tested open-source volumetric engines first while building the full commercial hardware modeling UX.

### `AFB-16` (M11 Track J1) — External Volumetric 3D Full-Wave Backends: Palace (FEM) & openEMS (FDTD)

- **Subprocess-Isolated External Solver Adapters (zero GPL linking, Apache-2.0 clean):** Mirroring the verified `nec2c` adapter architecture — auto-detection, guided setup dialog, honest refusal with diagnostics when absent, and full provenance (solver version, mesh cells/tets, polynomial order, PML/ABC layers, residual/energy decay):
  - **Palace (AWS / MFEM, Apache-2.0) + Gmsh (`--backend palace_fem`):** 3D tetrahedral `H(curl)` Nédélec FEM with inhomogeneous & dispersive/anisotropic dielectrics (`ε_r`, `tan δ`, `μ_r`, `σ`), PML/ABC radiation boundaries, lumped & wave/eigenmode ports, adaptive frequency sweeps, multi-port `S_ij`, volumetric 3D `E`/`H` field slices, and Stratton-Chu near-to-far-field radiation patterns.
  - **openEMS (FDTD, GPL-3.0 user-installed subprocess, `--backend openems_fdtd`):** Graded Cartesian Yee FDTD for broadband transient excitation, wideband PCB/microstrip/enclosure solves, native multi-port TDR, lossy metals & dispersive materials (Debye/Lorentz/Drude), and NF2FF far-field extraction.
- **Canonical Result & Workbench Unification:** Both external solvers map directly into EMFieldBench's canonical `Solution`, `MultiPortResult`, and `FieldDataset` contracts — so Smith charts, Sweeps, TDR, MIMO ECC/DG/TARC, Limit Masks, Tolerance Monte Carlo, VNA `.s1p` overlays, PyVista 3D slice/isosurface viewers, PDF reports, and AI Copilot / MCP tools work identically across MoM, Palace FEM, and openEMS FDTD.
- **Native MoM Coupling & Scale Companions (M11 remainder):**
  - **Wire-to-surface junctions:** Attachment basis coupling native `rwg_surface` meshes to `galerkin_pws` thin wires (probe-fed patches, coax pins, mast-mounted arrays).
  - **MLFMA / FMM large-N acceleration:** Multilevel fast multipole path benchmarked against dense FP64 on overlapping sizes.
  - **RTX 4090 CUDA FP64 / mixed-precision benchmark publication** & **Windows MSI** installer *(macOS Homebrew/`.dmg`, Windows portable, and Linux `.AppImage`/`.tar.gz` already shipped)*.

### `AFB-18` — Commercial RF Hardware Ecosystem: Modern PCBs, Complex Dielectrics, Device Enclosures & Chip/Routing Integration

| Pillar | Planned Capabilities |
| :--- | :--- |
| **1. New Preset Categories** | • **Multilayer RF PCBs & Planar Feeds:** Inset-fed & aperture-coupled microstrip patches on FR-4 / Rogers RO4350B / RT5880, GCPW & differential microstrip feed networks, via-fenced SMA/SMP end-launches, meandered IFA/PIFA & chip-antenna PCB evaluation boards (2.4/5/6 GHz Wi-Fi, BLE, UWB, GNSS, 5G FR1/FR2), Wilkinson / branch-line / Butler planar dividers, and SIW (Substrate-Integrated Waveguide) slot arrays.<br/>• **Complex Dielectrics & Radomes:** A-sandwich / C-sandwich radome-covered phased arrays, Dielectric Resonator Antennas (DRA), Fresnel/Luneburg dielectric lenses, conformal antennas on composite shells, and lossy tissue/phantom proximity models (wearables & SAR near-field).<br/>• **Device Enclosures, Shielding & EMI/EMC:** IoT/handheld plastic + metal-chassis enclosures with battery/display keep-outs, slotted metallic RF shield cans (Shielding Effectiveness), heatsink/chassis coupling, cavity resonances, and 77 GHz automotive radar behind painted bumper fascia.<br/>• **Chip, Package & Routing Co-Design:** QFN/BGA/WLCSP RFIC launch transitions, wirebond & flip-chip bump launches, RF front-end (PA / LNA / switch / balun / matching network) pad-to-antenna channels, differential RF pairs, and embedded 0201/0402 SMD lumped/Touchstone `.s2p` landing pads. |
| **2. EDA, Mechanical CAD & Chip Integrations (`io/`, CLI, MCP)** | • **PCB Layout Import:** Headless native parsers for **KiCad (`.kicad_pcb`)**, **IPC-2581**, **ODB++**, and **Gerber RS-274X + Excellon Drill** — automatic layer-stackup import, copper polygons/traces, stitched via arrays, board cutouts, and selective RF net extraction.<br/>• **3D Mechanical & Enclosure CAD:** **STEP (`.step`/`.stp`)** & **IGES** solid B-Rep assembly import (via OpenCASCADE / Gmsh boundary) alongside `.stl`/`.obj`, preserving per-body material/solid group assignments (enclosure, shield can, heatsink, radome, PCB core).<br/>• **Chip, Package & Circuit Co-Simulation:** Multi-port **Touchstone `.sNp` black-box sub-blocks** (vendor SMD passives, baluns, couplers, MMIC/PA/LNA/filter/IC packages), **IBIS / SPICE netlist port coupling**, and automated EM–circuit co-simulation combining solved 3D EM `S`-matrices with schematic matching and IC port networks.<br/>• **RF Material & Stackup Library:** Curated, citation-backed dispersive material database (Rogers, Isola, Panasonic Megtron, FR-4, PTFE, alumina, ABS/PC/PEEK radome polymers, Hammerstad/Huray copper surface roughness, solder, aluminum/steel). |
| **3. Interactive Editors & Volumetric Visualization (`ui/`)** | • **Multilayer PCB Stackup & Layer Editor:** Visual cross-section editor for copper layers, prepreg/core dielectrics (`h`, `ε_r`, `tan δ`, roughness), drill/via pairs (through, blind, buried, microvia), and per-layer visibility/transparency in 2D/3D.<br/>• **3D Solid, Enclosure & Dielectric Volume Editor:** Parametric & Boolean solid modeling (extrude, shell, union, subtract, intersect for enclosures/radomes/cutouts), per-body material inspector, volumetric mesh preview with local refinement boxes, and interactive **3D volumetric E/H/SAR slice-plane & isosurface viewers**.<br/>• **RF Routing, Port & Chip-Launch Editor:** Interactive microstrip/CPW/stripline trace routing with live `Z0` calculator, automatic via-fence/stitching generator, wave-port / lumped-gap / coaxial-pin / IC-pad port placement on PCB nets, and schematic-to-EM port binding. |

---

## 🚀 Long-Term Track — `v1.0+` (M12) First-Party Native Volumetric 3D FEM & FDTD Engines (`AFB-17`)

> **Goal:** Eliminate external-solver friction by owning a **first-party, Apache-2.0, GPU-accelerated volumetric FEM + FDTD solver stack** built directly into `native/emfieldbench_native/` (Rust) + Apple Silicon Metal + NVIDIA CUDA — delivering a single unified multi-solver engine (`MoM + PMCHWT + FDTD + FEM`) out of the box with zero third-party solver installation required.

### `AFB-17` (M12 / Track J4) — First-Party Native 3D FDTD & 3D FEM Engines

- **Phase 1 — Native 3D Volumetric FDTD Engine (`fdtd_native`, Rust + Metal + CUDA):**
  - Graded non-uniform Cartesian Yee grid with sub-cell conformal PEC/dielectric averaging and thin-sheet copper/resistive-surface models.
  - Convolutional Perfectly Matched Layer (**CPML**) absorbing boundaries, dispersive Debye / Lorentz / Drude material updates, lumped/microstrip/waveguide excitations, and on-the-fly **Near-to-Far-Field (NTFF)** frequency transforms.
  - Massive GPU parallelism via **Apple Metal compute shaders** and **NVIDIA CUDA C++ kernels** (natural `O(N)` memory & stencil bandwidth scaling) for broadband PCB, enclosure, TDR, and EMI/EMC simulations.
- **Phase 2 — Native 3D Volumetric FEM Engine (`fem_native`, Rust + Metal + CUDA):**
  - Higher-order curl-conforming **Nédélec (`H(curl)`)** tetrahedral finite elements on `emfieldbench/project@0.2` volumetric meshes.
  - **Automated Adaptive `h`-Refinement Loop:** Residual/flux error estimator refining high-field regions (via launches, edges, slots, feed gaps) until port `Δ|S_ij|` converges below the user's tolerance — identical confidence workflow to commercial adaptive FEM solvers.
  - Sparse direct + algebraic multigrid / domain-decomposition Krylov solvers (Rust + `cuDSS`/`cuSPARSE`/Metal), PML boundaries, eigenmode wave ports, and **Hybrid FEM–BI (Boundary Integral)** coupling our native RWG MoM engine for exact open-space radiation truncation.
- **Continuous Cross-Validation Gate:** Both `fdtd_native` and `fem_native` must pass the full 6-layer verification pyramid against analytical cavity/waveguide/Mie oracles, IEEE measured hardware benchmarks (`AFB-14`), and external **Palace (FEM)** / **openEMS (FDTD)** reference runs (`AFB-16`) before promotion to default production status.

### Multi-Physics Solver Architecture Trajectory

| Problem Class | Native MoM (`v0.2–v0.3`) | External Volumetric (`v0.4 / M11`) | First-Party Multi-Solver (`v1.0+ / M12`) |
| :--- | :--- | :--- | :--- |
| **Wires, arrays, dishes, reflectors, horns (open space / ground)** | `galerkin_pws` · `rwg_surface` · `gpu_metal` · `gpu_dense` · `hmat` ✅ | Cross-check (`nec2c`, Palace, openEMS) | Native Rust/Metal/CUDA MoM + H-Matrix / MLFMA |
| **Radomes, lenses, homogeneous dielectric substrates** | `AFB-15` PMCHWT RWG & 2.5D Multilayer MoM | `AFB-16` Palace FEM / openEMS FDTD | Native PMCHWT MoM + `fem_native` / `fdtd_native` |
| **Multilayer PCBs, RF routing, IC/package launches, lossy enclosures** | — *(honest refusal / PEC-only warning)* | **`AFB-16` Palace (FEM) + openEMS (FDTD)** + `AFB-18` EDA/CAD/Editors | **`AFB-17` Native `fdtd_native` & `fem_native`** + Hybrid FEM–BI |

---

## Ground rules

1. Nothing enters **Shipped / Verified** without passing the PLAN.md §6
   verification pyramid and the honest-reporting contract (PLAN §12).
2. Every solver result carries provenance; every capability claim is
   backed by a benchmark card or an independent reference.
3. Negative results are documented, not hidden.