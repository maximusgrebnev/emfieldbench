# AntFieldBench — Living Roadmap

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
  frequency sweeps, MMANA tapering, signed pulse offsets + four load kinds,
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

### Solver portfolio (current)

- **`galerkin_pws` — default FP64 wire solver** (formulation
  `AFB-EFIE-PWS-3.0`): Piecewise-Sinusoidal Galerkin basis + exact
  elliptic-integral cylindrical kernel + closed-form singularity
  extraction; the default GUI solver.
- **`rwg_surface` — 3D solid surface MoM** (formulation
  `AFB-EFIE-RWG-3D-1.0`): Rao–Wilton–Glisson triangular-patch EFIE with
  exact singularity extraction, PEC image ground, sheet loss — **5 solid
  3D templates** (microstrip patch over finite ground, bowtie plate,
  strip dipole, 90° corner reflector, parabolic dish).
- **`gpu_metal` — Apple Silicon GPU backend**: Metal compute-shader
  far-field offload + Accelerate mixed-precision dense path, transparent
  CPU fallback.
- **Experimental**: `matrix_free`, `hmat`, `gpu_dense` (CUDA);
  **external**: `nec2c` (user-installed subprocess).

### Presets & parametric builders

- **73 built-in presets across 11 groups**, every built-in CLI-replay
  verified to the same model hash, including:
  - **12 Real-World Applications** (QFH NOAA, cloverleaf, GPS L1 helix,
    ADS-B, LoRa, LPDA, J-Pole, Slim Jim, Windom, …).
  - **14 High-Gain & Complex Arrays** covering PESA, AESA, DBF
    Dual-Beam, Hybrid 5G mmWave, Switched-Beam Butler, Smart/Adaptive
    Nulling, Conformal 3D Circular Ring, Sparse/Thinned, Curtain HR 4/2,
    End-Fire Hansen-Woodyard, TCDA, Phased Stacked Yagi, Crossed-Yagi
    RHCP, and Spatially Fed Reflectarray.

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
- **Right Context Help sidebar** (`Shift+F1`).
- Upgraded **6-tab EN/RU Documentation** dialog (`F1`).
- Bilingual (EN/RU) UI, reports, and docs; every GUI action mirrors an
  exact CLI command (parity log).

---

## 🚧 Next / Active Track (M10–M11)

### M10 — Multi-port arrays & matching networks

- Multi-port **active S_ij matrix** (reciprocity-gated `S_ij = S_ji`)
  and total accepted power `Σ ½ Re(V_k I_k*)`.
- External **2-port L / Pi / T / stub ABCD matching network**
  synthesizer with component Q/loss efficiency and live Smith/SWR
  overlay; exact cascade & energy-conservation gates.
- CLI + GUI parity + EN/RU i18n for both.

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
- **Native desktop installers**: macOS DMG · Windows MSI · Linux
  AppImage.

---

## Ground rules

1. Nothing enters **Shipped / Verified** without passing the PLAN.md §6
   verification pyramid and the honest-reporting contract (PLAN §12).
2. Every solver result carries provenance; every capability claim is
   backed by a benchmark card or an independent reference.
3. Negative results are documented, not hidden.