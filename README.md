# AntFieldBench — Antenna Field Bench

**Modern, open-source, cross-platform antenna laboratory** — wire-antenna
modeling and electromagnetic analysis (Method of Moments) with a **GUI + CLI /
headless core** architecture, designed as a modern replacement for the
functionality of [MMANA-GAL PRO](http://gal-ana.de/promm/) (GAL-ANA), built on
the proven engineering patterns of
[FilterBench](https://github.com/maximusgrebnev/filterbench)
(read-only reference — FilterBench is never modified).

> **Status:** **M0–M9 landed** — the shipped, verified state at a glance
> (full detail: [ROADMAP.md](ROADMAP.md) · [CHANGELOG.md](CHANGELOG.md)):
>
> - **Solvers:** `galerkin_pws` — the default FP64 wire solver
>   (formulation `AFB-EFIE-PWS-3.0`: piecewise-sinusoidal Galerkin basis +
>   exact elliptic-integral kernel); `rwg_surface` — 3D solid metallic
>   surface MoM (RWG triangles, `AFB-EFIE-RWG-3D-1.0`) with 5 solid
>   templates; `gpu_metal` — Apple Silicon Metal GPU backend;
>   experimental `matrix_free` / `hmat` / `gpu_dense` (CUDA); external
>   user-installed `nec2c` (subprocess-only); frozen `--backend auto`
>   selection policy with a full audit trail.
> - **Presets:** 73 built-in designs across 11 groups — every built-in
>   CLI-replay-verified to the same model hash — including 12 Real-World
>   Applications and 14 High-Gain & Complex Arrays (PESA, AESA, DBF
>   Dual-Beam, Hybrid 5G mmWave, Switched-Beam Butler, Smart/Adaptive
>   Nulling, Conformal 3D Circular Ring, Sparse/Thinned, Curtain HR 4/2,
>   End-Fire Hansen-Woodyard, TCDA, Phased Stacked Yagi, Crossed-Yagi
>   RHCP, Spatially Fed Reflectarray).
> - **Ground:** 10 ITU-R P.527 real-world terrain profiles (Average, Sea,
>   Fresh Water, Farmland, Forest, Suburban, City, Rocky, Desert, Ice)
>   with a dedicated Ground tab (interactive 3D Move/Rotate steppers,
>   Center XY/Z).
> - **Workbench:** interactive circuit schematic + 9-column lumped-loads
>   table, Hybrid 2D/3D wire editor, unified Add/Build wizard, Excel/CSV
>   wire-table I/O with multi-select scaling, Compare Solvers dialog with
>   literature reference targets, detachable multi-monitor & full-screen
>   results viewport, Right Context Help sidebar (`Shift+F1`), and a
>   6-tab bilingual (EN/RU) Documentation dialog (`F1`).
> - **Next:** M10–M11 — multi-port active `S_ij` matrix + external 2-port
>   ABCD matching networks; external 3D Volumetric FEM/FDTD adapter
>   (Palace/MFEM + Gmsh / openEMS); wire-to-surface junctions; MLFMA/FMM
>   large-N acceleration; RTX 4090 CUDA benchmark publication; native
>   installers (macOS DMG / Windows MSI / Linux AppImage).

## Reading order

1. **[PLAN.md](PLAN.md)** — master engineering plan
   (**GPU + Scalable MoM Revision**): solver strategy portfolio (dense CPU FP64
   reference → GPU baselines → Tensor Core / mixed precision → matrix-free
   Krylov → FMM/MLFMA → hierarchical low-rank → NEC adapter), benchmark &
   confirmation program, verification pyramid, roadmap **M0 → M9**.
2. **[docs/FEATURE_PARITY.md](docs/FEATURE_PARITY.md)** — feature-by-feature
   mapping of MMANA-GAL basic/PRO → AntFieldBench with milestone tags.
3. **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — first-round architecture
   draft (layering, I/O, GUI/CLI layout). **PLAN.md governs** where they differ;
   module boundaries in PLAN §3.3 supersede the draft's §11 map (reconcile at M0).
4. **[docs/FILE_FORMATS.md](docs/FILE_FORMATS.md)** — native `.afb.json` project
   format, `.maa` interoperability, result snapshots, CSV/Touchstone exports.
5. **[docs/M1_VALIDATION.md](docs/M1_VALIDATION.md)** — M1 gate evidence:
   fidelity vs the frozen prototype, convergence ladder, power/reciprocity
   checks, size envelope, refuted-variant highlights.
6. **[docs/SOLVER_SELECTION.md](docs/SOLVER_SELECTION.md)** — M7 measured
   bake-off decision table + the frozen `--backend auto` policy (and the
   4090-input protocol that can change it).
7. **[docs/VERIFICATION.md](docs/VERIFICATION.md)** — M9 audit of the
   6-layer verification pyramid, artifact by artifact, gaps included.
8. **[docs/VALIDATED_MODELS.md](docs/VALIDATED_MODELS.md)** — model classes
   and operating envelopes AntFieldBench may claim today — and the
   explicit non-claims.

## Quick start

```bash
uv sync --group dev          # Python 3.12 + numpy/scipy/matplotlib + pytest/ruff (CPU-only)
uv run pytest -q             # hermetic tests + gated skips (each names its enable flag)
uv run antfieldbench new dipole.afb.json
uv run antfieldbench check dipole.afb.json
uv run antfieldbench solve dipole.afb.json --backend galerkin_pws   # default FP64 exact-kernel wire solver
uv run antfieldbench farfield dipole.afb.json --out out/ant   # pattern + §5 dataset
uv run antfieldbench sweep dipole.afb.json --range 13e6 15e6 41 --out out/sweep.csv
uv run antfieldbench nearfield dipole.afb.json --box=-1,-1,0,1,1,2 --samples 5,5,5
uv run antfieldbench optimize dipole.afb.json --param 1:p2:y:0.3:11.0 --out tuned.afb.json
uv run antfieldbench convert model.maa project.afb.json      # clean-room .maa interop
uv run antfieldbench report dipole.afb.json --out report.pdf --figs figs
uv run antfieldbench bench benchmarks/cards/*-v2.json        # benchmark card gates → rc 0

# Parametric builds (32 wire/array templates + surface; guard-valid by construction)
uv run antfieldbench build phased_array array.afb.json --architecture linear --nx 8 --freq 5.8e9
uv run antfieldbench build reflectarray reflectarray.afb.json --nx 10 --ny 10 --freq 10e9
uv run antfieldbench build surface patch.afb.json --surface-kind patch_ground --freq 2.45e9

uv run antfieldbench gui     # workbench (needs: uv sync --extra gui); --lang en|ru
```

Engineering rules: [AGENTS.md](AGENTS.md) · CLI: [docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md) ·
Physics conventions: [docs/NUMERICAL_CONVENTIONS.md](docs/NUMERICAL_CONVENTIONS.md) ·
Dependencies/licenses: [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md)

## One-paragraph pitch

AntFieldBench models antennas as wires (segments, sources, lumped loads,
grounds), solves them through a family of interchangeable solver strategies
behind one canonical `Solution`/`FieldDataset` contract — a trustworthy CPU FP64
reference, GPU dense/mixed-precision paths, matrix-free iterative solvers, and
scalable FMM/MLFMA and hierarchical low-rank methods — and presents
impedance/SWR/gain/F-B characteristics, 2D/3D far-field patterns, near-field
maps, current distributions, an automatic optimizer, and HF matching-component
tools in a bilingual (EN/RU) PySide6 + PyVista desktop app and an identical
headless CLI. Every result carries provenance and is cross-verified against
analytical oracles, convergence studies, power invariants, and independent
NEC-family comparisons — the FilterBench engineering contract, extended to
GPU-scale electromagnetics.

## Development platform

- **Primary experimental GPU:** NVIDIA RTX 4090 (24 GB), with the user's
  modified/unlocked configuration treated strictly as an experimental benchmark
  profile (stock vs unlocked profiles reported separately; the application never
  requires unlocked firmware).
- **CPU-only operation remains fully supported** — GPU/CuPy/PyVista/PySide6 are
  optional layers, never solver dependencies.

## License (proposed)

Apache-2.0, with attribution notices for modules adapted from FilterBench
(Apache-2.0) and references to public-domain MININEC / NEC2 algorithm
literature. No MMANA-GAL code, binaries, or model-library files are used or
distributed.
