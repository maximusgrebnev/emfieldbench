# AntFieldBench — Antenna Field Bench

**Modern, open-source, cross-platform antenna laboratory** — wire-antenna
modeling and electromagnetic analysis (Method of Moments) with a **GUI + CLI /
headless core** architecture, designed as a modern replacement for the
functionality of [MMANA-GAL PRO](http://gal-ana.de/promm/) (GAL-ANA), built on
the proven engineering patterns of
[FilterBench](https://github.com/maximusgrebnev/filterbench)
(read-only reference — FilterBench is never modified).

> **Status:** **M2d-A landed** — real ground (MMANA/MININEC semantics): the
> half-space (εr, σ) enters the far/near fields through Fresnel reflection
> coefficients of the direct + image ray system while Z keeps the perfect-
> ground PEC image (bitwise-gated); moment-level oracle cross-check vs
> momwire v0.108.0 PASSED (ρ ~1e-11, composition ~1e-12 — hermetic in
> `tests/test_m2d_ground.py`, 15 gates) + engine-level sanity (field-formula
> decomposition ratio 1.0002); frozen "normal" Φ-term weight (PyNEC golden
> measurements); contact / sub-plane / multi-layer honest refusals with
> measured numbers (§11 #22); new benchmark card
> `bench-008-real-ground-elevated-dipole-v2` (pinned Zin / gain / honest
> power balance).
> Prior: **M2c** MMANA tapering segmentation (card bench-007),
> **M2b** signed pulse offsets + four load kinds (card bench-006),
> **M2a** field engine (cards 004/005). 237-test suite incl. 15 M2d-A ground
> gates. Evidence:
> [docs/M1_VALIDATION.md](docs/M1_VALIDATION.md) (§10 M2d-A), NUMERICAL-
> CONVENTIONS §4/§7–§8 (frozen). M1: formulation **AFB-EFIE-PULSE-1.0** +
> dense CPU FP64 reference solver. Next: **M2d-B** (Sommerfeld compose
> ground — ground loss inside Z, contact-capable) then **M2e** (NEC adapter
> spike). M0 scaffold:
> project schema v0 (`antfieldbench/project@0.1`), CLI (`new`/`check`/`info`/
> `gui`), GUI skeleton, CI.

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

## Quick start (M2c)

```bash
uv sync --group dev          # Python 3.12 + numpy/scipy + pytest/ruff (CPU-only)
uv run pytest -q             # 217 tests: schema/CLI/protocol/cards + M1 numerics + M2 fields + M2c taper
uv run antfieldbench new dipole.afb.json
uv run antfieldbench check dipole.afb.json
uv run antfieldbench solve dipole.afb.json    # dense CPU FP64 reference solve
uv run antfieldbench farfield dipole.afb.json --out out/ant   # pattern + §5 dataset
uv run antfieldbench sweep dipole.afb.json --range 13e6 15e6 41 --out out/sweep.csv
uv run antfieldbench export dipole.afb.json currents --out out/dipole
uv run antfieldbench bench benchmarks/cards/*-v2.json   # 7 card gates → rc 0
uv run python validation/fidelity_gate.py     # M1 fidelity + envelope evidence
uv run antfieldbench gui     # skeleton window (needs: uv sync --extra gui)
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
