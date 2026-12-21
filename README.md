# AntFieldBench — Antenna Field Bench

**Modern, open-source, cross-platform antenna laboratory** — wire-antenna
modeling and electromagnetic analysis (Method of Moments) with a **GUI + CLI /
headless core** architecture, designed as a modern replacement for the
functionality of [MMANA-GAL PRO](http://gal-ana.de/promm/) (GAL-ANA), built on
the proven engineering patterns of
[FilterBench](https://github.com/maximusgrebnev/filterbench)
(read-only reference — FilterBench is never modified).

> **Status:** **M7 landed** — algorithm bake-off + solver selection:
> `solve --backend auto` (deterministic policy over the MEASURED
> envelopes — dense wins CPU wall time everywhere it fits, register
> #37; out of dense memory → hmat; Sommerfeld → dense only; reduced
> precision → mixed_dense) with every answer auditing its choice in
> `diagnostics['auto_selection']`; `antfieldbench bakeoff` —
> reproducible full-portfolio dashboards (JSON schema
> `antfieldbench/bakeoff@0.1`, env block, refusals-as-data; six
> committed decks + artifacts under `benchmarks/bakeoffs/`; decision
> report docs/SOLVER_SELECTION.md). Headline dashboard rows: reference
> dense fastest at N=41→3201; hmat the CPU iterative winner (1.5–3.2×
> over matrix_free, 9.3× less memory than dense at N=6401); Sommerfeld:
> external nec2c 12.8 ms vs AFB dense quadrature 418 ms (comparison,
> not parity). Prior: **M6 (hierarchical half) landed** — single-level H-matrix
> prototype (Strategy E/F): `solve --backend hmat` — spatial block
> partition, near blocks EXACT (byte-equal `efie.z_pair` grid), far blocks
> weak-ACA low-rank (measured rank 4–7 for 1e-6 on our frozen matrix —
> the MLFMA premise validated on OUR matrices), GMRES on the approximate
> operator + **polish on the EXACT operator + exact residual gate** (the
> M4 discipline lifted to the algorithm level: the approximation can
> never reach the reported answer). Measured: eta is the accuracy knob
> (matvec err 2.7e-3 → 5.5e-14 from eta 1 → 2), the ACA stop tolerance
> is NOT an error bound (register #36); memory 5.8× below dense at
> N=3201, hmat matvec 475× cheaper than matrix-free recompute after
> build, hmat-vs-matrix_free crossover measured-bracketed N=1601..3201 —
> but CPU wall time still belongs to LAPACK at all measured N (docs/
> HIERARCHICAL.md; MLFMA/FMM remains open M6 scope). Prior: **M5 landed** — matrix-free iterative backend (Strategy D):
> `solve --backend matrix_free` — GMRES(m=30) over a TILED operator that
> never materializes Z (row windows of the same frozen formulation blocks;
> banded-LU preconditioner built from `efie.z_band` diagonals, byte-equal
> to the dense assembly), convergence judged on TRUE residuals, stall =
> refusal. Measured envelope (docs/MATRIX_FREE.md §3): band12 converges
> 4→12 iterations single-restart across N = 41→801 (κ(M⁻¹A) = 5.5),
> constant memory (Z never materialized); NOT a CPU throughput win at
> measured sizes — the recompute cost was first understated by a broken
> bench (retracted + re-measured, register #37); unpreconditioned GMRES and Jacobi
> stall at fine N — Jacobi measured a no-op on κ (register #35). Two
> GMRES traps recorded: the silent M⁻¹r₀-seeding wrong-answer (#33) and
> a refuted lost-orthogonality attribution (#34). Prior: **M4 landed** —
> mixed-precision dense backend (Strategy C):
> `solve --backend mixed_dense --precision fp32|tf32|fp16|bf16|split_fp32`
> — reduced-mode factorization, FP64 residuals + iterative refinement,
> audit trail in `solver_extra`, honest FP64 fallback where the measured
> deck×mode envelope misses (bf16 on near-ground κ≈793 → fallback,
> solution still FP64-exact; docs/MIXED_PRECISION.md table). Proof: fp32
> mode reproduces the pinned bench-009 FP64 Zin exactly. Refuted
> expectation recorded: κ alone does not order refinement contraction
> (§3). GPU Tensor Core modes = 4090 runbook pending.
> Prior: **M3 landed (code + gates; 4090 measurements pending)** —
> Strategy B dense GPU FP64 backend `solver/gpu_dense`: frozen M1 assembly
> refactored into xp-parameterized block helpers (CPU/GPU share ONE kernel
> source of truth; raw-Z-byte sha256 gates prove the refactor moved zero
> bytes; tiled == full assembly pinned bitwise), cuBLAS/cuSOLVER solve,
> full/tiled assembly modes, explicit transfer accounting, VRAM preflight —
> no CUDA stack → honest rc-3 refusal, never a silent CPU fallback
> (`solve --backend gpu_dense`, docs/GPU_BASELINE.md incl. the RTX-4090
> runbook). Prior: **M2e** NEC-2 engine adapter spike (Strategy H):
> `nec-export` CLI writes nec2c-dialect NEC cards; `solve --backend nec2c`
> drives a **user-installed external nec2c** (subprocess only — never
> linked/bundled; `ANTFIELDBENCH_NEC2C` or PATH, honest rc-3 refusal when
> absent) and maps the punch onto the canonical `Solution` with
> `EXTERNAL-NEC2 (nec2c)` provenance. Oracle self-verification: the card
> writer reproduces momwire's nec2c gn-2 golden matrix **18/18 at punch
> precision** (worst 1e-4 Ω, docs/M1_VALIDATION.md §12); the AFB↔nec2c
> u45 impedance offset is one documented convention family (< 3 Ω drift
> free-space → Sommerfeld, `docs/NEC_ADAPTER.md` §3). Engine quirks
> registered (nec2c free-format dialect, `char[81]` paths, GN-0 NAN
> limit — NUMERICAL_CONVENTIONS §11 #30–#31). Prior: **M2d-B** Sommerfeld
> compose ground (NEC2 gn-2 semantics): ground loss enters Z via
> `z = z_free + C₂·(PEC image) − Q`
> (`setup.ground_impedance_mode: "sommerfeld"` — contact-capable, sub-plane
> refused). Engine `formulation/sommerfeld.py` — NEC-2 theory manual (NOSC
> TD-316) eqs 123, 136–172; math core ported WITH attribution from momwire
> v0.108.0 (MIT — NOTICE / DEPENDENCIES.md). Limits unit-gated: free-space
> BITWISE, PEC image rel 9.964e-09 at h = 0.2λ; 39-test suite in
> `tests/test_m2d_sommerfeld.py` (engine identities, TD-316 figure-extrema
> oracle, compose limits, hermetic nec2c/PyNEC golden residuals + N-
> convergence ladder, guards); new benchmark card
> `bench-009-sommerfeld-compose-ground-dipole-v2` (pinned Sommerfeld Zin /
> gain / honest power balance — 93.2% of accepted power absorbed in ground).
> Prior: **M2d-A** real ground (MMANA/MININEC semantics: Fresnel fields,
> PEC-image Z; card bench-008),
> **M2c** MMANA tapering segmentation (card bench-007),
> **M2b** signed pulse offsets + four load kinds (card bench-006),
> **M2a** field engine (cards 004/005). 585-test suite (559 hermetic +
> 26 gated skips: 19 nec2c-engine + 4 CUDA + 1 envelope-deck +
> 1 packaging-smoke + 1 onscreen-GL (needs a desktop session) — each names
> its install path). Evidence:
> [docs/M1_VALIDATION.md](docs/M1_VALIDATION.md) (§12 M2e, §11 M2d-B,
> §10 M2d-A),
> NUMERICAL_CONVENTIONS §4/§7–§8 (frozen; §11 register #25–#37). M1:
> formulation **AFB-EFIE-PULSE-1.0** + dense CPU FP64 reference solver.
> Next: **M8** (GUI build-out, .maa interop; **M8a landed** —
> `nearfield` CLI window: points/box sampling, ground masking as visible
> masked-invalid rows, canonical long-form CSV — its gates caught and
> fixed a writer bug that had silently dropped every H component row;
> **M8b landed** — `optimize`: SWR optimizer over bounded wire
> coordinates, every evaluation a full gated solve, resonance pinned
> against an independent root (0.4745 λ, 0.06 mm agreement);
> **M8c landed** — `convert`: clean-room `.maa` ↔ project interop
> (both surveyed variants, honest-report contract, round-trip hash
> gates; L/C loads refused by name);
> **M8d landed** — `gui` workbench: project I/O incl. .maa, worker-thread
> solve/sweep with the auto-policy reason shown, 2D polar pattern cuts
> gated against the canonical dataset, parity log (every action = exact
> CLI command); PyVista 3D viewport + advanced editing deferred
> honestly (**M8f landed** — in-table geometry editing: apply runs the
> document guards + audit + discretization, refusal reverts the table,
> no partial state ever reaches a solve);
> **M8e landed** — `report`: bilingual (EN/RU) vector PDF dossier +
> PNG/SVG figures, one-payload contract (gated): `--json` prints
> exactly what the dossier renders — no drift channel;
> **M8g landed** — Tools ▸ HF calculators: closed-form v1 (λ↔f,
> electrical length, λ/2 dipole anchored to the measured 0.4745 λ,
> LC, λ/4 transformer, coax Z0) with hand-computed gates;
> **M8h landed** — packaging smoke: build → fresh venv → installed
> console script runs headless CLI, PySide6 provably absent from the
> base install (gated by ANTFIELDBENCH_PACKAGING=1, ~12 s);
> **M8i landed** — 3D viewport (PyVista + VTK + pyvistaqt in the
> `[gui]` extra): wire geometry, |I|-colored wires, closed gain
> surface — scene arrays gated equal to the engine dataset, and
> `pyvista`/`vtk` now import-gated out of the core; PRO 3D options
> remain follow-on;
> **M9c landed** — GUI i18n: all workbench chrome (tabs, menus,
> labels, headers, HF calculators, 2D-canvas prose) switches EN/RU
> live (`--lang en|ru`), with the verification pyramid's leak-scan
> layer ACTIVE (`test_m9c_i18n.py`); the action log and core
> diagnostics stay English by documented decision — they mirror CLI
> output verbatim;
> **M9d landed** — deep wire editing: undo/redo, add/delete wire and
> rigid transform in the workbench, every mutation through the
> solve's own guard chain; the transform gate is physics (Zin
> invariant under rigid motion, rel < 1e-9), refusals name the
> broken reference and change nothing;
> **M9e landed** — optimizer window (Tools ▸ Optimize SWR…): a thin
> shell over the frozen M8b contract — every evaluation a full gated
> solve, budget overrun a visible refusal applying nothing, the
> displayed best is the fresh verification solve (gated at the
> measured 0.4745 λ resonance anchor), Apply-best undoable;
> **M9g landed** — 3D endpoint dragging in the viewport: pick,
> screen-plane drag and guarded commit are pure-data and gated
> headless (no GL needed to test the decisions); the VTK interactor
> only forwards events where GL exists. Zero-length drags refused,
> successful drags undo exactly;
> **M9h landed** — Elements tab: sources (wire/pulse/V/phase) and
> loads (kind + JSON params) edited in the GUI through the same
> guarded commit; invalid pulses/params refused BY NAME, tables
> revert, and GUI-built documents solve BIT-IDENTICAL to core-built
> equivalents (gated);
> **M9i landed** — parametric builders (CLI `build` + GUI Build…):
> dipole, loop, vertical, Yagi — guard-valid by construction, with
> defaults anchored to the SOLVER-MEASURED resonance (the book
> shorthand failed our own physics gates and was corrected);
> **M9j landed** — vquad, triangle, fan, gp (elevated radials:
> on-ground radials are formulation-degenerate here and refused by
> name), inverted-V, inverted-L; one textbook expectation refuted by
> our own solves and documented (see CHANGELOG);
> **M9k landed** — solver-verified series-reactance matching advisor
> (CLI `match` + GUI Match advisor…); port transparency pinned as
> exact algebra; shunt-arm networks refused with reason, never
> approximated;
> **M9l landed** — Smith chart of the sweep: QPainter canvas,
> plotted gammas ARE the engine dataset (seam-pinned), math gated
> against hand computation, stale plots provably invalidated;
> **M9m landed** — the advisor's candidate drawn as a REAL second
> solver sweep on the chart (gold design-f marker), hash-pinned:
> a mutated document provably drops it;
> **M9n landed** — click-to-design on the chart: target → ONE
> series r+jX element, refused if non-passive, verified by a fresh
> solve, applied bit-identically to the core path and undoable;
> **M9o landed** — drag-scrub: live proposal provably unverified
> (zero solver calls mid-drag, Apply cannot arm), release-inside
> verification arms it; release-outside aborts cleanly;
> **M9p (spike, POSITIVE with honest limits)** — series-ladder
> matching moves Re(Zin) where one element cannot (60.8→50.0
> gated); unreachability for electrically small dipoles quantified
> as physics (|dRe/dx| ~ 1e-4/Ω), never hidden by an optimizer;
> **M9q landed** — the ladder wired into the GUI (Tools ▸ Series
> ladder…): verified before Apply can arm, applied bit-identically
> to the core path, hash-pinned, undoable;
> **M9r landed** — lossy pad: Zin to exact zref, EFFICIENCY PRINTED
> (2 m deck: 3.4%, rest dissipated in the pad — the honest
> headline); Re-above-zref refused with the physics reason. Within
> the kernel's series-only world the matching story is COMPLETE;
> **M9s landed** — preset library (built-ins REBUILD through the
> builders — every printed CLI command replayed to the same model
> hash, gated) + filterbench-style side panels (left work / right
> charts / bottom transcript; layout pattern from FilterBench,
> Apache-2.0, attribution kept).
> **M9s+ GUI Overhaul & Audit:** FilterBench-grade desktop workbench
> with 4 calibrated color themes (`Dark`, `Dark Gray`, `Light`,
> `Light Gray`), frosted unified HeaderBar, live sync/pending/error
> banner, ground quick-editor, embedded live `Smith` and `Sweep`
> (R / jX / SWR) chart tabs alongside `Pattern` and `3D View`,
> File ▸ Export menu (PDF, `.s1p`, currents/farfield/sweep CSV, `.maa`),
> persistent `settings.json` Preferences dialog, and integrated 6-tab
> bilingual (EN/RU) Documentation & Presets dialog (`F1`).
> The M3 RTX-4090 runbook
> executes when hardware is available — docs/GPU_BASELINE.md §3). M0 scaffold:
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
6. **[docs/SOLVER_SELECTION.md](docs/SOLVER_SELECTION.md)** — M7 measured
   bake-off decision table + the frozen `--backend auto` policy (and the
   4090-input protocol that can change it).
7. **[docs/VERIFICATION.md](docs/VERIFICATION.md)** — M9 audit of the
   6-layer verification pyramid, artifact by artifact, gaps included.
8. **[docs/VALIDATED_MODELS.md](docs/VALIDATED_MODELS.md)** — model classes
   and operating envelopes AntFieldBench may claim today — and the
   explicit non-claims.

## Quick start (M8)

```bash
uv sync --group dev          # Python 3.12 + numpy/scipy/matplotlib + pytest/ruff (CPU-only)
uv run pytest -q             # 559 hermetic tests + 26 gated skips (each names its enable flag)
uv run antfieldbench new dipole.afb.json
uv run antfieldbench check dipole.afb.json
uv run antfieldbench solve dipole.afb.json --backend auto   # frozen M7 policy, audit trail
uv run antfieldbench farfield dipole.afb.json --out out/ant   # pattern + §5 dataset
uv run antfieldbench sweep dipole.afb.json --range 13e6 15e6 41 --out out/sweep.csv
uv run antfieldbench nearfield dipole.afb.json --box -1,-1,0,1,1,2 --samples 5,5,5
uv run antfieldbench optimize dipole.afb.json --param 1:p2:y:0.3:11.0 --out tuned.afb.json
uv run antfieldbench convert model.maa project.afb.json      # clean-room .maa interop
uv run antfieldbench report dipole.afb.json --out report.pdf --figs figs
uv run antfieldbench bench benchmarks/cards/*-v2.json        # 9 card gates → rc 0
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
