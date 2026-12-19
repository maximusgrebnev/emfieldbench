# AGENTS.md — AntFieldBench Engineering, Modification & Verification Guide

Mandatory rules for **modifying code, updating features, and proving
correctness** in AntFieldBench. Applies to all coding agents and human
contributors. The master plan is [PLAN.md](PLAN.md) (GPU + Scalable MoM
Revision); where this file and PLAN.md differ, **PLAN.md wins**.

Verification methodology: the 6-level pyramid in [PLAN.md §6](PLAN.md);
frozen physics: [docs/NUMERICAL_CONVENTIONS.md](docs/NUMERICAL_CONVENTIONS.md).

---

## 1. Core Engineering Contract (Non-Negotiable)

1. **Every numerical result is self-verifying and carries provenance.** No
   impedance, current, field, or optimization result ships without an
   independent cross-check (analytical oracle, convergence, power balance,
   independent NEC-family comparison) and `Solution.provenance` metadata
   (solver, precision, backend, convergence, environment, model hash —
   PLAN.md §9, §12.2).
2. **Honest refusals over silent approximations.** Ill-posed models
   (crossed wires, disconnected feed, segment < λ/1000, singular matrix,
   unsupported precision, GPU memory exhaustion, non-convergence) raise named
   errors or documented fallbacks — never partial silent results (PLAN.md §12).
3. **Every verification gate must be proven non-decorative.** Pair positive
   tests with tamper/negative tests (corrupted signs, wrong self terms, wrong
   near/far classification, perturbed precision, broken stopping criteria)
   that MUST fail loudly (PLAN.md §5.3).
4. **Benchmark discipline.** A benchmark is a versioned scientific artifact
   (immutable cards in `benchmarks/cards/`). Never report a speedup without
   the paired accuracy and memory data. Stock vs unlocked RTX 4090 profiles
   are reported separately; the application never requires modified firmware
   (PLAN.md §5).
5. **Precision is part of correctness.** Explicit `np.isfinite` checks
   (`NaN > tol` is `False`); `math.isclose` for round-trip comparisons;
   observable-specific absolute/relative tolerances — never one global
   threshold; log domain for deep stopband/low-gain evaluation.
6. **No solver leakage.** No CUDA pointer, CuPy array, solver-specific matrix
   representation, or VTK object in the document IR, persisted project, or
   common result types (PLAN.md §3.3). PySide6 lives exclusively in
   `src/antfieldbench/ui/`; the core depends only on numpy/scipy (+ matplotlib
   from M2).
7. **Documentation stays synchronized — BOTH repo `.md` docs AND (from M8)
   the wired bilingual in-app help.** Every feature, formulation, CLI flag,
   module, preset, export, or workflow change updates the affected Markdown
   (`README.md`, `docs/*.md`, `AGENTS.md`, benchmark cards) in the same
   change. Stale docs count as an incomplete task.
8. **Localization from M8:** EN/RU everywhere (UI, logs, reports, help) with
   leak-audit tests. M0–M7 output is English-only by design; do not add
   user-facing strings to the GUI before the i18n layer lands.
9. **Never leave temporary files in the repository**, and **never `git
   commit` or push** unless explicitly requested by the user.
10. **License hygiene:** see [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md).
    No MMANA-GAL code/assets; FilterBench reuse keeps Apache-2.0 attribution;
    external NEC/FMM libraries are license-verified before integration.

## 2. Development Environment & Commands

- **Python:** 3.12+ managed via `uv` (`.python-version` pins 3.12).
- **Headless execution:** `QT_QPA_PLATFORM=offscreen` for GUI tests,
  `MPLBACKEND=Agg` for headless plot runs (from M2).

```bash
uv sync --group dev                  # core + dev deps (CPU-only)
uv sync --group dev --extra gui      # + PySide6 skeleton
uv run pytest -q                     # full suite (must be 100% green)
uv run ruff check src tests          # lint
QT_QPA_PLATFORM=offscreen uv run pytest tests/test_gui.py -v

# CLI smoke (M0)
uv run antfieldbench --help
uv run antfieldbench new /tmp/demo/dipole.afb.json && uv run antfieldbench check /tmp/demo/dipole.afb.json
```

GPU experiments (M3+) run on the RTX 4090 workstation with `--extra gpu`;
CPU-only operation must remain fully functional at all times.

## 3. Module Ownership Map (M0 state)

| Domain | Modules (`src/antfieldbench/`) | Tests (`tests/`) | Invariants |
|---|---|---|---|
| **Document IR & schema** | `model/document.py`, `io/project.py` | `test_schema.py` | Strict validation (finite, schema major, refs, pulses); atomic saves; round-trip identity |
| **Constants/units** | `constants.py` | `test_constants.py` | SI exactness; λ↔f round-trip |
| **Solver contract** | `solver/protocol.py` (+ `reference_dense/` M1) | `test_protocol.py` | One interface, canonical `Solution`; provenance fields |
| **CLI** | `cli.py` | `test_cli.py` | Exit codes 0/2/3/130; upfront validation; honest stubs name their milestone |
| **GUI skeleton** | `ui/main_window.py` | `test_gui.py` | PySide6 importable ONLY inside `ui/`; offscreen clean |
| **Benchmark cards** | `benchmarks/` | `test_benchmark_cards.py` | Immutable schema `benchmark-card@0.1`; finite expected values; positive tolerances |
| **Planned** | `discretization/`, `formulation/`, `operators/`, `preconditioners/`, `solution/`, `fields/`, `validation/`, `analysis/`, `visualization/`, `reporting/` | (per milestone) | Boundaries per PLAN.md §3.3; no leakage rule §1.6 |

## 4. Mandatory Workflow: Modify → Update → Prove

### 4.1 Numerics, formulation, or kernels
1. Check the frozen conventions first (docs/NUMERICAL_CONVENTIONS.md);
   formulation changes require a new formulation version + updated cards —
   never combine formulation, precision, and algorithm changes in one
   experiment (PLAN.md §3.1).
2. Cross-verify against an independent oracle (analytical card, convergence
   series, power invariant, or NEC-family comparison).
3. Add the paired tamper/negative test.
4. Update cards, conventions doc, and benchmark reports in the same change.

### 4.2 Schema / file formats
1. Bump the schema major only with migration hooks for N and N−1
   (docs/FILE_FORMATS.md §7); unknown majors are honest refusals.
2. Every save re-validates; every load rejects NaN/Inf constants at parse.
3. Round-trip tests (save → load → identical model) plus tamper tests
   (corrupted JSON, wrong schema, dangling refs) in `test_schema.py`.

### 4.3 CLI flags / subcommands
1. Validate all inputs upfront (rc 2, `error:` on stderr); no early returns
   bypassing post-processing.
2. Update [docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md) and
   `tests/test_cli_audit.py` (from M2) in the same change.
3. From M8: sync the GUI command builder (CLI ↔ GUI parity test).

### 4.4 GUI, presets, charts (from M8)
1. No PySide6 import outside `ui/` (enforced by test).
2. EN/RU catalogs updated together; leak-audit tests.
3. PyVista/VTK objects never cross into solver/model code.

### 4.5 Version bumps
Update in one change: `pyproject.toml`, `src/antfieldbench/__init__.py`,
README artifact examples, and (from M9) packaging version files. CI reads the
version dynamically from `pyproject.toml`.

## 5. Milestone Gates (summary — details in PLAN.md §7)

- **M0 (this scaffold):** clean install, CPU-only tests green, schema v0
  validation, benchmark-card format + starter cards, conventions spec,
  dependency inventory.
- **M1:** formulation frozen; dense CPU FP64 reference passes cards 001–003
  within card tolerances + tamper suite.
- **M2+:** per PLAN.md §7 — fields, GPU baselines, precision modes,
  matrix-free, FMM/hierarchical, bake-off, product GUI, hardening.

A milestone is not "done" until its full test suite is green, docs are
synchronized, and benchmark evidence exists for every capability claim.