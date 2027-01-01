# AGENTS.md — EMFieldBench Engineering, Modification & Verification Guide

Mandatory rules for **modifying code, updating features, and proving
correctness** in EMFieldBench. Applies to all coding agents and human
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
   `src/emfieldbench/ui/`; the core depends only on numpy/scipy (+ matplotlib
   from M2).
7. **Documentation stays synchronized — BOTH repo `.md` docs AND the wired
   bilingual in-app help (`ui/context_help.py`, `ui/docs_dialog.py`).** Every
   feature, formulation, CLI flag, module, preset, export, or workflow change
   updates the affected Markdown (`README.md`, `docs/*.md`, `AGENTS.md`,
   benchmark cards) in the same change. Stale docs count as an incomplete task.
8. **Localization (EN/RU):** UI chrome, Context Help, 6-tab Docs, and PDF
   reports are bilingual EN/RU (`test_m9c_i18n.py` leak-audit gated). CLI
   parity Logs and core solver diagnostics remain English by design.
9. **Never leave temporary files in the repository**, and **never `git
   commit` or push** unless explicitly requested by the user.
10. **License hygiene:** see [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md).
    Clean-room implementation only (no proprietary third-party code or assets);
    external NEC/FMM libraries are license-verified before integration.

## 2. Development Environment & Commands

- **Python:** 3.12+ managed via `uv` (`.python-version` pins 3.12).
- **Headless execution:** `QT_QPA_PLATFORM=offscreen` for GUI tests,
  `MPLBACKEND=Agg` for headless plot runs.

```bash
uv sync --group dev                        # core + dev deps (CPU-only)
uv sync --group dev --extra gui            # + PySide6 + PyVista/VTK desktop GUI
uv sync --group dev --extra gui --extra ai # + optional MCP server extra
uv run pytest -q                           # full suite (must be 100% green)
uv run ruff check src tests                # lint
QT_QPA_PLATFORM=offscreen uv run pytest tests/test_gui.py tests/test_context_help_and_docs.py -v

# CLI smoke
uv run emfieldbench --help
uv run emfieldbench new /tmp/demo/dipole.emfb.json && uv run emfieldbench check /tmp/demo/dipole.emfb.json
```

CUDA experiments run on NVIDIA hosts with `--extra gpu` (Apple Silicon uses
`gpu_metal` natively); CPU-only operation must remain fully functional at all times.

## 3. Module Ownership Map (`v0.3.0`)

Complete file-by-file catalog: [docs/MODULES_REFERENCE.md](docs/MODULES_REFERENCE.md).

| Domain | Modules (`src/emfieldbench/` & `native/`) | Primary Tests (`tests/`) | Invariants |
|---|---|---|---|
| **Document IR & schema** | `model/document.py`, `model/builders.py`, `presets.py`, `io/project.py` | `test_schema.py`, `test_m9s_presets.py` | Strict validation (finite, schema major, refs, pulses); atomic saves; 113 presets hash-verified |
| **Constants/units & core** | `constants.py`, `core/{native_rust,parallel,revisions}.py`, `native/emfieldbench_native/` | `test_constants.py`, `test_native_rust.py`, `test_cpu_parallel.py`, `test_revisions.py` | SI exactness; Rust ABI v3 FP64 parity `< 1e-12` + pure-Python fallback |
| **Formulations & solvers** | `discretization/`, `operators/`, `formulation/` (PWS, RWG, PMCHWT, 2.5D MPIE, 22 RF materials), `solver/` (13 backends) | `test_protocol.py`, `test_m7_selection.py`, `test_rwg_hmat_solver.py`, `test_afb15_dielectric_mom.py` | One `SolverBackend` protocol, canonical `Solution`; provenance fields; honest refusals |
| **Fields, analysis & trust** | `fields/`, `analysis/` (`convergence.py`, `trust.py`, `multiport.py`, `tdr.py`, `tolerance.py`, `limits.py`…), `benchmarks/` | `test_afb14_trust_convergence_benchmarks.py`, `test_benchmark_cards.py` | 9/9 v2 cards + 9 SHA-256 hardware cards; power balance & reciprocity gates |
| **CLI, AI Copilot & MCP** | `cli.py` (35 subcommands), `mcp_server.py`, `ai/` (26 tools, 18 `/` commands, 8 MCP installers) | `test_cli.py`, `test_mcp_server.py` | Exit codes 0/2/3/130; upfront validation; atomic guard refusals |
| **GUI & in-app help** | `ui/` (`main_window.py`, `context_help.py`, `docs_dialog.py`, `i18n.py`, `theme.py`…) | `test_gui.py`, `test_context_help_and_docs.py`, `test_m9c_i18n.py` | PySide6/PyVista importable ONLY inside `ui/`; EN/RU leak-scan clean |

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
2. Update [docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md),
   `src/emfieldbench/ui/docs_dialog.py`, and `tests/test_cli.py` in the same change.
3. Keep the GUI command builder & Logs tab synchronized (CLI ↔ GUI parity test).

### 4.4 GUI, presets, charts
1. No PySide6 import outside `ui/` (enforced by test).
2. EN/RU catalogs updated together; leak-audit tests (`test_m9c_i18n.py`,
   `test_context_help_and_docs.py`).
3. PyVista/VTK objects never cross into solver/model code.

### 4.5 Version bumps
Update in one change: `pyproject.toml`, `src/emfieldbench/__init__.py`,
README artifact examples, and packaging version files (`packaging/version_info.txt`).
CI reads the version dynamically from `pyproject.toml`.

## 5. Milestone Gates (summary — details in PLAN.md §7 & ROADMAP.md)

- **M0–M9+, `v0.2.0` (`AFB-01`…`AFB-10`), `v0.3.0` (`AFB-11`…`AFB-15`):**
  Shipped and verified (`1,062` tests, 9/9 v2 cards, 9 SHA-256 measured hardware
  cards, Rust native kernels, 40k-edge 3D H-Matrix, Metal/CUDA GPUs, PMCHWT &
  2.5D multilayer PCB MoM, bilingual GUI + 35-command CLI + 26-tool MCP).
- **M11 (`v0.4.0`):** External volumetric FEM/FDTD adapters (`Palace` / `openEMS`,
  `AFB-16`) & commercial PCB/enclosure/chip EDA integrations (`AFB-18`).
- **M12 (`v1.0+`):** First-party native Rust/Metal/CUDA 3D FEM & FDTD (`AFB-17`).

A milestone is not "done" until its full test suite is green, docs are
synchronized, and benchmark evidence exists for every capability claim.