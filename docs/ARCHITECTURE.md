# AntFieldBench — Proposed Architecture

> **Governance note (post plan-revision):** the master plan —
> [PLAN.md](../PLAN.md), *"GPU + Scalable MoM Revision"* — **governs** solver
> strategy (§4 strategies A–I), module boundaries (§3.3), the verification
> pyramid (§6), the roadmap (M0–M9, §7), and the visualization decision
> (§9: **PyVista + VTK + PyVistaQt**). The module map (§11), solver section
> (§4), and milestone tags below are from the **first planning round** and will
> be reconciled with PLAN.md at M0; where they differ, **PLAN.md wins**.
> Still authoritative here: the layering principles (§1), CLI command surface
> (§8), and the I/O boundary rules (§6).

Mirrors the FilterBench architecture contract (strict headless core / optional
GUI / CLI parity / self-verifying pipelines), specialized for MoM antenna
analysis. FilterBench itself is a read-only reference and is never modified.

---

## 1. Architectural principles (inherited from FilterBench)

1. **Strict Headless Core / Optional GUI Boundary** — all physics, solving,
   field integration, optimization, I/O depend only on `numpy`, `scipy`,
   `matplotlib`. `PySide6` lives exclusively in `src/antfieldbench/ui/` behind the
   `[gui]` extra.
2. **Self-Verifying Pipelines** — no impedance, pattern, near-field, or
   optimization result ships without an independent cross-check (analytical
   oracle, convergence, power balance, NEC cross-validation) and a paired
   tamper/negative test.
3. **Single Source of Truth for Specifications & Commands** — the GUI builds the
   `AntennaDocument` from live widgets on every action and renders the exact
   reproducible `antfieldbench …` CLI command in the Logs tab (CLI ↔ GUI parity).
4. **UI-Agnostic Intermediate Representations** — one document IR consumed by
   table editor, 3D viewport, wire editor, SVG/PNG figure renderers, and the
   PDF dossier renderer.
5. **Honest refusals** — ill-posed models (crossed wires, disconnected feed,
   segment ≪ λ/1000, singular matrix) raise named errors; never silent fixes.

## 2. Layered system architecture

```mermaid
flowchart TD
    subgraph L5["Layer 5 — Frontends & Packaging"]
        CLI["cli.py (new/check/solve/sweep/farfield/nearfield/optimize/export/convert/gui)"]
        GUI["ui/ PySide6 workbench (EN/RU, dark/light)"]
        PKG["packaging/ + runtime.py (Win exe / macOS dmg / Linux AppImage)"]
    end

    subgraph L4["Layer 4 — Verification, Visualization & I/O"]
        VER["verification.py (oracle gates, convergence, tamper harness)"]
        PLOT["plotting.py (Z/SWR/Gain/F-B, 2D cuts, currents)"]
        VIEW3D["viewers/ (3D FF, near-field, geometry viewport IR)"]
        PDF["pdf_report.py (EN/RU vector dossier)"]
        IOF["io/ (.afb.json project, .maa, NEC .in, CSV, Touchstone, .nfd-class NF)"]
    end

    subgraph L3["Layer 3 — Analysis & Synthesis"]
        SWEEP["sweep.py (speculation/all/detail/resonance/grid)"]
        FIELD["fields.py (far-field integrals, NF grid, gain/F-B/HPBW)"]
        OPT["optimizer.py (variables, association, goals, history)"]
        CMP["compare.py (snapshot overlay + metric diff)"]
        HFC["hf_components.py (coil, LC/hairpin/stub/line match)"]
    end

    subgraph L2["Layer 2 — Solvers"]
        MOM["mom/ reference kernel (numpy/scipy sparse MoM)"]
        ACC["solver backends (optional accelerated: Cython/Rust/open-NEC)"]
    end

    subgraph L1["Layer 1 — Core Model (src/antfieldbench/core/)"]
        DOC["document.py (AntennaDocument IR)"]
        WIRE["wire.py / segment.py (geometry, tapering segmentation)"]
        SRC["source.py / load.py (delta-gap pulses, RLC/trap/S-loads)"]
        GND["ground.py (perfect images / real half-space, layers)"]
        EQN["equation.py (R/I/F constants, +-*/() )"]
        GRAPH["connectivity.py (junction graph, auto-check, BVH)"]
    end

    L5 --> L4
    L5 --> L3
    L4 --> L3
    L3 --> L2
    L2 --> L1
```

## 3. Core data model (Layer 1)

```python
AntennaDocument:            # single source of truth, JSON-serializable
  meta:        ProjectMeta  # name, unit_mode (m|lambda), freq_hz, schema
  antennas:    list[AntennaModel]      # PRO merge = n antennas in one doc
  ground:      GroundSpec   # mode, layers[(eps, sigma_mSm)], add_height_m, virtual
  setup:       SolveSetup   # zref_ohm, fb_rear_sector_deg, seg defaults, tolerances
  # AntennaModel:
  wires:       list[Wire]           # p1, p2 (Vec3), radius_m (signed), seg_mode,
                                    # seg params (DM1, DM2, SC, EC) | explicit
  sources:     list[Source]         # wire ref + pulse convention (C|B|E + offset),
                                    # voltage_v, phase_deg
  loads:       list[Load]           # kind: RLC | TRAP(L,C,Q) | RjX | LAPLACE(A[],B[])
                                    # + wire/pulse placement
  # Wire geometry keeps MMANA semantics:
  #   equal-endpoint XYZ  => connected junction
  #   radius == 0         => insulated link
  #   radius < 0          => taper marker (absolute value used)
```

- `equation.py`: cell-level expressions (`5*R/8`, `30*F`, `(1+5)*2`) evaluated
  at edit time; both expression string and resolved value persisted.
- `connectivity.py`: junction graph (union-find on exact-coordinate endpoints),
  element grouping, island detection, and the auto-check suite:
  segment–segment intersection (cKDTree/BVH), duplicate wires, source on
  disconnected end, wires below ground-proximity threshold, radius/segment
  ratio guards (segment < λ/1000, segment/radius > 4:1 warnings).
- `segment.py`: tapering segmentation implementing MMANA DM1/DM2/SC/EC exactly
  (so `.maa` imports reproduce identically) + modern auto mode
  (default λ/10, refinement near junctions/bends/feeds).

## 4. Solver layer (Layer 2)

### 4.1 Reference kernel (`mom/`, pure Python)

- **Equation:** thin-wire EFIE, pulse basis + sinusoidal Galerkin testing
  (MININEC/NEC2 algorithm family; public-domain references only).
- **Assembly:** vectorized pairwise segment-pair integrals → complex sparse
  `Z` (CSR); loads added to diagonal; delta-gap excitation vector at pulse.
- **Ground:** perfect ground = PEC image theory (MMANA Z semantics). Real
  ground has two Z semantics selected by `setup.ground_impedance_mode`:
  `"pec"` (default, M2d-A) = reflection-coefficient model (MININEC/MMANA
  semantics): Z keeps the perfect-ground PEC image, the half-space (εr, σ)
  enters the fields only through Fresnel coefficients of direct + image
  rays (`formulation/ground.py`; single homogeneous half-space, wires
  standing clear of the plane); `"sommerfeld"` (M2d-B) = NEC2 gn-2 compose
  semantics: ground loss enters Z as `z = z_free + C₂·(image block) − Q`
  (`formulation/sommerfeld.py` — TD-316 eqs 123/136–172, math core ported
  with attribution from momwire MIT; contact-capable, sub-plane refused).
  Multi-layer ground is still pending; the explicit flag documents the
  semantic choice.
- **Solve:** `scipy.sparse.linalg.splu` (factorized; reused across frequency
  sweeps where the matrix is frequency-independent enough, rebuilt when
  kernel/loads change).
- **Solution object:** segment currents (complex), Zin per source, accepted /
  radiated / dissipated power, solver diagnostics (conditioning, iterations).

### 4.2 Backend protocol (superseded by PLAN §3.2)

Canonical contract from the revised plan:

```python
SolverBackend.solve(problem: SolveProblem, options: SolverOptions) -> Solution
```

- `SolveProblem`: canonical geometry/connectivity, discretization &
  basis/testing definitions, frequency & excitation, loads & ground, numerical
  conventions, requested outputs — immutable and serializable.
- `Solution`: complex segment currents, feed-point V/I and Zin, diagnostics &
  convergence history, precision/backend/algorithm metadata, model/problem hash
  and reproducibility metadata (PLAN §9 provenance).
- A common field engine consumes `Solution` and returns the canonical
  `FieldDataset`; a backend may accelerate field evaluation but must return the
  same schema.
- No solver-specific matrix representation, CUDA pointer, CuPy array, or VTK
  object leaks into the document or persisted model (PLAN §3.3).

Backends form the strategy portfolio (PLAN §4 A–I): dense CPU FP64 reference →
dense GPU FP64 → mixed precision/Tensor Core → matrix-free Krylov → FMM/MLFMA →
hierarchical low-rank → FFT where applicable → external NEC adapter. Any
backend earns the right to serve results only through the benchmark &
confirmation program (PLAN §5); parity/equivalence tolerances are
observable-specific, not a single global threshold.


### 4.3 Field integration (`fields.py`, Layer 3)

- Far field: radiation integral over solved currents on user grids —
  2D cuts default az 1° / el 0.1° (MMANA parity), 3D grid step configurable
  (PRO parity, 0.5°…); polarization decomposition Eθ/Eφ → V/H/Total/Superposed;
  gain dBi & dBd, F/B (configurable rear sector), HPBW, sidelobe table.
- Near field: Cartesian grid (start/stop/step × X/Y/Z), E and H vectors from
  vector/magnetic potential integrals of segment currents; scales dB /
  linear / dBµV + normalized/auto/selected-slice options (PRO parity).

## 5. Analysis layer (Layer 3)

- `sweep.py`: frequency-characteristics engine with MMANA modes —
  **Speculation** (linear R/Ga/F-B approx + series-resonance jX/SWR approx),
  **All-points** (5), **Detail** (21), **Resonance** (fo search), plus modern
  arbitrary-grid mode; results cached per (model-hash, f-grid).
- `optimizer.py`: variable table (MMANA taxonomy: wire coords/radius, polar
  len/az/el, element params, loads, height, frequency, source V/phase, stack
  spacing), **association** expressions (±link, `1*1.05`-style formulas),
  weighted goals (jX, SWR, gain, F/B, elevation, current, matching, arbitrary
  Z target with `*` ignore markers), multi-band, pitch/min/max with `#var`
  bounds; engine = coordinate descent (MMANA-like, predictable) with optional
  `scipy.optimize` polish; full history log with restore; runs in a worker
  thread (non-blocking GUI), cancellable.
- `compare.py`: snapshot registry; overlay of 2D cuts / 3D surfaces / Z-SWR
  curves + numeric diff table (Δgain, Δfo, ΔSWR…).
- `hf_components.py`: resonance L/C, single-layer coil designer (verified vs
  Wheeler/Nagaoka closed forms), LC/hairpin/capacitive match, stub match
  (shorted/open + line library Vf/Z0), series-section line match, Q-match —
  each design **re-simulated as loads on the antenna model** through the same
  solver (self-verifying, a modern upgrade over MMANA's standalone formulas).

## 6. I/O & persistence (Layer 4) — see also FILE_FORMATS.md

- `io/project.py`: `.afb.json` schema-validated project (model + setup +
  results snapshots + optimizer history) — FilterBench `project.py` pattern.
- `io/maa.py`: clean-room `.maa` reader/writer (sections `***Wires***`,
  `***Source***`, `***Load***`, `Segmentation`, `G/H/M/R/AzEl/X`, comments).
- `io/nec_cards.py`: NEC2-style card export for cross-validation.
- `io/exports.py`: CSVs (currents / near field / far-field gain / freq
  characteristics — MMANA column layouts), Touchstone `.s1p`, PNG/SVG.
- `io/nf.py`: near-field file format (own documented format; `.nfd`
  best-effort writer later).
- `settings.py` / `runtime.py`: adapted from FilterBench (frozen/portable data
  dirs, theme, language, defaults).

## 7. GUI (Layer 5, `ui/`)

PySide6 workbench, dark/light EDA theme, EN/RU (`i18n.py` adapted), wired
in-app help (`docs_dialog.py` pattern). Layout keeps MMANA-GAL's mental model:

| Panel | Contents |
|---|---|
| **Geometry** tab | wire table (auto-complete rows, equation bar, λ toggle), source/load sub-tables, toolbar: wire scale, S&R, round, stack, auto-check |
| **View** tab | 3D viewport: wires, segments, current arrows/colors (vertical red / horizontal blue MMANA convention), zoom/rotate, wire pick → table sync |
| **Calculate** tab | frequency, ground panel (mode, layers, add height), Zref, Start; result readout Z/SWR/Ga/F-B; Plots button |
| **Plots** window | Z (R, jX), SWR, Gain/F-B tabs; bandwidth box; Speculation/All/Detail/Resonance buttons; print/export |
| **Far Field** window | 2D az/el cuts + measurement vectors; **3D** window (PRO parity: scales, slices, grid step, antenna overlay) |
| **Near Field** window | grid calc dialog, E/H, scales, X/Y/Z slice cursors, viewer mode for saved files |
| **Wire / Element editors** | modal windows (multi-view wire editing; parametric element table) |
| **Optimization** window | variable table w/ association, goal sliders, bands, log + step restore, live view |
| **Compare** window | snapshot picker, overlay plots, diff table |
| **Tools** menu | HF components, library browser, presets, settings, language |
| **Logs** tab | every action's exact CLI command (parity), solver diagnostics, errors w/ jump-to-wire |

Threading: solves/optimization run in `QThread` workers; document mutations go
through the undo command stack; no GUI import outside `ui/` (enforced by test).

## 8. CLI (Layer 5)

```
antfieldbench new        model.afb.json [--from-maa file.maa]
antfieldbench check      model.afb.json            # connectivity/intersection/quality report
antfieldbench solve      model.afb.json --freq 14.05e6 [--json out.json]
antfieldbench sweep      model.afb.json --band 14.0-14.35 [--mode detail|all|speculation|resonance|grid]
antfieldbench farfield   model.afb.json --freq … --grid az:1,el:0.1 [--csv/--png/--json]
antfieldbench nearfield  model.afb.json --box xmin..xmax,… --steps … --field E|H|EH
antfieldbench optimize   model.afb.json --goals swr,gain --variables vars.json [--history]
antfieldbench export     model.afb.json --touchstone z.s1p --csv … --nec cards.in --pdf report.pdf
antfieldbench convert    in.maa out.afb.json | in.afb.json out.maa
antfieldbench gui        [model.afb.json]
```

Rules inherited from FilterBench CLI contract: upfront validation (NaN/inf,
negative radii, unknown pulse refs → `rc=2` + `error:` on stderr), no early
returns bypassing post-processing, machine-readable `--json`, exit codes
documented, every flag mapped to a GUI control (parity test).

## 9. Verification pyramid (adapted FilterBench 6-layer)

1. **Analytical oracles:** λ/2 dipole, λ/4 monopole (perfect ground), small
   loop closed forms, transmission-line references.
2. **Convergence:** segment-refinement asymptotics (Z, gain, F/B) with stated
   tolerances; tapering-vs-uniform segmentation comparison.
3. **Physics invariants:** power balance (accepted = radiated + dissipated),
   reciprocity (two-source), load passivity, ground-image symmetry checks.
4. **External cross-validation:** NEC-card export → open NEC2-class solver →
   documented tolerances (ground-semantics aware).
5. **CLI/GUI/parity & localization audits:** command parity, RU/EN leak scans,
   offscreen GUI renders.
6. **Tamper suite:** every oracle paired with a broken variant that must fail.

## 10. Packaging & CI (adapted from FilterBench)

- uv + hatchling, `src/antfieldbench` layout, `[gui]` extra (PySide6).
- PyInstaller: Windows portable `.exe` (+zip, SHA256SUMS), macOS `.app`/`.dmg`
  (arm64/x86_64), Linux `.AppImage`/`.tar.gz` + desktop entry.
- GitHub Actions: test matrix (offscreen Qt), build workflows per platform,
  version read from `pyproject.toml` (single source).
- Data dirs: `~/.antfieldbench/` (installed) / beside-binary (portable), per
  `runtime.py` pattern.

## 11. Repository layout (proposed)

```
AntFieldBench/
  PLAN.md  README.md  AGENTS.md  LICENSE  NOTICE
  pyproject.toml  uv.lock
  src/antfieldbench/
    __init__.py  cli.py
    core/            document.py wire.py segment.py source.py load.py
                     ground.py equation.py connectivity.py units.py
    mom/             kernel.py assembly.py basis.py ground_kernel.py
                     backend.py solution.py
    fields.py  sweep.py  optimizer.py  compare.py  hf_components.py
    io/              project.py maa.py nec_cards.py exports.py nf.py touchstone.py
    verification.py  plotting.py  pdf_report.py  presets.py  settings.py  runtime.py
    ui/              main_window.py geometry_table.py view3d.py plots_window.py
                     farfield_window.py nearfield_window.py wire_editor.py
                     element_editor.py optimize_window.py compare_window.py
                     tools_dialogs.py docs_dialog.py i18n.py theme.py
  tests/             test_mom_oracles.py test_ground.py test_segmentation.py
                     test_maa_roundtrip.py test_sweep.py test_fields.py
                     test_optimizer.py test_cli_audit.py test_gui.py test_i18n.py …
  docs/              PLAN.md FEATURE_PARITY.md ARCHITECTURE.md FILE_FORMATS.md
                     MATH_REFERENCE.md (later) CLI_REFERENCE.md (later) …
  packaging/  .github/workflows/
```
