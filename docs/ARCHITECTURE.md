# EMFieldBench — System Architecture (`v0.3.0`)

> **Status:** Shipped `v0.3.0` architecture (`M0–M10`, `AFB-01`…`AFB-15`).
> Built around a strict **Headless Core + Optional GUI + CLI Parity + Self-Verifying
> Pipeline** contract specialized for full-wave Method-of-Moments (MoM) wire, 3D
> solid metallic surface, homogeneous 3D dielectric, and 2.5D multilayer PCB
> electromagnetic analysis. For the complete file-by-file module catalog, see
> [MODULES_REFERENCE.md](MODULES_REFERENCE.md).

---

## 1. Architectural principles

1. **Strict Headless Core / Optional GUI Boundary** — all physics, solving,
   field integration, optimization, I/O depend only on `numpy`, `scipy`,
   `matplotlib`. `PySide6` lives exclusively in `src/emfieldbench/ui/` behind the
   `[gui]` extra.
2. **Self-Verifying Pipelines** — no impedance, pattern, near-field, or
   optimization result ships without an independent cross-check (analytical
   oracle, convergence, power balance, NEC cross-validation) and a paired
   tamper/negative test.
3. **Single Source of Truth for Specifications & Commands** — the GUI builds the
   `AntennaDocument` from live widgets on every action and renders the exact
   reproducible `emfieldbench …` CLI command in the Logs tab (CLI ↔ GUI parity).
4. **UI-Agnostic Intermediate Representations** — one document IR consumed by
   table editor, 3D viewport, wire editor, SVG/PNG figure renderers, and the
   PDF dossier renderer.
5. **Honest refusals** — ill-posed models (crossed wires, disconnected feed,
   segment ≪ λ/1000, singular matrix) raise named errors; never silent fixes.

## 2. Layered system architecture

```mermaid
flowchart TD
    subgraph L5["Layer 5 — Frontends, AI/MCP & Packaging"]
        CLI["cli.py (35 subcommands)"]
        MCP["mcp_server.py + ai/ (26 EM tools, 5 guides, 9 prompts, 8 installers)"]
        GUI["ui/ PySide6 + PyVista/VTK workbench (EN/RU, 5 themes + 8 schemes)"]
        PKG["packaging/ + runtime.py (macOS dmg / Win portable / Linux AppImage)"]
    end

    subgraph L4["Layer 4 — Verification, Benchmarks & I/O"]
        VER["analysis/convergence.py + trust.py (Verify Mesh ~1.4x, Validity Audit)"]
        BMK["benchmarks/ (9 v2 cards + 9 SHA-256 hardware cards)"]
        IOF["io/ (.emfb.json, .maa, .stl/.obj CAD, .s1p/.sNp, CSV/XLSX, PDF)"]
    end

    subgraph L3["Layer 3 — Fields & RF Analysis"]
        FLD["fields/ (2D/3D far-field, near-field, CP AR, PEC/Fresnel)"]
        ANA["analysis/ (sweep, match, optimize, S-params/MIMO, TDR, waterfall, tolerance, feedline)"]
    end

    subgraph L2["Layer 2 — Formulations, Solvers & Native Kernels"]
        FRM["formulation/ (PWS-3.0, RWG-3D, PMCHWT, 2.5D MPIE, 22 RF materials, Sommerfeld)"]
        SLV["solver/ (13 backends: galerkin_pws, rwg_surface, hmat 40k, multilayer_25d_mom, pmchwt_rwg, gpu_metal, gpu_dense, nec2c)"]
        NAT["native/emfieldbench_native/ (Rust ABI v3) + core/parallel.py"]
    end

    subgraph L1["Layer 1 — Core Model & Discretization"]
        DOC["model/ (AntennaDocument IR, 34 builders, 113 presets, ground profiles)"]
        SEG["discretization/segment.py + operators/junction.py (KCL, guards)"]
        REV["core/revisions.py (in-file Git DAG)"]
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
  # Wire geometry semantics:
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
- `segment.py`: tapering segmentation implementing DM1/DM2/SC/EC exactly
  (so legacy `.maa` imports reproduce identically) + modern auto mode
  (default λ/10, refinement near junctions/bends/feeds).

## 4. Solver layer (Layer 2)

### 4.1 Reference kernel (`mom/`, pure Python)

- **Equation:** thin-wire EFIE, pulse basis + sinusoidal Galerkin testing
  (MININEC/NEC2 algorithm family; public-domain references only).
- **Assembly:** vectorized pairwise segment-pair integrals → complex sparse
  `Z` (CSR); loads added to diagonal; delta-gap excitation vector at pulse.
- **Ground:** perfect ground = PEC image theory. Real
  ground has two Z semantics selected by `setup.ground_impedance_mode`:
  `"pec"` (default, M2d-A) = reflection-coefficient model (MININEC PEC-image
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
  2D cuts default az 1° / el 0.1°, 3D grid step configurable
  (0.5°…); polarization decomposition Eθ/Eφ → V/H/Total/Superposed;
  gain dBi & dBd, F/B (configurable rear sector), HPBW, sidelobe table.
- Near field: Cartesian grid (start/stop/step × X/Y/Z), E and H vectors from
  vector/magnetic potential integrals of segment currents; scales dB /
  linear / dBµV + normalized/auto/selected-slice options (PRO parity).

## 5. Analysis layer (Layer 3)

- `sweep.py`: frequency-characteristics engine with standard sweep modes —
  **Speculation** (linear R/Ga/F-B approx + series-resonance jX/SWR approx),
  **All-points** (5), **Detail** (21), **Resonance** (fo search), plus modern
  arbitrary-grid mode; results cached per (model-hash, f-grid).
- `optimizer.py`: variable table (wire coords/radius, polar
  len/az/el, element params, loads, height, frequency, source V/phase, stack
  spacing), **association** expressions (±link, `1*1.05`-style formulas),
  weighted goals (jX, SWR, gain, F/B, elevation, current, matching, arbitrary
  Z target with `*` ignore markers), multi-band, pitch/min/max with `#var`
  bounds; engine = predictable coordinate descent with optional
  `scipy.optimize` polish; full history log with restore; runs in a worker
  thread (non-blocking GUI), cancellable.
- `compare.py`: snapshot registry; overlay of 2D cuts / 3D surfaces / Z-SWR
  curves + numeric diff table (Δgain, Δfo, ΔSWR…).
- `hf_components.py`: resonance L/C, single-layer coil designer (verified vs
  Wheeler/Nagaoka closed forms), LC/hairpin/capacitive match, stub match
  (shorted/open + line library Vf/Z0), series-section line match, Q-match —
  each design **re-simulated as loads on the antenna model** through the same
  solver (self-verifying, beyond standalone analytical formulas).

## 6. I/O & persistence (Layer 4) — see also FILE_FORMATS.md

- `io/project.py`: `.emfb.json` schema-validated project (model + setup +
  results snapshots + optimizer history).
- `io/maa.py`: clean-room `.maa` reader/writer (sections `***Wires***`,
  `***Source***`, `***Load***`, `Segmentation`, `G/H/M/R/AzEl/X`, comments).
- `io/nec_cards.py`: NEC2-style card export for cross-validation.
- `io/exports.py`: CSVs (currents / near field / far-field gain / freq
  characteristics), Touchstone `.s1p`/`.sNp`, PNG/SVG.
- `io/nf.py`: near-field file format (own documented format; `.nfd`
  best-effort writer later).
- `settings.py` / `runtime.py`: portable & per-user data dirs, theme,
  language, and solver defaults.

## 7. GUI (Layer 5, `ui/`)

PySide6 + PyVista/VTK workbench, **5 studio themes** (`Dark`, `Dark Gray`,
`Sodium Vapor 589 nm`, `Light`, `Light Gray`) + **8 accent color schemes**,
bilingual EN/RU (`ui/i18n.py`), Left **Context Help** (`Shift+F1`), Right **AI
Copilot**, and 6-tab bilingual **Docs** (`F1`, `ui/docs_dialog.py`):

| Panel | Contents |
|---|---|
| **Geometry** tab | wire table (dimensions, Excel/CSV I/O, multi-select scaling), 4-viewport Hybrid CAD wire/surface editor, and for 3D surfaces/PCBs: interactive multilayer **Stackup** editor (22 RF materials, `Std h [mm]` chips) & parametric sizing |
| **Elements** tab | unified Add/Build wizard (telescoping tubes, parametric curves), interactive Circuit Schematic, 9-column Lumped Loads table, Vector Phasing / Beam Alignment |
| **Ground** tab | Free / PEC / Real ground (10 ITU-R P.527 profiles + Sommerfeld), radials, 3D Move/Rotate steppers |
| **Solve / Sweep** tab | backend picker (`auto` + 13 backends), Compare Solvers, 1-click **Verify Mesh & Trust**, Reference Plane coax/balun bar, Limit Masks, frequency sweep table |
| **Presets** tab | **113 built-in presets across 11 groups** (incl. 14 `Trusted` Dielectric & PCB Substrates) + `+`/`−` custom user presets |
| **History** tab | in-file Git-like revision DAG (Commit, Branch, Checkout, metric/geometry diff card, pinned dashed chart overlays) |
| **Logs** tab | exact English `emfieldbench` CLI equivalent of every action (parity), solver provenance, diagnostics |
| **Results** pane (5 tabs) | **Pattern** (2D polar/elevation), **3D View** (`Pattern 3D | Currents | Mesh/Wires`, phase animation, hotspots, explode), **Smith** (interactive scrub + VNA `.s1p`), **Sweep** (R/jX/SWR, Limit Masks, TDR & Morlet CWT, 3D Waterfall, Dynamic Scrub), **Multi-Port / MIMO** (`S`/`Z`/`Y`, `.sNp`, ECC/DG/TARC, beam weights) |
| **Sidebars & Dialogs** | Left Context Help (`Shift+F1`), Right AI Copilot (`18 /` commands), CAD `.stl`/`.obj` import dialog, 3-tab Verify Mesh / Validity Audit / Hardware Benchmarks dialog, Tolerance/MC, Optimizer, Settings (incl. 8 one-click MCP installers) |

Threading: solves/sweeps/verifications run in `QThread` workers (`ui/workers.py`);
document mutations go through the undo command stack; no GUI import outside `ui/`
(enforced by `tests/test_gui.py`).

## 8. CLI (Layer 5 — 35 Subcommands)

All 35 CLI subcommands (`new`, `build`, `presets`, `import-mesh`, `solve`,
`farfield`, `sweep`, `nearfield`, `match`, `optimize`, `convert`, `report`,
`export`, `nec-export`, `bench`, `bakeoff`, `check`, `info`, `rev`,
`check-limits`, `feedline`, `s-params`, `tdr`, `param-sweep`, `tolerance`,
`pattern-waterfall`, `vna-import`, `align`, `verify-mesh`, `trust-audit`,
`hw-bench`, `materials`, `mie-rcs`, `mcp`, `gui`) are specified in full in
[docs/CLI_REFERENCE.md](CLI_REFERENCE.md).

CLI contract rules: upfront validation (NaN/inf, invalid radii, unknown pulse
refs → `rc=2` + `error:` on stderr), no early returns bypassing post-processing,
machine-readable `--json`, frozen exit codes (`0`/`2`/`3`/`130`), and strict
GUI ↔ CLI parity verified by tests.

## 9. Verification pyramid (6-layer)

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

## 10. Packaging & CI

- uv + hatchling, `src/emfieldbench` layout, `[gui]` extra (PySide6).
- PyInstaller: Windows portable `.exe` (+zip, SHA256SUMS), macOS `.app`/`.dmg`
  (arm64/x86_64), Linux `.AppImage`/`.tar.gz` + desktop entry.
- GitHub Actions: test matrix (offscreen Qt), build workflows per platform,
  version read from `pyproject.toml` (single source).
- Data dirs: `~/.emfieldbench/` (installed) / beside-binary (portable), per
  `runtime.py` pattern.

## 11. Repository layout (`v0.3.0`)

```
EMFieldBench/
  PLAN.md  ROADMAP.md  README.md  CHANGELOG.md  AGENTS.md  LICENSE  NOTICE
  pyproject.toml  uv.lock
  native/emfieldbench_native/    # zero-dep Rust ABI v3 cdylib (RWG, H-Matrix, PWS, Sommerfeld, FF)
  src/emfieldbench/
    __init__.py  cli.py  mcp_server.py  constants.py  presets.py  preset_references.py
    settings.py  runtime.py
    core/            native_rust.py  parallel.py  revisions.py
    model/           document.py  errors.py  hashing.py  builders.py  circuit.py
                     elements.py  ground_presets.py  parametric.py
    discretization/  segment.py
    operators/       junction.py
    formulation/     efie.py  pws.py  galerkin.py  rwg.py  rwg_meshes.py  rwg_satcom.py
                     rwg_arrays_patches.py  rwg_airborne.py  surface_layers.py
                     materials.py  pmchwt.py  substrate_25d.py  kernels.py  loads.py
                     conductor.py  ground.py  sommerfeld.py  radiation.py
    solver/          protocol.py  selection.py  galerkin_pws/  rwg_surface/  hmat/
                     multilayer_25d_mom/  pmchwt_rwg/  galerkin_dense/  gpu_metal/
                     gpu_dense/  matrix_free/  mixed_dense/  mixed_precision/
                     reference_dense/  nec2c/
    fields/          dataset.py  farfield.py  nearfield.py  pec_image.py
    analysis/        derived.py  sweep.py  matching.py  optimizer.py  hfcalc.py
                     bakeoff.py  limits.py  feedline.py  hotspots.py  multiport.py
                     tdr.py  param_scrub.py  tolerance.py  band_strip.py  waterfall.py
                     alignment.py  trace_math.py  array_taper.py  corporate_feed.py
                     convergence.py  trust.py
    ai/              tools.py  tools_core.py  tools_extended.py  web_tools.py  guides.py
                     config.py  client.py  context.py  commands.py  permissions.py
                     mcp_install.py
    benchmarks/      card.py  runner.py  hardware.py
    io/              project.py  maa.py  exports.py  wires_table.py  touchstone.py
                     cad_mesh.py  report.py
    ui/              main_window.py  context_help.py  docs_dialog.py  i18n.py  theme.py
                     copilot_panel.py  cad_import_dialog.py  verify_mesh_dialog.py …
  benchmarks/        cards/ (9 v2 cards)  hardware/ (9 SHA-256 measured cards)
  tests/             86 test_*.py files (1,062 tests)
  docs/              USER_GUIDE.md  ARCHITECTURE.md  MODULES_REFERENCE.md  CLI_REFERENCE.md
                     AI_MCP.md  HARDWARE_BENCHMARKS.md  NUMERICAL_CONVENTIONS.md …
  packaging/         PyInstaller specs, macOS/Windows/Linux build scripts, icons
  .github/workflows/ ci.yml  build-macos.yml  build-windows-portable.yml  build-linux.yml
```
