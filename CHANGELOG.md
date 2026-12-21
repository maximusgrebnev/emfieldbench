# Changelog

Format: milestone-level entries (commit-level detail lives in `git log`;
benchmark-card and numerical-conventions changes are governed by the
immutability rules in PLAN/AGENTS and not rewritten here).

## Unreleased (M9 in progress)

- Full codebase audit + FilterBench-grade GUI overhaul:
  - **Physics, fields & ground:** fixed real-ground near-field H reflection
    dyad (`D_H = -ρ_h(I - p̂p̂) + ρ_v p̂p̂`) and below-ground boundary tolerance;
    guarded lossless real-ground grazing (`eps_t=1`) and lower-hemisphere
    Brewster pole in `formulation/ground.py`; fixed far-field polar bases
    at zenith poles, zenith clamping, and broadside `sinc` cancellation in
    `fields/farfield.py` and `formulation/radiation.py`; fixed `FieldDataset`
    finiteness validation for `e_xyz` and far-field arrays; replaced grid-bin
    junction rounding with metric `cKDTree` + union-find clustering.
  - **Solvers & discretization:** fixed `gpu_dense` junction `T^H @ rhs`
    projection; fixed IEEE-754 RNE rounding, non-contiguous slices, and
    overflow checks in `mixed_precision/precision.py`; clamped
    `BandPreconditioner` width for small `N`; fixed GMRES inner stop
    (`/ nb`), final residual verification on `max_restarts=0`, `max_iterations`
    forwarding, and junction dense-band cap; fixed H-matrix ACA `used_rows`
    pool refill for rank > 16; fixed `nec2c` `B`/`E` pulse mapping,
    lambda-mode design-frequency scaling, per-antenna wire IDs, and punch
    error handling; added Laplace load near-pole guards and finite/non-zero
    feed-current guards across all solvers.
  - **Models, presets, analysis, I/O & CLI:** fixed `build_triangle`
    equilateral geometry, `build_fan` matched-segment center feed bridge
    (restoring dual-band resonance), `build_gp` tilt validation, and preset
    `_halfwave()` / `yagi_3el_20m` 2× factor bug; fixed `hfcalc` velocity
    factor formula; fixed `match_series_ladder` stale `z0` & exact Jacobian
    backtracking; fixed `io/report.py` global gain over ground (eliminating
    the `-296 dBi` horizon-null bug) and PDF metadata; updated Touchstone
    `.s1p` header to compliant `# Hz Z RI R 1`; fixed `cli.py` `--json`
    complex serialization, added `--freq` to `solve`/`farfield`, fixed
    `export` defaults, and enforced atomic writes across presets/settings/exports.
  - **GUI bug fixes & FilterBench-grade redesign:** fixed Smith chart
    constant-X circle centers `(1, ±1/x)`, `"0"` label, and marker cross;
    fixed `PatternPlot` open elevation-cut closure and NaN gap handling;
    fixed `view3d` pattern scalar wrap shear; fixed `viewport_qt` VTK Y-axis
    inversion and wire camera reset; fixed `hf_tools` swapped `(f, len)`
    arguments; fixed `main_window` Save As (`getSaveFileName`), `None` doc/gain
    crashes, stale candidate guards, and non-sequential wire IDs in ladder
    defaults; fixed `wire_editor` split refusal message and multi-antenna lookup;
    added `optimizer_dlg` parameter add/remove buttons. Redesigned the desktop
    workbench with 4 calibrated FilterBench-inspired themes (`Dark`, `Dark Gray`,
    `Light`, `Light Gray`), frosted HeaderBar, sync/pending/error banner,
    ground quick-editor, live embedded `Smith` and `Sweep` (R/jX/SWR) tabs,
    File ▸ Export menu, persistent `settings.py` + grouped-card `SettingsDialog`,
    and integrated 6-tab bilingual (EN/RU) `DocsDialog` (`F1`).
  - **Complex presets, top preset bar, auto-compute & quantitative 3D view:**
    added 4 new parametric builders (`build_moxon`, `build_quad`,
    `build_biquad`, `build_corner_reflector`) and elevated/ground options on
    `build_yagi`, expanding `BUILTIN_PRESETS` from 12 to 21 designs (tri-band
    fan, Moxon rectangle, 2-el Cubical Quad, 2.45 GHz BiQuad + 7-wire
    reflector, 5-el & 7-el Yagis, elevated 5-el Yagi over real ground, 14-wire
    90° Corner Reflector, and 10-el long-boom UHF Yagi). Placed a grouped
    FilterBench-style `PresetCombo` + `+`/`−` controls in the top HeaderBar;
    selecting a preset or pressing `▶ Solve` automatically computes solve,
    2D/3D patterns, Smith chart, and sweep in one pass, while heavy models
    (≥ 180 segments or ≥ 90 segments over real ground) compute a fast solve +
    2D/3D preview first and surface an amber banner with a 1-click button for
    the full sweep and fine 5° 3D grid. Upgraded `view3d.py` & `viewport_qt.py`
    with `Solid` / `Net (Grid)` / `Triangulated` / `Wireframe` meshes,
    5 colormaps (default `inferno`), selectable `20 / 30 / 40 dB` floor and
    `5° / 10°` angular grid, 3D X/Y/Z axes + equatorial & dBi reference rings
    + meridians, peak & top sidelobe 3D callouts, scaled physical antenna wire
    overlay, VTK scalar colorbar, `Iso / XY / XZ / YZ` camera presets, and an
    always-visible quantitative metrics HUD bar (`Max Gain`, `Peak θ/el/φ`,
    `Floor`, `F/B`, `HPBW Az/El`, `Sidelobe`, `Grid`).
  - **Refactored antenna editing, hybrid 2D/3D editor, on-chart Smith &
    smooth zoom:** added headless `model/elements.py` (real-world dimensions
    `L [m/cm/mm/λ]`, outer diameter `Ø [mm]`, physical bounding box, straight/
    attached/symmetric-or-whip auto-connected stepped-tube builders, and
    exact-XYZ `auto_connect_endpoints`); upgraded Geometry tab with live
    real-world summary bar, `L [m]` & `Ø [mm]` columns, `+ Element / Stepped…`
    dialog (`ui/element_dialog.py`), and `Auto-Connect`; refactored
    `ui/wire_editor.py` into a **Hybrid 2D+3D Editor** with interactive 3D
    perspective orbit/drag, axis-lock (`Free/X/Y/Z`), magnetic endpoint snap,
    real-world scale bars, and bidirectional Length/Ø controls; simplified
    chart toolbars to single segmented mode switches + one `↻ Compute` button
    with automatic recompute on tab/cut/mode switch for non-heavy models;
    moved all interactive Smith matching actions (`Resonate (jX)`,
    `Pad → Zref`, `Ladder…`, `Apply Match`, `Clear`, click/drag target, live
    hover impedance) directly onto the embedded Smith tab; replaced coarse
    stepped zooming with smooth 60 Hz damped continuous wheel/trackpad zoom +
    pan + double-click reset across `Viewport3D`, `SmithPlot`, `PatternPlot`,
    `SweepPlotCanvas`, and the Hybrid 2D/3D editor.
  - **Context-aware element builder, modal editor UX & 3D wire ID sync:**
    unified `AddElementDialog` into a single common element list (simplest
    first: Simple Wire, Attached Branch, Parasitic Director/Reflector, Stepped
    Tube, Closed Loop) with dynamic field adaptation and context-aware
    defaults (`suggest_element_defaults`, `auto_grid_step_m`) scaled to the
    existing antenna (mm/cm on SHF/UHF, m on HF, thin-wire `Δ/a` checks);
    upgraded `wire_editor.py` with compact ~280 px inspector, inline `+`/`−`
    add/remove element controls, click-on-wire selection across 2D & 3D,
    adaptive grid net + auto-connect ON by default, net-point snapping, wire
    ID badges (`#1`, `#2`, …), and rock-steady framing (never zooms on point
    select/drag); simplified the 3D chart `Wires` toolbar to a single edit
    button, added 3D `#ID` wire badges, and added bidirectional 3D-chart ↔
    Geometry-table click-to-select & double-click-to-open-editor sync.
- M9u (fix, motivated by the user's first on-screen macOS run): the
  3D viewport's WHOLE GL branch was untested code — every CI run is
  offscreen, and on the Mac it showed the fallback label. Three
  real bugs, all on the previously-dead path: (1) pyvistaqt >= 0.9
  interactors ARE the plotter (no .plotter attribute — the old
  hasattr check always failed); (2) pyvista >= 0.49 refuses to wrap
  bare lists in add_points (handles crashed); (3) no deterministic
  honesty gate — Viewport3D now refuses the offscreen Qt platform
  explicitly instead of pretending VTK might work. Fixed in
  ui/viewport_qt.py; verified RENDERING on macOS (Apple Silicon,
  VTK 9.7/Qt 6.12) and gated by a new on-screen end-to-end test
  (real GL context + scenes + handles) that skips honestly on
  headless CI — the skip bucket is now 26, named. Lesson recorded:
  a fallback path exercised by 100% of tests is a code path tested
  by ZERO of them.
- M9t (harvest from an external MININEC-style prototype the user
  supplied): physics-layer negative pair — the tamper gate proving
  our power/passivity gates are NOT vacuous. Flipping the kernel
  conjugation against the phasor coefficients (k → −k, ω kept: the
  classic exp(±jωt) convention mix-up) drives P_accepted negative,
  gated. The prototype's literal tamper (freq → −freq = conj(Z))
  is REFUTED and gated as such: Re(V/I) is conjugation-invariant
  for real excitation, so their premise tests nothing — Zin_tampered
  == conj(Zin) exactly. What did NOT transfer (documented, not
  guessed): MININEC node-collocation formulation (conflicts with
  frozen AFB-EFIE-PULSE-1.0 and the immutable cards; its own Zin
  oracle is looser than our analytic + nec2c + card gates), the
  seg/radius<2 warning (we hard-guard ≥8), and the λ/10 coarse
  advisory (we already warn at Δ>λ/4 with pinned gates and frozen
  §7 constants — threshold philosophy, not a missing feature).
- M9s: preset library + filterbench-style side panels. Core
  presets.py (headless): 12 grouped built-in designs that REBUILD
  through the guarded builders at the solver-measured physics
  anchors (never dead JSON), and user presets storing FULL
  validated documents (from_dict guards on save AND load;
  malformed stores refuse to half-load). THE honesty gate: every
  built-in's printed CLI command is replayed through the real CLI
  parser and must hit the SAME model hash — the specs card is not
  decoration (floats print via repr for exact round-trip). CLI
  `presets list|show|build|save|rm`; GUI Presets tab with grouped
  combo + honesty card (badge/summary/specs/$cli), Load/Save/
  Delete (built-ins protected). Layout: work area is now a
  left-work / right-charts QSplitter with captioned WorkPanes
  (layout pattern follows FilterBench, Apache-2.0 reference) and
  the transcript as a bottom panel — log semantics unchanged.
- M9r: lossy-pad match — one series r+jX lands Zin EXACTLY on zref
  (fresh-solve verified, rel err ~3e-13 measured on the 2 m deck),
  and the EFFICIENCY is reported, never hidden: the deck pads to
  50 ohm at 3.4% efficiency (96.6% dissipated — that is the honest
  headline). Refusal by physics, gated: when Re(Zin) > zref a
  series pad cannot help (it only raises Re; lowering needs a
  shunt arm the wire kernel does not model) — refused with the
  reason, not approximated. CLI `match --pad`, GUI Tools ▸ Lossy
  pad…, verified-before-Apply + hash-pin + undo as everywhere.
- M9q: series-ladder wiring in the GUI — Tools ▸ "Series ladder
  (reactances)…": target Zin, pulse positions (defaults derived from
  the source wire: 25%/75% along it) and the solve budget are user
  inputs; Run shows the per-element x and the FRESH-SOLVE-verified
  Zin, and Apply only arms after that verification. The applied
  document is bit-identical to the core path's (deterministic;
  gated), hash-pinned against staleness, undoable through the one
  guarded path. Small-deck refusal is fast (measured ~0.1 s at the
  default budget) and honest: Apply never enables.
- M9p (spike, result POSITIVE with honest limits): series-LADDER
  matching — several lossless reactances at DISTINCT wire pulses.
  Position-dependent coupling moves Re(Zin) (60.8 → 50.0 measured,
  series-only), which one element provably cannot. Sensitivities
  are probed by unit-reactance SOLVE passes (no analytic antenna
  model), Newton with recomputed Jacobian + backtracking, final
  fresh-solve verification or refusal. MEASURED COST stated:
  ~80 solver passes for a full 50-ohm match (LM measured ~126 —
  the cost surface IS a valley; no optimizer magic claimed).
  Unreachability quantified as PHYSICS, not optimizer failure:
  the 2 m deck's |dRe/dx| is ~1e-4 per ohm — electrically-small
  antenna territory; refusal is gated and honest. GUI wiring:
  follow-on (spike lives in core + CLI).
- M9o: drag-scrub on the chart — press (one solver pass captures
  the base Zin), move (LIVE proposal from pure circuit math, ZERO
  solver calls, labelled "NOT verified yet" and Apply CANNOT arm),
  release inside the disc (solver verification arms Apply). A
  release outside aborts cleanly. Chose "no solver mid-drag" over
  "throttled solver": nothing unverified can ever look verified.
- M9n: interactive chart redesign — click a target on the Smith
  chart; the required ONE series r+jX element is computed, REFUSED
  by name when it would need negative resistance (non-passive — the
  load guards decide, we don't pretend), and VERIFIED by a fresh
  solve (rel err <= 1e-6) before the Apply button enables. The
  applied document is bit-identical to the core path's
  (ULP-honest: the comparison follows the exact inverse-transform
  arithmetic the widget performed), undoable through the shared
  guarded path; a mutated document makes the candidate stale and
  the Apply refuses.
- M9m: match candidate ON the Smith chart — the advisor's document
  is RE-SWEPT by the real engine on the same grid (dashed trace,
  gold design-frequency marker) and hash-pinned: if the current
  model differs from the one the advisor saw, the candidate is
  dropped (gated). Never an interpolated or in-place fiction; a
  refused candidate re-sweep logs and skips honestly.
- M9l: Smith chart view of the sweep (Solve tab ▸ Plot Smith chart) —
  QPainter canvas, no new dependencies, pattern_view's seam doctrine:
  the plotted gammas ARE the engine sweep dataset (pinned rel
  1e-12), the chart math is gated against hand-computed reflection
  coefficients (z=jX sits ON |Γ|=1 exactly), passive solutions never
  leave the unit disc (outside-count in the footnote, no silent
  clipping), a document mutation provably invalidates the stale
  plot, and RU chrome passes the leak scan.
- M9k: matching advisor (CLI `match` + GUI Tools ▸ Match advisor…) —
  SERIES-REACTANCE only, and honestly so: the frozen M2b load
  semantics make an rjx load on the source pulse PORT-TRANSPARENT —
  Zin_after == Zin_before + jX exactly — a fact pinned by an exact
  gate, not assumed. The value is chosen by the solver (secant
  fallback for future perturbing backends) and verified by a fresh
  solve; already-resonant is an honest no-op (no zero load added);
  multi-source / existing-load / budget refusals change nothing.
  L/pi/T networks with shunt arms need a two-terminal path to ground
  the wire kernel does not model: refused with reason, never
  approximated. One wrong assumption caught mid-slice: I called the
  raw 2 m deck "anchored resonant" — the anchor is the OPTIMIZED
  deck; the gate now asserts the raw deck really is far off
  resonance and gets a real match through the guarded GUI path.
- M9j: more builder forms — vquad, triangle (delta), fan, gp,
  inverted-V, inverted-L (CLI + GUI + core). Three findings kept in
  the record: (1) radials ON real ground are formulation-degenerate
  here — the reflection path refuses contact, the Sommerfeld path
  refuses edges lying in the plane (R1=0 divergence, momwire makes
  the same refusal) — so build_gp emits ELEVATED radials (validated
  M2d-A clearance class) and refuses on-ground layouts BY NAME at
  build time; (2) the textbook "top-loading makes an inverted-L less
  capacitive" shorthand was REFUTED by our own solves at these
  dimensions (the vertical section dominates) — inverted-L gates are
  sign-agnostic coupling gates, the refutation is documented;
  (3) CLI --seg defaulted to -1/taper which silently overrode the
  builders' odd-count defaults — fixed to "omit = builder default".
  Physics gates are independent expectations: loop radiation
  resistance orientation invariance (measured 0.3% agreement),
  small-loop inductive input, inverted-V feed-resistance drop
  (76.7 → 38.4 Ω, textbook), exact junction clusters, coupling
  presence. The thin-wire §7 guard also refused a micro-length test
  probe — guard right, probe wrong.
- M9i: parametric builders (core `model/builders.py` + CLI `build`
  subcommand + GUI Tools ▸ Build antenna…) — dipole, loop, vertical,
  Yagi. The schema guards ARE the builder contract (every template
  returns `from_dict(...)`), and two findings are kept in the record:
  the book shorthand defaults were WRONG against our own measurements
  (0.47λ default dipole came out +31 Ω imaginary; geometric λ/4
  monopole was strongly inductive at 556+j1187) — defaults now use
  the SOLVER-MEASURED resonance 0.4745λ (and half of it for the
  monopole), and SEG defaults are ODD because the frozen §5 audit
  rule rejects centre pulses on even auto-N wires. Physics-window
  gates (never tuned-to-output): junction exactness, image-theory
  factor ~2, parasitic coupling > 10 Ω shift, refusal-by-name,
  determinism, and GUI build == core build model hash exactly.
- M9h: GUI Elements tab — sources (wire/pulse/V/phase) and loads
  (kind/JSON params) edited in the workbench through the shared
  guarded commit; tables are a VIEW over the schema (garbage pulses,
  invalid trap params and feed removal are refused BY NAME and the
  tables revert); the equivalence gate pins a GUI-built document to
  BIT-IDENTICAL solve results vs the core-built equivalent.
- M9g: 3D viewport editing — drag wire endpoints in the PyVista
  viewport. Doctrine keeps it honest: the whole edit path (handle
  projection, 12-px pick, screen-plane drag, guarded commit) is PURE
  DATA, gated headless without any GL; the VTK interactor style only
  forwards pointer events into it where windowed GL exists. Refused
  drags (e.g. zero-length) change nothing and push no history;
  successful drags commit through the shared apply_candidate path and
  undo exactly. v1 drag plane = screen plane through the grabbed
  endpoint; axis-lock/snap in 3D: follow-on.
- M9f: modal wire editor — three 2D projections (XY/XZ/YZ) with
  draggable endpoint handles, numeric fields, grid step + snap,
  connect-to-nearest (EXACT-XYZ junction equality, asserted with ==),
  split-into-N. Two real findings surfaced by the guards during the
  slice: split initially broke the C0 centre-pulse audit rule (even N
  → refusal — the first sub-wire now preserves the feed wire's id AND
  odd manual count), and connect refuses to pollute history when the
  junction already exists. All commits share one guarded path
  (apply_candidate) with the M9d undo history.
- M9e: GUI optimizer window (Tools ▸ Optimize SWR…) — thin shell over
  the frozen M8b contract: bounded endpoint params, every evaluation
  a full gated solve (history rows == engine eval count), budget
  overrun a visible refusal that applies nothing, displayed best is
  the fresh verification solve (gated at the M8b 10.1254 m = 0.4745 λ
  anchor), Apply-best routed through the M9d undo history, and the
  exact CLI line logged.
- M9d: deep wire editing — undo/redo (bounded snapshot history,
  hash-exact round-trips, refusals push nothing), add wire (extends
  the feed wire at an exact-XYZ junction), delete wire (a wire a
  source/load references is refused BY NAME, never re-pointed),
  rigid rotate-about-z + translate; every path runs the solve's own
  guard chain, and the transform gate is a PHYSICS gate: Zin of the
  free-space deck invariant under rigid motion (rel < 1e-9).
- M9c: GUI i18n — EN/RU workbench chrome (Tools ▸ Language live
  switch, `gui --lang`), HF-calculator and 2D-canvas prose translated;
  action log + core diagnostics English BY DECISION (CLI-parity
  transcript); verification layer 5 leak scan ACTIVE
  (`test_m9c_i18n.py`): catalog parity, Cyrillic-or-whitelisted-token
  rules, anti-hiding whitelist audit, bidirectional live widget scans.
- M9a: verification-pyramid audit (`docs/VERIFICATION.md`),
  validated-model envelopes (`docs/VALIDATED_MODELS.md`), CI gui-smoke
  extension + packaging job — with open gaps stated, not papered over
  (i18n leak scan pending i18n; hosted CI run pending hosting; native
  installers not built).

## M8 — Product GUI, editors, interop, optimizer (all landed)

- M8a `nearfield` CLI: points/box window, ground masking as visible
  masked-invalid rows, canonical long-form CSV — its gates caught and
  fixed an M2a-era writer bug that had silently dropped every H
  component row from CSV exports.
- M8b `optimize`: bounded wire-coordinate SWR optimization; every
  evaluation is a full gated solve; resonance cross-verified against
  an independent Im(Z)=0 root (0.06 mm agreement; 0.4745 λ measured).
- M8c `convert`: clean-room `.maa` ↔ project interop (both surveyed
  structural variants; honest-report contract; L/C loads refused by
  name; round-trip pinned at identical model hashes).
- M8d `gui` workbench: project I/O incl. `.maa`, worker-thread
  solve/sweep with the auto-policy reason displayed, 2D polar pattern
  cuts gated against the canonical dataset, parity log; PyVista 3D
  viewport deferred honestly (not pinned in dev env).
- M8e `report`: bilingual (EN/RU) vector PDF dossier + PNG/SVG
  figures; one-payload contract (`--json` prints exactly what the
  dossier renders); matplotlib pinned as core dependency.
- M8f wire editor (in-table): apply runs the same guard chain a solve
  runs (from_dict → audit → discretization); refusal reverts the
  table — no partial state reaches a solve.
- M8g Tools ▸ HF calculators: closed-form v1 surface with
  hand-computed gates; solver-vs-calculator anchor documented.
- M8h packaging smoke: build → fresh venv → installed console script
  runs headless CLI; PySide6 provably absent from the base install.

## M7 — Algorithm bake-off + solver selection

- Measured decision deck (`benchmarks/bakeoffs/`), frozen `auto`
  policy + audit trail, `docs/SOLVER_SELECTION.md`, reproducible
  dashboard artifacts.

## M6 — Hierarchical prototype (+ self-audit #37)

- Single-level H/ACA with **exact-operator polish and exact residual
  gate**; measured far-block rank stability vs N; memory 9.3× below
  dense at N=6401.
- **Register #37:** the M5 wall-time column was a broken bench
  artifact — retracted; matrix_free is ~130× slower wall-time than
  dense LU on this CPU; timing gates now use structural inequalities
  only.

## M5 — Matrix-free iterative (Strategy D)

- GMRES(m=30) + band LU over the tiled frozen-kernel operator
  (byte-identical kernel source); measured scaling and the memory
  story (Z never materialized).

## M4 — Mixed precision (Strategy C)

- TF32/BF16/FP16-mode factorization + FP64 refinement; accuracy
  envelope vs conditioning measured; only modes passing all checks
  promoted (`docs/MIXED_PRECISION.md`).

## M3 — GPU baseline (Strategy B)

- `gpu_dense` via lazy CuPy import; bitwise-verified frozen-kernel
  refactor so CPU/GPU share one kernel source; honest rc-3 refusals
  on CUDA-less machines; 4090 runbook ready (`docs/GPU_BASELINE.md §3`).

## M2e — NEC-2 engine adapter (Strategy H spike)

- `nec2c` subprocess backend (never bundled) + `nec-export`; live
  cross-solve gates behind `ANTFIELDBENCH_NEC2C=…`; refuted variants
  registered (incl. #31: nec2c NAN on some PEC configs).

## M2d-A/B — Ground models

- Real ground with Fresnel reflection-coefficient fields + PEC-image
  Z (MMANA semantics); Sommerfeld composed ground (NEC2 gn-2
  semantics) with its own composition inside Z.
- Fix: near-field adaptive bisection mis-pairing (latent since M2a).

## M2a–M2c — Field engine, loads, tapering

- Far/near field engine on the canonical `FieldDataset`, derived
  analysis, sweeps, CSV/Touchstone/JSON exports (cards 004–005).
- Signed pulse offsets + rjx/LC/S loads, passivity enforced (card 006).
- MMANA tapering segmentation, frozen OK1M recipe, full SEG code set
  (card 007).

## M1 — Formulation frozen

- `AFB-EFIE-PULSE-1.0` (NUMERICAL_CONVENTIONS §4) + dense CPU FP64
  reference solver; analytic/NEC/paper cross-validation
  (`docs/M1_VALIDATION.md`).

## M0 — Foundation

- Repo, packaging (uv+hatchling), CI, `.afb.json` schema v0, CLI/GUI
  skeletons, numerical conventions, benchmark-card format,
  dependency/license inventory.
