# Verification Pyramid Audit (`v0.3.0`)

Audited at `v0.3.0` (suite: **1,062 collected tests across 86 `test_*.py` files**;
**9/9 v2 benchmark cards**; **9 SHA-256 measured-hardware cards** in
[HARDWARE_BENCHMARKS.md](HARDWARE_BENCHMARKS.md); ruff clean). Each pyramid layer
(docs/ARCHITECTURE.md §9) maps to concrete, named artifacts — and open scope
boundaries stay visible, exactly as loudly as the coverage.

## Layer 1 — Analytical oracles

| Oracle | Artifact | Status |
|---|---|---|
| λ/2 dipole Rin ≈ 73 Ω (thin-wire) | `bench-001-halfwave-dipole-v2`, `tests/test_m1_numerics.py` | covered |
| λ/4 monopole over PEC (image, Rin ≈ 36.5 Ω) | `bench-002-quarterwave-monopole-pec-v2` | covered |
| Small loop radiation resistance closed form | `bench-003-small-square-loop-v2` | covered |
| HF closed-form identities (λ↔f, LC, QWT, coax Z0) | `tests/test_m8g_hfcalc.py` (hand-computed) | covered |
| Optimizer resonance vs independent brentq root of Im(Zin)=0 | `tests/test_m8b_optimizer.py` (0.06 mm agreement) | covered |

## Layer 2 — Convergence

| Claim | Artifact | Status |
|---|---|---|
| Segment-refinement asymptotics (Z, gain) with tolerances | docs/M1_VALIDATION.md §5; convergence suite in `test_m1_numerics.py` | covered |
| Taper-vs-uniform segmentation | `bench-007-dipole-taper-seg-v2` (M2c, frozen OK1M recipe, NUMERICAL_CONVENTIONS §7) | covered |
| Iterative/hierarchical convergence (krylov iters, ACA rank vs η) | `test_m5_matrix_free.py`, `test_m6_hmat.py` (iteration pins, ladder); docs/MATRIX_FREE.md, docs/HIERARCHICAL.md | covered |
| Mixed-precision accuracy envelope + refinement convergence | docs/MIXED_PRECISION.md, `test_m4_mixed_precision.py` | covered |

## Layer 3 — Physics invariants

| Invariant | Artifact | Status |
|---|---|---|
| Power balance (accepted vs radiated; reported on every far-field export) | `test_m2_fields.py`; `extras["power_balance_rel"]` asserted | covered |
| Reciprocity (two-source) | `test_m1_numerics.py` | covered |
| Load passivity (negative-R refusal by name) | `test_m2b_loads.py` | covered |
| Ground-image symmetry | `test_m2d_ground.py` | covered |
| Builder physics windows (independent expectations, not fitted outputs: image-theory Rin factor ~2 vs free dipole, 0.1λ-loop R < 1 Ω per card bench-003 class, short-vs-long dipole Im ordering, parasitic coupling > 10 Ω shift, junctions EXACT-XYZ, GUI build == core build hash) | `test_m9i_builders.py` (M9i) | covered |
| Builder form physics (loop R orientation invariance, small-loop inductive input, inverted-V feed-R drop, radial/arm/top coupling presence, exact junction clusters; REFUTED expectation documented: inv-L top-loading sign claim — gates made sign-agnostic; on-ground radials refused as formulation-degenerate) | `test_m9j_builder_forms.py` (M9j) | covered |
| Matching advisor: rjx-on-source-pulse PORT TRANSPARENCY pinned as exact algebra (rel 1e-9); report provenance (before-zin == our own fresh solve); SWR improvement + radiation-R unchanged < 20 % (reactance cancellation must not rebuild the antenna); refusals (multi-source, existing loads, budget) change NOTHING; GUI apply == core hash exactly + undo exact | `test_m9k_matching.py` (M9k) | covered |
| Smith chart: gamma math vs hand-computed values (incl. z=jX ON |Γ|=1); plotted gammas == engine sweep dataset (rel 1e-12); passive outside-count == 0; mutation clears the stale plot; RU canvas + paint smoke | `test_m9l_smith.py` (M9l) | covered |
| Interactive redesign: inverse chart math round-trip + hand-computed; series_to_target verified rel <= 1e-6 (fresh solve) and NEGATIVE-R target refused by name; widget gamma_at == exact inverse of the px mapping; GUI click → apply == core doc hash (via the same inverse arithmetic), undo exact, stale candidate refused | `test_m9n_redesign.py` (M9n) | covered |
| Drag-scrub: three-phase widget scrub gated pure (press/move/abort-release); mid-drag proposal provably unverified (label text + Apply disabled, ZERO solver calls by construction); release-inside verification arms Apply, apply == core hash, undo exact; RU labels | `test_m9o_scrub.py` (M9o) | covered |
| Series ladder (M9p spike): Re(Zin) moved 60.8→50.0 by lossless SERIES elements at distinct pulses (fresh-solve verified, |ΔR| > 5 gated); small-antenna unreachability MEASURED as physics (|dRe/dx| < 1e-3/Ω probes on the 2 m deck) + refusal within budget gated; duplicate-position and existing-load refusals by name | `test_m9p_ladder.py` (M9p) | covered |
| GUI ladder (M9q): dialog Run → Apply lands on the core `match_series_ladder` document EXACTLY (same inputs, deterministic), undo exact; 41-segment default positions derived from the wire (1:B10,1:B30); small-deck refusal keeps Apply disabled + doc untouched; bad input refused; stale candidate refused after mutation; RU chrome | `test_m9q_ladder_gui.py` (M9q) | covered |
| Lossy pad (M9r): deck pads to zref with fresh-solve rel err <= 1e-9; efficiency == Re0/zref EXACT (independent anchor) + <5% headline gated; degenerate zref==Re0 is lossless eff 1.0; Re-above-zref refused with "only raise" reason; guard refusals; CLI --pad/--apply + mode-exclusion rc 2; GUI verified-apply == core hash, undo exact, stale refused, refusal keeps Apply disabled, RU chrome | `test_m9r_pad.py` (M9r) | covered |
| Presets (M9s → v0.3.0): all **113 built-ins across 11 groups** (incl. 14 `Trusted` Dielectric & PCB Substrates) guard-clean + deterministic; CLI replay hits exact model hash; user store round-trip, collision suffix, built-in delete protection | `test_m9s_presets.py`, `test_parametric_curves_and_presets.py`, `test_satcom_spacecraft_presets.py`, `test_driven_arrays_and_patch_presets.py`, `test_airborne_radar_presets.py`, `test_afb15_dielectric_mom.py` | covered |
| Side panels (M9s+ → v0.3.0): Left **Context Help** (`Shift+F1`, 23 bilingual topics) & Right **AI Copilot** (swappable in Settings), 7 left tabs (`Geometry`, `Elements`, `Ground`, `Solve/Sweep`, `Presets`, `History`, `Logs`), 5 right tabs (`Pattern`, `3D View`, `Smith`, `Sweep`, `Multi-Port/MIMO`); i18n leak scan green | `test_m9s_presets.py`, `test_context_help_and_docs.py`, `test_m9c_i18n.py` | covered |
| Rust native kernels (`AFB-12`), 40k-edge 3D RWG `hmat` (`AFB-13`), 1-click Mesh Convergence & 9 Hardware Cards (`AFB-14`), Native PMCHWT & 2.5D Multilayer PCB MoM (`AFB-15`), CAD `.stl`/`.obj` import (`AFB-11`) | `test_native_rust.py`, `test_rwg_hmat_solver.py`, `test_afb14_trust_convergence_benchmarks.py`, `test_afb15_dielectric_mom.py`, `test_cad_mesh_import.py`, `test_mcp_server.py` | covered |
| Physics tamper negative pair (M9t): k→−k with ω kept (convention-mix) drives P_accepted < 0 and Re(Zin) < 0 — power gates provably non-vacuous; the external prototype's freq→−freq tamper REFUTED and pinned (conj(Z) leaves Zin conjugated EXACTLY, rel 1e-12) | `test_m1_numerics.py::test_time_convention_tamper_flips_power_sign` (M9t) | covered |
| On-screen 3D (M9u): end-to-end GL gate on a real windowed platform — gl_ok True with real VTK render window, currents scene (PolyData handles) AND pattern scene render; skips honestly on offscreen CI (bucket: onscreen-GL); the fallback-label path stays gated offscreen (gl_ok False deterministic) | `test_m8i_view3d.py::test_viewport3d_onscreen_gl_end_to_end` (M9u) | covered on desktop sessions |
| Smith match candidate: dashed trace == core matched-sweep gammas value-by-value (rel 1e-12); design-f marker ON the real axis (|Im| < 1e-3) and inside the disc; hash-pin: mutated document drops the candidate (footnote too); refusal re-sweep logs + skips | `test_m9m_match_marker.py` (M9m) | covered |
| Near-field conductor masking + equatorial symmetry (bitwise) | `test_m8a_nearfield.py` | covered |

## Layer 4 — External cross-validation (NEC class)

| Claim | Artifact | Status |
|---|---|---|
| nec2c cross-solves within documented tolerances (ground-semantics aware) | `test_m2e_nec_adapter.py` (19 gated tests → live with `EMFIELDBENCH_NEC2C=…`), cards 001/002/008/009 | covered (gated) |
| External engine REFUSALS are data too (nec2c GN-0 NAN on PEC h=0.2λ; register #31) | docs/NEC_ADAPTER.md, bakeoff deck `sommerfeld_u41` | covered |
| Bundling rule: subprocess + file exchange only, never linked | `test_m2e_nec_adapter.py` + docs/NEC_ADAPTER.md | covered |

## Layer 5 — CLI/GUI parity & localization

| Claim | Artifact | Status |
|---|---|---|
| CLI exit-code contract (`test_cli.py`, docs/CLI_REFERENCE.md) | frozen rc table + per-command tests | covered |
| GUI actions log their exact CLI equivalent; displayed Z == direct core solve | `test_m8d_gui.py` (byte-path formatting equality, `$ emfieldbench …` log pins) | covered |
| Offscreen GUI renders (window, pattern cut == engine dataset) | `test_gui.py`, `test_m8d_gui.py` (QT_QPA_PLATFORM=offscreen) | covered |
| 3D scene data == engine dataset (wires/\|I\|/gain surface; honest offscreen degradation) | `test_m8i_view3d.py` (M8i) | covered |
| `pyvista`/`vtk`/`PySide6` never leak into core imports | `test_gui.py` subprocess gate (extended M8i) | covered |
| GUI edit integrity (undo/redo hash-exact, refusals push no history, guard chain on every mutation, Zin invariant under rigid transform) | `test_m9d_editing.py` (M9d) | covered |
| GUI optimizer preserves the M8b engine contract (history rows == evals, budget overrun = visible refusal applying nothing, displayed best == fresh verification solve at the M8b measured anchor, apply through undo history, exact CLI line logged) | `test_m9e_optimizer.py` (M9e) | covered |
| GUI modal wire editor (drag == transform-inverse consistency via grid snap; connect exact-equality; split id-preserving + centre-pulse odd-N audit honored; refusals keep dialog open, change nothing) | `test_m9f_wire_editor.py` (M9f) | covered |
| 3D edit path == pure data, gated WITHOUT GL (projection/pick/drag math pinned via synthetic camera; guarded commit + undo; zero-length drag refused, no history); interactor style is GL-only forwarding | `test_m9g_3d_edit.py` (M9g) | covered (interactor wiring itself untestable headless — stated, not hidden) |
| GUI sources/loads editing (pulse regex refused by name; trap param errors surface the schema's exact message; removing the last source refused; GUI-built doc solves BIT-IDENTICAL to the core-built equivalent; tables revert on refusal) | `test_m9h_elements.py` (M9h) | covered |
| Report one-payload contract (json == what PDF renders) | `test_m8e_report.py` | covered |
| **RU/EN UI leak scan** | `test_m9c_i18n.py` (M9c): catalog key parity, RU-values-are-Cyrillic-or-whitelisted-tokens, whitelist can't hide untranslated strings, live offscreen chrome scans both directions, canvas prose, log-stays-English decision | covered (layer ACTIVE since M9c) |

## Layer 6 — Tamper suite

| Pairing | Artifact | Status |
|---|---|---|
| Schema tamper (unknown keys, dangling refs, malformed pulses) | `test_schema.py` | covered |
| Card format tamper (missing required keys, observable-conditional requirements) | `test_benchmark_cards.py` | covered |
| Refusal-by-name paths (LC loads in .maa, unknown report language, budget overrun, conductor-penetrating near-field samples, L=insulated r=0 links) | `test_m8c_maa.py`, `test_m8e_report.py`, `test_m8b_optimizer.py`, `test_m8a_nearfield.py`, `test_m8f_wire_editor.py` | covered |
| Negative results REGISTER (refuted variants never silently dropped) | NUMERICAL_CONVENTIONS §11 register #25–#37, incl. **#37 self-retraction of the M5 wall-time column** | covered |
| Timing gates use structural inequalities, never absolute ms (post-#37 discipline) | e.g. `test_tiled_matvec_pays_recompute_cost_structurally` | covered |

## Packaging & platform matrix

| Claim | Artifact | Status |
|---|---|---|
| Build → fresh venv → installed CLI, headless rule at artifact level | `test_m8h_packaging.py` (gated `EMFIELDBENCH_PACKAGING=1`, ~12 s) | covered locally |
| Cross-platform CI (ubuntu/macos/windows matrix + gui smoke) | `.github/workflows/ci.yml` | **Covered on hosted GitHub Actions (`maximusgrebnev/emfieldbench`)** — green across Linux, macOS, and Windows including native Rust build & offscreen Qt smoke. |
| Native desktop installers (macOS `.dmg` arm64/x86_64 + Homebrew cask, Windows portable `.exe`/`.zip`, Linux `.AppImage`/`.tar.gz`) | `.github/workflows/build-{macos,windows-portable,linux}.yml`, `packaging/` | **Covered on `v0.3.0` release** — all 3 platform build workflows green with SHA-256 checksums and MCP stdio smoke checks (`docs/RELEASE.md`). |

## Honesty-mechanism audit (meta-layer)

- Every numerical claim in docs names its deck, hardware, and tolerance;
  wall-time claims follow the #37 discipline.
- Benchmark cards are immutable once used (v1 retired, v2 frozen 9/9, plus 9
  SHA-256 measured hardware cards `hw-001`…`hw-009` in `benchmarks/hardware/`).
- Live Apple M5 Metal and RTX 4090 CUDA FP64 / Mixed-IR benchmarks are recorded
  in `docs/GPU_BASELINE.md`; hosts without CUDA still receive an honest rc-3
  refusal from `gpu_dense` (never a silent CPU substitution).

## Remaining Scope Boundaries (Next Milestones)

1. External volumetric 3D FEM / FDTD adapters (`Palace` + `openEMS`, `AFB-16`,
   `v0.4.0` M11) for inhomogeneous multi-material enclosures/shields (`hw-009`).
2. Commercial EDA / PCB / chip-routing integrations (`AFB-18`, `v0.4.0`) and
   first-party native Rust/GPU 3D FEM & FDTD (`AFB-17`, `v1.0+`).
