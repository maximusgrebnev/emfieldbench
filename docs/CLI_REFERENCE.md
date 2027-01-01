# EMFieldBench — CLI Reference

Headless entry point: `emfieldbench` (console script → `emfieldbench.cli:main`).
The GUI shows the exact reproducible CLI command for every action from M8
 onward (CLI ↔ GUI parity, AGENTS.md §1).

Coverage (35 subcommands across M0–M9+, `v0.2.0` `AFB-01`…`AFB-10`, and `v0.3.0` `AFB-11`…`AFB-15` headless core): `new`, `build`, `presets`, `import-mesh`, `check`, `info`, `solve`, `bench`, `hw-bench`, `bakeoff`, `farfield`, `sweep`, `nearfield`, `match`, `optimize`, `convert`, `export`, `nec-export`, `report`, `rev`, `check-limits`, `feedline`, `s-params`, `tdr`, `param-sweep`, `tolerance`, `pattern-waterfall`, `vna-import`, `align`, `verify-mesh`, `trust-audit`, `materials`, `mie-rcs`, `mcp`, and `gui`. No command is an honest stub (rc 3) right now — the mechanism stays for future milestones.

## Exit codes — FROZEN

| Code | Meaning |
|---|---|
| `0` | success |
| `2` | validation / input / model error — `error: ...` on stderr |
| `3` | not implemented yet — `not implemented: ...` on stderr, names the milestone (PLAN.md §7) |
| `130` | interrupted (Ctrl-C) |

Mapping (`main()`): `ProjectFileError` → 2, `ModelGuardError` → 2,
`NotImplementedError` → 3, `KeyboardInterrupt` → 130.

`bench` has its own precedence (frozen): any card `failed`/`error`, or an
empty result set → 2; else any card `refused` → 3; else → 0. A non-zero bench
exit always echoes the reason lines on stderr (prefixed `error:` /
`not implemented:`); stdout carries the human report or `--json` payload.

## `emfieldbench new <path> [--name NAME] [--freq HZ] [--unit m|lambda] [--force]`

Creates a template `.emfb.json` project (center-fed 20 m dipole at 10 m,
14.05 MHz default, ground mode `free`). Refuses to overwrite without
`--force` (rc 2).

## `emfieldbench match <path> [--freq HZ] [--zref OHM] [--backend B] [--max-evals N] [--apply OUT] [--force]` 🆕 (M9k)

Series-reactance matching advisor. Adds ONE `rjx` load (r = 0) on
the SOURCE pulse; the value is chosen and then VERIFIED by fresh
solves (secant fallback under the frozen port-transparency result).
Prints before/after `zin` + SWR, the element in L (µH) / C (pF)
form, eval count and backend name (provenance). Already-resonant →
honest no-op (no zero-valued load added). Refusals (rc 2, document
untouched): multi-source, existing loads, budget exhausted, bad
zref. Default is analysis-only — nothing written without `--apply`.
M9p spike: `--ladder W:PULSE[,…] --target R+Xj [--ladder-evals N]`
— lossless reactances at DISTINCT pulses; position coupling moves
Re(Zin) (single elements cannot); sensitivities probed by solver
passes, verified by fresh solve or refused. Measured cost ~80
passes for a full match; small-antenna unreachability is quantified
in gates as physics (dRe/dx ~ 1e-4/Ω), refusal honest. M9r: `--pad`
— one series r+jX matches Zin to `--zref` exactly (verified by a
fresh solve); efficiency and pad dissipation are PRINTED (2 m deck:
3.4% efficiency — honest headline); Re(Zin) > zref refused with the
physics reason (series pads only raise Re; shunt arms stay
unrepresentable).

## `emfieldbench build <template> <path> [options]` 🆕 (M9i/M9j)

Parametric templates → guard-valid projects (the schema guards ARE the
builder contract — nothing emitted that a solve would later refuse).
Templates: `dipole` (`--length` m; default = solver-MEASURED resonance
0.4745·λ, the M8b anchor), `loop` / `vquad` / `triangle`
(`--perimeter-lambda` ∈ (0, 0.3], validated envelope of card
bench-003; corners shared EXACTLY), `vertical` (`--height` m;
default = measured resonance halved, over PERFECT ground), `fan`
(repeatable `--arm ANGLE:LEN`, all halves meet at the origin EXACTLY),
`gp` (`--radials N`, `--radial-length`, `--feed-height` (default
0.15·λ), `--tilt`, `--height`; ELEVATED radials over REAL ground —
on-ground radials are formulation-degenerate and refused by name:
pec mode refuses contact, Sommerfeld refuses in-plane edges),
`inverted_v` (`--leg-length`, `--included-angle`), `inverted_l`
(`--height` AND `--top` required — no default, the resonant split is
the caller's choice; PERFECT ground), `yagi` (repeatable
`--element X:LEN[:SEG]`, `--source-index`, optional `--height` and
`--ground-mode free|perfect|real`; wires only — no boom modeled),
`moxon` (2-el folded Moxon rectangle), `quad` (`--spacing-lambda`,
2-el full-wave Cubical Quad), `biquad` (`--ref-wires`, figure-8 double
quad over parallel wire-grid reflector), and `corner_reflector`
(`--wing-angle`, `--ref-wires`, driven dipole inside a V wire-grid
corner reflector), `phased_array` (`--architecture` ∈ linear, planar,
hybrid, dbf_dual, adaptive_null, butler, conformal_ring, sparse,
curtain, endfire, tcda, phased_yagi, cross_yagi; `--nx`, `--ny`,
`--dx-lambda`, `--dy-lambda`, `--steer-az`, `--steer-el`, `--null-az`
(adaptive_null), `--taper uniform|cosine|taylor|chebyshev|cosine_pedestal`,
`--no-reflector`, `--plane XY|XZ|YZ`, `--element-length-lambda`), `reflectarray`
(`--nx`, `--ny`, `--spacing-lambda`, `--focal-lambda`, `--steer-az`,
`--steer-el`), `aesa-custom` (1..12-ring custom 3D AESA), and `surface`
(solid 3D metallic / dielectric / 2.5D PCB RWG-MoM bodies across **25**
`--surface-kind` templates, repeatable `--surface-param KEY=VAL` SI overrides,
`--conductivity` S/m, plus `AFB-15` substrate flags `--substrate-model
multilayer_25d|pmchwt_3d`, `--substrate-material`, `--eps-r`, `--tan-delta`,
`--substrate-h-mm`, and repeatable `--substrate-layer H_MM:EPS_R:TAN_D[:NAME]`).
Altogether `emfieldbench build` supports **34** template choices (`32` wire/array
+ `surface` + `aesa-custom`). Common: `--freq` Hz, `--zref`, `--radius-mm`, `--seg`
(omit = per-template ODD uniform count; the §5 centre-pulse audit
rule is enforced AT BUILD TIME), `--force`. Prints the model hash.
Refusals name the bad input (`perimeter_lambda`, `source_index`,
`0.1*lambda`, `element 0 needs numeric x and length`…) → rc 2.

## `emfieldbench presets list|show KEY|build KEY [--out OUT]|save KEY --from FILE [--summary S]|rm KEY [--store PATH]` 🆕 (M9s)

Grouped preset library. Built-ins are BUILDER CALLS, not stored
geometry: `build` rebuilds through the guarded builders at the
solver-measured anchors, so the printed `cli` line on every preset
card is a REAL command — gated by replaying it through this very
parser and demanding the same model hash (floats print as repr for
exact round-trip). User presets (`save`) store the full document
validated by the model guards on save AND load; `rm` protects
built-ins and never deletes unknown keys. Default user store is
per-user (`~/.config/emfieldbench/presets.json`; macOS
Application Support; Windows APPDATA); `--store` overrides.

**113 built-in presets across 11 engineering categories (including 25 native 3D RWG / PMCHWT / 2.5D substrate templates):** Dielectric & PCB Substrates (14 `Trusted` presets); Phased Arrays (18); Driven Arrays (9); Microstrip & Patch (12); Dipoles (13); Monopoles & Verticals (8); Loops (8); Yagi-Uda & Parasitic (8); Reflector & Aperture (7); Helical & Spiral (6); Broadband & Traveling-Wave (10) (user presets live in User Presets).

## `emfieldbench check <path> [--json]`

Loads + strictly validates the project schema, then runs the structural
audit (zero-length wires → errors; duplicate wires / missing source →
warnings; exact-XYZ connectivity & discretization checks). Schema gates include: `ground.mode == "real"` requires ≥ 1 layer;
`"free"`/`"perfect"` require empty layers (ProjectFileError → rc 2).
`--json` emits `{ok, errors, warnings, stats}`.

## `emfieldbench info <path> [--json]`

Prints project summary (schema, name, unit mode, frequency, ground, Zref,
antenna/wire/source/load counts).

## `emfieldbench gui [path] [--lang en|ru]`  (M8d–M9s+ workbench)

Launches the desktop workbench: frosted HeaderBar (one-click Solve all
charts, New/Open/Save, Undo/Redo, grouped top Preset picker with `+`/`−`
actions, live ActivityPill, Split/Stack layout switcher, bilingual Docs
`F1`, and Preferences `Ctrl+,`), sync/pending/heavy/error banner strip
(auto-computes all charts on preset load; heavy models ≥ 180 segments or
≥ 90 segments over real ground run a fast solve + 2D/3D preview first and
prompt with a 1-click button for the full sweep + fine 5° 3D grid), **5
studio themes** (`dark`, `dark_gray`, `sodium_amber` [Sodium Vapor 589 nm],
`light`, `light_gray`) + **8 accent color schemes**, `.maa` / `.stl` / `.obj`
import/export (full honest report in the transcript), File ▸ Export menu
(PDF dossier, Touchstone `.s1p`/`.sNp`, currents/farfield/sweep CSV, `.maa`),
editable geometry table + interactive multilayer PCB **Stackup** editor + ground
quick-editor + 4-viewport hybrid CAD wire/surface editor (undo/redo, add/delete
wire, rotate/translate, connect-closest, split-N, explode slider), Elements tab,
worker-thread solve/sweep across the full backend portfolio (including `auto`),
2D polar pattern cuts, quantitative 3D viewport (Solid / Net / Triangulated /
Wireframe meshes, colormaps, 20/30/40 dB floor, 1°–10° angular grid, 3D X/Y/Z
axes + equatorial & dBi rings, peak & top sidelobe callouts, antenna overlay,
current phase animation & hotspots, VTK scalar colorbar, Iso/XY/XZ/YZ/Peak
camera presets, live metrics HUD, and 3D endpoint drag), live embedded Smith
chart + interactive target scrub, live Sweep (R / jX / SWR, TDR, Morlet Wavelet,
3D Pattern Waterfall, Limit Masks, VNA `.s1p` overlay), Multi-Port / MIMO tab,
**113 built-in + user presets**, Tools (HF calculators, parametric builders,
match advisor, series ladder, lossy pad, SWR/3D optimizers, Tolerance/MC, Verify
Mesh & Trust), Left Context Help (`Shift+F1`), Right AI Copilot (18 `/`
commands), and a Logs tab recording the exact CLI equivalent of every action
(English by design for CLI parity). `--lang en|ru`
overrides the saved language preference. Requires the `gui` extra
(`pip install "emfieldbench[gui]"`); missing PySide6 → rc 2 with install
hint.

**Deferred honestly (M8d–M9f):** the 3D viewport embeds only where
windowed OpenGL exists (offscreen runs show a visible reason while still
computing all scene arrays and quantitative HUD metrics). Remaining
deferrals: 3D-drag axis-lock/snap, interactive 3D slice planes, and
shunt-arm matching networks (no ground terminal in the wire kernel).

## `emfieldbench solve <path> [--freq HZ] [--json] [--backend galerkin_pws|rwg_surface|hmat|multilayer_25d_mom|pmchwt_rwg|gpu_metal|gpu_dense|galerkin_dense|reference_dense|mixed_dense|matrix_free|auto|nec2c] [--precision …]`

Solves the antenna model using any of the **13 registered backends**:
- **`galerkin_pws` (default wires, `AFB-EFIE-PWS-3.0`)**, **`rwg_surface` (3D metallic surfaces, `AFB-EFIE-RWG-3D-1.0`)**, **`multilayer_25d_mom` (2.5D multilayer/Dual-PCB substrates, `AFB-MPIE-25D-SUBSTRATE-1.0`)**, and **`pmchwt_rwg` (homogeneous 3D dielectrics/DRAs, `AFB-PMCHWT-RWG-3D-1.0`)** — all accelerated on CPU by zero-dependency Rust native kernels (`AFB-12`, disable with `EMFB_NATIVE_RUST=0`).
- **`hmat` (Internal, `AFB-13`):** multi-level symmetric Rust ABI v3 H-Matrix ACA + near-block ILU GMRES supporting **3D RWG surfaces up to 40k+ edges** (`39,790` edges in `35.6 s`, `2.71 GB` vs `25.33 GB` dense) as well as large wire arrays (`docs/HIERARCHICAL.md` §7).
- **`auto`:** deterministic policy (`docs/SOLVER_SELECTION.md` §2) — evaluates 3D surfaces first (`dielectric_dra`/`pmchwt_3d` → `pmchwt_rwg`; `multilayer_25d` → `multilayer_25d_mom`; metallic `M > max_surface_rwg_edges` → `hmat`; else `rwg_surface`), then wire envelopes (`reference_dense` / `mixed_dense` / `hmat` / `matrix_free`). Provenance stays verbatim with `diagnostics['auto_selection']`.
- **`gpu_metal` (macOS Apple Silicon)** and **`gpu_dense` (Windows/Linux NVIDIA CUDA FP64 + Mixed-IR):** full-GPU RWG/PWS + 3D far-field (`docs/GPU_BASELINE.md`). Without `[gpu]`/CUDA, `gpu_dense` exits with rc 3 (never a silent CPU fallback).
- **`reference_dense` (`AFB-EFIE-PULSE-1.0`)**, **`galerkin_dense` (`AFB-EFIE-GALERKIN-2.0`)**, **`mixed_dense`** (`--precision fp32|tf32|fp16|bf16|split_fp32`, `docs/MIXED_PRECISION.md`), **`matrix_free`** *(Experimental, `O(N)` RAM GMRES, `docs/MATRIX_FREE.md`)*, and **`nec2c`** *(External subprocess, `EMFIELDBENCH_NEC2C`, `docs/NEC_ADAPTER.md`)*.

Backend portfolio (grouped):

| group | backends |
|---|---|
| Internal | `galerkin_pws` (default wires), `rwg_surface` (3D RWG), `hmat` (40k-edge 3D RWG & wire H-Matrix), `multilayer_25d_mom` (2.5D PCB stackups), `pmchwt_rwg` (3D dielectrics/DRAs), `galerkin_dense` (linear rooftop), `gpu_metal` (macOS Metal), `gpu_dense` (NVIDIA CUDA FP64/Mixed-IR), plus reference/policy aliases (`reference_dense`, `mixed_dense`, `auto`) |
| Experimental | `matrix_free` (`O(N)` RAM GMRES) |
| External | `nec2c` (externally installed NEC-2 engine) |

*Environment controls:* `EMFB_CPU_THREADS=N` overrides the multi-core CPU worker pool (`0` = Auto, capped at 16 on Windows); `EMFB_NATIVE_RUST=0` forces pure-Python NumPy fallback; `EMFIELDBENCH_MAX_RWG_EDGES` overrides the dense 3D RWG edge cap (`6,000–32,000`, default `8,500`).

Output (default): `Zin`, per-source Zin lines when multiple sources exist,
segment/wire/junction counts, solve residual, Z-symmetry, warnings,
formulation + model_hash provenance. `--json` emits
`{zin_ohm, currents, diagnostics, provenance}` with all complex values as
`{"re", "im"}` objects (including `diagnostics.zin_per_source`).

Guarantees (frozen): residual gate ‖Zr·Jr−Vr‖/‖Vr‖ ≤ 1e-6 enforced inside the
backend; singular matrices / LinAlgError → `ModelGuardError` (rc 2), never a
silent answer; memory preflight refuses Z above 4 GiB (rc 2) and warns above
N = 2561. Sources accept signed pulse offsets (`C/B/E` + offset, §5)
and all four lumped-load kinds (`rlc`/`trap`/`rjx`/`laplace`, §6) as of M2b;
resolved loads appear in `diagnostics` (`n_loads`, `load_segments`,
`load_impedances_ohm`). As of M2c the full SEG code set solves (`>0` manual
uniform, `0` auto uniform, `−1/−2/−3` tapering via the frozen recipe, §7);
malformed codes (`seg < -3`), SC ≤ 1 and C0-on-even-N-taper are hard
refusals (rc 2). As of M2d-A real ground (single homogeneous half-space,
wires standing clear of the plane) **solves** — reflection-coefficient
fields, PEC-image Z (docs/NUMERICAL_CONVENTIONS.md §4/§8.7); as of M2d-B
`setup.ground_impedance_mode: "sommerfeld"` switches Z to Sommerfeld compose
semantics (ground loss inside Z, contact-capable — NEC2 gn-2,
formulation/sommerfeld.py; contact stays refused in the default "pec" mode).
Sub-plane penetration, multi-layer ground and insulated radii stay honest
refusals (rc 2/3) naming their milestone — never a PEC approximation.

**Multi-source currents semantics:** each RHS column is the response to that
source *alone*; `currents` exposes column 0 (feed 0) only, consistent with
`zin_ohm = V₀/I₀`; per-source impedances are in
`diagnostics.zin_per_source`. Per-source current columns land M2/M8.

Template smoke value: `solve` on a fresh `new` project →
`4020.736372230292 − 1271.3232416653523j` (λ-mode bit-identical).

## `emfieldbench bench [cards...] [--dir DIR] [--json]`  (M1)

Runs benchmark-card regression gates (`benchmarks/README.md`). Default card
directory: repo `benchmarks/cards`. Per-card statuses `passed` / `failed` /
`refused` / `error` with the exit-code precedence above.

- `refused` (rc 3): pre-freeze cards (formulation `TBD-M1`) and any feature
  the backend honestly does not implement — stderr carries `not implemented: …`.
- `error` (rc 2): corrupt/tampered card — schema violation, `model_hash`
  mismatch, or unknown formulation id — stderr carries `error: …`.
- Draft cards (`size.model_hash: null`) are skipped with a warning, never run.
- `--json` emits `[{card_id, status, message, …}]` for every card.

```bash
uv run emfieldbench bench benchmarks/cards/*-v2.json        # v2 cards → rc 0
uv run emfieldbench bench                                   # default dir incl. retired
                                                             # v1 → refused, rc 3 (by design)
uv run emfieldbench bench benchmarks/cards/bench-001-halfwave-dipole.json
                                                             # v1 → refused, rc 3
```

## `emfieldbench bakeoff <path> [--freqs F1,F2,…] [--backends B[:PREC],…] [--repeat N] [--out FILE]`  (M7)

Runs the FULL strategy portfolio over one deck: for every
`backend[:precision]` spec (default: reference_dense, mixed_dense:fp32,
matrix_free, hmat, gpu_dense, nec2c) one warmup + `--repeat` timed full
solves; prints the table and writes a reproducible JSON dashboard
(schema `emfieldbench/bakeoff@0.1`: env block — platform, numpy/scipy
versions, dense cap — per-entry min/median wall ms, cross-backend
parity vs reference (external NEC compared, never parity-gated), and
refusals recorded BY STATUS — a refusal is data, only harness bugs
raise). Committed decks + artifacts: `benchmarks/bakeoffs/`; decision
report: docs/SOLVER_SELECTION.md. Wall times are never pinned by tests;
the harness structure is.

## `emfieldbench farfield <path> [--freq HZ] [--json] [--backend B] [--zenith-step D] [--azimuth-step D] [--out STEM]`  (M2a)

Far-field pattern at `--freq` (defaults to `meta.freq_hz`): solves with
the selected backend, then runs the frozen field engine
(docs/NUMERICAL_CONVENTIONS.md §8) on the default 5°×5° grid.

- Grid steps must divide 180°/360° exactly (zenith 0…180 inclusive ×
  azimuth 0…<360, zenith-major) — violations are `error:` (rc 2).
- stdout report: Zin, `p_rad_w`, `p_acc_w`, `power_balance_rel`,
  `max_gain_dbi` + direction, `fb_db`; PEC problems carry `ground_mode` and
  the exact ½-halving diagnostics (§8.2). All-invalid grids report `None`
  extras honestly (rc 0, never fabricated numbers).
- `--out STEM` additionally writes the §5 binary dataset
  (`STEM.emfb.ff.json` + `.npy` sidecars, sha256-recorded;
  `docs/FILE_FORMATS.md` §5).
- Real-ground problems (M2d-A): the stdout report names the mode
  (`real ground`); validity is the upper hemisphere only, `p_rad_w` is the
  D-weighted upper-hemisphere integral and `power_balance_rel` stays honestly
  > 0 (PEC-image Zin excludes ground absorption — §8.7). The `--out` dataset
  extras carry the medium provenance (`ground_eps_r`, `ground_sigma_s_per_m`,
  `ground_z`); `p_rad_combined_w` is never fabricated (JSON `null`).

```bash
uv run emfieldbench farfield dipole.emfb.json                  # report only
uv run emfieldbench farfield dipole.emfb.json --out out/ant    # + dataset
uv run emfieldbench farfield dipole.emfb.json --zenith-step 2 --azimuth-step 5
```

## `emfieldbench sweep <path> (--freqs F1,F2,… | --range F1 F2 N) [--far-field] [--out CSV] [--json] [--backend B]`  (M2a)

Frequency sweep: per-point Zin / SWR (+ optional Ga / F/B / power balance
with `--far-field` — slow: one 400×720 radiation integral per point).
Fail-fast: the first failing point aborts the whole sweep (rc 2,
`analysis/sweep.py` §8.6); the document is never mutated. Frequencies are
Hz. `--out` writes the §4 `*_sweep.csv` (columns
`freq_hz,r_ohm,x_ohm,swr,ga_dbi,fb_db`; `--far-field` off → Ga/F-B columns
empty).

```bash
uv run emfieldbench sweep dipole.emfb.json --range 13e6 15e6 41
uv run emfieldbench sweep dipole.emfb.json --freqs 14.05e6,14.1e6 --far-field --out out/sweep.csv
```

## `emfieldbench export <path> <currents|farfield|sweep|touchstone> [--out STEM] [--json] [--backend B] [--freqs … | --range F1 F2 N] [--far-field]`  (M2a)

Result exports (docs/FILE_FORMATS.md §4 — every file carries `#`/`!`
provenance comment headers; non-finite tokens are `inf`/`-inf`/`nan` in CSV,
`null` in JSON):

| kind | output (`--out` stem; default = project stem) |
|---|---|
| `currents` | `STEM_currents.csv` — wire, pulse, X, Y, Z, Re(I), Im(I), \|I\|, phase° |
| `farfield` | `STEM.emfb.ff.json` + `.npy` sidecars **and** `STEM_farfield.csv` (zenith°, azimuth°, V_dBi, H_dBi, Total_dBi; null pattern → `-inf`) |
| `sweep` | `STEM_sweep.csv` (needs `--freqs`/`--range`; `--far-field` opt-in) |
| `touchstone` | `STEM.s1p` — Touchstone 1.0/2.0 1-port `# Hz Z RI R 1` (unnormalized ohms; `! zref_ohm=...` comment) |

Near-field CSV & `.emfb.nf.json` export is handled via `emfieldbench nearfield --out STEM` (see `nearfield` below).

```bash
uv run emfieldbench export dipole.emfb.json currents --out out/dipole
uv run emfieldbench export dipole.emfb.json farfield --out out/dipole
uv run emfieldbench export dipole.emfb.json sweep --range 13e6 15e6 21 --out out/dipole
uv run emfieldbench export dipole.emfb.json touchstone
```

## `emfieldbench nec-export <path> [-o OUT] [--freq-hz F]`  (M2e)

Translate a project into **nec2c-dialect NEC cards** (Strategy H,
docs/NEC_ADAPTER.md §2 — the dialect rules, with the fixed-column-NEC
pitfalls, are documented there and in `solver/nec2c/cardgen.py`). Card
only: no engine needed to export. Outside the spike envelope (loads,
multi-source, tapering/auto seg, insulated radii, multi-layer ground,
`add_height_m`, `virtual_ground`, even-N feed grids) → rc 3 refusal
naming the mapping path. `--freq-hz` overrides `meta.freq_hz` for the
`FR` card (sweep use).

```bash
emfieldbench nec-export dipole.emfb.json -o dipole.nec      # write card
emfieldbench nec-export dipole.emfb.json                    # stdout
EMFIELDBENCH_NEC2C=/path/to/nec2c \
  emfieldbench solve dipole.emfb.json --backend nec2c       # live external solve
```

## `emfieldbench nearfield <path> (--points="x,y,z;…" | --box=x0,y0,z0,x1,y1,z1 [--samples nx,ny,nz]) [--backend B] [--out FILE] [--json]`  (M8; engine M2a)

Near-field E/H samples at the design frequency, metres, project frame
(z-up). Use the `--option=value` form for coordinate tuples, especially
when the first coordinate is negative (for example, `--box=-1,-1,0,1,1,2`
or `--points=-1,0,0`). `--box` builds a grid (default 5,5,5; ≤ 100 000 samples).
Samples inside a conductor → rc 2 refusal; samples below a ground plane
are **masked invalid** (reported as masked rows — never silently
zeroed). `--out` writes the canonical long-form CSV: six component rows
per valid sample (E_x,E_y,E_z,H_x,H_y,H_z — a real bug silently dropped
all H rows until the M8a gates pinned it). Full conventions:
docs/FILE_FORMATS.md §4.

## `emfieldbench optimize <path> --param WIRE:ENDPOINT:AXIS:LO:HI[:INIT] [--param …] [--freq F] [--zref Z] [--max-evals N] [--backend B] [--out NEW.emfb.json] [--json]`  (M8b)

Single-frequency SWR minimization over bounded wire-endpoint coordinates
(project length units). Derivative-free Nelder-Mead (the pipeline is a
black box); **every evaluation is a full gated solve** — the reported
answer is a fresh re-solve of the winning document (own provenance),
never the optimizer's word. Evaluation budget is a hard cap: overrun is
an rc-2 refusal, not a quiet "best so far". Bounds are honored at every
evaluation (pinned). v1 scope: endpoint coordinates + SWR objective —
the ARCHITECTURE.md §optimizer taxonomy (radius/polar variables, goals
mix, evolutionary explore stage) is incremental follow-on.

The GUI optimizer window (M9e, Tools ▸ Optimize SWR…) is a thin shell
over this exact contract — per-evaluation gated solves, the hard
budget cap (overrun shows as a visible refusal, nothing is applied),
a full history table, and Apply-best routed through the M9d undo
history.

Measured anchor (pinned by gates, 2026-12-22): resonant half-wave
length for the free u41 dipole at 14.05 MHz → 10.1254 m = **0.4745 λ**
(textbook ≈ 0.474), cross-checked against the independently computed
Im(Zin)=0 root (10.12544 m): agreement 0.06 mm (gate: < 2 mm);
98 evaluations, 0.05 s.

## `emfieldbench convert <src> <dst>`  (M8c)

Clean-room `.maa`/`.mma` ↔ `.emfb.json` interoperability — one `.maa`
side, one project side (direction inferred from extensions). Import
handles both surveyed structural variants, SEG taper markers, C/B/E
designator sources, rjx loads, segmentation parameters and the ground
row; the import report prints the **honest readings** (field-2
conductivity ambiguity, eps_r-from-soil derivation, comment capture)
and unknown sections are listed as ignored, never guessed. L/C and
S-parameter loads are refused by name (rc 2). Export emits canonical
variant B; non-metric projects are refused until converted. Full
contract + provenance: docs/FILE_FORMATS.md §2.

## `emfieldbench report <path> [--freq F] [--backend B] [--band F1 F2] [--points N] [--lang en|ru] [--verify-mesh] [--convergence-factor F] [--out report.pdf] [--figs STEM] [--fig-format png|svg] [--json]`  (M8e / AFB-14)

Bilingual (EN/RU) vector PDF dossier: model/setup/wire tables, fresh
gated solve results with full provenance (formulation, model hash,
backend), reproduction command; then sweep curves (Z + SWR) and gain
cuts (azimuth/elevation) as vector pages. `--figs` additionally writes
PNG/SVG figures. **One-payload contract (gated):** `--json` prints
exactly the payload the PDF/figures render — the machine answer and
the printed dossier can never drift. Unknown language is a refusal,
not a silent fallback. matplotlib (core dependency since M8e).

## `emfieldbench rev <log|commit|branch|checkout|diff> ...` 🆕 (AFB-01)

In-file Git-like revision control stored inside `.emfb.json` (zero external VCS):
- `emfieldbench rev log <path> [--branch NAME] [--json]` — list revisions newest-first (walks `parent_id` chain when `--branch` is set).
- `emfieldbench rev commit <path> -m "message" [--metrics-json FILE] [--json]` — snapshot `{meta, ground, setup, antennas}` onto the current branch and save atomically. Refuses empty messages or detached HEAD (rc 2, file untouched).
- `emfieldbench rev branch <path> <name> [--from REV] [--preset KEY] [--json]` — create a new branch at HEAD (or `--from REV`) and switch HEAD to it; when `--preset KEY` is given, snapshots uncommitted work on the previous branch if needed and commits the preset model on the new branch inside the same `.emfb.json` project.
- `emfieldbench rev checkout <path> <branch_or_rev> [--json]` — validate snapshot through `AntennaDocument.from_dict` before mutating; non-tip `rev_id` enters detached HEAD.
- `emfieldbench rev diff <path> <rev_a> <rev_b> [--json]` — structural diff (wires `ΔL`, loads, sources, 3D surface/parametric, ground, setup/limits) plus metric deltas when both sides carry `metrics_summary`.

## `emfieldbench check-limits <path> [--backend B] [--range F1 F2 N] [--json]` 🆕 (AFB-02)

Evaluates `setup.limits` pass/fail specification masks at `meta.freq_hz` (or over `--range F1 F2 N`), routing 3D solid surfaces through `rwg_surface` automatically and computing far-field metrics when `gain_dbi` or `fb_db` rules are present. Exit `0` on PASS, `2` on FAIL, unevaluable/missing metric, empty band, or invalid rules.

## `emfieldbench feedline <path> --cable PRESET --length M --balun RATIO [--freq HZ] [--zref OHM] [--backend B] [--json]` 🆕 (AFB-03)

Zero-mutation post-processing transform of antenna-terminal `Zin` through an ideal balun (`1:1`, `4:1`, `9:1`, `1:4`) followed by a lossy transmission line (`ideal_50`, `rg58`, `rg213`, `lmr400`, `rg6_75`, `ladder_450`, or `custom` with `--custom-z0/--custom-vf/--custom-alpha`). Uses the frozen `v0.2.0` skin-effect `sqrt(f)` attenuation law and overflow-safe ABCD power-delivery cascade. Works on both wire models and 3D solid surfaces; raw `Solution.zin` is never overwritten.

## `emfieldbench s-params <path> [--freq HZ | --range F1 F2 N] [--backend B] [--mimo] [--weights "1,0.5j,…"] [--out FILE.sNp] [--force] [--freq-unit MHz] [--format RI|MA|DB] [--json]` 🆕 (AFB-05, M10 part 1)

Computes the full complex N×N short-circuit port admittance `Y_port`, open-circuit impedance `Z_port = inv(Y_port)`, and S-parameter matrix `S = (I − Z0·Y_port)(I + Z0·Y_port)^−1` referenced to `setup.zref_ohm` (single multi-RHS solve on native wire and multi-port 3D solid surface backends `rwg_surface` / `gpu_metal` / `gpu_dense`), active port impedance/SWR under arbitrary `--weights`, optional `--mimo` `Z0`-terminated 3D-pattern ECC / diversity gain / TARC, and Touchstone `.sNp` export via `--out` (refuses overwrite without `--force`). Refuses single-port (`< 2` ports) models honestly (rc 2).

## `emfieldbench tdr <path> --range F1 F2 N [--vf 1.0] [--window hann|rectangular|kaiser] [--backend B] [--out FILE.csv] [--force] [--json]` 🆕 (AFB-07)

Computes a distance-resolved Time-Domain Reflectometry impedance profile `Z(x)` and step reflection `ρ(x)` from a uniform linear wideband frequency sweep (`N ≥ 8`, passive `|Γ| ≤ 1 + 1e-9`; routes 3D solid surfaces to `rwg_surface` automatically). Uses a low-pass Hermitian IFFT with one-sided DC-normalized spectral windowing (`hann`, `kaiser`, or `rectangular`) and phase-continuous sub-`f_0` DC extrapolation (explicitly flagged in `warnings` when `f_0 > Δf`). Distance `x = c·vf·t / 2` starts at the feed reference plane (`t = 0`); spatial resolution `Δx = c·vf / (2·BW)` is always reported and emits an honest warning when `Δx > 1.0 m`. Discontinuity peaks are detected on `|h(t)|` (>10% of max). `--out` writes `distance_m,time_ns,rho,impulse,z_ohm` CSV; `--json` emits `TDRProfile.to_dict()` (non-finite `Z` as `null` + `z_inf_mask`) plus provenance (`backend`, `model_hash`). Exit 2 on guard errors.

## `emfieldbench param-sweep <path> --target SPEC --min V1 --max V2 [--steps N] [--backend B] [--include-3d] [--json]` 🆕 (AFB-04)

Evaluates a guarded 1D parametric grid (`N` odd ≥ 3, default 31) in SI units over wire documents (`has_surface` refused with rc 2). Supported `--target` specs: `wire:<id>:<p1|p2>:<x|y|z|length>`, `wire:<id>:length`, `height`, `load:<idx>:<r_ohm|l_h|c_f|l_uh|c_pf|q|x_ohm>`, `source:<idx>:<voltage_v|phase_deg>`, or `frequency`. Every grid point passes through `AntennaDocument.from_dict` + `audit()` + gated solve; refused points are recorded with their exact guard reason without aborting valid neighbours. Exit 0 if at least one frame succeeds; exit 2 on invalid target/range or when all frames are refused.

## `emfieldbench tolerance <path> --spec SPEC [--spec SPEC ...] [--trials N] [--max-trials M] [--seed S] [--backend B] [--target-swr V] [--range F1 F2 N] [--json]` 🆕 (AFB-06)

Runs One-At-a-Time (OAT) sensitivity tornado analysis (ranking parameters by worst-case SWR swing and resonant-frequency shift) and deterministic seeded Monte Carlo production-yield simulation (`np.random.default_rng(seed)`). Supported `--spec` tokens: `wire:<id>:length:±<v>[%|m|mm]`, `wire:<id>:radius:±<v>[%|mm]`, `load:<idx>:<r|l|c>:±<v>%`, `height:±<v>[m|mm]` (optional `:normal` or `:uniform` distribution suffix; uniform default). Every trial is evaluated strictly against `setup.limits` via `analysis/limits.py:evaluate_limits` (or an explicit `--target-swr` threshold when no limits are configured); physically invalid perturbed geometries (e.g. wires below ground) are recorded as honest refusals (`n_refused`) without aborting the run. Refuses 3D solid surfaces, explicit `--backend gpu_dense` when CUDA is unavailable (auto mode falls back to `galerkin_pws` and records provenance), invalid specs, or `--trials > --max-trials` (rc 2). Exit 0 on completion even when production yield is below 100%.

## `emfieldbench vna-import <file.s1p> [--zref 50] [--json]` 🆕 (AFB-09)

Imports a VNA / Touchstone 1.0 1-port `.s1p` measurement via the
headless `io/touchstone.py:read_s1p` reader (docs/FILE_FORMATS.md §4.1):
`S` or `Z` parameters in `RI`/`MA`/`DB`, units `Hz`/`kHz`/`MHz`/`GHz`,
renormalized to `--zref` (default 50 Ω). Prints the frequency range,
point count, file `Z0` vs target `zref`, and the min-SWR summary
(frequency + SWR). Malformed files — missing header, unknown
unit/format, non-finite values, ≤ 1 point, non-increasing/duplicate
frequencies, or non-passive `|Γ| > 1 + 1e-9` — are strict
`ProjectFileError` refusals (rc 2). `--json` emits the machine-readable
payload. The `.s1p` writer format (`# Hz Z RI R 1`) is untouched.

## `emfieldbench align <path> --weights "1@0deg,1@90deg" [--freq HZ] [--backend ...] [--step 5] [--apply OUT] [--force] [--json]` 🆕 (AFB-09)

Vector phasing / beam alignment over cached per-port fields
(`analysis/alignment.py`): superposes the per-source far fields with
the given complex weights (e.g. `"1@0deg,1@90deg"`, or plain complex
forms such as `"1,1j"`) at `--freq` (default `meta.freq_hz`) on a
`--step`-degree grid (default 5) via `--backend` (default
`galerkin_pws`), and prints the superposed pattern summary (max gain
and direction, `P_acc`). Analysis-only by default — nothing is written
unless `--apply OUT` writes a project with the equivalent source
phases at the design frequency (refuses overwrite without `--force`).
`--json` emits the machine-readable payload. Refuses `< 2` sources and
3D solid surfaces honestly (rc 2).

## `emfieldbench pattern-waterfall <path> --range F1 F2 N [--cut az|E|H] [--step 5] [--backend B] [--out FILE.csv] [--force] [--json]` 🆕 (AFB-08)

Computes a full frequency-vs-angle far-field pattern grid `(n_freq, n_angle)` headlessly via `analysis/waterfall.py` (automatically routing wire models through `compute_far_field` and 3D solid surfaces through `rwg_surface` + `compute_surface_far_field`). Outputs gain `gain_dbi`, directional front-to-back `fb_grid_db`, per-frequency `max_gain_dbi` / `fb_db`, and provenance. `--out` writes `freq_hz,angle_deg,gain_dbi,fb_db` CSV (refuses overwrite without `--force`); `--json` prints the JSON-safe matrix payload. Exit 2 on guard errors (invalid `--range`, non-divisor `--step`, or incompatible surface backend).

## `emfieldbench mcp [--core-only] [--transport stdio|streamable-http|sse] [--host H] [--port P] [--path PATH] [--stateless] [--status] [--install HARNESS|all] [--remove HARNESS|all] [--http-url URL]` 🆕 (AFB-10 / v0.3.0)

Starts the Model Context Protocol (MCP) server (`emfieldbench.mcp_server`) over `stdio` (default), `streamable-http`, or `sse`, or manages 1-click config installation across **8 external MCP harnesses** (`opencode`, `claude_code`, `claude_desktop`, `codex`, `antigravity`, `cursor`, `deepseek_harness`, `zcode`). Exposes **26 unified headless EM tools**, **5 live RF methodology guide resources**, and **9 RF workflow prompts** (pass `--core-only` for the strict 11-tool AFB-10 profile). Also available as `emfieldbench-mcp`. Requires the optional `[ai]` extra (`uv sync --extra ai`); missing `mcp` exits with rc 2 and a clear install hint. See `docs/AI_MCP.md`.

## `emfieldbench import-mesh <src> <out> --freq HZ [--unit mm|cm|m|in] [--feed-xyz X Y Z] [--feed-edge IDX] [--bridge-groups A B] [--weld-tol M] [--zref OHM] [--ground-mode free|perfect|real] [--name NAME] [--force] [--json]` 🆕 (AFB-11)

Imports an ASCII/binary `.stl` or `.obj` triangle surface mesh via `io/cad_mesh.py`, applies unit conversion and spatial vertex welding (`--weld-tol`, default `1e-7` m), runs the 4-gate `validate_rwg_mesh` validator (manifold edges, non-degenerate triangles, electrical resolution, active dense RWG edge cap), attaches delta-gap feed ports via `--feed-xyz`, explicit `--feed-edge`, or `.obj` `--bridge-groups`, and writes an `imported_mesh` `.emfb.json` project ready for `rwg_surface`, `gpu_metal`, or `gpu_dense`.

## `emfieldbench build aesa-custom <out> [--freq HZ] [--lattice hex|rect|circular_rings] [--rings N] [--pitch-mm MM] [--element-type dual_feed_patch|truncated_patch|stacked_patch] [--taper uniform|cosine|taylor|chebyshev|cosine_pedestal] [--sll DB] [--nbar N] [--scan-theta DEG] [--scan-phi DEG] [--pol rhcp|lhcp|lp] [--port-mode superposed_single|multiport_per_element] [--subdiv 1..4] [--force]` 🆕 (AFB-11)

Builds a parametric arbitrary-ring custom AESA 3D RWG surface project (`rings` 1–12 across hexagonal, rectangular, or circular-ring lattices with unified Taylor/Chebyshev/cosine-on-pedestal amplitude tapers from `analysis/array_taper.py`).

## `emfieldbench verify-mesh <path> [--freq HZ] [--backend B] [--factor 1.4] [--s11-tol 0.5] [--zin-rel-tol 0.05] [--gain-tol 0.25] [--strict] [--json]` 🆕 (AFB-14)

Refines the active antenna discretization by `--factor` (default `1.4×` — wire segment scaling, 3D RWG template subdivision, or conformal 1-to-4 triangle midpoint subdivision for imported CAD meshes), solves baseline vs refined meshes, and reports `Δ|S11|`, `|ΔΓ|`, `ΔZin`, `ΔSWR`, `ΔGain`, `ΔF/B`, `ΔAR`, power balance, `CONVERGED / MARGINAL / NOT CONVERGED` verdict, and validity envelope audit. With `--strict`, exits with rc 2 if `not_converged`. Also integrated into `emfieldbench report --verify-mesh`.

## `emfieldbench trust-audit <path> [--freq HZ] [--backend B] [--pre-solve-only] [--json]` 🆕 (AFB-14)

Runs the explicit validity envelope & physics-regime audit (`analysis/trust.py`): thin-wire `Δ/λ`, `a/Δ`, `a/λ`, wire proximity, low-height Fresnel real-ground warning, 3D RWG edge lengths, triangle angles, PEC-in-air substrate disclosure, lossless power balance, linear residual, and single-port passivity.

## `emfieldbench hw-bench [cards...] [--dir DIR] [--no-cross-solver] [--plot FILE] [--markdown] [--json]` 🆕 (AFB-14 / AFB-15)

Runs the versioned, SHA-256 hash-verified measured-hardware & cross-solver benchmark suite (`benchmarks/hardware/hw-*.json`) against published IEEE/NBS/Kraus/Balanis/Mie measurements with explicit ± error bars and live `nec2c` / `mie_exact` cross-checks (honestly refusing volumetric multi-material cards pending `AFB-16`). `--plot` writes a Matplotlib normalized error-bar overlay figure (`png`/`svg`/`pdf`); `--markdown` emits a Markdown table.

## `emfieldbench materials [--json]` 🆕 (AFB-15)

Lists EMFieldBench's **22-material** commercial & GOST RF dielectric/substrate catalog (`Air`, `Rogers RT/duroid 5880`, `Taconic TLY-5`, `Rogers RO4003C`, `RO4350B`, `Isola I-Tera MT40`, `Panasonic Megtron 6`, `Rogers RO3003`, `RO3006`, `RO3010`, `TMM10i`, `FR-4 Standard`, `FR-4 High-Freq`, `GOST FAF-4D`, `FLAN-5`, `FLAN-10`, `PTFE`, `Alumina Ceramic 99.6% Al₂O₃`, `Polycor 99.7%`, `Fused Quartz`, `High-K Ceramic DRA`, `ABS / Polycarbonate Radome`) with `εr`, `tan δ`, standard thicknesses, `max_freq_ghz`, and datasheet citations.

## `emfieldbench mie-rcs [--freq-mhz 3000] [--radius-mm 23.873] [--eps-r 4.0] [--tan-delta 0.0] [--mu-r 1.0] [--subdiv 2] [--json]` 🆕 (AFB-15)

Solves homogeneous 3D dielectric sphere plane-wave scattering via native PMCHWT RWG MoM (`AFB-PMCHWT-RWG-3D-1.0`) and compares monostatic/forward RCS, scattering cross section, absorption cross section, and Optical Theorem closure directly against the exact closed-form analytical Mie (1908) series.


## Planned (honest stubs — rc 3 until delivered)

None right now — every planned M8 command has landed. The rc-3 stub
mechanism stays in place for future milestones.

## Examples

```bash
emfieldbench new dipole.emfb.json --freq 14.05e6
emfieldbench check dipole.emfb.json
emfieldbench info dipole.emfb.json --json
emfieldbench solve dipole.emfb.json            # M1 dense FP64 reference
emfieldbench solve dipole.emfb.json --json     # machine-readable
emfieldbench bench benchmarks/cards/*-v2.json # v2 cards vs pinned values
emfieldbench farfield dipole.emfb.json --out out/ant   # M2a field dataset
emfieldbench sweep dipole.emfb.json --range 13e6 15e6 41 --out out/sweep.csv
```