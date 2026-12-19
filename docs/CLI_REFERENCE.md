# AntFieldBench — CLI Reference

Headless entry point: `antfieldbench` (console script → `antfieldbench.cli:main`).
The GUI shows the exact reproducible CLI command for every action from M8
 onward (CLI ↔ GUI parity, AGENTS.md §1).

Coverage: M0 commands (`new`, `check`, `info`, `gui`) + M1 commands
(`solve`, `bench`). Everything else stays an honest stub (rc 3).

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

## `antfieldbench new <path> [--name NAME] [--freq HZ] [--unit m|lambda] [--force]`

Creates a template `.afb.json` project (center-fed 20 m dipole at 10 m,
14.05 MHz default, ground mode `free`). Refuses to overwrite without
`--force` (rc 2).

## `antfieldbench check <path> [--json]`

Loads + strictly validates the project schema, then runs the structural
audit (zero-length wires → errors; duplicate wires / missing source →
warnings). Schema gates include: `ground.mode == "real"` requires ≥ 1 layer;
`"free"`/`"perfect"` require empty layers (ProjectFileError → rc 2).
Connectivity, junction graph, and wire-crossing checks arrive at M2.
`--json` emits `{ok, errors, warnings, stats}`.

## `antfieldbench info <path> [--json]`

Prints project summary (schema, name, unit mode, frequency, ground, Zref,
antenna/wire/source/load counts).

## `antfieldbench gui [path]`

Launches the skeleton PySide6 window. Requires the `gui` extra
(`pip install "antfieldbench[gui]"`); missing PySide6 → rc 2 with install hint.
Full workbench: M8.

## `antfieldbench solve <path> [--json] [--backend reference_dense]`  (M1)

Dense CPU FP64 reference solve, formulation **AFB-EFIE-PULSE-1.0**
(NUMERICAL_CONVENTIONS §4–§5; validation evidence: docs/M1_VALIDATION.md).
`--backend` accepts `reference_dense` only at M1 — anything else → rc 2.

Output (default): `Zin`, per-source Zin lines when multiple sources exist,
segment/wire/junction counts, solve residual, Z-symmetry, warnings,
formulation + model_hash provenance. `--json` emits
`{zin_ohm, currents, diagnostics, provenance}` with all complex values as
`{"re", "im"}` objects (including `diagnostics.zin_per_source`).

Guarantees (frozen): residual gate ‖Zr·Jr−Vr‖/‖Vr‖ ≤ 1e-6 enforced inside the
backend; singular matrices / LinAlgError → `ModelGuardError` (rc 2), never a
silent answer; memory preflight refuses Z above 4 GiB (rc 2) and warns above
N = 2561. Unimplemented physics (real ground, loads, taper, pulse offsets) →
honest refusal rc 3 naming M2 — never a PEC approximation.

**Multi-source currents semantics:** each RHS column is the response to that
source *alone*; `currents` exposes column 0 (feed 0) only, consistent with
`zin_ohm = V₀/I₀`; per-source impedances are in
`diagnostics.zin_per_source`. Per-source current columns land M2/M8.

Template smoke value: `solve` on a fresh `new` project →
`4020.736372230292 − 1271.3232416653523j` (λ-mode bit-identical).

## `antfieldbench bench [cards...] [--dir DIR] [--json]`  (M1)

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
uv run antfieldbench bench benchmarks/cards/*-v2.json        # v2 cards → rc 0
uv run antfieldbench bench                                   # default dir incl. retired
                                                             # v1 → refused, rc 3 (by design)
uv run antfieldbench bench benchmarks/cards/bench-001-halfwave-dipole.json
                                                             # v1 → refused, rc 3
```

## Planned (honest stubs — rc 3 until delivered)

| Command | Milestone |
|---|---|
| `sweep` | M2 — frequency characteristics |
| `farfield` | M2 — far-field integrator |
| `nearfield` | M8 — near-field window |
| `optimize` | M8 — optimizer |
| `export` | M2 (CSV/Touchstone) / M8 (PDF) |
| `convert` | M8 — `.maa` interoperability |

## Examples

```bash
antfieldbench new dipole.afb.json --freq 14.05e6
antfieldbench check dipole.afb.json
antfieldbench info dipole.afb.json --json
antfieldbench solve dipole.afb.json            # M1 dense FP64 reference
antfieldbench solve dipole.afb.json --json     # machine-readable
antfieldbench bench                            # v2 cards vs pinned values
```