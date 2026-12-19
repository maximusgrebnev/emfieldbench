# AntFieldBench — CLI Reference (M0)

Headless entry point: `antfieldbench` (console script → `antfieldbench.cli:main`).
The GUI shows the exact reproducible CLI command for every action from M8
onward (CLI ↔ GUI parity, AGENTS.md §1).

## Exit codes — FROZEN

| Code | Meaning |
|---|---|
| `0` | success |
| `2` | validation / input / model error — `error: ...` on stderr |
| `3` | not implemented yet (milestone pending, PLAN.md §7) |
| `130` | interrupted (Ctrl-C) |

## Implemented at M0

### `antfieldbench new <path> [--name NAME] [--freq HZ] [--unit m|lambda] [--force]`

Creates a template `.afb.json` project (center-fed 20 m dipole at 10 m,
14.05 MHz default). Refuses to overwrite without `--force` (rc 2).

### `antfieldbench check <path> [--json]`

Loads + strictly validates the project schema, then runs the M0 structural
audit (zero-length wires → errors; duplicate wires / missing source →
warnings). M0 scope only — connectivity, junction graph, and wire-crossing
checks arrive at M2. `--json` emits `{ok, errors, warnings, stats}`.

### `antfieldbench info <path> [--json]`

Prints project summary (schema, name, unit mode, frequency, ground, Zref,
antenna/wire/source/load counts).

### `antfieldbench gui [path]`

Launches the skeleton PySide6 window. Requires the `gui` extra
(`pip install "antfieldbench[gui]"`); missing PySide6 → rc 2 with install hint.
Full workbench: M8.

## Planned (honest stubs — rc 3 until delivered)

| Command | Milestone |
|---|---|
| `solve` | M1 — dense CPU FP64 reference |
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
antfieldbench solve dipole.afb.json   # rc 3 until M1, names the milestone
```