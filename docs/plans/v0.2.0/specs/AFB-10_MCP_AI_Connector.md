# AFB-10 — MCP AI Connector (`antfieldbench mcp`)

**Source note:** `AGENT_AI_CONNECTOR.md` wins over the older `MCP.md`
(8 tools → **11 tools**, audit-reconciled: `af_rev_branch` and `af_rev_commit`
are separate tool functions). **Depends on:** AFB-01, AFB-02, AFB-04
(wraps their CLI/core APIs; stretch tools need AFB-05/06/07/09).
**Effort:** 3–4 days. **Gate:** §6. **Ships last — v0.2.0 release gate.**

## 1. Goal

Let LLM clients (Claude Desktop, Cursor, Cline, tool-calling agents)
iteratively design, edit, solve, sweep, match, verify limits, and branch
antennas through AntFieldBench's **guarded headless core** — never through
the GUI, never bypassing a guard. Local `stdio` only in v0.2.0.

## 2. Verified anchors

- Headless purity is the repo's first law (`AGENTS.md` §1.6):
  `mcp_server.py` must import **no** `PySide6`, `vtk`, or `pyvista`.
- Reusable entry points (verify signatures before wrapping — several
  differ from the zip's shorthand):
  - Build: `cli.py:cmd_build` / `presets.py:preset_document`,
    `BUILTIN_PRESETS` (73, verified) via `find_preset(key)`.
  - Solve: `solver.get_backend` + `SolveProblem`/`SolverOptions`
    (`protocol.py`); far field via `fields/farfield.py:compute_far_field`.
  - Sweep: `analysis/sweep.py:sweep_frequencies` → `SweepDataset.to_rows()`.
  - Match: `analysis/matching.py:match_series_reactance`,
    `match_series_ladder`, `pad_match` (return `(new_doc, report)`).
  - Optimize: `analysis/optimizer.py:optimize_swr` with
    `WireCoordParam` specs `WIRE:ENDPOINT:AXIS:LO:HI` (CLI `--param`).
  - Limits: `analysis/limits.py:evaluate_limits` (AFB-02).
  - Revisions: `core/revisions.py` (AFB-01).
  - Check: `AntennaDocument.audit()` (errors/warnings) + `doc.stats()`.
- `pyproject.toml` has no `ai` extra yet; `mcp` must be optional so headless
  installs stay lean.

## 3. Packaging & entry point

```toml
# pyproject.toml [project.optional-dependencies]
ai = ["mcp>=1.2.0"]
# [project.scripts]  (add)
antfieldbench-mcp = "antfieldbench.mcp_server:main"
```
Plus `antfieldbench mcp` subcommand in `cli.py` (stdio transport, default).
If `mcp` is not installed, `antfieldbench mcp` exits `2` with:
`MCP support requires the 'ai' extra: uv sync --extra ai` — never a
traceback, never a silent no-op. `uv run antfieldbench mcp` must work
from a source checkout (add the `[ai]` extra to the dev sync docs).

## 4. Tool contract — `src/antfieldbench/mcp_server.py`

Every tool: strict typed signature, docstring (the LLM reads it),
returns a JSON-serializable `dict`, and wraps guard failures as
`{"ok": false, "error": "<exact guard message>", "error_type": "ModelGuardError" | "ProjectFileError" | ...}`
— **never raise through the server** (a crashed server loses the session;
the LLM needs the reason to self-correct). Success envelope:
`{"ok": true, …payload…}`. Paths are validated (`Path` exists / parent
writable) before any write; mutations are **atomic** (write temp file in
the same directory, `os.replace`) so a refused update leaves the project
byte-identical.

| # | Tool | Wraps | Key returned fields |
|---|---|---|---|
| 1 | `af_build_template(template, out_path, freq_hz, options=None)` | `model/builders.py` dispatch (no argparse coupling) | `model_hash`, `summary` (wires/sources/loads counts), `freq_hz` |
| 2 | `af_load_preset(preset_key, out_path)` | `presets.find_preset` + `preset_document` | `model_hash`, `freq_hz`, `title`, `group` |
| 3 | `af_inspect_project(project_path)` | `load_project` + `audit()` + `stats()` + `discretize_document` (for min Δ/a on wire models) | full doc JSON (meta/ground/setup/antennas), `check`: `{errors, warnings, stats}`, min Δ/a ratio (wire models) |
| 4 | `af_update_geometry(project_path, wires=None, sources=None, loads=None, ground=None, freq_hz=None)` | `from_dict` rebuild + guards | new `model_hash`, `changed_sections`; refused ⇒ file untouched |
| 5 | `af_solve(project_path, freq_hz=None, backend="galerkin_pws", include_farfield=True)` | gated solve (routes `has_surface` to `rwg_surface` + `compute_surface_far_field`) + far field (5° grid) | `zin_ohm {re, im}`, `swr`, `max_gain_dbi`, `max_gain_dir_deg {zenith, azimuth}`, `fb_db`, `power_balance_rel`, `provenance` |
| 6 | `af_sweep(project_path, f_start_hz, f_stop_hz, n_points=11, backend="galerkin_pws")` | `sweep_frequencies` (surface-aware) | per-point `freq_hz, r_ohm, x_ohm, swr` + `min_swr_freq_hz`, `bw_2to1_hz` (contiguous 2:1-SWR band containing the minimum — define it, don't approximate) |
| 7 | `af_match(project_path, mode="series", apply_out_path=None, target_z=None, ladder_pulses=None)` | `matching.*` (series/ladder/pad; refuses `has_surface`) | before/after `zin_ohm`, `swr`, element values (L µH / C pF / pad r,x), `efficiency` (pad only), `verified` flag |
| 8 | `af_optimize(project_path, params, out_path, freq_hz=None, max_evals=120, backend="galerkin_pws")` | `optimize_swr` (`params`: list of `{"wire_id": int, "endpoint": "p1"|"p2", "axis": "x"|"y"|"z", "lo": float, "hi": float}` or `"WIRE:EP:AXIS:LO:HI"` strings) | optimized `model_hash`, final SWR, eval count, per-param final values |
| 9 | `af_check_limits(project_path)` | `evaluate_limits` on a single solve (surface-aware) | `passed`, per-rule margins, `worst_margin` |
| 10 | `af_rev_branch(project_path, branch_name, from_rev_id=None)` | `core/revisions.py:create_branch` | `branch`, `from_rev_id`, `model_hash` |
| 11 | `af_rev_commit(project_path, message)` | `core/revisions.py:commit_revision` | `rev_id`, `branch`, `model_hash` |

Stretch tools (implement only if AFB-05/06/07/09 have landed — mark
`optional` in the tool list, never in the required 11):
`af_s_params`, `af_tolerance`, `af_tdr`, `af_vna_import`.

**Defaults frozen:** `backend="galerkin_pws"` (the verified default — the
zip's older `MCP.md`/`cmd_match` default `reference_dense` is *not*
propagated here; matching tools use the caller's backend, defaulting to
`galerkin_pws` for consistency). `af_solve` far-field grid: 5°×5°,
`include_farfield=True`.

## 5. Documentation — `docs/AI_MCP.md`

Ready-to-paste configs for Claude Desktop and Cursor:
`{"command": "antfieldbench", "args": ["mcp"]}` (and the
`antfieldbench-mcp` variant), install instructions (`uv sync --extra ai`),
a worked example session (build dipole → solve → sweep → match → commit),
and the guard-error contract. No secrets, no network — the server is
local stdio; state that explicitly.

## 6. Tests — `tests/test_mcp_server.py`

- **Registration:** server exposes exactly the 11 required tools with the
  §4 signatures (inspect the tool list; `mcp` missing ⇒ `pytest.importorskip("mcp")`).
- **Round-trip:** build template → inspect → update geometry → solve →
  sweep → match → `af_rev_branch` + `af_rev_commit`; every step returns
  `ok: true` and the file on disk matches the returned `model_hash`.
- **Honest refusals:** update with a wire violating Δ/a ⇒ `ok: false`,
  `error_type == "ModelGuardError"`, file byte-identical (hash before/after);
  unknown template/preset ⇒ `ok: false` with a helpful list, no crash;
  solve a guard-invalid model ⇒ structured error, server still alive
  (next tool call succeeds).
- **Backend default:** `af_solve` without `backend` reports
  `provenance.backend == "galerkin_pws"`.
- CLI: `antfieldbench mcp` without the `ai` extra exits 2 with the
  install hint (simulate by blocking the import in a subprocess).
- Headless grep clean; `test_m9c_i18n.py` unaffected (no UI strings).

## 7. Acceptance — v0.2.0 release gate

- [ ] §6 green; manual smoke: Claude Desktop / Cursor config from
      `docs/AI_MCP.md` completes build→solve→match without the LLM
      hallucinating a guard bypass.
- [ ] `pyproject.toml` version bumped to `0.2.0` **only now**;
      `CHANGELOG.md` Unreleased → `0.2.0 (<release-date>)`.
- [ ] `README.md` status block updated; `ROADMAP.md` v0.2.0 → Shipped
      with evidence links (test names), M10/M11 remainder as in roadmap §5.
- [ ] `uv run pytest -q` + `ruff` green on the **final** tree (all ten
      phases together, not per-phase snapshots).

## 8. Non-goals

No HTTP/SSE transport, no auth, no remote execution, no write access
outside caller-supplied paths, no auto-apply of LLM edits without a
guarded `af_update_geometry` round-trip. The MCP server is a client of
the core, never a second implementation of it.
