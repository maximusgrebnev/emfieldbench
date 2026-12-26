# AI Copilot & MCP Connector (`AFB-10`)

AntFieldBench provides **two tightly unified AI workflows** powered by the exact same **19 headless EM antenna tools** (`src/antfieldbench/ai/tools.py`) plus **3 live RF methodology guide resources** and **7 parameterized RF workflow prompts** (`src/antfieldbench/ai/guides.py`) — zero solver physics duplicated, every mutation guarded by `doc.audit()`, and every solver result backed by explicit provenance (`galerkin_pws` default for wire antennas, `rwg_surface` for 3D solid surfaces).

---

## Mode 1 — Built-In Sidebar AI Copilot (OpenCode-Style)

By default, **AI Copilot** opens in the **Right Sidebar Panel** and **Context Help** opens in the **Left Sidebar Panel**. Both sides are configurable in **Settings → Appearance & Workspace** (`None (Hidden)`, `Context Help`, or `AI Copilot`); selecting a panel active on the opposite side automatically swaps them.

### Features
- **OpenCode-compatible Models JSON** (`Settings → AI Copilot & MCP Connector`): configure any OpenAI-compatible provider (local Ollama / Basalt-Ada / vLLM / LM Studio, OpenAI, OpenRouter, Anthropic-compatible gateways) using standard `opencode.json` syntax (`provider.<id>.options.baseURL`, `apiKey`, `{env:VAR}` secret expansion, `models.<id>`).
- **1-Click Import**: click **Import `opencode.json`…** in Settings to load your existing `~/.config/opencode/opencode.json` directly.
- **Persistent Chat Threads & Per-Thread Artifact Folders**: create, pin, rename, fork, export, and delete threads (`~/.config/antfieldbench/ai_threads/`), each paired with its own folder under **AI Projects Folder** (default `~/Documents/AntFieldBench/AI_Projects/`).
- **16 `/` Slash Commands & Inline Palette**: type `/` in the composer to open the command palette:
  - Session commands: `/new`, `/compact [focus]`, `/fork`, `/undo`, `/clear`, `/export [path]`, `/cd <dir>`, `/model [query]`, `/help`.
  - RF workflow macros (expand into structured EM workflows): `/design`, `/tune-match`, `/sweep-bw`, `/wideband`, `/make-cp`, `/scale-band`, `/array-2x2`.
- **Live Context Meter & 80% Auto-Compaction**: a read-only circular ring + token/percentage pill in the composer tracks live prompt context against the active model limit (`ai/context.py`), automatically compacting older history at ≥ 80% (or on demand via `/compact`) with expandable compacted summary cards.
- **Granular Permission Gates**: configure `Auto` / `Ask` / `Deny` independently for **Thread Folder Files**, **External Files**, **Local Network (LAN)**, and **Internet** (`ai/permissions.py`), gating both LLM endpoints and the 5 interactive Copilot tools (`af_web_search`, `af_web_fetch`, `af_list_folder`, `af_read_text_file`, `af_open_project`).
- **Live Workbench Sync + Full Undo**: when the Copilot builds a template, loads/opens a project, edits wire/surface geometry, updates `zref_ohm`, scales to a target frequency, sets ground/loads, matches the feedpoint, or optimizes dimensions, the active workbench updates live — adopting saved file paths cleanly, resetting stale wire-table selections, switching the preset selector to `Custom / Manual` when custom geometry is active, and pushing an undo snapshot (**Ctrl+Z** / **Cmd+Z**).

### Example OpenCode Models JSON

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "local/basalt-ada",
  "provider": {
    "local": {
      "name": "Local (Ollama / Basalt-Ada)",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "not-needed"
      },
      "models": {
        "basalt-ada": {
          "name": "Basalt-Ada",
          "limit": { "context": 32768, "output": 4096 }
        }
      }
    },
    "openai": {
      "name": "OpenAI",
      "options": {
        "baseURL": "https://api.openai.com/v1",
        "apiKey": "{env:OPENAI_API_KEY}"
      },
      "models": {
        "gpt-4o": {
          "name": "GPT-4o",
          "limit": { "context": 128000, "output": 16384 }
        }
      }
    }
  }
}
```

---

## Mode 2 — External Harness via MCP Server (OpenCode, Cursor, Claude Desktop)

Install the optional `[ai]` extra once:

```bash
uv sync --extra ai
# or: pip install "antfieldbench[ai]"
```

Run the stdio MCP server via either entry point:

```bash
antfieldbench mcp               # full 19-tool suite + 3 RF guide resources + 7 workflow prompts
antfieldbench mcp --core-only   # strict 11-tool AFB-10 core profile
antfieldbench-mcp               # direct console script
```

### Live MCP Resources, Workflow Prompts & Dynamic Solver Cap
- **Resources (3):** `antfieldbench://guides/methodology`, `antfieldbench://guides/templates`, `antfieldbench://guides/workflows` (also discoverable via `af_list_catalog(kind="guides"|"methodology"|"workflows"|"template_specs")` for clients that only call tools).
- **Prompts (7):** `design_optimal_antenna`, `tune_match`, `sweep_bw`, `wideband_patch`, `make_cp`, `scale_band`, `design_subarray`.
- **Configurable 3D Surface RWG Edge Cap:** defaults to **8,000** RWG edges (configurable `6,000–32,000` in **Settings → Solver & Project Defaults** or via `ANTFIELDBENCH_MAX_RWG_EDGES`, auto-scaled to 23% of host RAM: e.g. `22,000` on 32 GB, `31,000` on 64 GB). Running MCP servers hot-reload `settings.json` changes automatically via mtime caching and expose the active cap in `af_list_catalog()["solver_limits"]` and `af_solve()["mesh"]`.

### OpenCode (`~/.config/opencode/opencode.json`)

You can copy this snippet in one click from **Settings → AI Copilot & MCP Connector → Copy OpenCode MCP JSON**:

```json
{
  "mcp": {
    "antfieldbench": {
      "type": "local",
      "command": ["antfieldbench", "mcp"],
      "enabled": true
    }
  }
}
```

### Claude Desktop / Cursor (`claude_desktop_config.json` / `.cursor/mcp.json`)

Copy in one click via **Settings → Copy Claude/Cursor MCP**:

```json
{
  "mcpServers": {
    "antfieldbench": {
      "command": "antfieldbench",
      "args": ["mcp"]
    }
  }
}
```

---

## Tool Reference (19 Unified Tools)

All tools return JSON-safe dicts containing `"ok": true|false` (never `NaN`/`Inf`, never unhandled exceptions over stdio).

### Core AFB-10 Tools (11)

| Tool | Purpose |
|---|---|
| `af_build_template` | Build a parametric antenna template (`dipole`, `yagi`, `moxon`, `quad`, `lpda`, `patch`, etc.) to `.afb.json` |
| `af_load_preset` | Materialize any of the 96+ built-in presets to `.afb.json` |
| `af_inspect_project` | Read wires, surface spec, sources, loads, ground, limits, `model_hash`, and audit errors/warnings |
| `af_update_geometry` | Mutate wire coordinates/radii/segments, surface parameters, sources, loads, `zref_ohm`, or frequency with atomic guard validation |
| `af_solve` | Single-frequency EM solve (`galerkin_pws` default for wires, `rwg_surface` for 3D surfaces) → `Z_in`, SWR, `G_max`, F/B, efficiency, CP `polarization` (`sense`, `ar_db`, `g_rhcp_dbic`, `g_lhcp_dbic`, `xpd_cp_db`), `mesh` telemetry, provenance |
| `af_sweep` | Frequency sweep returning per-point `Z_in`, SWR, `f_res_hz`, `min_swr`, `bw_1p5_hz`, and `bw_2to1_hz` |
| `af_match` | Feedpoint matching (`series_reactance` or `l_network`) with optional in-place `--apply` |
| `af_optimize` | Bounded Nelder-Mead geometry optimization (`swr`, `gain`, `fb`, or composite) with guard enforcement |
| `af_check_limits` | Evaluate `setup.limits` pass/fail mask against solved metrics & margins |
| `af_rev_branch` | Create or switch project revision branches (`AFB-01`) |
| `af_rev_commit` | Commit an immutable project revision snapshot with message |

### Extended Editor, Tuning & Analysis Tools (8)

| Tool | Purpose |
|---|---|
| `af_list_catalog` | Discover templates, presets, ground presets, live `solver_limits`, and Layer 1 RF methodology guides/workflows |
| `af_edit_antenna` | Full antenna editor operations (`scale`, `translate`, `rotate`, `set_ground`, `set_conductor`, `set_zref`, `load_file`, `add_wire`, `delete_wire`, `add_load`, `remove_load`, `set_surface_params`) |
| `af_set_limits` | Configure `setup.limits` pass/fail mask rules directly on the project (accepts canonical keys and shorthand aliases) |
| `af_s_params` | Multi-port `Y`/`Z`/`S` matrix, reciprocity/passivity checks, and MIMO ECC/DG/TARC (`AFB-05`) |
| `af_tolerance` | OAT sensitivity tornado + seeded Monte Carlo yield (`AFB-06`) |
| `af_tdr` | Wideband Time-Domain Reflectometry impedance profile `Z(x)` / `ρ(x)` (`AFB-07`) |
| `af_vna_import` | Import NanoVNA Touchstone `.s1p` measurement (`AFB-09`) |
| `af_align` | Multi-port vector phasing / beam alignment (`AFB-09`) |

---

## Worked Optimal-Antenna Design Workflow

1. **Branch**: `af_rev_branch(path, "yagi-2m-opt")` to isolate experiments.
2. **Build**: `af_build_template("yagi", path, 144.2e6, options={"elements": 5})` and `af_set_limits(path, [{"metric": "swr", "op": "<=", "threshold": 1.35}, {"metric": "gain_dbi", "op": ">=", "threshold": 9.0}])`.
3. **Baseline**: `af_solve(path)` + `af_sweep(path, 143e6, 146e6, 11)` to measure initial `Z_in`, SWR, `G_max`, and 2:1 bandwidth.
4. **Tune & Optimize**: `af_edit_antenna(path, "scale", {"target_freq_hz": 144.2e6})` or `af_optimize(path, params=[...], out_path=path, max_evals=25)`, followed by `af_match(path, mode="series", apply_out_path=path)` if residual reactance remains.
5. **Verify & Commit**: `af_check_limits(path)` → confirm `passed: true` → `af_rev_commit(path, "2m 5-el Yagi tuned to SWR < 1.3")`.

---

## Guard & Security Contract

- **Atomic Guard Refusals**: every mutating tool (`af_update_geometry`, `af_edit_antenna`, `af_match`, `af_optimize`) runs `doc.audit()` and discretization guards before saving. If a proposed edit violates physical/numerical limits (e.g. thin-wire $\Delta/a$ ratio, wire-below-ground, invalid frequency), the tool returns `{"ok": false, "error_type": "ModelGuardError", "error": "..."}` and leaves the `.afb.json` file on disk **byte-identical**.
- **Local-Only Transport**: `antfieldbench mcp` speaks strictly over `stdio` — no network socket is opened. In Mode 1, external HTTP requests go only to the `baseURL` endpoints explicitly configured in your OpenCode Models JSON.
