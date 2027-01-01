# AI Copilot & MCP Connector (`AFB-10` / `v0.3.0`)

EMFieldBench provides **two tightly unified AI workflows** powered by the exact same **26 headless EM antenna tools** (`src/emfieldbench/ai/tools.py`, `tools_core.py`, `tools_extended.py`) plus **5 live RF methodology guide resources** and **9 parameterized RF workflow prompts** (`src/emfieldbench/ai/guides.py`) — zero solver physics duplicated, every mutation guarded by `doc.audit()`, and every solver result backed by explicit provenance (`galerkin_pws` default for wire antennas, `rwg_surface` / 40k-edge `hmat` for 3D solid surfaces, `multilayer_25d_mom` for grounded PCB stackups, and `pmchwt_rwg` for homogeneous 3D dielectrics).

---

## Mode 1 — Built-In Sidebar AI Copilot (OpenCode-Style)

By default, **AI Copilot** opens in the **Right Sidebar Panel** and **Context Help** opens in the **Left Sidebar Panel**. Both sides are configurable in **Settings → Appearance & Workspace** (`None (Hidden)`, `Context Help`, or `AI Copilot`); selecting a panel active on the opposite side automatically swaps them.

### Features
- **OpenCode-compatible Models JSON** (`Settings → AI Copilot & MCP Connector`): configure any OpenAI-compatible provider (local Ollama / Basalt-Ada / vLLM / LM Studio, OpenAI, OpenRouter, Anthropic-compatible gateways) using standard `opencode.json` syntax (`provider.<id>.options.baseURL`, `apiKey`, `{env:VAR}` secret expansion, `models.<id>`).
- **1-Click Import**: click **Import `opencode.json`…** in Settings to load your existing `~/.config/opencode/opencode.json` directly.
- **Persistent Chat Threads & Per-Thread Artifact Folders**: create, pin, rename, fork, export, and delete threads (`~/.config/emfieldbench/ai_threads/`), each paired with its own folder under **AI Projects Folder** (default `~/Documents/EMFieldBench/AI_Projects/`).
- **18 `/` Slash Commands & Inline Palette**: type `/` in the composer to open the command palette:
  - **Session commands (10):** `/new`, `/undo`, `/compact [focus]`, `/fork`, `/export [path]`, `/cd <dir>`, `/open <path>`, `/model [query]`, `/settings`, `/clear`.
  - **RF workflow macros (8):** `/tune-match`, `/sweep-bw`, `/wideband`, `/make-cp`, `/scale-band`, `/subarray` (alias `/array-2x2`), `/substrate`, `/verify`.
- **Live Context Meter & 80% Auto-Compaction**: a read-only circular ring + token/percentage pill in the composer tracks live prompt context against the active model limit (`ai/context.py`), automatically compacting older history at ≥ 80% (or on demand via `/compact`) with expandable compacted summary cards.
- **Granular Permission Gates**: configure `Auto` / `Ask` / `Deny` independently for **Thread Folder Files**, **External Files**, **Local Network (LAN)**, and **Internet** (`ai/permissions.py`), gating both LLM endpoints and the **6 interactive Copilot tools** (`em_web_search`, `em_web_fetch`, `em_list_folder`, `em_read_text_file`, `em_write_text_file`, `em_open_project`).
- **Live Workbench Sync + Full Undo**: when the Copilot builds a template, loads/opens a project, edits wire/surface geometry or substrate layers, updates `zref_ohm`, scales to a target frequency, sets ground/loads, matches the feedpoint, or optimizes dimensions, the active workbench updates live — adopting saved file paths cleanly, resetting stale selections, switching the preset selector to `Custom / Manual` when custom geometry is active, and pushing an undo snapshot (**Ctrl+Z** / **Cmd+Z**).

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

## Mode 2 — External Harnesses via MCP Server (`stdio` / `streamable-http` / `sse`)

Install the optional `[ai]` extra once:

```bash
uv sync --extra ai
# or: pip install "emfieldbench[ai]"
```

Run the MCP server over **stdio** (default) or **HTTP/SSE**, or manage external client configs directly via CLI:

```bash
emfieldbench mcp                          # full 26-tool suite + 5 RF guides + 9 workflow prompts (stdio)
emfieldbench mcp --core-only              # strict 11-tool AFB-10 core profile
emfieldbench-mcp                          # direct console script
emfieldbench mcp --transport streamable-http --host 127.0.0.1 --port 8765 --path /mcp
emfieldbench mcp --transport sse --host 127.0.0.1 --port 8765
```

### 1-Click Installer for 8 External MCP Clients (`ai/mcp_install.py`)

Both **Settings → AI Copilot & MCP Connector → External MCP Clients** and the CLI support 1-click detection, install, and removal across **8 MCP harnesses**:

| Harness ID | Client | Config Format | Default Config Path |
|---|---|---|---|
| `opencode` | **OpenCode** | JSON (`mcp`) | `~/.config/opencode/opencode.json` |
| `claude_code` | **Claude Code** | JSON (`mcpServers`) | `~/.claude.json` |
| `claude_desktop` | **Claude Desktop** | JSON (`mcpServers`) | OS App Support `claude_desktop_config.json` |
| `codex` | **Codex CLI** | TOML (`mcp_servers`) | `~/.codex/config.toml` |
| `antigravity` | **Antigravity** | JSON (`mcpServers`) | `~/.gemini/antigravity/mcp_config.json` |
| `cursor` | **Cursor** | JSON (`mcpServers`) | `~/.cursor/mcp.json` |
| `deepseek_harness` | **DeepSeek Harness** | YAML (`insert`) | `~/.dsh/profiles/desktop/cordis.patch.yml` |
| `zcode` | **ZCode (Z.ai)** | JSON (`mcp.servers`) | `~/.zcode/cli/config.json` |

```bash
emfieldbench mcp --status                       # list detected clients & connection status
emfieldbench mcp --install claude_code          # install into Claude Code
emfieldbench mcp --install deepseek_harness     # install into DeepSeek Harness
emfieldbench mcp --install zcode                # install into ZCode (Z.ai)
emfieldbench mcp --install all                  # install into all detected harnesses
emfieldbench mcp --install opencode --http-url http://127.0.0.1:8765/mcp
emfieldbench mcp --remove zcode                 # remove EMFieldBench entry cleanly
```

### Live MCP Resources, Workflow Prompts & Dynamic Solver Cap
- **Resources (5):** `emfieldbench://guides/methodology`, `emfieldbench://guides/optimization`, `emfieldbench://guides/templates`, `emfieldbench://guides/workflows`, `emfieldbench://guides/dielectrics_and_trust` (also discoverable via `em_list_catalog(kind="guides"|"methodology"|"workflows"|"template_specs")` for clients that only call tools).
- **Prompts (9):** `design_optimal_antenna`, `tune_match`, `sweep_bw`, `wideband_patch`, `make_cp`, `scale_band`, `design_subarray`, `design_substrate_patch`, `verify_and_audit`.
- **Configurable 3D Surface RWG Edge Cap:** defaults to **8,500** RWG edges (configurable `6,000–32,000` in **Settings → Solver & Project Defaults** or via `EMFIELDBENCH_MAX_RWG_EDGES`, auto-scaled to 23% of host RAM; meshes exceeding the dense cap route automatically to multi-level 40k-edge `hmat`). Running MCP servers hot-reload `settings.json` changes automatically via mtime caching and expose the active cap in `em_list_catalog()["solver_limits"]` and `em_solve()["mesh"]`.

### Manual Config Snippets

#### OpenCode (`~/.config/opencode/opencode.json`)

```json
{
  "mcp": {
    "emfieldbench": {
      "type": "local",
      "command": ["emfieldbench", "mcp"],
      "enabled": true
    }
  }
}
```

#### Claude Code / Claude Desktop / Cursor / Antigravity (`mcpServers`)

```json
{
  "mcpServers": {
    "emfieldbench": {
      "command": "emfieldbench",
      "args": ["mcp"]
    }
  }
}
```

---

## Tool Reference (26 Unified EM Tools)

All tools return JSON-safe dicts containing `"ok": true|false` (never `NaN`/`Inf`, never unhandled exceptions over stdio/HTTP).

### Core AFB-10 Tools (11)

| Tool | Purpose |
|---|---|
| `em_build_template` | Build a parametric antenna template (34 builders incl. `dipole`, `yagi`, `moxon`, `quad`, `lpda`, `surface` [25 3D kinds], `aesa-custom`) to `.emfb.json` |
| `em_load_preset` | Materialize any of the **113 built-in presets across 11 groups** to `.emfb.json` |
| `em_inspect_project` | Read wires, surface & substrate stackup spec, sources, loads, ground, limits, `model_hash`, and audit errors/warnings |
| `em_update_geometry` | Mutate wire coordinates/radii/segments, surface/substrate parameters, sources, loads, `zref_ohm`, or frequency with atomic guard validation |
| `em_solve` | Single-frequency EM solve (`galerkin_pws`, `rwg_surface`, `hmat`, `multilayer_25d_mom`, `pmchwt_rwg`, `gpu_metal`, `gpu_dense`) → `Z_in`, SWR, `G_max`, F/B, efficiency, CP `polarization` (`sense`, `ar_db`, `g_rhcp_dbic`, `g_lhcp_dbic`, `xpd_cp_db`), `mesh` telemetry, provenance |
| `em_sweep` | Frequency sweep returning per-point `Z_in`, SWR, `f_res_hz`, `min_swr`, `bw_1p5_hz`, and `bw_2to1_hz` |
| `em_match` | Feedpoint matching (`series_reactance`, `series_ladder`, or `pad`) with optional in-place `--apply` |
| `em_optimize` | Bounded Nelder-Mead wire or Global→Local 3D surface geometry optimization (`swr`, `gain`, `fb`, or composite) with guard enforcement |
| `em_check_limits` | Evaluate `setup.limits` pass/fail mask against solved metrics & margins |
| `em_rev_branch` | Create or switch project revision branches (`AFB-01`) |
| `em_rev_commit` | Commit an immutable project revision snapshot with message |

### Extended Editor, CAD, Dielectric, Trust & Analysis Tools (15)

| Tool | Purpose |
|---|---|
| `em_list_catalog` | Discover templates, 113 presets, ground presets, live `solver_limits`, and RF methodology guides/workflows |
| `em_edit_antenna` | Full antenna editor operations (`scale`, `translate`, `rotate`, `set_ground`, `set_conductor`, `set_zref`, `load_file`, `add_wire`, `delete_wire`, `add_load`, `remove_load`, `set_surface_params`) |
| `em_import_cad_mesh` | Import external `.stl` / `.obj` 3D CAD meshes with unit scaling, vertex welding, 4-gate watertight check, and delta-gap feed edges (`AFB-11`) |
| `em_set_limits` | Configure `setup.limits` pass/fail mask rules directly on the project (accepts canonical keys and shorthand aliases) |
| `em_s_params` | Multi-port `Y`/`Z`/`S` matrix, reciprocity/passivity checks, and MIMO ECC/DG/TARC (`AFB-05`, wires & 3D surfaces) |
| `em_tolerance` | OAT sensitivity tornado + seeded Monte Carlo yield (`AFB-06`) |
| `em_tdr` | Wideband Time-Domain Reflectometry impedance profile `Z(x)` / `ρ(x)` (`AFB-07`) |
| `em_vna_import` | Import VNA Touchstone `.s1p` measurement (`AFB-09`) |
| `em_align` | Multi-port vector phasing / beam alignment (`AFB-09`) |
| `em_corporate_feed` | Synthesize & analyze planar corporate-fed microstrip patch arrays and 1-to-2 / 1-to-4 power dividers (`AFB-11`) |
| `em_verify_mesh` | 1-click `~1.4×` mesh-refinement convergence check (`ΔZin`, `Δ|S11|`, `ΔGain`, `ΔAR`, power balance) (`AFB-14`) |
| `em_validity_audit` | Pre/post-solve physics Validity Envelope audit (`Trusted` / `Caution` / `Warning` findings) (`AFB-14`) |
| `em_hardware_benchmarks` | Run all **9 SHA-256 measured-hardware benchmark cards** (`hw-001`…`hw-009`) (`AFB-14`/`AFB-15`) |
| `em_list_materials` | Query the **22-material commercial & GOST RF dielectric/substrate catalog** (`AFB-15`) |
| `em_mie_rcs` | Analytical Mie (1908) vs `pmchwt_rwg` dielectric sphere scattering verification (`AFB-15`) |

---

## Worked Optimal-Antenna Design Workflow

1. **Branch**: `em_rev_branch(path, "yagi-2m-opt")` to isolate experiments.
2. **Build**: `em_build_template("yagi", path, 144.2e6, options={"elements": 5})` and `em_set_limits(path, [{"metric": "swr", "op": "<=", "threshold": 1.35}, {"metric": "gain_dbi", "op": ">=", "threshold": 9.0}])`.
3. **Baseline**: `em_solve(path)` + `em_sweep(path, 143e6, 146e6, 11)` to measure initial `Z_in`, SWR, `G_max`, and 2:1 bandwidth.
4. **Tune & Optimize**: `em_edit_antenna(path, "scale", {"target_freq_hz": 144.2e6})` or `em_optimize(path, params=[...], out_path=path, max_evals=25)`, followed by `em_match(path, mode="series", apply_out_path=path)` if residual reactance remains.
5. **Verify & Commit**: `em_check_limits(path)` + `em_verify_mesh(path)` + `em_validity_audit(path)` → confirm `passed: true` & `Trusted` → `em_rev_commit(path, "2m 5-el Yagi tuned to SWR < 1.3")`.

---

## Guard & Security Contract

- **Atomic Guard Refusals**: every mutating tool (`em_update_geometry`, `em_edit_antenna`, `em_match`, `em_optimize`) runs `doc.audit()` and discretization guards before saving. If a proposed edit violates physical/numerical limits (e.g. thin-wire $\Delta/a$ ratio, wire-below-ground, invalid frequency), the tool returns `{"ok": false, "error_type": "ModelGuardError", "error": "..."}` and leaves the `.emfb.json` file on disk **byte-identical**.
- **Transport Isolation**: `emfieldbench mcp` defaults to local-only `stdio` (zero listening sockets); optional `--transport streamable-http` / `sse` binds strictly to `127.0.0.1` unless you explicitly pass `--host`. In Mode 1, external HTTP requests go only to the `baseURL` endpoints explicitly configured in your OpenCode Models JSON.
