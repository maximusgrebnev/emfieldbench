# EMFieldBench `v0.2.0` — Agent Implementation Plan (`AFB-01`…`AFB-10`)

> **Audited & Synchronized:** 2026-12-24 against live codebase state (`v0.1.1`,
> 73 built-in presets across 11 groups, 18 CLI subcommands, 11 solver backends,
> `main_window.py` 10,706 lines).
> **Governing documents:** [ROADMAP.md](../../../ROADMAP.md) · [PLAN.md](../../../PLAN.md) · [AGENTS.md](../../../AGENTS.md) · [Progress Dashboard](../../PROGRESS_DASHBOARD.html)

---

## 1. Verified Baseline State (2026-12-24)

Before starting `AFB-01`, confirm your working tree (`git status --short`) and
branch cleanly off the current baseline (do **not** reset/stash uncommitted work
without explicit user approval):

- **Solvers (11 registered):**
  - Primary CPU: `galerkin_pws` (`AFB-EFIE-PWS-3.0`, default), `rwg_surface`
    (`AFB-EFIE-RWG-3D-1.0`, 5 solid 3D templates), `galerkin_dense`
    (`AFB-EFIE-GALERKIN-2.0`).
  - Primary GPU: `gpu_metal` (macOS Apple Silicon), **`gpu_dense`** (upgraded
    Dec 24 to full FP64 `AFB-EFIE-PWS-3.0` + `AFB-EFIE-RWG-3D-1.0` on NVIDIA
    CUDA; primary Internal Solver on Windows/Linux when CUDA is present).
  - Experimental (Settings toggle): `matrix_free`, `hmat` (`AFB-EFIE-PWS-3.0`),
    plus legacy/oracle `reference_dense`, `mixed_dense`, `auto`.
  - External: `nec2c`.
  - All solver labels carry canonical English `[CPU]` / `[GPU]` prefixes in both
    EN and RU (`ui/i18n.py` `TECHNICAL_TOKENS` + `ui/settings_dialog.py`).
- **Packaging & Startup UX:** macOS `.dmg` built (`packaging/build_macos_dmg.sh`),
  Windows portable supports `-HostCuda` (CuPy + host CUDA 12 + `CudaSetupDialog`
  startup prompt / `AppSettings.suppress_cuda_prompt`) and `-BundleCuda`.
- **Schema (`model/document.py`):** `emfieldbench/project@0.1` (`TOP_LEVEL_KEYS`:
  `schema, meta, ground, setup, antennas, results, optimizer_history`; strict
  `_no_unknown_keys` on every sub-object).
- **GUI structure (`ui/main_window.py`):**
  - Left-pane tabs (6): **Geometry, Elements, Ground, Solve / Sweep, Presets, Logs**.
  - Output tabs (4): **Pattern** (`QPainter`), **3D View** (`PyVistaQt`), **Smith**
    (`QPainter`), **Sweep** (`Matplotlib`).
  - Undo: plain snapshot list `_undo_stack: list[dict]` (`apply_candidate`), NOT `QUndoStack`.
- **None of `AFB-01`…`AFB-10` exists yet:** no `src/emfieldbench/core/`,
  `revisions`, `limits`, `feedline`, `hotspots`, `param_scrub`, `multiport`,
  `tolerance`, `tdr`, `band_strip`, `waterfall`, `io/touchstone.py` reader,
  `alignment`, `trace_math`, or `mcp_server.py`.

---

## 2. Audit Corrections Applied to the Specs (Read Before Implementing)

Every bug discovered during the 2026-12-24 ground-truth audit has already been
patched in `specs/AFB-01`…`AFB-10`:

1. **`AFB-05` Multi-Port / MIMO physics fixes:**
   - Removing a voltage source on an unbroken wire enforces **`V_k = 0` (short circuit)**,
     not open circuit. Read `Y_port[k, j] = I_k^(j) / V_j`, then invert to
     `Z_port = inv(Y_port)` and `S = (I − Z0·Y)(I + Z0·Y)⁻¹`.
   - Single-source sanity checks `1 / Y_port[0, 0] == Solution.zin` (not `Z_port[0, 0]`).
   - Replaced impossible lossless antenna check `||SᴴS − I|| < 1e-6` with strict
     passivity (`I − SᴴS > 0`) and radiation power balance
     `P_rad(a) = ½ aᴴ (I − SᴴS) a`.
   - Fixed `TARC = sqrt(||S·a||² / ||a||²)` (real scalar in `[0, 1]`) and
     orthogonal-dipole `DG > 9.9 dB` (hard ceiling of `10·sqrt(1 − ECC)` is `10.0 dB`).
   - Pinned `Z0`-terminated embedded element patterns `F^(Z0) = F^(sc)·(I + Z0·Y)⁻¹` for IEEE MIMO ECC.
2. **`AFB-09` Touchstone `.s1p` reader fixes:**
   - Fixed `param == "S"` `RI` conversion: **`Γ = v1 + 1j * v2` directly** (NOT `Z = R + jX`).
   - Added `param == "Z"` support so EMFieldBench round-trips its own
     `io/exports.py:write_touchstone_s1p` (`# Hz Z RI R 1`) exports.
   - Aligned passive guard to `|Γ| ≤ 1 + 1e-9` (matching `AFB-07`).
3. **`AFB-07` TDR IFFT algorithm fix:**
   - Pinned low-pass Hermitian spectrum (`0, Δf, …, f_max` with honest real DC
     fill `Γ(0) = Re(Γ[0])` + warning when `f_0 > Δf`), exact DC-normalized
     window scaling so `ρ(t) = cumsum(h)` holds `Z(x) ≈ 75 Ω` past a 50→75 Ω
     step, and discontinuity peak detection on **`|h(t)|`** (not `|ρ(t)|`).
4. **Entity IDs & Load Parameter Units (`AFB-01`, `AFB-04`, `AFB-06`):**
   - `Wire.id` is **`int`**, not `str`.
   - `Source` and `Load` have **NO `id` field** — address by 0-based list index
     (`load_index` / `source_index`) or `(wire, pulse)` key in diffs.
   - `rlc` loads store `l_h` [H] / `c_f` [F] / `r_ohm`, while `trap` loads store
     `l_uh` [µH] / `c_pf` [pF] / `q`, and `rjx` stores `r_ohm` / `x_ohm`.
5. **Headless Purity, Hash Discipline & Surface Guards (`AFB-01`…`AFB-10`):**
   - `AFB-02`: `model/hashing.py:document_model_hash()` excludes `setup.limits`
     so editing visual masks never invalidates cached EM solves.
   - `AFB-03`: `hotspots.py` takes `model: DiscretizedModel` + `currents`
     (unified signature with per-wire slicing and `model.mids`).
   - `AFB-06`: `ComputeCancelled` MUST live in `model/errors.py` (never imported
     from `ui/workers.py` into `analysis/`), and explicit `--backend gpu_dense`
     refuses strictly without CUDA (only `backend_name=None` auto-selects).
   - `AFB-08`: corrected `pattern_view.py` & `smith_view.py` as **QPainter**
     widgets (not Matplotlib), documented integration with existing
     `AntennaCircuitWidget` and hover crosshairs, and specified the
     `pattern-waterfall` CLI.
   - `AFB-10`: reconciled **11 required tools** (`em_rev_branch` and
     `em_rev_commit` are separate tools), `model/builders.py` dispatch, and
     `em_optimize` JSON schema.
   - Explicit `doc.has_surface` handling specified across all 10 phases.

---

## 3. Execution Order & Dependency DAG

```text
AFB-01 Revisions ──┬──▶ AFB-04 Dynamic Scrub (Apply → Commit)
                   ├──▶ AFB-08 Interactive Chart UI (pinned compare overlays)
                   └──▶ AFB-10 MCP (em_rev_branch, em_rev_commit)

AFB-02 Limits ─────┬──▶ AFB-06 Tolerance & Monte Carlo (yield vs limits)
                   ├──▶ AFB-08 Interactive Chart UI (mask overlay & strip)
                   └──▶ AFB-10 MCP (em_check_limits)

AFB-03 Postproc Trio ── independent (after AFB-01 for schema discipline)
AFB-05 Multi-Port/MIMO ── independent core (discharges M10 part 1) ──▶ AFB-09 VNA/Alignment
AFB-07 TDR ──────────── independent core (sweep-only; .s1p input added in AFB-09)
AFB-10 MCP ──────────── LAST (release gate: bumps 0.1.1 → 0.2.0)
```

> **Serial UI rule:** `src/emfieldbench/ui/main_window.py` is 10,706 lines.
> Headless core modules (`AFB-02`, `AFB-05`, `AFB-07`) may be developed in
> parallel, but **all `main_window.py` UI wiring must land serially** with a
> full offscreen GUI test pass between phases.

| Phase | Spec | New Core / UI Modules | New CLI | Test Suite | Effort |
|---|---|---|---|---|---|
| **AFB-01** | [AFB-01_Revisions_History.md](specs/AFB-01_Revisions_History.md) | `core/revisions.py`, `ui/history_tab.py` | `rev log/commit/branch/checkout/diff` | `tests/test_revisions.py` | 4–6 d |
| **AFB-02** | [AFB-02_Limit_Masks.md](specs/AFB-02_Limit_Masks.md) | `analysis/limits.py` | `check-limits` | `tests/test_limits.py` | 2–3 d |
| **AFB-03** | [AFB-03_Postproc_Trio.md](specs/AFB-03_Postproc_Trio.md) | `analysis/feedline.py`, `analysis/hotspots.py` | `feedline` | `tests/test_postproc_trio.py` | 4–5 d |
| **AFB-04** | [AFB-04_Dynamic_Scrub.md](specs/AFB-04_Dynamic_Scrub.md) | `analysis/param_scrub.py`, `ui/param_scrub_bar.py` | `param-sweep` | `tests/test_param_scrub.py` | 5–7 d |
| **AFB-05** | [AFB-05_Multiport_MIMO.md](specs/AFB-05_Multiport_MIMO.md) | `analysis/multiport.py` | `s-params` | `tests/test_multiport_mimo.py` | 5–7 d |
| **AFB-06** | [AFB-06_Tolerance_MonteCarlo.md](specs/AFB-06_Tolerance_MonteCarlo.md) | `analysis/tolerance.py` | `tolerance` | `tests/test_tolerance.py` | 4–5 d |
| **AFB-07** | [AFB-07_TDR.md](specs/AFB-07_TDR.md) | `analysis/tdr.py` | `tdr` | `tests/test_tdr.py` | 2–3 d |
| **AFB-08** | [AFB-08_REW_UI.md](specs/AFB-08_REW_UI.md) | `analysis/band_strip.py`, `analysis/waterfall.py` | `pattern-waterfall` | `tests/test_rew_ui_features.py` | 4–5 d |
| **AFB-09** | [AFB-09_VNA_Alignment.md](specs/AFB-09_VNA_Alignment.md) | `io/touchstone.py`, `analysis/alignment.py`, `analysis/trace_math.py` | `vna-import`, `align` | `tests/test_vna_alignment.py` | 4–5 d |
| **AFB-10** | [AFB-10_MCP_AI_Connector.md](specs/AFB-10_MCP_AI_Connector.md) | `mcp_server.py` (optional `[ai]` extra) | `mcp` (`emfieldbench-mcp`) | `tests/test_mcp_server.py` | 3–4 d |

---

## 4. Mandatory Per-Phase Agent Verification Gates

A phase is **done** only when ALL of the following pass on the merged tree:

1. **Lint:** `uv run ruff check src tests scripts` → zero errors.
2. **Phase tests (unit + CLI + offscreen GUI + tamper/negative):**
   `QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg uv run pytest tests/test_<phase>.py -v`
3. **Bilingual i18n parity:**
   `QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg uv run pytest tests/test_m9c_i18n.py -q`
   *(Every new UI string in EN + RU; Latin-only tokens added to `TECHNICAL_TOKENS` only when actively shared identically.)*
4. **Headless purity check:**
   ```bash
   rg -n "PySide6|pyvista|import vtk" src/emfieldbench/core src/emfieldbench/analysis src/emfieldbench/model src/emfieldbench/io src/emfieldbench/mcp_server.py
   ```
   Must return **no matches**.
5. **Backward compatibility:** pre-v0.2.0 `.emfb.json` (no `head`/`branches`/`revisions`, no `setup.limits`) loads, solves, and re-saves without data loss.
6. **Documentation sync (same change as code, per `AGENTS.md` §1.7):**
   - `docs/CLI_REFERENCE.md` (new subcommands & flags)
   - `docs/FILE_FORMATS.md` (`AFB-01` revisions, `AFB-02` limits, `AFB-05` `.sNp`, `AFB-09` `.s1p` reader)
   - `docs/ARCHITECTURE.md` (new `core/` and `analysis/` modules)
   - `src/emfieldbench/ui/docs_dialog.py` & `src/emfieldbench/ui/context_help.py` (EN + RU)
   - `CHANGELOG.md` (Unreleased section; bump `0.1.1 → 0.2.0` **only at AFB-10 release gate**)
   - `docs/VERIFICATION.md` (new gates)
7. **Full regression suite:**
   `QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg uv run pytest -q`
