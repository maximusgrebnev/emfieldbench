# AFB-14 — Engineering Trust, 1-Click Mesh Convergence & Measured Hardware Benchmarks

> **Track:** `v0.3.0` · **Status:** ✅ Shipped / Verified (`2026-12-31`, `tests/test_afb14_trust_convergence_benchmarks.py`)
> **Goal:** Give every EMFieldBench solve transparent engineering trust diagnostics (Explicit Validity Envelope & Physics-Regime Audit), 1-click automated Mesh Convergence Verification (`emfieldbench verify-mesh` + GUI "Verify Mesh" + PDF dossier stamp), and a versioned, citation-backed Measured-Hardware & Cross-Solver Benchmark Suite (`benchmarks/hardware/` + `emfieldbench hw-bench`).

---

## 1. Motivation & Engineering Contract (PLAN.md §5, §6, §12)

A numerical MoM answer is only as trustworthy as its discretization convergence and physical regime validity:
- **Discretization drift:** Users routinely run coarse wire grids (`Δ > λ/10`) or coarse 3D RWG meshes (`subdiv = 1..2`) without knowing whether `Zin`, `|S11|`, `Gain`, or `AR` has converged.
- **Physics-regime boundaries:** Thin-wire EFIE degrades when `a/Δ > 0.25` or `a/λ > 0.01`; Fresnel real ground omits near-ground Sommerfeld coupling when `h < 0.2λ`; PEC-in-air RWG MoM does not model finite-`εr` dielectric substrates (`AFB-15`).
- **Independent validation:** Every claim of accuracy must be backed by versioned, hash-verified benchmark cards comparing EMFieldBench against published IEEE/NBS/NASA measurements with explicit ± error bars and cross-solver references (`nec2c`, plus honest refusals for dielectric cases pending `AFB-15`/`AFB-16`).

---

## 2. Architecture (Headless Core + CLI + MCP + Report + GUI)

### 2.1 Explicit Validity Envelope & Physics-Regime Audit (`src/emfieldbench/analysis/trust.py`)
Pure headless module (zero Qt/VTK imports):
- `TrustFinding(code, severity, category, title_en, title_ru, detail_en, detail_ru, metrics)` where `severity ∈ {"ok", "info", "warn", "fail"}`.
- `ValidityAudit(status, badge_label, model_hash, freq_hz, backend, formulation, model_kind, summary_metrics, findings)`:
  - `status`: `"trusted"` (no warn/fail), `"caution"` (≥1 warn, 0 fail), `"warning"` (≥1 fail).
- **Deterministic checks:**
  1. **Thin-wire regime:** `max(Δ/λ)` (`> 0.125` warn, `> 0.20` fail), `max(a/Δ)` (`> 0.25` warn, `> 0.50` fail), `max(a/λ)` (`> 0.01` warn, `> 0.03` fail), non-connected wire proximity (`d_min < 4a` warn), Fresnel real ground low height (`z_min < 0.20λ` without `ground_impedance_mode="sommerfeld"` warn).
  2. **3D RWG surface regime:** `median(L_edge/λ)` (`> 0.10` warn, `> 0.25` fail), `max(L_edge/λ)` (`> 0.25` warn, `> 0.55` fail), triangle min-angle (`min < 3°` or `p5 < 12°` warn; `min < 2°` fail), **PEC-only planar substrate disclosure** (`info` finding whenever a planar patch template is solved in air-dielectric PEC RWG MoM — citing `AFB-15`).
  3. **Post-solve numerical & physical invariants:**
     - Lossless power-balance closure (`power_balance_rel > 0.01` warn, `> 0.05` fail; marked `info` when real ground, finite wire conductivity, or lossy loads intentionally dissipate power).
     - Linear-system relative residual (`solve_residual_rel > 1e-4` warn, `> 1e-2` fail).
     - Single-port passivity (`Re(Zin) < -1e-6` fail).
     - Matrix condition estimate when reported (`cond_est > 1e8` warn, `> 1e12` fail).
     - Approximate-operator disclosure (`hmat` ACA tolerance & compression ratio as `info`).

### 2.2 1-Click Mesh Convergence Verification (`src/emfieldbench/analysis/convergence.py`)
Pure headless module:
- `refine_document_for_convergence(doc, factor=1.4, *, freq_hz=None) -> tuple[AntennaDocument, dict]`:
  - **Thin-wire models:** scales positive wire `seg` by `factor` (min `+2`, preserving odd parity on `C`-pulse and odd wires); for tapered `seg == -1` wires, increases uniform target density cleanly via `discretize_document` segment count × `factor` (odd parity preserved).
  - **3D RWG parametric templates:** increments each template's native discretization params (`mesh_subdiv`, `nx_patch`/`ny_patch`, `n_radial`/`n_across`, `n_along`, `n_wall_r`/`n_wall_z`, `n_rings`/`n_az`, `n_rod_seg`/`n_body_z`, `n_patch`, `n_axial`/`n_fin`) within `SURFACE_PARAM_SPECS` bounds toward `~1.4×` linear density.
  - **Imported CAD meshes (`imported_mesh`) & templates at param ceiling:** conformal 1-to-4 midpoint triangle subdivision (`_subdivide_rwg_mesh_1to4`) splitting every triangle into 4 congruent sub-triangles and splitting every excited feed edge `(u, v)` into `(u, m)` + `(m, v)` so the physical feed slit is preserved identically.
- `verify_mesh_convergence(doc, freq_hz=None, *, backend="auto", factor=1.4, tolerances=None, progress_cb=None) -> MeshConvergenceReport`:
  - Solves Baseline (`1×`) and Refined (`~1.4×`, auto-promoting to `hmat` if dense RWG edge cap would be exceeded and recording `refined_backend` transparently).
  - Computes far-field on both runs (`max_gain_dbi`, `fb_db`, `axial_ratio_db`, `power_balance_rel`).
  - Reports `delta_s11_db`, `delta_gamma`, `delta_zin_ohm`, `delta_zin_rel`, `delta_swr`, `delta_gain_db`, `delta_fb_db`, `delta_ar_db`, `power_balance_base`, `power_balance_refined`, `verdict` (`"converged"` | `"marginal"` | `"not_converged"`), and `validity` (`ValidityAudit` on baseline & refined).
  - Default engineering thresholds:
    - **Converged:** `Δ|S11| ≤ 0.50 dB` (or `|ΔΓ| ≤ 0.03`), `rel |ΔZin| ≤ 5%`, `|ΔGain| ≤ 0.25 dB`, `|ΔAR| ≤ 0.50 dB` (when CP `AR < 10 dB`).
    - **Marginal:** within `2×` of converged thresholds.
    - **Not Converged:** exceeds marginal thresholds.

### 2.3 Public Measured-Hardware & Cross-Solver Benchmark Suite (`benchmarks/hardware/` + `src/emfieldbench/benchmarks/hardware.py`)
- Card schema: `emfieldbench/hardware-benchmark@0.1`, hash-verified (`sha256` of canonical `problem`), immutable, full bibliographic reference + measurement method + explicit `±uncertainty` error bars + cross-solver reference anchors (`nec2c`, planned `palace_fem` / `openems_fdtd`).
- Initial curated suite (`benchmarks/hardware/`):
  1. `hw-001-nbs-yagi-5el.json` — NBS TN-688 (Viezbicke 1976) open-range measured 5-el Yagi-Uda (`galerkin_pws` + live `nec2c` cross-check).
  2. `hw-002-balanis-halfwave-dipole.json` — Balanis §4.6 / King–Middleton thin half-wave dipole (`galerkin_pws` + live `nec2c`).
  3. `hw-003-monopole-quarterwave-pec.json` — Brown & Woodward (1945) / Balanis §4.7 quarter-wave monopole over PEC (`galerkin_pws` + live `nec2c`).
  4. `hw-004-kraus-axial-helix-6turn.json` — Kraus Ch. 7 / King & Wong (1980 IEEE TAP) 6-turn RHCP axial-mode helix (`galerkin_pws` + live `nec2c`).
  5. `hw-005-yang-eshaped-air-patch.json` — Yang, Zhang, Ye & Rahmat-Samii (2001 IEEE TAP) measured wideband air-substrate E-shaped microstrip patch (`rwg_surface` 3D MoM, center + band-edge VSWR / Gain).
  6. `hw-006-hall-seq-rot-cp-2x2-patch.json` — Hall, Dahele & James (1989 IEE Proc. H) measured 2×2 sequentially-rotated CP patch array (`rwg_surface` 3D MoM, AR + Gain + SWR).
  7. `hw-007-mie-dielectric-sphere-ref.json` — Mie (1908) / Harrington Ch. 6 canonical dielectric sphere (`εr = 4.0`) — **honest refusal** (`requires_capability: "dielectric_mom_or_fem"`, `AFB-15`/`AFB-16`).
  8. `hw-008-rogers-patch-substrate-ref.json` — Balanis §14.2 / Carver & Mink (1981 IEEE TAP) microstrip patch on Rogers RT/duroid 5880 (`εr = 2.2`) — **honest refusal** (`requires_capability: "dielectric_mom_or_fem"`, `AFB-15`/`AFB-16`).
- Overlay plot generator `write_hardware_benchmark_plot(results, out_path)` (Matplotlib headless PNG/SVG/PDF with measured ± error bars, EMFieldBench markers, and live `nec2c` overlay when installed) + Markdown summary formatter.

### 2.4 CLI, MCP / AI Copilot, PDF Dossier & Desktop GUI Integration
- **CLI:**
  - `emfieldbench verify-mesh <project> [--freq HZ] [--backend NAME] [--factor 1.4] [--strict] [--json]`
  - `emfieldbench trust-audit <project> [--freq HZ] [--backend NAME] [--json]`
  - `emfieldbench hw-bench [paths...] [--dir DIR] [--plot PATH] [--markdown] [--json]`
  - `emfieldbench report <project> ... [--verify-mesh]`
- **PDF Report Dossier (`io/report.py`):** Always embeds the Validity Envelope Audit summary on Page 1; when `--verify-mesh` or precomputed convergence data is present, stamps `Δ|S11|`, `ΔZin`, `ΔGain`, `ΔAR`, power-balance residual, and convergence verdict (EN/RU).
- **MCP & AI Copilot:** Adds read-only `em_verify_mesh` tool (`ai/tools_core.py`, `ai/tools.py`, `mcp_server.py`) and attaches compact `validity_status` + `validity_warnings` to `em_solve`.
- **GUI:**
  - Banner **Trust badge** (`trust_pill_lbl`) next to `limit_pill_lbl` (Light, Dark, Sodium Vapor theme-aware; clickable to inspect findings & run convergence).
  - **Verify Mesh** button (`btn_verify_mesh`) in Solve / Sweep tab + compact **Trust / Mesh** row in `Solve Results` card (`trust_lbl`).
  - Dedicated bilingual **Trust, Convergence & Hardware Benchmarks Dialog** (`ui/verify_mesh_dialog.py`) with 3 clean tabs: **Validity Audit**, **Mesh Convergence (1× vs ~1.4×)**, and **Hardware Benchmarks**.

---

## 3. Verification Gates

- `tests/test_afb14_trust_convergence_benchmarks.py`:
  - Headless validity audit tests (trusted dipole, coarse wire, thick wire `a/Δ` fail, low real-ground Fresnel warning, PEC patch substrate disclosure, tampered power-balance & negative `Re(Zin)` failure).
  - Mesh refinement & convergence tests on thin-wire dipole, 3D parametric patch (`surface_patch_2450`), and imported CAD mesh (conformal 1-to-4 subdivision preserving feed slit).
  - Hardware benchmark suite: hash verification, all 6 runnable IEEE/NBS/Kraus/Balanis cards PASS within published ± error bars, both dielectric cards (`hw-007`, `hw-008`) return honest `"refused"`, overlay plot writes valid PNG, tampered hash triggers `ModelGuardError`.
  - CLI (`verify-mesh`, `trust-audit`, `hw-bench`, `report --verify-mesh`), MCP tool (`em_verify_mesh`), and offscreen PySide6 GUI tests (Trust badge updates on solve, Verify Mesh dialog opens and runs cleanly, EN/RU `test_m9c_i18n.py`, no layout clipping at `1280×820`).
