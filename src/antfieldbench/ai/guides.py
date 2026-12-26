"""Universal RF/EM antenna design guides, MCP resources, and workflow prompts.

Pure headless module (no PySide6 / PyVista / VTK / matplotlib). Provides:

- :data:`ANTENNA_METHODOLOGY_INSTRUCTIONS` — concise universal engineering
  methodology shared by both the internal AI Copilot system prompt and the
  external AntFieldBench MCP server ``instructions`` payload.
- Dynamic MCP resource renderers (``antfieldbench://guides/*``):
  - ``methodology``: coarse-to-fine meshing, physics parameter sensitivity,
    dense RWG edge budgeting, versioning, and engineering table reporting.
  - ``templates``: live-generated wire and 3D surface template catalog with
    exact valid parameter names, units, and guard ranges.
  - ``workflows``: reusable engineering recipes (impedance matching, BW sweep,
    wideband patch, circular polarization, band scaling, subarray design).
- Parameterized MCP prompt builders (``design_optimal_antenna``,
  ``tune_match``, ``sweep_bw``, ``wideband_patch``, ``make_cp``,
  ``scale_band``, ``design_subarray``).
"""

from __future__ import annotations

import inspect
from typing import Any

from ..formulation.rwg import DEFAULT_MAX_SURFACE_RWG_EDGES, get_max_surface_rwg_edges
from ..formulation.rwg_meshes import (
    SURFACE_DEFAULT_FREQ_MHZ,
    SURFACE_PARAM_SPECS,
    SURFACE_TEMPLATES,
)

__all__ = [
    "ANTENNA_METHODOLOGY_INSTRUCTIONS",
    "MCP_GUIDE_RESOURCES",
    "MCP_WORKFLOW_PROMPTS",
    "design_optimal_antenna",
    "design_subarray",
    "make_cp",
    "render_methodology_guide",
    "render_templates_guide",
    "render_workflows_guide",
    "scale_band",
    "sweep_bw",
    "tune_match",
    "wideband_patch",
]

#: Concise universal RF engineering methodology injected into both the MCP
#: server ``instructions`` field and the internal Copilot system prompt.
ANTENNA_METHODOLOGY_INSTRUCTIONS = f"""\
RF Engineering Methodology (AntFieldBench):
- Two-stage meshing (Coarse -> Fine): use moderate mesh density while hunting
  resonance/feed (`patch_ground`: `nx_patch`/`ny_patch` 12..16; surface arrays:
  `mesh_subdiv` 2), then switch to fine mesh (`20..24` or `3..4`) for final
  `Zin`, far-field, polarization, and sweeps. Watch `mesh.n_rwg_edges` against
  the active dense RWG cap (default {DEFAULT_MAX_SURFACE_RWG_EDGES} edges,
  configurable in Settings) and avoid extreme
  feed offsets that create sliver triangles near edges.
- Physics tuning knobs:
  * Patch (`patch_ground`, `patch_eshaped`, `patch_truncated_cp`, arrays):
    `patch_l_m` / `patch_size_m` shifts resonance (f_r ~ 1/L_eff);
    `feed_offset_frac` tunes R_in (toward center lowers R_in, toward edge
    raises R_in); `height_m` increases impedance BW and probe inductance X_in;
    `patch_w_m` adjusts radiation conductance/BW; `chamfer_m` tunes CP AR.
  * Circular polarization: `patch_ground` is single-probe linear. For RHCP/LHCP
    (AR < 3 dB), use `patch_truncated_cp`, `patch_seq_rot_array`,
    `sotm_phased_array`, `hex_patch_aesa`, `stacked_patch_array`, `qfh`, or
    `helix` (`pol_sense`: +1=RHCP, -1=LHCP) and check `polarization.ar_db` and
    `g_rhcp_dbic`/`g_lhcp_dbic` from `af_solve(include_farfield=true)`.
  * Arrays: keep element spacing ~0.50..0.65 lambda to suppress grating lobes
    while managing mutual coupling; check multi-port S21/active SWR with
    `af_s_params`.
  * Wires: scale wire radius with frequency (~0.002 lambda at GHz) to stay
    within thin-wire MoM guards.
- Non-destructive versioning: never overwrite a user's baseline/reference file.
  Save iterations via `af_rev_branch`/`af_rev_commit` or distinct versioned
  filenames (use unique identifiers — avoid rounded filenames that collide in
  parallel sweeps).
- Verification & reporting: pass `include_farfield=true` whenever Gain, F/B,
  beam direction, or AR matter. For band flatness, pair `af_sweep` (`bw_1p5_hz`,
  `bw_2to1_hz`) with `af_solve(include_farfield=true)` at band-low, center, and
  band-high. Always present a Markdown comparison table across iterations with
  exact tool outputs (`Version | Key Params | Z_in [Ohm] | SWR | Max Gain |
  F/B [dB] | Pol / AR | Verdict`).
- On-demand guides: read MCP resources `antfieldbench://guides/methodology`,
  `antfieldbench://guides/templates`, and `antfieldbench://guides/workflows`,
  OR call `af_list_catalog(kind="guides" | "methodology" | "workflows" |
  "template_specs")` when your client exposes tools only.
"""

_SURFACE_ROLE_NOTES: dict[str, str] = {
    "patch_ground": "Single-probe linearly polarized microstrip patch over finite ground",
    "patch_eshaped": "Wideband E-shaped slotted single-element patch (linear)",
    "patch_truncated_cp": "Single-element truncated-corner circularly polarized patch (RHCP/LHCP)",
    "patch_seq_rot_array": "2x2 sequentially-rotated CP patch subarray (wide AR & impedance BW)",
    "sotm_phased_array": (
        "Rectangular Nx x Ny dual-probe CP/linear SOTM phased array "
        "with Taylor taper & steering"
    ),
    "hex_patch_aesa": (
        "Hexagonal-lattice dual-probe CP AESA "
        "(1..12 rings; 1..4 rings fit dense cap cleanly)"
    ),
    "stacked_patch_array": "Wideband dual-layer stacked parasitic patch array (RHCP/LHCP)",
    "radar_series_patch": "Series-fed tapered microstrip patch linear array (mmWave/radar)",
    "conformal_cyl_patch": "Cylindrically conformal patch array",
    "vivaldi_tsa": "Wideband tapered-slot Vivaldi linear array",
    "vivaldi_eggcrate": "Dual-polarized Vivaldi eggcrate array",
    "gnss_choke_patch": "Multipath-rejecting GNSS choke-ring CP patch",
    "isoflux_ttc": "Spacecraft isoflux TT&C circularly polarized cavity/ring antenna",
    "cubesat_turnstile": "Deployable CubeSat canted turnstile on 3D bus chassis",
    "offset_reflector_horn": "Offset parabolic reflector fed by pyramidal horn",
    "parabolic_dish": "Prime-focus parabolic reflector dish",
    "corner_reflector": "Solid 3D metallic corner reflector with dipole feed",
    "bowtie": "Wideband planar solid bowtie dipole",
    "strip_dipole": "Flat metallic strip dipole",
    "adaptive_null_array": "Adaptive beamforming/null-steering array",
}


def render_methodology_guide() -> str:
    """Render the full universal AntFieldBench RF design methodology guide."""
    active_cap = get_max_surface_rwg_edges()
    return f"""\
# AntFieldBench RF Design & Optimization Methodology

This guide defines universal engineering practices for designing, analyzing,
and optimizing wire and 3D surface antennas through AntFieldBench's guarded
full-wave MoM solvers (`galerkin_pws` for wires, `rwg_surface` for 3D surfaces).

---

## 1. Closed-Loop Design Sequence

1. **Inspect & lock specifications first:**
   - Call `af_inspect_project` on an existing model before modifying it.
   - Encode quantitative limits early with `af_set_limits` using canonical
     metrics (`swr`, `gain_dbi`, `fb_db`, `r_ohm`, `x_ohm`) and `op` (`<=` / `>=`).
2. **Choose the right antenna topology (do not force the wrong template):**
   - Single linear patch -> `patch_ground`
   - Wideband single patch -> `patch_eshaped` (or taller `height_m` on `patch_ground`)
   - Single circularly polarized (RHCP/LHCP) patch -> `patch_truncated_cp`
   - 2x2 wideband CP subarray -> `patch_seq_rot_array`
   - Steerable rectangular phased array (2x2 to 8x8) -> `sotm_phased_array`
   - Hexagonal AESA -> `hex_patch_aesa`
   - Wideband stacked patch array -> `stacked_patch_array`
   - Wire arrays / Yagis / helices / QFH -> `af_list_catalog(kind="templates")`
3. **Coarse -> Fine optimization (two-stage speed & accuracy):**
   - **Stage A (Coarse search):** hunt resonance ($X_{{in}} \\to 0$) and input
     resistance ($R_{{in}} \\to Z_{{ref}}$) with moderate mesh density:
     - `patch_ground`: `nx_patch = 12..16`, `ny_patch = 12..16`
     - `sotm_phased_array` / `hex_patch_aesa` / `stacked_patch_array`: `mesh_subdiv = 2`
   - **Stage B (Fine verification):** lock dimensions on a fine mesh
     (`nx_patch = ny_patch = 20..24`, or `mesh_subdiv = 3..4` within cap), then
     run `af_solve(include_farfield=true)`, `af_sweep`, `af_check_limits`, and
     (for multi-port models) `af_s_params`.
4. **Verify honesty & convergence:**
   - Never fabricate or extrapolate solver metrics.
   - Always check `mesh.n_triangles`, `mesh.n_rwg_edges`, `power_balance_rel`,
     and `mesh.solve_residual_rel`.
   - If a tool returns `ok: false`, read `error`, `error_type`, and
     `accepted_options` (when present) and adjust parameters cleanly.

---

## 2. Physics Parameter Sensitivity Reference

### Microstrip Patch Antennas (Air / Finite Ground RWG MoM)
- **`patch_l_m` / `patch_size_m` (Resonant length):**
  Primary control of resonant frequency ($f_r \\propto 1 / L_{{\\text{{eff}}}}$).
  If $X_{{in}}$ indicates resonance is too high (capacitive below resonance or
  dip above target $f_0$), increase `patch_l_m`; if resonance is too low,
  decrease `patch_l_m`. First-order scale estimate:
  $L_{{\\text{{new}}}} \\approx L_{{\\text{{old}}}} \\cdot (f_r / f_0)$.
- **`feed_offset_frac` (Probe offset from patch center, fraction of $L$):**
  Primary control of input resistance $R_{{in}}$ at resonance:
  $R_{{in}}(x) \\approx R_{{\\text{{edge}}}} \\cos^2(\\pi x / L)$ (measured from edge).
  Moving the feed **closer to center** (smaller `feed_offset_frac`) lowers
  $R_{{in}}$; moving **closer to the radiating edge** (larger `feed_offset_frac`)
  raises $R_{{in}}$. Avoid extreme edge proximity (`> 0.42`) where probe-to-edge
  mesh cells become sliver triangles.
- **`height_m` (Patch height above ground):**
  Increases fractional impedance bandwidth roughly linearly with $h/\\lambda_0$,
  while adding series probe inductance ($+jX_{{in}}$). Raising `height_m`
  typically requires slightly reducing `patch_l_m` (larger fringing extension)
  and re-tuning `feed_offset_frac`.
- **`patch_w_m` (Patch width):**
  Wider patches raise radiation conductance (lowering edge $R_{{in}}$ and
  slightly widening bandwidth) while avoiding higher-order cross-pol modes
  ($W / L$ typically $1.05\\text{{--}}1.35$).
- **`ground_l_m`, `ground_w_m` (Finite ground plane):**
  Larger ground planes improve Front-to-Back Ratio (F/B) and reduce diffraction
  ripples, at the cost of extra RWG edges.
- **`chamfer_m` (Truncated-corner CP patches):**
  Splits degenerate $TM_{{10}}$ / $TM_{{01}}$ modes by $90^\\circ$. Tune
  `chamfer_m` to minimize `polarization.ar_db` ($< 3\\text{{ dB}}$) at center
  frequency while verifying `polarization.sense` matches RHCP or LHCP.

### Phased Arrays & Subarrays
- **Element spacing (`pitch_m`):**
  Typically $0.50\\lambda\\text{{--}}0.65\\lambda$. Tighter spacing increases
  mutual coupling ($S_{{21}}$) and active-SWR shift; wider spacing raises
  broadside gain slightly but risks grating lobes when steering (`steer_theta_deg`).
- **Circular polarization:**
  Set `pol_sense = +1` (RHCP) or `-1` (LHCP) on dual-probe / truncated-CP
  templates, and verify `polarization.ar_db`, `g_rhcp_dbic`, `g_lhcp_dbic`, and
  `xpd_cp_db` in `af_solve(include_farfield=true)`.
- **Dense RWG edge budget (active cap = {active_cap} edges; configurable in Settings):**
  - `sotm_phased_array` exact counts: 5x5 (`subdiv=2/3/4` = 1,820 / 4,340 / 8,060
    edges), 6x6 (`subdiv=2/3/4` = 2,657 / 6,305 / 11,681 edges), and 8x8
    (`subdiv=2/3/4` = 4,805 / 11,333 / 20,933 edges). Up to 5x5 `subdiv=4`,
    6x6 `subdiv=3`, and 8x8 `subdiv=2` solve cleanly at the default
    {DEFAULT_MAX_SURFACE_RWG_EDGES} cap; raising Settings to 12,000+ unlocks
    6x6 `subdiv=4` and 8x8 `subdiv=3`. For `mesh_subdiv >= 3`, `feed_offset_frac`
    (`0.18..0.40`, default `0.25`) pins the exact probe inset to tune active-port
    $R_{{in}}$ consistently across `subdiv=3` and `subdiv=4` (`subdiv=2` uses the
    compact edge-fed 3-cell mesh).
  - `hex_patch_aesa`: `mesh_subdiv=1` and `2` both use the minimal 3-cell
    dual-probe patch (~85 edges/element); 1..4 rings (7..61 elements, up to
    ~5,158 edges) fit within the dense cap. Larger rings (e.g., 12 rings = 469
    elements, ~39,790 edges) exceed dense RAM (~25 GB) and are intentionally
    guarded.
- **Mutual coupling:** use `af_s_params` on multi-port models to extract the
  full $S$-matrix ($S_{{11}}, S_{{21}}, S_{{31}}$), active SWR, and MIMO ECC/TARC.

### Wire Antennas
- Scale wire radius proportionally with wavelength ($r \\approx 0.002\\lambda$
  at microwave/mmWave frequencies) to satisfy thin-wire kernel assumptions.
- For lumped impedance matching on wire antennas, use `af_match` (not applicable
  to 3D solid surfaces). For geometry optimization on wires, use `af_optimize`.

---

## 3. Non-Destructive Versioning & File Hygiene

- **Never overwrite a baseline or validated reference model.**
- Prefer `af_rev_branch` + `af_rev_commit` inside a project, or save new
  candidate files with explicit unique suffixes (e.g. `<stem>_v2.afb.json`,
  `<stem>_h095mm.afb.json`).
- **Avoid rounding collisions in parameter sweeps:** format decimal parameter
  values unambiguously in filenames (e.g., `h095` and `h130`, never
  `Math.round(h_mm)` which collides `0.8/0.95/1.3 mm` into `1mm`).

---

## 4. Bandwidth, Gain Flatness & Reporting Standard

- **Fast broadband check:** run `af_sweep` across the operating band to extract
  `min_swr_freq_hz`, `min_swr`, `bw_1p5_hz` (SWR < 1.5), and `bw_2to1_hz`
  (SWR < 2.0), then run `af_solve(include_farfield=true)` at **band-low**,
  **band-center**, and **band-high** to quantify gain flatness, F/B, beam squint
  (`max_gain_dir_deg`), and axial ratio (`polarization.ar_db`).
- **Iteration comparison table:** summarize every simulation batch with a
  Markdown table containing exact solver numbers:

| Version | Params | Mesh (Tris/RWG) | Z_in [Ohm] | SWR | Gain [dBi] | F/B | Pol/AR | Verdict |
|---|---|---|---|---|---|---|---|---|
"""


def _format_surface_spec_line(spec: tuple[Any, ...]) -> str:
    pname, _lbl, unit, lo, hi = spec[0], spec[1], spec[2], spec[3], spec[4]
    if unit == "mm":
        return f"`{pname}` (metres; guard {lo:g}..{hi:g} mm)"
    if unit == "deg":
        return f"`{pname}` (deg; [{lo:g}, {hi:g}])"
    if unit == "int":
        return f"`{pname}` (int; [{int(lo)}, {int(hi)}])"
    return f"`{pname}` ([{lo:g}, {hi:g}])"


def render_templates_guide() -> str:
    """Render a live catalog of all 3D surface and wire templates with guard bounds."""
    from .tools_core import TEMPLATE_BUILDERS

    active_cap = get_max_surface_rwg_edges()
    lines: list[str] = [
        "# AntFieldBench Live Template & Guard Reference",
        "",
        "Generated directly from the active solver parameter schemas. Pass any",
        "3D surface template name as `template` to `af_build_template`, with",
        "parameters inside `options` (dimensional values in SI metres unless",
        "marked `deg`, `int`, or dimensionless fraction).",
        "",
        f"Active dense 3D surface RWG edge cap: **{active_cap}** edges "
        "(configurable in Settings).",
        "",
        "## 3D Solid Surface Templates (`rwg_surface`)",
        "",
    ]

    for tpl in SURFACE_TEMPLATES:
        f_mhz = SURFACE_DEFAULT_FREQ_MHZ.get(tpl)
        f_note = f" (default {f_mhz:g} MHz)" if f_mhz is not None else ""
        role = _SURFACE_ROLE_NOTES.get(tpl, "3D solid surface antenna")
        lines.append(f"### `{tpl}`{f_note}")
        lines.append(f"- **Role:** {role}")
        specs = SURFACE_PARAM_SPECS.get(tpl, [])
        if specs:
            joined = "; ".join(_format_surface_spec_line(s) for s in specs)
            lines.append(f"- **Allowed params & guards:** {joined}")
        lines.append("")

    lines.append("## Wire Templates (`galerkin_pws`)")
    lines.append("")
    for name, fn in TEMPLATE_BUILDERS.items():
        if name == "surface":
            continue
        sig = inspect.signature(fn)
        opts = [
            f"`{p}`"
            + (
                f"={param.default!r}"
                if param.default is not inspect.Parameter.empty
                else ""
            )
            for p, param in sig.parameters.items()
            if p != "freq_hz"
        ]
        opt_str = ", ".join(opts) if opts else "(frequency only)"
        lines.append(f"- **`{name}`**: {opt_str}")
    lines.append("")
    return "\n".join(lines)


def render_workflows_guide() -> str:
    """Render reusable step-by-step antenna engineering workflow recipes."""
    return """\
# AntFieldBench Standard Engineering Workflows

These recipes correspond to the parameterized MCP prompts exposed by the
AntFieldBench server. Every workflow preserves reference models and reports
exact solver outputs in a comparison table.

---

## 1. `tune_match` — Resonance & Impedance Matching ($X_{in} \\to 0$, $R_{in} \\to Z_{ref}$)
1. Call `af_inspect_project` to record current frequency, template, and geometry.
2. Save working copy to a new versioned path (never overwrite baseline).
3. **Coarse stage:** reduce mesh density if fine (e.g., `nx_patch=ny_patch=14..16`
   or `mesh_subdiv=2`). Sweep resonant length (`patch_l_m` / wire length) to
   zero out $X_{in}$ at target frequency, then adjust `feed_offset_frac` to
   bring $R_{in} \\to Z_{ref}$ (typically 50 Ohm).
4. **Fine stage:** restore/raise to fine mesh (`20..24` or `3..4`), re-solve
   with `include_farfield=true`, and fine-trim if mesh refinement shifted $f_r$.
5. Verify with `af_check_limits` and present a before/after comparison table.

## 2. `sweep_bw` — Impedance Bandwidth & Gain Flatness
1. Compute `n_points = round((f_stop - f_start) / step) + 1` (clamped to `[2, 201]`).
2. Run `af_sweep(project_path, f_start_hz, f_stop_hz, n_points)` to obtain
   `min_swr_freq_hz`, `min_swr`, `bw_1p5_hz` (SWR < 1.5), and `bw_2to1_hz` (SWR < 2.0).
3. Run `af_solve(include_farfield=true)` at **band-low**, **band-center**, and
   **band-high** to check gain flatness, F/B, beam squint (`max_gain_dir_deg`),
   and axial ratio (`polarization.ar_db`).
4. Report pass/fail against the requested SWR and gain-flatness limits.

## 3. `wideband_patch` — Bandwidth Widening
1. Inspect baseline `height_m`, `patch_l_m`, `patch_w_m`, and current `bw_1p5_hz`.
2. Option A (parametric single patch): increase `height_m` (typically
   $0.06\\lambda\\text{--}0.10\\lambda$), reduce `patch_l_m` to compensate
   increased fringing, and re-tune `feed_offset_frac` on a coarse mesh before
   fine verification.
3. Option B (wideband topology): compare against `patch_eshaped` (slotted
   wideband patch) or `stacked_patch_array` (dual-layer parasitic patch) built
   via `af_build_template`.
4. Verify broadband match with `af_sweep` and band-edge far-field solves.

## 4. `make_cp` — Circular Polarization (RHCP / LHCP, AR < 3 dB)
1. Check current `polarization` from `af_solve(include_farfield=true)`.
2. Note: `patch_ground` is single-probe linear. Switch to a CP-capable template
   if needed:
   - Single element -> `patch_truncated_cp` (tune `chamfer_m` & `patch_size_m`,
     set `pol_sense = +1` for RHCP or `-1` for LHCP).
   - 2x2 subarray -> `patch_seq_rot_array` (sequentially rotated CP patches).
   - Phased array -> `sotm_phased_array`, `hex_patch_aesa`, or `stacked_patch_array`
     with `pol_sense = +1` (RHCP) or `-1` (LHCP).
   - Wire -> `qfh`, `helix`, or `cloverleaf`.
3. Optimize until `polarization.sense` matches the target hand,
   `polarization.ar_db < 3.0`, and SWR/gain/F/B meet limits across the band.

## 5. `scale_band` — Frequency Scaling & Re-Tuning to a New Band
1. Compute scale factor $k = f_{\\text{old}} / f_{\\text{new}}$.
2. Create a new versioned project (`af_edit_antenna` with `action="scale"` and
   `params={"target_freq_hz": f_new}`, or `af_build_template` at `f_new`).
3. Verify guard bounds on all scaled dimensions (wire radius, `height_m`,
   `pitch_m`, mesh density), then run coarse -> fine `tune_match` + `sweep_bw`
   across `[f_min_hz, f_max_hz]` and verify main-beam stability (`max_gain_dir_deg`).

## 6. `design_subarray` — Subarray & Mutual Coupling Analysis
1. Build candidate subarray (`sotm_phased_array`, `patch_seq_rot_array`,
   `hex_patch_aesa`, `stacked_patch_array`, or wire `phased_array`) with element
   spacing $0.50\\lambda\\text{{--}}0.65\\lambda$ and check `mesh.n_rwg_edges`
   headroom against the dense cap.
2. Solve broadside (and steered angles if required) with `af_solve(include_farfield=true)`.
3. Run `af_s_params(project_path, include_mimo=true)` on multi-port models to
   measure $S_{11}$, inter-element coupling ($S_{21}, S_{31}$), and `active_swr`.
4. Sweep pitch vs gain / sidelobes / coupling and report the trade-off table.
"""


def design_optimal_antenna(requirements: str) -> str:
    """Design an optimal antenna for the given requirements.

    Structured engineering prompt for the external harness (OpenCode /
    Claude / Cursor): encode requirements with ``af_set_limits``, build or
    load a candidate, iteratively solve/sweep/edit/optimize/match, verify
    limits, and commit.
    """
    return (
        "You are an expert RF/EM antenna engineer using AntFieldBench via MCP. "
        f"Requirements: {requirements}\n\n"
        "Follow this methodology strictly using only AntFieldBench MCP tools "
        "(never bypass a guard, never invent solver numbers, never overwrite a "
        "user's baseline file):\n"
        "1. Read `antfieldbench://guides/templates` if unsure of template "
        "parameter names or guard ranges. Encode quantitative targets with "
        "`af_set_limits` first.\n"
        "2. Build a candidate with `af_build_template` or load one with "
        "`af_load_preset`; inspect it with `af_inspect_project`.\n"
        "3. Use two-stage Coarse -> Fine meshing: search resonance and feed "
        "match on a moderate mesh (`nx_patch/ny_patch` 12..16 or `mesh_subdiv` 2), "
        "then verify on a fine mesh (`20..24` or `3..4`) within the dense RWG cap.\n"
        "4. Iteratively solve with `af_solve(include_farfield=true)` and sweep "
        "with `af_sweep`; edit geometry with `af_edit_antenna` / "
        "`af_update_geometry`, optimize wires with `af_optimize` / `af_match`.\n"
        "5. Verify against all limits with `af_check_limits` (plus band-edge "
        "far-field solves for gain flatness & AR, and `af_s_params` for arrays).\n"
        "6. Save progress cleanly with `af_rev_branch` and `af_rev_commit`.\n"
        "Report a Markdown comparison table with model hash, mesh size, Zin, "
        "SWR, Max Gain, F/B, Polarization/AR, bandwidth, and limit margins."
    )


def tune_match(
    project_path: str,
    target_freq_hz: float,
    target_swr: float = 1.3,
) -> str:
    """Tune antenna resonance (X_in -> 0) and input resistance (R_in -> Zref)."""
    f_mhz = float(target_freq_hz) / 1e6
    return (
        f"Tune impedance match for `{project_path}` at {f_mhz:.3f} MHz "
        f"(target SWR <= {float(target_swr):.2f}, X_in -> 0 Ohm, R_in -> Zref).\n\n"
        "Workflow:\n"
        "1. Call `af_inspect_project` on the baseline; do NOT overwrite it "
        "(save iterations to a new versioned path or branch with `af_rev_branch`).\n"
        "2. Stage 1 (Coarse): use moderate mesh (`nx_patch/ny_patch` 12..16 or "
        "`mesh_subdiv` 2). Adjust resonant length (`patch_l_m` / wire length) to "
        "center resonance at the target frequency, then sweep `feed_offset_frac` "
        "to match R_in -> Zref.\n"
        "3. Stage 2 (Fine): restore fine mesh density, re-solve with "
        "`af_solve(include_farfield=true)`, and make final trim adjustments.\n"
        "4. Verify with `af_check_limits` and present a Markdown comparison table "
        "(Version | Key Params | Mesh | Z_in | SWR | Max Gain | F/B | Pol/AR | Verdict)."
    )


def sweep_bw(
    project_path: str,
    f_start_hz: float,
    f_stop_hz: float,
    step_hz: float = 50e6,
    swr_limit: float = 1.5,
) -> str:
    """Run an operating-band SWR sweep and 3-point far-field gain flatness check."""
    f1_mhz = float(f_start_hz) / 1e6
    f2_mhz = float(f_stop_hz) / 1e6
    step_mhz = max(1e-6, float(step_hz) / 1e6)
    span_hz = float(f_stop_hz) - float(f_start_hz)
    n_pts = max(2, min(201, round(span_hz / max(float(step_hz), 1.0)) + 1))
    f_mid_hz = 0.5 * (float(f_start_hz) + float(f_stop_hz))
    return (
        f"Evaluate operating bandwidth and gain flatness for `{project_path}` "
        f"from {f1_mhz:.3f} to {f2_mhz:.3f} MHz (step ~{step_mhz:.3f} MHz, "
        f"n_points={n_pts}, target SWR <= {float(swr_limit):.2f}).\n\n"
        "Workflow:\n"
        f"1. Run `af_sweep(project_path={project_path!r}, f_start_hz={float(f_start_hz)}, "
        f"f_stop_hz={float(f_stop_hz)}, n_points={n_pts})` and record `min_swr_freq_hz`, "
        "`min_swr`, `bw_1p5_hz`, `bw_2to1_hz`, and worst in-band SWR.\n"
        f"2. Run `af_solve(include_farfield=true)` at band-low ({float(f_start_hz)} Hz), "
        f"band-center ({f_mid_hz} Hz), and band-high ({float(f_stop_hz)} Hz) to "
        "check gain flatness, F/B, beam squint (`max_gain_dir_deg`), and "
        "`polarization.ar_db`.\n"
        "3. Report a Markdown table summarizing sweep bandwidth and 3-point "
        "radiation stability."
    )


def wideband_patch(
    project_path: str,
    target_freq_hz: float,
    target_bw_pct: float = 7.0,
) -> str:
    """Widen patch impedance bandwidth via height increase or wideband topology."""
    f_mhz = float(target_freq_hz) / 1e6
    return (
        f"Widen the impedance bandwidth of `{project_path}` around {f_mhz:.3f} MHz "
        f"(target fractional bandwidth >= {float(target_bw_pct):.1f}%).\n\n"
        "Workflow:\n"
        "1. Inspect the baseline (`af_inspect_project`) and record baseline "
        "`height_m`, `bw_1p5_hz`, and `bw_2to1_hz`; never overwrite the baseline.\n"
        "2. Increase `height_m` (typically 0.06..0.10 lambda) on a coarse mesh, "
        "re-tune `patch_l_m` (shorter to offset fringing) and `feed_offset_frac` "
        "(to compensate probe inductance and match R_in -> 50 Ohm). Use unique "
        "non-colliding filenames for height probes.\n"
        "3. If single-layer height alone hits probe-inductance limits, compare "
        "against `patch_eshaped` or `stacked_patch_array` built via "
        "`af_build_template` (check `antfieldbench://guides/templates`).\n"
        "4. Verify final candidate on a fine mesh with `af_sweep` and band-edge "
        "`af_solve(include_farfield=true)`, and report a comparison table."
    )


def make_cp(
    project_path: str,
    sense: str = "RHCP",
    target_ar_db: float = 3.0,
) -> str:
    """Design or convert an antenna to Circular Polarization (RHCP/LHCP)."""
    pol = "LHCP" if str(sense).strip().upper().startswith("L") else "RHCP"
    pol_sense = -1 if pol == "LHCP" else 1
    return (
        f"Achieve {pol} circular polarization (Axial Ratio < {float(target_ar_db):.1f} dB "
        f"in the main beam) starting from `{project_path}`.\n\n"
        "Workflow:\n"
        "1. Inspect `{project_path}` (`af_inspect_project`) and check current "
        "`polarization` (`sense`, `ar_db`, `g_rhcp_dbic`, `g_lhcp_dbic`) via "
        "`af_solve(include_farfield=true)`.\n"
        f"2. Note that `patch_ground` is single-probe linear. If linear, build a "
        f"CP-capable candidate (`pol_sense={pol_sense}`) without overwriting the "
        "baseline: `patch_truncated_cp` (single patch), `patch_seq_rot_array` "
        "(2x2 wideband CP), `sotm_phased_array`, `hex_patch_aesa`, or "
        "`stacked_patch_array` (read `antfieldbench://guides/templates` for bounds).\n"
        "3. Coarse -> Fine tune `patch_size_m`, `chamfer_m` (if truncated), and "
        "`feed_offset_frac` to meet both SWR and AR targets.\n"
        "4. Verify across band edges with `af_solve(include_farfield=true)` and "
        "present a comparison table including `sense`, `ar_db`, and CP gain [dBic]."
    )


def scale_band(
    project_path: str,
    target_freq_hz: float,
    f_min_hz: float,
    f_max_hz: float,
) -> str:
    """Scale and re-tune an existing antenna design to a new frequency band."""
    f0_mhz = float(target_freq_hz) / 1e6
    f1_mhz = float(f_min_hz) / 1e6
    f2_mhz = float(f_max_hz) / 1e6
    return (
        f"Scale and re-tune `{project_path}` for {f0_mhz:.3f} MHz "
        f"(operating band {f1_mhz:.3f}..{f2_mhz:.3f} MHz).\n\n"
        "Workflow:\n"
        "1. Inspect the source project (`af_inspect_project`); save the scaled "
        "model to a new versioned path so the original band file stays intact.\n"
        f"2. Scale geometry to {float(target_freq_hz)} Hz using `af_edit_antenna` "
        "(`action='scale'`, `params={'target_freq_hz': ...}`) or build a fresh "
        "scaled template, checking guard bounds in `antfieldbench://guides/templates`.\n"
        "3. Perform Coarse -> Fine tuning of resonant length and feed match, then "
        f"run `af_sweep` across [{float(f_min_hz)}, {float(f_max_hz)}] Hz.\n"
        "4. Check `af_solve(include_farfield=true)` at low, center, and high band "
        "frequencies to confirm pattern stability (no excessive main-beam squint) "
        "and report a comparison table."
    )


def design_subarray(
    template: str = "sotm_phased_array",
    freq_hz: float = 11.7e9,
    spacing_lambda: float = 0.58,
) -> str:
    """Build a subarray, evaluate mutual coupling (S21), and optimize gain/F/B."""
    f_mhz = float(freq_hz) / 1e6
    pitch_m = float(spacing_lambda) * (299_792_458.0 / max(float(freq_hz), 1.0))
    active_cap = get_max_surface_rwg_edges()
    return (
        f"Design a subarray using template `{template}` at {f_mhz:.3f} MHz with "
        f"target element spacing {float(spacing_lambda):.2f} lambda "
        f"(~{pitch_m * 1e3:.2f} mm).\n\n"
        "Workflow:\n"
        "1. Check parameter guard ranges in `antfieldbench://guides/templates` "
        f"and keep total RWG edges within the {active_cap}-edge "
        "dense cap.\n"
        "2. Build a coarse-mesh candidate with `af_build_template`, then run "
        "`af_solve(include_farfield=true)` to inspect Zin, SWR, Max Gain, F/B, "
        "polarization/AR, and `mesh.n_rwg_edges`.\n"
        "3. Run `af_s_params(project_path, include_mimo=true)` to evaluate "
        "mutual coupling (S21, S31), active SWR, and ECC/TARC.\n"
        "4. Compare spacing/taper trade-offs across versioned candidates, verify "
        "the best design with `af_sweep` + `af_check_limits`, and present a "
        "Markdown comparison table."
    )


#: Registered MCP guide resources: ``(uri, name, title, description, renderer)``.
MCP_GUIDE_RESOURCES: tuple[tuple[str, str, str, str, Any], ...] = (
    (
        "antfieldbench://guides/methodology",
        "methodology",
        "RF Design & Optimization Methodology",
        "Universal AntFieldBench coarse-to-fine meshing, physics parameter "
        "sensitivity, dense RWG edge budgets, versioning, and reporting rules.",
        render_methodology_guide,
    ),
    (
        "antfieldbench://guides/templates",
        "templates",
        "Live Template & Guard Parameter Reference",
        "Live-generated catalog of all 20 3D surface templates and wire "
        "templates with exact parameter names, units, and valid guard ranges.",
        render_templates_guide,
    ),
    (
        "antfieldbench://guides/workflows",
        "workflows",
        "Standard RF Engineering Workflows",
        "Reusable step-by-step recipes for impedance matching, BW sweeps, "
        "wideband patches, circular polarization, band scaling, and subarrays.",
        render_workflows_guide,
    ),
)

#: Registered MCP prompt functions.
MCP_WORKFLOW_PROMPTS: tuple[Any, ...] = (
    design_optimal_antenna,
    tune_match,
    sweep_bw,
    wideband_patch,
    make_cp,
    scale_band,
    design_subarray,
)
