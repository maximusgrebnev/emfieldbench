"""Universal RF/EM antenna design guides, MCP resources, and workflow prompts.

Pure headless module (no PySide6 / PyVista / VTK / matplotlib). Provides:

- :data:`ANTENNA_METHODOLOGY_INSTRUCTIONS` — concise universal engineering
  methodology shared by both the internal AI Copilot system prompt and the
  external EMFieldBench MCP server ``instructions`` payload.
- Dynamic MCP resource renderers (``emfieldbench://guides/*``):
  - ``methodology``: coarse-to-fine meshing, physics parameter sensitivity,
    dense RWG edge budgeting, versioning, and engineering table reporting.
  - ``optimization``: Global -> Local RF optimization playbook (wide-sweep mode
    diagnosis, crossing non-convex mode ridges, decoupled secant refinement,
    sweep-point budgeting, and Pareto verification).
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
    "design_substrate_patch",
    "make_cp",
    "render_dielectrics_and_trust_guide",
    "render_methodology_guide",
    "render_optimization_guide",
    "render_templates_guide",
    "render_workflows_guide",
    "scale_band",
    "sweep_bw",
    "tune_match",
    "verify_and_audit",
    "wideband_patch",
]

#: Concise universal RF engineering methodology injected into both the MCP
#: server ``instructions`` field and the internal Copilot system prompt.
ANTENNA_METHODOLOGY_INSTRUCTIONS = f"""\
RF Engineering Methodology (EMFieldBench):
- Two-stage meshing (Coarse -> Fine): use moderate mesh density while hunting
  resonance/feed (`patch_ground`: `nx_patch`/`ny_patch` 12..16; surface arrays:
  `mesh_subdiv` 2), then switch to fine mesh (`20..24` or `3..4`) for final
  `Zin`, far-field, polarization, and sweeps. Watch `mesh.n_rwg_edges` against
  the active dense RWG cap (default {DEFAULT_MAX_SURFACE_RWG_EDGES} edges,
  configurable in Settings) and avoid extreme
  feed offsets that create sliver triangles near edges.
- Physics tuning knobs:
  * Patch (`patch_ground`, `patch_inset_substrate`, `patch_stacked_substrate`,
    `patch_eshaped`, `patch_truncated_cp`, arrays):
    without a `substrate`, built-in RWG patches are **air-dielectric (`eps_r = 1`)**,
    so resonant length is ~0.46..0.49 lambda_0 (~56..60 mm at 2.45 GHz);
    **with a planar dielectric substrate** (`multilayer_25d_mom`, AFB-15 — single-layer
    `patch_inset_substrate`, embedded radome stackups, or Dual-PCB wideband stacked
    parasitic patches `patch_stacked_substrate`, built with
    `options={{"substrate_material": "rogers_rt5880", "substrate_h_mm": 1.575}}` or
    multi-layer `options={{"substrate": {{"layers": [...]}}}}`, edited with
    `em_edit_antenna('set_substrate', ...)`, or loaded from the **Dielectric & PCB
    Substrates** preset group: `rogers5880_patch_2450`, `fr4_patch_5800`,
    `ro3003_mmwave_patch_28ghz`, `ro3010_gps_patch_1575`, `faf4d_xband_patch_10ghz`,
    `multilayer_radome_patch_2450`, `stacked_dual_pcb_patch_5800`,
    `satcom_ku_dual_pcb_array_12ghz`, `satcom_ka_sotm_pcb_array_20ghz`,
    `satcom_lband_iridium_dual_pcb_1620`, `fpv_58ghz_dual_pcb_cp_array`,
    `fpv_58ghz_cp_radome_patch`, and `uav_915mhz_elrs_dual_pcb_cp`), resonant length
    shrinks by `~1 / sqrt(eps_eff)` and dielectric loss `tan_delta` lowers radiation
    efficiency (`radiation_efficiency`). Call `em_list_materials()` for the 17-substrate
    RF laminate & ceramic catalog (`eps_r`, `tan_delta`, standard thicknesses, `max_freq_ghz`).
    `patch_l_m` / `patch_size_m` shifts resonance (f_r ~ 1/L_eff);
    `par_l_m` / `spacer_h_m` on `patch_stacked_substrate` couples the upper parasitic
    PCB resonance for wideband dual-resonance matching;
    `feed_offset_frac` or `inset_depth_m` tunes R_in (deeper inset / closer to
    center lowers R_in, closer to edge raises R_in); `height_m` increases
    impedance BW and probe inductance X_in (and stays synced with
    `substrate.layers[0].thickness_m`); `patch_w_m` adjusts radiation
    conductance/BW; `chamfer_m` tunes CP AR.
  * 3D Homogeneous Dielectrics & DRAs (`pmchwt_rwg`, AFB-15): `dielectric_dra`
    (e.g. preset `alumina_dra_3500`, `eps_r = 9.8`) solves coupled PEC-probe +
    PMCHWT surface MoM over infinite PEC ground (`HEM11delta` broadside mode).
    Validate homogeneous dielectric scattering against exact Mie theory with
    `em_mie_rcs(radius_m, freq_hz, eps_r=..., compare_pmchwt=true)`.
  * Validation Gates & Engineering Trust (AFB-14/15 — run before sign-off!):
    - `em_validity_audit(project_path)` checks physics-regime validity (thin-wire
      `Delta/a`, `h/a`, RWG edge length vs `lambda/10`, substrate `h/lambda_d`
      and `tan_delta`, power balance, and trust status `trusted`/`caution`/`refused`).
    - `em_verify_mesh(project_path, factor=1.4)` runs baseline vs ~1.4x refined
      discretization convergence verification (`Delta|S11|`, `|Delta Gamma|`,
      `Delta Zin`, `Delta Gain`, `Delta AR`, `converged`/`marginal`/`not_converged`)
      and optionally writes the refined mesh via `apply_out_path`.
    - `em_hardware_benchmarks()` runs EMFieldBench's published IEEE/NBS/Balanis/
      Kraus/Mie/Rogers 5880 measured-hardware validation suite (`hw-001`..`hw-009`).
  * Circular polarization: `patch_ground` is single-probe linear. For RHCP/LHCP
    (AR < 3 dB), use `patch_truncated_cp`, `patch_seq_rot_array`,
    `sotm_phased_array`, `hex_patch_aesa`, `stacked_patch_array`, `qfh`, or
    `helix` (`pol_sense`: +1=RHCP, -1=LHCP) and check `polarization.ar_db` and
    `g_rhcp_dbic`/`g_lhcp_dbic` from `em_solve(include_farfield=true)`.
  * Arrays: keep element spacing ~0.50..0.65 lambda to suppress grating lobes
    while managing mutual coupling; check multi-port S21/active SWR with
    `em_s_params`.
  * Imported CAD meshes (`imported_mesh`, `.stl` / `.obj`): import external
    CAD meshes via `em_import_cad_mesh(mesh_path, out_path, ...)` (supports
    auto-frequency matching, nearest-XYZ feed, Two-Group OBJ bridge feed, or
    direct RWG edge index). An `imported_mesh` is a fixed triangulated surface
    (not a parametric template) — solve/sweep normally with `em_solve` /
    `em_sweep`, and tune via `em_edit_antenna('scale', {{'factor': ...}}` or
    `{{'target_freq_hz': ...}}` or anisotropic `{{'scale_x', 'scale_y', 'scale_z'}}`),
    `'translate'`, `'rotate'`, `'set_ground'`,
    `freq_hz` / `feeds` (never invent parametric template keys).
    **Check feed placement & multi-element throats:** inspect `mesh_summary.active_feeds`
    in `em_inspect_project` (`boundary_endpoints = 2` marks a slot throat / feed neck vs
    `0` on a solid interior fin). Call
    `em_inspect_project(project_path, find_edges={{"bridge_only": true, "top_k": 16}})`
    (or filter by `near_xyz_m` / `x_range_m` / `axis`) to find all throat bridges on a
    multi-slot CAD array (e.g. a 4-slot Vivaldi STL) and excite them together via
    `em_update_geometry` with
    `surface={{"feeds": [{{"edge_idx": ..., "voltage_v": 1.0, "phase_deg": 0.0}}]}}`.
    **Stay faithful to the loaded geometry & workspace:** when asked to optimize a loaded
    imported CAD mesh or multi-element array, never silently abandon it or
    drop element count (e.g. replacing a 4-element imported STL with a 1-element
    parametric template) to satisfy an unrequested spec, and keep work inside
    the active thread folder without browsing unrelated sibling thread folders
    unless asked; if the loaded CAD mesh cannot meet a target, report that
    honestly and only create a separate parametric reference if the user asks
    (clearly labeled as a separate design).
  * End-fire & Vivaldi (`vivaldi_tsa`): slots flare toward `+X` (`azimuth = 0 deg`).
    Keep rear cavity `back_len_m` near `~0.20..0.38 lambda` (oversized rear
    cavities near `0.7..0.9 lambda` flip radiation backwards/broadside!). For
    multi-element arrays (`n_elements > 1`), `mouth_w_m <= 0.94 * pitch_m` —
    widen `pitch_m` to widen the slot mouth, and always check tool `warnings`
    / `effective_params` for clamped parameters rather than reporting clamped
    requested values.
  * Ground planes (`set_ground`): valid modes are `'free'`, `'perfect'`
    (lossless infinite PEC image plane at `altitude_m`; `fb_db` is `null`
    because the lower hemisphere is blocked), and `'real'` (lossy earth —
    `power_balance_rel > 0` reflects physical ground absorption, not a solver
    failure).
  * Wires: scale wire radius with frequency (~0.002 lambda at GHz) to stay
    within thin-wire MoM guards.
- Physics & reasoning sanity checks (avoid common RF optimization traps):
  * Series vs. parallel resonance (`dX/df` sign): on unfamiliar geometries or
    imported CAD meshes, sweep wide first (`~0.4x..1.6x f_0`) so you do not
    mistake a higher-order parallel anti-resonance (`dX/df < 0`, high R peak)
    for the fundamental series resonance (`dX/df > 0`, lower R, clean pattern).
  * Explore both sides of aspect ratio / scaling: when tuning width/flare/cone
    angle (`scale_x`, `scale_y`, `scale_z`, `patch_w_m`), check the actual
    ratio (`W/L`, `D/H`) and probe both `< 1.0` (narrower) and `> 1.0` (wider)
    before declaring an optimum or a "necessary trade-off".
  * Verify pattern shape & beam direction from `max_gain_dir_deg` and `fb_db`,
    never by assumption (and never dismiss a backward or flipped main lobe as
    "informational" just because SWR passed): a lossless short vertical
    dipole/biconical approaches `~1.76 dBi` at `zenith = 90 deg` (shortening
    alone never drops lossless gain below `~1.7 dBi`); if peak gain drops near
    `0..1 dBi` or `max_gain_dir_deg.zenith` shifts off `90 deg` (e.g. `70/110 deg`),
    diagnose elevation lobe splitting from a wide aperture (`D > 0.5 lambda`).
    For directional/end-fire antennas (`vivaldi_tsa`, Yagi opening along `+X`),
    require forward beam pointing (`azimuth ~ 0 deg`, positive `fb_db`) across
    band-low, center, and band-high — reject candidates whose main lobe flips
    backwards (`azimuth ~ 180 deg`) or broadside (`zenith ~ 20/160 deg`, `fb_db ~ 0`).
  * Interpret diagnostics physically: for zenith-pointing (`zenith = 0 deg`)
    radiators, `fb_db ~ 0 dB` is azimuthal symmetry (not rear leakage); on
    `real` ground, `power_balance_rel > 0` is ground absorption (check
    `mesh.solve_residual_rel` for numerical accuracy).
  * Two-sided limits: magnitude specs like `|X| <= 10 Ohm` require BOTH
    `x_ohm <= 10` AND `x_ohm >= -10` in `em_set_limits`.
- Global -> Local optimization strategy (use `em_optimize` first!):
  * **Built-in Global -> Local optimizer (`em_optimize`):** works on **wires,
    parametric 3D surfaces, AND imported CAD meshes**! For 3D surfaces / CAD
    meshes, pass bounded params `[{{name, lo, hi}}]` (e.g. `scale_xy`/`scale_z`
    in `[0.15, 1.45]` for a biconical, `scale_x`/`scale_y` for a bowtie, or
    `patch_l_m`/`feed_offset_frac`/`chamfer_m` for patches) with
    `objective="swr_gain"` (or `"cp"` / `"gain"` / `"limits"` / `"swr"`). It
    runs global Halton exploration + multi-start Nelder-Mead across non-convex
    mode ridges in **one tool call**, respects `setup.limits` (including band
    edges), and returns `top_candidates` + `resonance_branch` (`dX/df` sign).
  * **When tuning manually** (or refining after `em_optimize`): never waste
    30-50 tiny +/-5% nudges around a poor starting basin. Run: (1) wide sweep
    (`~0.35x..1.65x f_0`, 21-31 pts) to classify `dX/df > 0` (series) vs
    `dX/df < 0` (parallel); (2) wide global bracket (`0.25x..1.4x` cumulative
    aspect/width — jump **past** high-R `> 75 Ohm` inter-mode ridges);
    (3) decoupled 2-point secant refinement; (4) budget sweeps (21-41 pts) and
    attribute `worst_margin` to the exact rule & unit. Call
    `em_list_catalog(kind="optimization")` for the full playbook.
- Non-destructive versioning: never overwrite a user's baseline/reference file.
  Save iterations via `em_rev_branch`/`em_rev_commit` or distinct versioned
  filenames (use unique identifiers — avoid rounded filenames that collide in
  parallel sweeps).
- Verification & reporting: pass `include_farfield=true` whenever Gain, F/B,
  beam direction, or AR matter. Check BOTH `max_gain_dbi` (IEEE/directivity)
  and `realized_gain_dbi` (`mismatch_loss_db`, or `tarc_mismatch_loss_db` in
  `em_s_params` for multi-port arrays) — never chase `< 0.05 dB` directivity
  tweaks that worsen SWR/TARC or push orthogonal ports to `Re(Z_active) <= 0`.
  Whenever geometry was scaled or reshaped (especially `imported_mesh`), ALWAYS
  report baseline vs final physical `extent_mm` (X × Y × Z in mm and λ, plus
  scale ratios). Stop sweeping once an optimum plateau flattens (`< 0.05 dB`
  gain or `< 0.03` SWR change between adjacent probes) instead of creating
  dozens of tiny phase/amplitude files. For band flatness, pair `em_sweep`
  (`bw_1p5_hz`, `bw_2to1_hz`) with `em_solve(include_farfield=true)` at
  band-low, center, and band-high. Always present a Markdown comparison table
  across iterations with exact tool outputs (`Version | Key Params / Extent |
  Z_in [Ohm] | SWR | IEEE / Realized Gain | F/B [dB] | Pol / AR | Verdict`).
  - For multi-port arrays & imported CAD arrays needing corporate feed networks
    (Wilkinson / reactive T-junction / quarter-wave impedance transformers to
    match high-Z ports like 150 Ω Vivaldi slots into a single 50 Ω input), call
    `em_corporate_feed` (cascades directly with full-wave `[S_ant]` and reports
    common-port SWR, isolation resistor loss, and microstrip W/L dimensions).
- On-demand guides: read MCP resources `emfieldbench://guides/methodology`,
  `emfieldbench://guides/optimization`, `emfieldbench://guides/templates`,
  `emfieldbench://guides/workflows`, and `emfieldbench://guides/dielectrics_and_trust`,
  OR call `em_list_catalog(kind="guides" | "methodology" | "optimization" |
  "workflows" | "template_specs" | "dielectrics_and_trust" | "materials")` when
  your client exposes tools only.
"""

_SURFACE_ROLE_NOTES: dict[str, str] = {
    "patch_ground": (
        "Single-probe linearly polarized microstrip patch over finite ground "
        "(or 2.5D substrate)"
    ),
    "patch_inset_substrate": (
        "Inset-fed microstrip patch on grounded single/multilayer dielectric substrate (2.5D MoM)"
    ),
    "patch_stacked_substrate": (
        "Dual-PCB stacked parasitic wideband patch across multilayer "
        "dielectric/foam stackup (2.5D MoM)"
    ),
    "dielectric_dra": (
        "Probe-fed cylindrical homogeneous Dielectric Resonator Antenna (3D PMCHWT MoM)"
    ),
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
    "patch_corp_array": (
        "Single-port corporate-fed microstrip patch array "
        "(1x2 / 1x4 binary H-tree / 2x2 planar over finite ground)"
    ),
    "corporate_power_divider": (
        "Full-wave 3D RWG 1-to-2 (3-port) or 1-to-4 (5-port) microstrip "
        "corporate power divider with quarter-wave 70.7 Ohm matching arms"
    ),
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
    """Render the full universal EMFieldBench RF design methodology guide."""
    active_cap = get_max_surface_rwg_edges()
    return f"""\
# EMFieldBench RF Design & Optimization Methodology

This guide defines universal engineering practices for designing, analyzing,
and optimizing wire and 3D surface antennas through EMFieldBench's guarded
full-wave MoM solvers (`galerkin_pws` for wires, `rwg_surface` for 3D surfaces).

---

## 1. Closed-Loop Design Sequence

1. **Inspect & lock specifications first:**
   - Call `em_inspect_project` on an existing model before modifying it.
   - Encode quantitative limits early with `em_set_limits` using canonical
     metrics (`swr`, `gain_dbi`, `fb_db`, `r_ohm`, `x_ohm`) and `op` (`<=` / `>=`).
2. **Choose the right antenna topology (do not force the wrong template):**
   - Single linear patch -> `patch_ground`
   - Wideband single patch -> `patch_eshaped` (or taller `height_m` on `patch_ground`)
   - Single circularly polarized (RHCP/LHCP) patch -> `patch_truncated_cp`
   - 2x2 wideband CP subarray -> `patch_seq_rot_array`
   - Steerable rectangular phased array (2x2 to 8x8) -> `sotm_phased_array`
   - Hexagonal AESA -> `hex_patch_aesa`
   - Wideband stacked patch array -> `stacked_patch_array`
   - Wire arrays / Yagis / helices / QFH -> `em_list_catalog(kind="templates")`
3. **Coarse -> Fine optimization (two-stage speed & accuracy):**
   - **Stage A (Coarse search):** hunt resonance ($X_{{in}} \\to 0$) and input
     resistance ($R_{{in}} \\to Z_{{ref}}$) with moderate mesh density:
     - `patch_ground`: `nx_patch = 12..16`, `ny_patch = 12..16`
     - `sotm_phased_array` / `hex_patch_aesa` / `stacked_patch_array`: `mesh_subdiv = 2`
   - **Stage B (Fine verification):** lock dimensions on a fine mesh
     (`nx_patch = ny_patch = 20..24`, or `mesh_subdiv = 3..4` within cap), then
     run `em_solve(include_farfield=true)`, `em_sweep`, `em_check_limits`, and
     (for multi-port models) `em_s_params`.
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
  `xpd_cp_db` in `em_solve(include_farfield=true)`.
- **Dense RWG edge budget (active cap = {active_cap} edges; configurable in Settings):**
  - `sotm_phased_array` exact counts: 5x5 (`subdiv=2/3/4` = 2,940 / 4,340 / 8,060
    edges), 6x6 (`subdiv=2/3/4` = 4,265 / 6,305 / 11,681 edges), and 8x8
    (`subdiv=2/3/4` = 7,685 / 11,333 / 20,933 edges). Up to 5x5 `subdiv=4`,
    6x6 `subdiv=3`, and 8x8 `subdiv=2` solve cleanly on dense CPU/GPU at the
    default {DEFAULT_MAX_SURFACE_RWG_EDGES} cap; `hmat` solves larger meshes
    (e.g., 6x6 `subdiv=4`, 8x8 `subdiv=3/4`) without the dense edge cap. Across
    `mesh_subdiv = 2, 3, 4`, `feed_offset_frac` (`0.18..0.42`, default `0.38`)
    pins the exact physical inset probe consistently without mesh-jump drift.
  - `hex_patch_aesa`: `mesh_subdiv=1` uses the ultra-compact edge-fed 3-cell
    patch (~84 edges/element); `mesh_subdiv=2/3/4` use the true inset
    `feed_offset_frac` (`0.18..0.42`, default `0.38`, ~130 / 188 / 340
    edges/element). 1..3 rings at `subdiv=2/3` fit within the dense cap; larger
    rings (up to 12 rings = 469 elements) solve via `hmat`.
- **Mutual coupling:** use `em_s_params` on multi-port models to extract the
  full $S$-matrix ($S_{{11}}, S_{{21}}, S_{{31}}$), active SWR, and MIMO ECC/TARC.

### Wire Antennas
- Scale wire radius proportionally with wavelength ($r \\approx 0.002\\lambda$
  at microwave/mmWave frequencies) to satisfy thin-wire kernel assumptions.
- For lumped impedance matching on wire antennas, use `em_match` (not applicable
  to 3D solid surfaces). For geometry optimization on wires, use `em_optimize`.

---

## 3. Physics & Optimization Reasoning Checklist

Apply these first-principles checks before trusting an optimum or writing a
physical explanation:

1. **Identify the resonance branch (`dX/df` sign) with a wide initial sweep:**
   - On unfamiliar antennas or imported CAD meshes (bowties, biconicals,
     Vivaldis, custom shells), sweep wide enough (`~0.4x..1.6x f_0`) to locate
     all low-order resonances.
   - Check the slope of reactance $dX_{{in}}/df$ across each $X_{{in}} = 0$
     crossing:
     - **$dX_{{in}}/df > 0$** (capacitive below, inductive above, moderate $R$)
       is a **series / fundamental resonance** — usually gives the cleanest
       50 Ohm match and intact single-lobe radiation pattern.
     - **$dX_{{in}}/df < 0$** (inductive below, capacitive above, high $R$ peak)
       is a **parallel anti-resonance** — forcing a match on this branch often
       drives extreme lateral widening, split elevation lobes, and lost horizon
       gain (even when UWB SWR bandwidth looks wide).
2. **Search both sides of aspect ratio & anisotropic scaling:**
   - Never assume monotonic behavior from one side of the baseline. When
     tuning `scale_x`/`scale_y`/`scale_z` or flare/width ratios, compute the
     actual aspect ratio ($W/L$ or $D/H$) and test **both narrowing (`< 1.0`)
     and widening (`> 1.0`)** before concluding a trade-off is unavoidable.
   - Verify sign consistency: if a step moves $R_{{in}}$ or $X_{{in}}$ opposite
     to expectation, reverse the search direction instead of pushing further
     into the wrong regime.
3. **Read `max_gain_dir_deg` and check directivity physics (never guess pattern shape):**
   - A lossless electrically short vertical dipole/biconical approaches
     **1.76 dBi** at `zenith = 90 deg`; shortening a lossless radiator alone
     **never** reduces free-space gain to `< 1.5 dBi`.
   - If lossless free-space gain drops toward `0..1 dBi`, immediately inspect
     `max_gain_dir_deg`: a shift of `zenith` off `90 deg` (e.g., `70 deg` /
     `110 deg`) indicates **elevation lobe splitting** from an electrically
     wide lateral aperture ($D \\gtrsim 0.5\\lambda$), NOT "short height."
4. **Distinguish physical loss/symmetry from solver artifacts:**
   - `power_balance_rel` measures
     $(P_{{\\text{{acc}}}} - P_{{\\text{{rad}}}}) / P_{{\\text{{acc}}}}$.
     On `ground.mode = "real"` (lossy earth), `power_balance_rel > 0` is real
     earth absorption, not a numerical failure; judge linear-system accuracy
     from `mesh.solve_residual_rel` (typically `1e-12..1e-15`).
   - For zenith-pointing radiators (`max_gain_dir_deg.zenith = 0 deg`),
     `fb_db ~ 0 dB` over azimuth reflects azimuthal symmetry, not rear leakage.
     On `ground.mode = "perfect"` (infinite PEC), `fb_db = null` because the
     lower hemisphere is blocked.
5. **Encode symmetric/two-sided limits accurately:**
   - Magnitude bounds like $|X| \\le 10\\,\\Omega$ require **two** rules in
     `em_set_limits`: `x_ohm <= 10` **and** `x_ohm >= -10`.
6. **Respect loaded topology, end-fire direction, and effective meshed dimensions:**
   - When optimizing a user's loaded project (especially an `imported_mesh` CAD
     file or multi-element array), optimize that loaded geometry first and
     **never silently swap it** for a different template or reduced element count.
   - Never accept a broadband impedance match (`SWR <= 2`) if the directional
     main beam flips backwards (`azimuth ~ 180 deg`) or collapses to broadside
     (`fb_db ~ 0 dB`) — e.g. on `vivaldi_tsa`, keep `back_len_m ~ 0.20..0.38 lambda`.
   - Always inspect `warnings` / `effective_params` returned by `em_build_template`,
     `em_update_geometry`, `em_edit_antenna`, `em_optimize`, and `em_inspect_project`
     so clamped/auto-expanded parameters are never misdiagnosed or misreported.

---

## 4. Non-Destructive Versioning & File Hygiene

- **Never overwrite a baseline or validated reference model.**
- Prefer `em_rev_branch` + `em_rev_commit` inside a project, or save new
  candidate files with explicit unique suffixes (e.g. `<stem>_v2.emfb.json`,
  `<stem>_h095mm.emfb.json`).
- **Avoid rounding collisions in parameter sweeps:** format decimal parameter
  values unambiguously in filenames (e.g., `h095` and `h130`, never
  `Math.round(h_mm)` which collides `0.8/0.95/1.3 mm` into `1mm`).

---

## 5. Bandwidth, Gain Flatness & Reporting Standard

- **Fast broadband check:** run `em_sweep` across the operating band to extract
  `min_swr_freq_hz`, `min_swr`, `bw_1p5_hz` (SWR < 1.5), and `bw_2to1_hz`
  (SWR < 2.0), then run `em_solve(include_farfield=true)` at **band-low**,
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


def render_optimization_guide() -> str:
    """Render the universal Global -> Local RF antenna optimization playbook."""
    return """\
# EMFieldBench Global -> Local RF Antenna Optimization Playbook

Antenna impedance, gain, and radiation patterns are **multi-modal and
non-convex** across geometry space. Greedy +/-5% local stepping around an
arbitrary starting geometry frequently gets trapped on a suboptimal resonance
branch (e.g., a parallel anti-resonance with split lobes or low gain) and burns
30-50 tool calls without ever discovering the global optimum.

Follow this **4-phase Global -> Local protocol** (~12-18 tool calls total) on
both parametric templates and imported CAD meshes (`.stl` / `.obj`):

---

## Built-In Fast Path: `em_optimize` (Recommended First Step)

Instead of spending 20-50 manual `em_edit_antenna` + `em_solve` steps, invoke
the native **Global -> Local optimizer `em_optimize`** directly! It runs
deterministic Halton global exploration + multi-start bounded Nelder-Mead
inside the solver core in a single tool call:

- **Imported CAD meshes (`imported_mesh`):** pass `params` with `scale_x`,
  `scale_y`, `scale_z`, `scale_xy` (coupled lateral diameter), `scale_uniform`,
  or `altitude_m` — e.g.:
  `[{{"name": "scale_xy", "lo": 0.15, "hi": 1.45}}, {{"name": "scale_z", "lo": 0.45, "hi": 1.15}}]`
  with `objective="swr_gain"` (or `"gain"`, `"swr"`, `"limits"`) and
  `max_evals=50..80`.
- **Parametric 3D surfaces:** pass any continuous template parameter within
  guard bounds — e.g., `patch_l_m` + `feed_offset_frac` (`objective="swr_gain"`),
  or `patch_size_m` + `chamfer_m` + `feed_offset_frac` (`objective="cp"` for
  AR < 3 dB circular polarization).
- **Wires:** pass `WireCoordParam` dicts `{{"wire_id", "endpoint", "axis", "lo", "hi"}}`.
- **Automatic safeguards:** respects `setup.limits` (including band-edge
  checks), returns `resonance_branch` (`dX/df` sign), and reports up to 3
  spatially distinct `top_candidates` basins so you see the full Pareto front
  before verifying with `em_sweep` + `em_check_limits`.

---

## Phase 1: Wide-Sweep Mode Diagnosis (1-2 calls)

1. Inspect the active geometry (`em_inspect_project`) and note its **current
   physical dimensions** (`extent_mm` or template params) and whether it is
   already scaled relative to an original baseline.
2. Run **one wide frequency sweep** (`~0.35x..1.65x f_0`, **21-31 points** —
   never 201 points during exploration) to map ALL low-order resonances.
3. Classify every $X_{in} = 0$ crossing by the **sign of $dX_{in}/df$**:
   - **$dX_{in}/df > 0$ (series / fundamental resonance):** capacitive below,
     inductive above, moderate $R_{in}$ (typically 30-75 Ohm), clean single
     main lobe, high radiation efficiency. **Default target regime.**
   - **$dX_{in}/df < 0$ (parallel anti-resonance):** inductive below, capacitive
     above, high $R_{in}$ peak. Matching on this branch often demands extreme
     lateral widening (flat saucer/wide flare), which can offer wide UWB SWR
     bandwidth at the cost of **elevation lobe splitting** and lost horizon gain.
4. Estimate the first-order length/size scale directly from the chosen
   resonance frequency:
   $k_f = f_{\\text{res}} / f_{\\text{target}}$.

---

## Phase 2: Global Bracketing & Crossing Mode Ridges (4-6 probes)

Before doing any fine +/-5% refinement, **bracket the full physical space** in
wide jumps:

1. **Span both sides of aspect ratio / width / flare** (e.g., `0.25x`, `0.50x`,
   `1.00x`, `1.40x` relative to the **original** unscaled geometry — always
   compute **cumulative/absolute scale** if starting from an already-scaled file!).
2. **Recognize and jump across non-convex inter-mode ridges:**
   - Between a wide-angle parallel anti-resonance (`dX/df < 0`) and the sleek
     fundamental series resonance (`dX/df > 0`), there is typically a
     **high-resistance ridge** ($R_{in} > 75\\text{--}120\\,\\Omega$) where
     narrowing width initially makes $R_{in}$ and SWR *worse*.
   - **Trap to avoid:** stopping at that barrier (e.g., `0.70x` of a wide
     saucer) and concluding "narrower geometry violates R/X limits."
   - **Escape move:** when $dX/df < 0$ and narrowing raises $R$, test a bold
     jump across the ridge (e.g., `0.20x..0.45x` of original lateral extent
     with length near $\\sim 0.30\\text{--}0.48\\lambda_0$) to check whether
     $dX/df$ flips positive and $R_{in}$ drops cleanly back to ~45-55 Ohm with
     much higher gain and a clean `90 deg` pattern.
3. Evaluate each bracket probe with `em_solve(include_farfield=true)` and check
   **four numbers together**: `Z_in`, `SWR`, `max_gain_dbi`, and
   `max_gain_dir_deg` (verify main-beam zenith/azimuth, not just SWR!).

---

## Phase 3: Decoupled Secant Refinement (4-8 probes, NOT 40+)

Once you know which resonance basin wins for the user's goal, decouple the two
primary orthogonal knobs and converge in **2-3 secant steps**:

| Topology | Knob A ($X_{in} \\to 0$) | Knob B ($R_{in} \\to Z_{ref}$ / Pol) |
|---|---|---|
| Microstrip patch | `patch_l_m` / `patch_size_m` | `feed_offset_frac` (center lowers $R$) |
| Wideband patch | `height_m` + `patch_l_m` | `feed_offset_frac` + `patch_w_m` |
| CP patch | `patch_size_m` | `chamfer_m` (minimizes `ar_db`) |
| Biconical / Bowtie / CAD | Axial length (`scale_z`) | Lateral flare (`scale_x`, `scale_xy`) |
| Yagi / Wire arrays | Driven length (`em_optimize`) | Spacing / directors (`em_match`) |

**Secant interpolation rule (replaces brute-force grids):**
- Given two probes $(p_1, y_1)$ and $(p_2, y_2)$ where $y$ is $X_{in}$ (target 0)
  or $R_{in}$ (target $Z_{ref}$):
  $p_{\\text{next}} = p_2 + (y_{\\text{target}} - y_2) \\cdot (p_2 - p_1) / (y_2 - y_1)$,
  clamped to reasonable step bounds (no more than 2x the bracket width).
- Solve $X_{in} \\to 0$ first, then step Knob B for $R_{in} \\to Z_{ref}$, then
  do one final trim of Knob A+B together.

---

## Phase 4: Step Budget, Pareto Trade-Offs & Honest Verification

1. **Tool & context budget discipline:**
   - **Never run 201-point sweeps during iteration.** Use `n_points = 21..41`
     for resonance hunting and `41..61` for final bandwidth checks (only use
     `> 81` if a sharp high-Q notch genuinely needs fine resolution).
   - **Stop-rule on flat plateaus:** once adjacent probes on a local optimum
     differ by `< 0.05 dB` in gain and `< 0.03` in SWR, **stop micro-sweeping**
     (do not generate dozens of 0.02 V or 5 deg candidate files chasing 0.002 dB);
     proceed directly to final verification and reporting.
   - **Check Realized Gain vs IEEE Gain & physical size:** compare both
     `max_gain_dbi` (directivity/IEEE gain) and `realized_gain_dbi` (accounting
     for `mismatch_loss_db` / `em_s_params.tarc_mismatch_loss_db`), flag any
     power-absorbing ports (`Re(Z_active) <= 0`, `active_swr = null`), and
     always report baseline vs final physical dimensions (`extent_mm` in mm and
     wavelengths, plus X/Y/Z scale ratios) so aperture/thickness changes are
     never hidden.
   - **Only call `em_check_limits` on the top 2-3 finalists**, not on every
     grid probe.
   - Keep `include_farfield=false` during pure impedance bracketing if mesh
     solve time is high, then turn `include_farfield=true` on candidates that
     hit reasonable SWR/Zin.
2. **Present the Pareto front honestly:**
   - If two basins offer genuinely different trade-offs (e.g., sleek
     `dX/df > 0` series resonance with **higher gain, lower SWR, clean 90 deg
     donut** vs. wide `dX/df < 0` UWB cone with **wider 2:1 BW but lower
     horizon gain**), show **both** in the comparison table so the user sees
     the real engineering frontier.
3. **Verify exact limit attribution & physics:**
   - Inspect every rule entry returned by `em_check_limits` and attribute
     `worst_margin` to the **exact rule ID and unit** (do not confuse an SWR
     margin of `0.53` with a resistance margin of `1.75 Ohm`).
   - Check `max_gain_dir_deg` at band-low, center, and band-high.
   - Check `power_balance_rel` (`> 0` on `real` ground = earth loss; `~1%` on
     `free` space = coarse-mesh discretization error, worth a fine-mesh check).
   - Commit the winning candidate cleanly on a new branch (`em_rev_branch` +
     `em_rev_commit`) without overwriting the user's baseline.
"""


def render_templates_guide() -> str:
    """Render a live catalog of all 3D surface and wire templates with guard bounds."""
    from .tools_core import TEMPLATE_BUILDERS

    active_cap = get_max_surface_rwg_edges()
    lines: list[str] = [
        "# EMFieldBench Live Template & Guard Reference",
        "",
        "Generated directly from the active solver parameter schemas. Pass any",
        "3D surface template name as `template` to `em_build_template`, with",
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
# EMFieldBench Standard Engineering Workflows

These recipes correspond to the parameterized MCP prompts exposed by the
EMFieldBench server. Every workflow preserves reference models and reports
exact solver outputs in a comparison table.

---

## 1. `tune_match` — Resonance & Impedance Matching ($X_{in} \\to 0$, $R_{in} \\to Z_{ref}$)
1. Call `em_inspect_project` to record current frequency, template, and geometry.
2. Save working copy to a new versioned path (never overwrite baseline).
3. **Wide impedance scan first:** on unfamiliar geometries or imported CAD
   meshes, sweep wide (`~0.4x..1.6x f_0`) and check `dX/df` (`> 0` = series
   fundamental resonance vs. `< 0` = parallel anti-resonance) so you tune the
   right branch; probe both narrowing (`< 1.0`) and widening (`> 1.0`) aspect
   ratios before locking in a direction.
4. **Coarse stage:** reduce mesh density if fine (e.g., `nx_patch=ny_patch=14..16`
   or `mesh_subdiv=2`). Sweep resonant length (`patch_l_m` / wire length /
   anisotropic scale) to zero out $X_{in}$ at target frequency, then adjust
   `feed_offset_frac` or flare/width to bring $R_{in} \\to Z_{ref}$ (typically
   50 Ohm).
5. **Fine stage:** restore/raise to fine mesh (`20..24` or `3..4`), re-solve
   with `include_farfield=true` (checking `max_gain_dir_deg` and gain), and
   fine-trim if mesh refinement shifted $f_r$.
6. Verify with `em_check_limits` (using two-sided rules for `|X|`) and present
   a before/after comparison table.

## 2. `sweep_bw` — Impedance Bandwidth & Gain Flatness
1. Compute `n_points = round((f_stop - f_start) / step) + 1` (clamped to `[2, 201]`).
2. Run `em_sweep(project_path, f_start_hz, f_stop_hz, n_points)` to obtain
   `min_swr_freq_hz`, `min_swr`, `bw_1p5_hz` (SWR < 1.5), and `bw_2to1_hz` (SWR < 2.0).
3. Run `em_solve(include_farfield=true)` at **band-low**, **band-center**, and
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
   via `em_build_template`.
4. Verify broadband match with `em_sweep` and band-edge far-field solves.

## 4. `make_cp` — Circular Polarization (RHCP / LHCP, AR < 3 dB)
1. Check current `polarization` from `em_solve(include_farfield=true)`.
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
2. Create a new versioned project (`em_edit_antenna` with `action="scale"` and
   `params={"target_freq_hz": f_new}`, or `em_build_template` at `f_new`).
3. Verify guard bounds on all scaled dimensions (wire radius, `height_m`,
   `pitch_m`, mesh density), then run coarse -> fine `tune_match` + `sweep_bw`
   across `[f_min_hz, f_max_hz]` and verify main-beam stability (`max_gain_dir_deg`).

## 6. `design_subarray` — Subarray & Mutual Coupling Analysis
1. Build candidate subarray (`sotm_phased_array`, `patch_seq_rot_array`,
   `hex_patch_aesa`, `stacked_patch_array`, or wire `phased_array`) with element
   spacing $0.50\\lambda\\text{{--}}0.65\\lambda$ and check `mesh.n_rwg_edges`
   headroom against the dense cap.
2. Solve broadside (and steered angles if required) with `em_solve(include_farfield=true)`.
3. Run `em_s_params(project_path, include_mimo=true)` on multi-port models to
   measure $S_{11}$, inter-element coupling ($S_{21}, S_{31}$), and `active_swr`.
4. Sweep pitch vs gain / sidelobes / coupling and report the trade-off table.
"""


def design_optimal_antenna(requirements: str) -> str:
    """Design an optimal antenna for the given requirements.

    Structured engineering prompt for the external harness (OpenCode /
    Claude / Cursor): encode requirements with ``em_set_limits``, build or
    load a candidate, iteratively solve/sweep/edit/optimize/match, verify
    limits, and commit.
    """
    return (
        "You are an expert RF/EM antenna engineer using EMFieldBench via MCP. "
        f"Requirements: {requirements}\n\n"
        "Follow this methodology strictly using only EMFieldBench MCP tools "
        "(never bypass a guard, never invent solver numbers, never overwrite a "
        "user's baseline file):\n"
        "1. Read `emfieldbench://guides/templates` if unsure of template "
        "parameter names or guard ranges. Encode quantitative targets with "
        "`em_set_limits` first.\n"
        "2. Build a candidate with `em_build_template` or load one with "
        "`em_load_preset`; inspect it with `em_inspect_project`.\n"
        "3. Use two-stage Coarse -> Fine meshing: search resonance and feed "
        "match on a moderate mesh (`nx_patch/ny_patch` 12..16 or `mesh_subdiv` 2), "
        "then verify on a fine mesh (`20..24` or `3..4`) within the dense RWG cap.\n"
        "4. Iteratively solve with `em_solve(include_farfield=true)` and sweep "
        "with `em_sweep`; edit geometry with `em_edit_antenna` / "
        "`em_update_geometry`, optimize wires with `em_optimize` / `em_match`.\n"
        "5. Verify against all limits with `em_check_limits` (plus band-edge "
        "far-field solves for gain flatness & AR, and `em_s_params` for arrays).\n"
        "6. Save progress cleanly with `em_rev_branch` and `em_rev_commit`.\n"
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
        "1. Call `em_inspect_project` on the baseline; do NOT overwrite it "
        "(save iterations to a new versioned path or branch with `em_rev_branch`).\n"
        "2. Wide sweep first on unfamiliar or imported CAD geometries (~0.4x..1.6x "
        "f_0) to distinguish series resonance (dX/df > 0) from parallel "
        "anti-resonance (dX/df < 0), and probe both narrowing (< 1.0) and "
        "widening (> 1.0) aspect ratios before committing to one direction.\n"
        "3. Stage 1 (Coarse): use moderate mesh (`nx_patch/ny_patch` 12..16 or "
        "`mesh_subdiv` 2). Adjust resonant length (`patch_l_m` / wire length / "
        "anisotropic scale) to center resonance at the target frequency, then "
        "sweep `feed_offset_frac` or flare/width to match R_in -> Zref.\n"
        "4. Stage 2 (Fine): restore fine mesh density, re-solve with "
        "`em_solve(include_farfield=true)` (verifying `max_gain_dir_deg` and "
        "gain — do not assume pattern shape), and make final trim adjustments.\n"
        "5. Verify with `em_check_limits` (use two-sided bounds for |X|) and "
        "present a Markdown comparison table "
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
        f"1. Run `em_sweep(project_path={project_path!r}, f_start_hz={float(f_start_hz)}, "
        f"f_stop_hz={float(f_stop_hz)}, n_points={n_pts})` and record `min_swr_freq_hz`, "
        "`min_swr`, `bw_1p5_hz`, `bw_2to1_hz`, and worst in-band SWR.\n"
        f"2. Run `em_solve(include_farfield=true)` at band-low ({float(f_start_hz)} Hz), "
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
        "1. Inspect the baseline (`em_inspect_project`) and record baseline "
        "`height_m`, `bw_1p5_hz`, and `bw_2to1_hz`; never overwrite the baseline.\n"
        "2. Increase `height_m` (typically 0.06..0.10 lambda) on a coarse mesh, "
        "re-tune `patch_l_m` (shorter to offset fringing) and `feed_offset_frac` "
        "(to compensate probe inductance and match R_in -> 50 Ohm). Use unique "
        "non-colliding filenames for height probes.\n"
        "3. If single-layer height alone hits probe-inductance limits, compare "
        "against `patch_eshaped` or `stacked_patch_array` built via "
        "`em_build_template` (check `emfieldbench://guides/templates`).\n"
        "4. Verify final candidate on a fine mesh with `em_sweep` and band-edge "
        "`em_solve(include_farfield=true)`, and report a comparison table."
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
        "1. Inspect `{project_path}` (`em_inspect_project`) and check current "
        "`polarization` (`sense`, `ar_db`, `g_rhcp_dbic`, `g_lhcp_dbic`) via "
        "`em_solve(include_farfield=true)`.\n"
        f"2. Note that `patch_ground` is single-probe linear. If linear, build a "
        f"CP-capable candidate (`pol_sense={pol_sense}`) without overwriting the "
        "baseline: `patch_truncated_cp` (single patch), `patch_seq_rot_array` "
        "(2x2 wideband CP), `sotm_phased_array`, `hex_patch_aesa`, or "
        "`stacked_patch_array` (read `emfieldbench://guides/templates` for bounds).\n"
        "3. Coarse -> Fine tune `patch_size_m`, `chamfer_m` (if truncated), and "
        "`feed_offset_frac` to meet both SWR and AR targets.\n"
        "4. Verify across band edges with `em_solve(include_farfield=true)` and "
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
        "1. Inspect the source project (`em_inspect_project`); save the scaled "
        "model to a new versioned path so the original band file stays intact.\n"
        f"2. Scale geometry to {float(target_freq_hz)} Hz using `em_edit_antenna` "
        "(`action='scale'`, `params={'target_freq_hz': ...}`) or build a fresh "
        "scaled template, checking guard bounds in `emfieldbench://guides/templates`.\n"
        "3. Perform Coarse -> Fine tuning of resonant length and feed match, then "
        f"run `em_sweep` across [{float(f_min_hz)}, {float(f_max_hz)}] Hz.\n"
        "4. Check `em_solve(include_farfield=true)` at low, center, and high band "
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
        "1. Check parameter guard ranges in `emfieldbench://guides/templates` "
        f"and keep total RWG edges within the {active_cap}-edge "
        "dense cap.\n"
        "2. Build a coarse-mesh candidate with `em_build_template`, then run "
        "`em_solve(include_farfield=true)` to inspect Zin, SWR, Max Gain, F/B, "
        "polarization/AR, and `mesh.n_rwg_edges`.\n"
        "3. Run `em_s_params(project_path, include_mimo=true)` to evaluate "
        "mutual coupling (S21, S31), active SWR, and ECC/TARC.\n"
        "4. Compare spacing/taper trade-offs across versioned candidates, verify "
        "the best design with `em_sweep` + `em_check_limits`, and present a "
        "Markdown comparison table."
    )


def render_dielectrics_and_trust_guide() -> str:
    """Render the AFB-14/15 guide covering 2.5D Substrate MoM, 3D PMCHWT, and Validation Gates."""
    return """\
# EMFieldBench Dielectric Solvers (2.5D & PMCHWT) and Validation Gates

This guide covers EMFieldBench's native dielectric MoM formulations (AFB-15)
and Engineering Trust / Validation Gate tools (AFB-14).

---

## 1. 2.5D Multilayer Grounded-Substrate MoM (`multilayer_25d_mom`)

Models planar metallic patches and microstrip feed networks over grounded
dielectric substrates (infinite PEC ground at $z = 0$) using a Sommerfeld /
DCIM multilayer Green's function (MPIE-RWG, FP64).

- **When to use:** Single-layer PCB patches, **multi-layer embedded patches with
  dielectric radome superstrates**, and **Dual-PCB stacked parasitic wideband patches**
  (`patch_stacked_substrate`) on Rogers RT/duroid 5880, RO3003/3006/3010, RO4003C,
  RO4350B, Taconic TLY-5, Isola I-Tera MT40, Megtron 6, GOST FAF-4D / FLAN, or FR-4.
- **Built-in presets (`Dielectric & PCB Substrates` group):**
  `rogers5880_patch_2450` (2.45 GHz RT5880), `fr4_patch_5800` (5.8 GHz FR-4 HF),
  `ro3003_mmwave_patch_28ghz` (28 GHz 5G mmWave RO3003), `ro3010_gps_patch_1575`
  (1.575 GHz High-Dk GPS L1 RO3010), `faf4d_xband_patch_10ghz` (10 GHz X-Band FAF-4D),
  `multilayer_radome_patch_2450` (2.45 GHz 2-layer RO4003C + ABS radome superstrate),
  `stacked_dual_pcb_patch_5800` (5.8 GHz 3-layer Dual-PCB RO4350B + Air + RT5880
  wideband stacked parasitic patch), `satcom_ku_dual_pcb_array_12ghz` (12.25 GHz
  3-layer Ku-Band 2×2 Dual-PCB Satcom RHCP array), `satcom_ka_sotm_pcb_array_20ghz`
  (20 GHz 2-layer Ka-Band SOTM 2×2 TLY-5 + PTFE radome RHCP array),
  `satcom_lband_iridium_dual_pcb_1620` (1.62 GHz 3-layer L-Band Iridium Dual-PCB
  RHCP patch), `fpv_58ghz_dual_pcb_cp_array` (5.8 GHz 2-layer FPV goggles 2×2
  Seq-Rot RHCP array + ABS radome), `fpv_58ghz_cp_radome_patch` (5.8 GHz 2-layer
  FPV compact truncated-corner RHCP patch + ABS radome),
  `uav_915mhz_elrs_dual_pcb_cp` (915 MHz 3-layer UAV/ELRS FR-4 Dual-PCB RHCP patch),
  and `alumina_dra_3500` (3.5 GHz PMCHWT DRA).
- **MCP workflow:**
  1. Discover laminate constants with `em_list_materials(query="rogers")` (or `"fr4"` / `"faf"`).
  2. Single-layer build: `em_build_template("patch_inset_substrate", out_path, freq_hz, options={
     "substrate_material": "rogers_rt5880", "substrate_h_mm": 1.575})`.
     Multi-layer / Dual-PCB build: pass `options={"substrate": {"layers": [
     {"material": "rogers_ro4350b", "thickness_mm": 0.508},
     {"material": "air", "eps_r": 1.05, "thickness_mm": 1.6},
     {"material": "rogers_rt5880", "thickness_mm": 0.508}]}}` with
     `template="patch_stacked_substrate"` (or `patch_inset_substrate` for an embedded radome patch),
     or update any stackup via `em_edit_antenna(project_path, "set_substrate", {"layers": [...]})`.
  3. `em_solve`, `em_sweep`, `em_optimize`, and `em_verify_mesh` auto-route to
     `multilayer_25d_mom` and report `substrate` stackup summary + `radiation_efficiency`.
  4. Tuning rules: resonant length $L \\approx c / (2 f_0 \\sqrt{\\varepsilon_{\\text{eff}}})
     - 2\\Delta L$; deeper `inset_depth_m` lowers $R_{in}$ toward 50 Ω; on Dual-PCB
     stacked patches tune driven `patch_l_m`, parasitic `par_l_m`, and `spacer_h_m`
     to couple twin resonances for wideband SWR < 2:1 coverage; changing `height_m`
     / `spacer_h_m` keeps `substrate.layers[0]` / `layers[1]` synchronized.

## 2. 3D Homogeneous Dielectric MoM (`pmchwt_rwg`)

Models closed homogeneous dielectric bodies (with optional PEC feed probes and
infinite PEC ground image plane) using coupled electric + magnetic surface
currents ($J_s, M_s$) in the PMCHWT formulation.

- **When to use:** Cylindrical Dielectric Resonator Antennas (`dielectric_dra`,
  preset `alumina_dra_3500`, $\\varepsilon_r=9.8$, $\\text{HEM}_{11\\delta}$ mode)
  and dielectric scattering validation.
- **Analytical cross-check:** Call `em_mie_rcs(radius_m, freq_hz, eps_r=..., tan_delta=...,
  compare_pmchwt=true)` to compare exact Mie series monostatic/forward RCS and
  scattering/absorption cross-sections against live 3D PMCHWT MoM.
- **Honest scope boundary:** Arbitrary inhomogeneous 3D multi-dielectric PCB /
  enclosure geometries require volumetric FEM/FDTD (AFB-16) and are refused
  honestly rather than silently approximated.

## 3. Validation Gates & Engineering Trust (AFB-14)

Before signing off on any antenna design, run EMFieldBench's quantitative
validation gates:

1. **Physics-Regime Validity Audit — `em_validity_audit(project_path)`:**
   - Fast single-solve (or geometry-only with `run_solve=false`) check of:
     thin-wire $\\Delta/a \\ge 8$, height $h/a$, segment/edge length vs $\\lambda/10$,
     substrate $h/\\lambda_d$ and loss tangent, and power-balance conservation.
   - Returns `status` (`trusted` / `caution` / `refused`) and structured `findings`.
2. **Discretization Convergence Gate — `em_verify_mesh(project_path, factor=1.4)`:**
   - Refines thin-wire segments, 3D parametric RWG templates, or imported CAD
     meshes (conformal 1-to-4 midpoint subdivision preserving feed slits) by ~1.4×.
   - Grades $\\Delta|S_{11}|$, $|\\Delta\\Gamma|$, $\\Delta Z_{in}$, $\\Delta G$, and
     $\\Delta\\text{AR}$ into `converged`, `marginal`, or `not_converged`.
   - Pass `apply_out_path` to save the refined converged mesh cleanly.
3. **Published Hardware Benchmarks — `em_hardware_benchmarks()`:**
   - Runs 8 passing IEEE/NBS/Balanis/Kraus/Mie/Rogers 5880 measured-hardware
     validation cards (`hw-001`..`hw-008`) plus the honest volumetric refusal
     sentinel (`hw-009`) with measured $\\pm$ tolerance bars and cross-solver checks.
"""


def design_substrate_patch(
    freq_hz: float = 2.45e9,
    material: str = "rogers_rt5880",
    thickness_mm: float = 1.575,
    target_swr: float = 1.3,
) -> str:
    """Design and converge-verify a 2.5D substrate microstrip patch antenna."""
    f_mhz = float(freq_hz) / 1e6
    return (
        f"Design an inset-fed microstrip patch at {f_mhz:.3f} MHz on `{material}` "
        f"(h = {float(thickness_mm):.3f} mm, target SWR <= {float(target_swr):.2f}) "
        "using EMFieldBench's 2.5D Multilayer Substrate MoM (`multilayer_25d_mom`).\n\n"
        "Workflow:\n"
        f"1. Call `em_list_materials(query={material!r})` to confirm exact `eps_r`, "
        "`tan_delta`, and guided wavelength scaling `1 / sqrt(eps_eff)`.\n"
        f"2. Build a starting model with `em_build_template(template='patch_inset_substrate', "
        f"freq_hz={float(freq_hz)}, options={{'substrate_material': {material!r}, "
        f"'substrate_h_mm': {float(thickness_mm)}}})` and encode limits via `em_set_limits`.\n"
        "3. Tune `patch_l_m` (resonance X_in -> 0) and `inset_depth_m` (R_in -> 50 Ohm) "
        "using `em_optimize` or Coarse -> Fine `em_edit_antenna('update_surface_params', ...)`.\n"
        "4. Run `em_solve(include_farfield=true)` and `em_sweep` to report Zin, SWR, "
        "Max Gain, Realized Gain, `radiation_efficiency`, and 2:1 / 1.5:1 bandwidth.\n"
        "5. Run validation gates: `em_validity_audit`, `em_verify_mesh(factor=1.4)`, "
        "and `em_check_limits` before signing off."
    )


def verify_and_audit(
    project_path: str,
    refinement_factor: float = 1.4,
    run_hardware_benchmarks: bool = False,
) -> str:
    """Run EMFieldBench's full AFB-14/15 validation gates on an antenna project."""
    bench_step = (
        "\n4. Run `em_hardware_benchmarks()` to verify solver compliance against "
        "published IEEE/NBS/Mie/Rogers measured-hardware cards."
        if run_hardware_benchmarks
        else ""
    )
    return (
        f"Run full Engineering Trust & Validation Gates on `{project_path}` "
        f"(mesh refinement factor = {float(refinement_factor):.2f}x).\n\n"
        "Workflow:\n"
        f"1. Call `em_validity_audit(project_path={project_path!r}, run_solve=true)` "
        "and report `status` (`trusted`/`caution`/`refused`) and any `warn`/`fail` findings.\n"
        f"2. Call `em_verify_mesh(project_path={project_path!r}, "
        f"factor={float(refinement_factor)})` "
        "and report baseline vs refined discretization, Δ|S11|, ΔZin, ΔGain, ΔAR, "
        "power balance, and convergence verdict (`converged`/`marginal`/`not_converged`).\n"
        f"3. Call `em_check_limits(project_path={project_path!r})` if limits are configured."
        f"{bench_step}\n"
        "Present a concise Markdown Trust & Convergence table and state honestly "
        "whether the model passes sign-off or needs mesh refinement / geometry fixes."
    )


#: Registered MCP guide resources: ``(uri, name, title, description, renderer)``.
MCP_GUIDE_RESOURCES: tuple[tuple[str, str, str, str, Any], ...] = (
    (
        "emfieldbench://guides/methodology",
        "methodology",
        "RF Design & Optimization Methodology",
        "Universal EMFieldBench coarse-to-fine meshing, physics parameter "
        "sensitivity, dense RWG edge budgets, versioning, and reporting rules.",
        render_methodology_guide,
    ),
    (
        "emfieldbench://guides/optimization",
        "optimization",
        "Global -> Local RF Antenna Optimization Playbook",
        "4-phase antenna optimization strategy: wide-sweep mode diagnosis "
        "(dX/df sign), global bracketing across non-convex mode ridges, "
        "decoupled secant refinement, sweep budgeting, and Pareto reporting.",
        render_optimization_guide,
    ),
    (
        "emfieldbench://guides/templates",
        "templates",
        "Live Template & Guard Parameter Reference",
        "Live-generated catalog of all 3D surface templates and wire "
        "templates with exact parameter names, units, and valid guard ranges.",
        render_templates_guide,
    ),
    (
        "emfieldbench://guides/workflows",
        "workflows",
        "Standard RF Engineering Workflows",
        "Reusable step-by-step recipes for impedance matching, BW sweeps, "
        "wideband patches, circular polarization, band scaling, and subarrays.",
        render_workflows_guide,
    ),
    (
        "emfieldbench://guides/dielectrics_and_trust",
        "dielectrics_and_trust",
        "2.5D Substrate MoM, 3D PMCHWT & Validation Gates",
        "Guide to 2.5D multilayer grounded-substrate MoM, 3D PMCHWT dielectric "
        "MoM, curated RF laminate/ceramic materials, and AFB-14 validation gates.",
        render_dielectrics_and_trust_guide,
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
    design_substrate_patch,
    verify_and_audit,
)
