# AFB-15 — Native Dielectric & Planar Substrate MoM (`PMCHWT` & `2.5D Multilayer`)

> **Status:** Audited implementation spec (`v0.3.x`)
> **Governing Contracts:** `PLAN.md` §§3–6, §12 · `ROADMAP.md` (`AFB-15`) · `docs/NUMERICAL_CONVENTIONS.md`
> **Unlocks:** Hardware benchmark cards `hw-007-mie-dielectric-sphere-ref` (analytical Mie sphere $\varepsilon_r = 4.0$) and `hw-008-rogers-patch-substrate-ref` (Rogers RT/duroid 5880 microstrip patch $\varepsilon_r = 2.2, \tan\delta = 0.0009, h = 1.575\text{ mm}$).

---

## 1. Objective & Scope

Extend EMFieldBench's pure-headless, FP64-verified Method-of-Moments stack beyond PEC-in-air surfaces to two canonical full-wave dielectric formulations with zero volumetric air-box meshing:

1. **Track A — Homogeneous 3D Dielectric PMCHWT RWG MoM (`pmchwt_rwg`):**
   - Coupled electric and magnetic surface currents $(\mathbf{J}_s, \mathbf{M}_s)$ on closed triangular surface meshes (spheres, dielectric resonator antennas, dielectric blocks/cylinders, radome shells, or imported closed CAD meshes), plus optional coupled PEC feed/radiator meshes (`J_pec`) over free space or infinite PEC ground ($z = 0$ image theory).
   - Exact Wilton (1984) `1/R` scalar/vector singularity extraction for complex wavenumber $k_i = \omega\sqrt{\mu_i\tilde{\varepsilon}_i}$ and exact Graglia (1993) closed-form $\nabla(1/R)$ solid-angle + edge-logarithm extraction for the Cauchy principal-value $\tilde{\mathcal{K}}_i$ operator.
   - Exact closed-form analytical **Mie (1908) series oracle** (`mie_sphere_rcs`) for independent Level-2 verification of monostatic/bistatic RCS and extinction/scattering cross sections.

2. **Track B — 2.5D Multilayer Planar Grounded-Substrate MoM (`multilayer_25d_mom`):**
   - Full-wave Michalski–Zheng Formulation C Mixed-Potential Integral Equation (MPIE) for arbitrary $L$-layer grounded planar dielectric stackups (`[(h_1, ε_r1, tan δ_1), ..., (h_L, ε_rL, tan δ_L)]` over infinite PEC ground at $z = 0$, air half-space above $z = H$).
   - Exact spectral-domain TE/TM transmission-line recursion, 1st-quadrant deformed Sommerfeld contour avoiding the $\text{TM}_0/\text{TE}_1$ surface-wave poles and branch points (zero branch-cut crossings under $e^{+j\omega t}$), quasi-static multi-image extraction + Wilton `1/R` self-singularity extraction, fast 1D radial spline tabulation for $G_A^{xx}(\rho)$ and $G_q(\rho)$, vertical coax-probe coupling inside the slab, and exact reciprocity stationary-phase multilayer far-field including dielectric loss and surface-wave power accounting.
   - Native substrate attachment to existing 3D planar surface templates (`patch_ground`, `patch_eshaped`, `patch_truncated_cp`, `patch_seq_rot_array`, `radar_series_patch`, `patch_corp_array`, `corporate_power_divider`, `hex_patch_aesa`, etc.) plus new planar **Inset-Fed Microstrip Patch** (`patch_inset_substrate`) and **Cylindrical/Rectangular DRA** (`dielectric_dra`) templates.

3. **Curated RF Dielectric & Substrate Material Catalog (`formulation/materials.py`):**
   - Citation-backed RF laminates and ceramics: Air ($\varepsilon_r = 1$), Rogers RT/duroid 5880 ($2.20, 0.0009$), Rogers RO4003C ($3.55, 0.0027$), Rogers RO4350B ($3.66, 0.0037$), FR-4 ($4.40, 0.020$), Isola I-Tera MT40 ($3.45, 0.0031$), Panasonic Megtron 6 ($3.71, 0.0020$), PTFE ($2.10, 0.0002$), Alumina 99.5% ($9.80, 0.0001$), Quartz ($3.78, 0.0001$), ABS/PC Radome ($2.75, 0.008$), High-K Ceramic DRA ($20.0, 0.0005$), and Custom.

---

## 2. Mathematical Formulation (Frozen Conventions)

### 2.1 Time & Medium Conventions
Matches `docs/NUMERICAL_CONVENTIONS.md` ($e^{+j\omega t}$):
- $\tilde{\varepsilon}_i = \varepsilon_0 \varepsilon_{r,i}(1 - j \tan\delta_i)$ ($\operatorname{Im}\tilde{\varepsilon}_i \le 0$ for passive loss), $\mu_i = \mu_0 \mu_{r,i}$.
- $k_i = \omega\sqrt{\mu_i \tilde{\varepsilon}_i}$ with $\operatorname{Re}(k_i) > 0, \operatorname{Im}(k_i) \le 0$; $\eta_i = \sqrt{\mu_i / \tilde{\varepsilon}_i}$.
- Scalar Green's function: $G_i(R) = \dfrac{e^{-j k_i R}}{4\pi R}$.

### 2.2 Track A — Scaled PMCHWT System (`AFB-PMCHWT-RWG-3D-1.0`)
On a closed surface $S$ with outward normal $\hat{\mathbf{n}}$ separating exterior Region 1 ($\varepsilon_1, \mu_1$) and interior Region 2 ($\varepsilon_2, \mu_2$), define $\mathbf{J}_s = \hat{\mathbf{n}} \times \mathbf{H}|_{S^+}$, $\tilde{\mathbf{M}}_s = \mathbf{M}_s / \eta_0 = -\frac{1}{\eta_0}\hat{\mathbf{n}} \times \mathbf{E}|_{S^+}$ expanded in RWG basis functions $\{\mathbf{f}_n\}_{n=1}^{M}$:
$$
\begin{bmatrix}
Z^{EJ} & Z^{EM} \\
-Z^{EM} & Z^{HM}
\end{bmatrix}
\begin{bmatrix}
\mathbf{I}^J \\
\mathbf{I}^{\tilde{M}}
\end{bmatrix}
=
\begin{bmatrix}
\mathbf{V}^E \\
\mathbf{V}^H
\end{bmatrix}
$$
where:
- $Z^{EJ}_{mn} = \langle \mathbf{f}_m, (\eta_1 \mathcal{L}_1 + \eta_2 \mathcal{L}_2) \mathbf{f}_n \rangle$ (complex symmetric),
- $Z^{HM}_{mn} = \eta_0^2 \langle \mathbf{f}_m, (\eta_1^{-1}\mathcal{L}_1 + \eta_2^{-1}\mathcal{L}_2) \mathbf{f}_n \rangle$ (complex symmetric),
- $Z^{EM}_{mn} = \eta_0 \langle \mathbf{f}_m, (\tilde{\mathcal{K}}_1 + \tilde{\mathcal{K}}_2) \mathbf{f}_n \rangle$ (complex symmetric: $(K)^T = K$),
- $V^E_m = \langle \mathbf{f}_m, \mathbf{E}^{\text{inc}} \rangle$, $V^H_m = \eta_0 \langle \mathbf{f}_m, \mathbf{H}^{\text{inc}} \rangle$.

Singularity extraction on near triangle pairs ($R_c < 2.6 \max(d_o, d_s)$):
- $\mathcal{L}_i$: exact Wilton (1984) `1/R` extraction + smooth $\frac{e^{-j k_i R} - 1}{4\pi R}$ 7-pt Dunavant quadrature.
- $\tilde{\mathcal{K}}_i$: zero on coplanar/self triangle pairs; on non-coplanar near pairs, using $(\mathbf{r}-\mathbf{r}')\times(\mathbf{r}'-\mathbf{r}_b) = (\mathbf{r}-\mathbf{r}')\times(\mathbf{r}-\mathbf{r}_b)$, exact Graglia (1993) analytical gradient $\mathbf{I}_\nabla(\mathbf{r}; T_s) = -\operatorname{sgn}(d)\Omega_s(\mathbf{r})\hat{\mathbf{n}}_s - \sum_{e=1}^3 \hat{\mathbf{u}}_e \ln\frac{r^+ + l^+}{r^- + l^-}$ plus bounded smooth remainder $\frac{1 - (1 + j k_i R)e^{-j k_i R}}{4\pi R^3}(\mathbf{r} - \mathbf{r}')$.

Coupled PEC + Dielectric block (for DRAs and radome-covered antennas):
- Adds PEC unknown block $\mathbf{I}^{\text{PEC}}$ on $S_{\text{PEC}} \subset \text{Region 1}$ coupled via $(\eta_1\mathcal{L}_1, \pm\eta_0\mathcal{K}_1)$ with optional $z = 0$ PEC ground plane images ($\mathbf{J}_{\text{img}} = (-J_x,-J_y,+J_z)$, $\mathbf{M}_{\text{img}} = (+M_x,+M_y,-M_z)$).

### 2.3 Track B — 2.5D Multilayer Grounded-Substrate MPIE (`AFB-MPIE-25D-SUBSTRATE-1.0`)
For $L$ planar dielectric layers $0 < z < H$ over infinite PEC ground at $z = 0$, spectral TE/TM transmission-line impedances $Z_\ell^{\text{TE}} = \frac{\omega\mu_\ell}{k_{z,\ell}}$, $Z_\ell^{\text{TM}} = \frac{k_{z,\ell}}{\omega\tilde{\varepsilon}_\ell}$ ($k_{z,\ell} = \sqrt{k_\ell^2 - k_\rho^2}, \operatorname{Im} k_{z,\ell} \le 0$) cascade upward from $Z_{\downarrow,0} = 0$ to the conductor interface $z = H$:
$$
\tilde{G}_A^{xx}(k_\rho) = \frac{1}{j\omega\mu_0} V_i^{\text{TE}}(H|H), \qquad
\tilde{G}_q(k_\rho) = \frac{-j\omega\varepsilon_0}{k_\rho^2}\left(V_i^{\text{TE}}(H|H) - V_i^{\text{TM}}(H|H)\right)
$$
Quasi-static extraction removes the exact self + multi-image tail (reproducing exact free-space + PEC image when $\varepsilon_r = 1$ with identically zero remainder):
- $\Delta\tilde{G}_A^{xx}(k_\rho) = \tilde{G}_A^{xx}(k_\rho) - \frac{1 - e^{-2\gamma_0 H}}{2\gamma_0}$
- $\Delta\tilde{G}_q(k_\rho) = \tilde{G}_q(k_\rho) - \frac{2}{\tilde{\varepsilon}_r + 1}\left[\frac{1}{2\gamma_0} - \frac{2\tilde{\varepsilon}_r}{\tilde{\varepsilon}_r + 1}\sum_{n=1}^{N_{\text{img}}} (-K)^{n-1}\frac{e^{-2 n \gamma_0 H}}{2\gamma_0}\right]$, $K = \frac{\tilde{\varepsilon}_r - 1}{\tilde{\varepsilon}_r + 1}$

The smooth remainders are integrated on a 1st-quadrant deformed contour ($0 \to k_0 + j\delta \to k_{\text{join}} + j\delta \to k_{\text{join}} \to \infty$, enclosing zero branch points or 4th-quadrant surface-wave poles) and tabulated via cubic spline over $\rho \in [0, \rho_{\max}]$. Far-field patterns use exact reciprocity plane-wave transfer functions $(1 + \Gamma^{\text{TE/TM}}(\theta)) e^{+j k_0 H \cos\theta}$ for horizontal metal plus $\frac{\varepsilon_0}{\tilde{\varepsilon}(z')} \tau_I^{\text{TM}}(z'; \theta)$ for vertical probes, and exact residue-evaluated $\text{TM}_0$ surface-wave power $P_{\text{sw}}$.

---

## 3. Schema Evolution (Additive, 100% Backward-Compatible on `emfieldbench/project@0.1`)

Additive optional `substrate` object on `SurfaceSpec` (omitted when `None` or air/PEC, so every existing project/preset hash is bit-exact unchanged):

```json
"surface": {
  "template": "patch_inset_substrate",
  "params": { ... },
  "substrate": {
    "model": "multilayer_25d",
    "material": "rogers_rt5880",
    "layers": [
      { "name": "Rogers RT/duroid 5880", "thickness_m": 0.001575, "eps_r": 2.2, "tan_delta": 0.0009, "mu_r": 1.0 }
    ]
  }
}
```
And for homogeneous 3D dielectric bodies (DRA / Mie sphere / radome):
```json
"substrate": {
  "model": "pmchwt_3d",
  "material": "alumina_995",
  "layers": [
    { "name": "Alumina 99.5%", "thickness_m": 0.012, "eps_r": 9.8, "tan_delta": 0.0001, "mu_r": 1.0 }
  ]
}
```
Strict validation in `model/document.py`:
- `model` in `("multilayer_25d", "pmchwt_3d")`
- `eps_r >= 1.0`, `tan_delta >= 0.0`, `mu_r >= 1.0`, `thickness_m > 0.0` (finite FP64)
- Unknown keys raise `ProjectFileError`.

---

## 4. Solver Backends, Auto Routing & Trust Audit

1. **New Registered Backends (`solver/__init__.py`, 11 → 13 backends):**
   - `pmchwt_rwg` (`solver/pmchwt_rwg/backend.py`, formulation `AFB-PMCHWT-RWG-3D-1.0`)
   - `multilayer_25d_mom` (`solver/multilayer_25d_mom/backend.py`, formulation `AFB-MPIE-25D-SUBSTRATE-1.0`)
2. **`AutoBackend` & `rwg_surface` Seamless Routing:**
   - When `SurfaceSpec.substrate` is present with `model == "multilayer_25d"`, `AutoBackend` and `rwg_surface` route cleanly to `multilayer_25d_mom` (preserving true `provenance.backend = "multilayer_25d_mom"`).
   - When `SurfaceSpec.substrate` is present with `model == "pmchwt_3d"` (or `dielectric_dra` / `dielectric_sphere`), `AutoBackend` and `rwg_surface` route cleanly to `pmchwt_rwg`.
   - When a wire deck or non-substrate model explicitly calls `pmchwt_rwg` or `multilayer_25d_mom` without compatible dielectric configuration, they raise honest `ModelGuardError` / `NotImplementedError`.
3. **Trust Audit (`analysis/trust.py`):**
   - Clears `pec_substrate_approx` whenever `SurfaceSpec.substrate` is active!
   - Emits an informative `active_dielectric_substrate` finding reporting `ε_r`, `tan δ`, `h`, $\lambda_d = \lambda_0 / \sqrt{\varepsilon_r}$, and edge length in dielectric wavelengths $\ell / \lambda_d$.
   - Warns (`thick_substrate_surface_wave`) when $h / \lambda_d > 0.08$ (strong surface-wave launch regime) or when mesh edges exceed $\lambda_d / 8$.
   - Recognizes lossy substrates ($\tan\delta > 0$) and surface-wave power in power-balance accounting so lossless vs lossy trust checks remain physically exact.

---

## 5. Hardware Benchmarks, Presets, CLI, MCP & GUI

- **Hardware Benchmarks (`benchmarks/hardware.py`):**
  - `AVAILABLE_CAPABILITIES` expands with `"dielectric_mom_pmchwt"`, `"substrate_25d_mom"`, and `"dielectric_mom_or_fem"`.
  - Adds `monostatic_rcs_dbsm`, `forward_rcs_dbsm`, and `extinction_cs_m2` observables to `KNOWN_HW_OBSERVABLES`.
  - Unlocks **`hw-007-mie-dielectric-sphere-ref`** (exact Mie 1908 oracle cross-check) and **`hw-008-rogers-patch-substrate-ref`** (Rogers RT/duroid 5880 patch, Balanis §14.2 / Carver & Mink 1981) — all **8/8** `hw-001..hw-008` cards PASS!
  - Adds `hw-009-inhomogeneous-pcb-shield-ref.json` (`requires_capability: "volumetric_fem_or_fdtd"`, honestly refused pending `AFB-16` Palace FEM / openEMS FDTD) so honest capability refusal continues to be exercised in production.
- **New Presets (99 → 102 presets):**
  - `rogers5880_patch_2450` — 2.45 GHz Inset-Fed Microstrip Patch on Rogers RT/duroid 5880 ($\varepsilon_r = 2.2, \tan\delta = 0.0009, h = 1.575\text{ mm}$)
  - `fr4_patch_5800` — 5.8 GHz Microstrip Patch on FR-4 ($\varepsilon_r = 4.4, \tan\delta = 0.020, h = 1.60\text{ mm}$)
  - `alumina_dra_3500` — 3.5 GHz 5G Alumina Cylindrical/Rectangular DRA ($\varepsilon_r = 9.8, \tan\delta = 0.0001$) over PEC ground (PMCHWT coupled probe + dielectric resonator)
- **CLI & Packaging:**
  - `emfieldbench materials` — list curated RF dielectric/substrate catalog (`--json`).
  - `emfieldbench mie-rcs --freq-mhz 3000 --radius-mm 23.873 --eps-r 4.0 [--tan-delta 0.0] [--subdiv 2] [--json]` — run PMCHWT 3D dielectric sphere scattering + exact analytical Mie series comparison.
  - Updated in `cli.py`, `packaging/emfieldbench_entry.py`, `docs/CLI_REFERENCE.md`, and `ui/docs_dialog.py` (EN/RU).
- **MCP / AI Tools:**
  - `em_list_materials` (curated RF substrate/dielectric catalog) + substrate parameters accepted by `em_edit_surface` / `em_solve` (`tests/test_mcp_server.py` updated cleanly).
- **Desktop GUI (`ui/main_window.py`, `ui/i18n.py`):**
  - Substrate selector bar in the 3D Surface Geometry inspector (`Substrate`: Air/PEC, Rogers RT/duroid 5880, RO4003C, RO4350B, FR-4, Isola I-Tera MT40, Megtron 6, PTFE, Alumina 99.5%, Custom + live `εr` and `tan δ` spinboxes) — bilingual EN/RU, Light/Dark/Sodium Vapor theme-safe, zero-overlap at `1280×820`.

---

## 6. Verification Pyramid (`tests/test_afb15_dielectric_mom.py`)

1. **Level 1 (Self-consistency & Conservation):**
   - Complex symmetry of PMCHWT blocks ($Z^{EJ}, Z^{HM}, Z^{EM}$) and 2.5D MPIE $Z = Z^T$ to `< 1e-12`.
   - PMCHWT transparent limit ($\varepsilon_r = 1, \mu_r = 1$) $\implies$ zero scattered field (`max |E_s| / |E_inc| < 1e-3`).
   - PMCHWT Optical Theorem: $|\sigma_{\text{ext}} - \sigma_{\text{sca}}| / \sigma_{\text{ext}} < 2\%$ (lossless) and $\sigma_{\text{abs}} = \sigma_{\text{ext}} - \sigma_{\text{sca}} > 0$ matching interior Poynting flux for $\tan\delta = 0.05$.
   - 2.5D Multilayer $\varepsilon_r \to 1$ exact reduction to PEC-image `rwg_surface` (`rel |ΔZin| < 1e-4`, `|ΔGain| < 0.02 dB`).
   - 2.5D Multilayer layer-splitting invariance: 2 identical layers of $h/2$ reproduce 1 layer of $h$ to `< 1e-11`.
   - Passivity & loss monotonicity: increasing $\tan\delta$ lowers radiation efficiency strictly monotonically with $0 < \eta_{\text{rad}} \le 1$.
2. **Level 2 (Exact Analytical Oracles):**
   - PMCHWT dielectric sphere ($\varepsilon_r = 4.0, ka = 1.5$) vs exact Mie (1908) series: monostatic & forward RCS within `± 0.6 dBsm` and improving monotonically under mesh refinement (`icosphere subdiv 1 → 2`).
   - Dielectric scaling: patch $f_{\text{res}}$ shifts down with $\varepsilon_r = 1.0 \to 2.2 \to 4.4$ matching cavity/Hammerstad prediction within `~3%`.
3. **Level 3 (Measured Hardware Cards):**
   - `hw-007-mie-dielectric-sphere-ref` PASS (PMCHWT vs Mie oracle).
   - `hw-008-rogers-patch-substrate-ref` PASS (2.5D Multilayer MoM vs Balanis / Carver & Mink Rogers 5880 patch: SWR within `1.15 ± 0.25`, Gain within `7.2 ± 0.6 dBi`).
   - `hw-009-inhomogeneous-pcb-shield-ref` REFUSED honestly (`volumetric_fem_or_fdtd` pending `AFB-16`).
4. **Level 4 (Schema, CLI, Trust, Headless Purity, GUI/i18n):**
   - Zero `PySide6`/`pyvista`/`vtk` imports in all new headless modules.
   - Backward compatibility of all existing project files & hashes.
   - `trust.py` clears `pec_substrate_approx` when substrate is active and flags `thick_substrate_surface_wave` when $h/\lambda_d > 0.08$.
   - Full `ruff check`, `test_m9c_i18n.py`, `test_context_help_and_docs.py`, `test_mcp_server.py`, and offscreen GUI substrate picker smoke test.
