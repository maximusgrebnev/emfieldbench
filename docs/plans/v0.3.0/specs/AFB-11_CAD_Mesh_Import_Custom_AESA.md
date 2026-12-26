# Technical Specification: `AFB-11` — CAD Mesh Import (`.stl` / `.obj`) & Parametric Arbitrary-Ring Custom AESA Engine

* **Status:** Planned (`v0.3.0` / Post-`v0.2.0` Track) — **Audited 2026-12-26**
* **Target Modules:** `src/antfieldbench/io/cad_mesh.py`, `src/antfieldbench/analysis/array_taper.py`, `src/antfieldbench/formulation/rwg_meshes.py`, `src/antfieldbench/formulation/rwg_satcom.py`, `src/antfieldbench/formulation/rwg_airborne.py`, `src/antfieldbench/model/document.py`, `src/antfieldbench/model/builders.py`, `src/antfieldbench/cli.py`, `src/antfieldbench/ui/`
* **Solver Compatibility:** `rwg_surface` (`AFB-EFIE-RWG-3D-1.0` on CPU FP64, `gpu_dense` NVIDIA CUDA FP64, and `gpu_metal` Apple Silicon Metal)
* **Depends on:** `AFB-05` (Multi-Port / MIMO RWG ports, shipped)

---

## 0. Codebase Audit Notes (2026-12-26)

Verified against live `AntFieldBench 0.1.1` (`96` presets, `20` native 3D RWG templates):

1. **Reuse existing Taylor implementations (do not duplicate):**
   - Exact 2D circular Taylor illumination already lives in `src/antfieldbench/formulation/rwg_airborne.py:circular_taylor_weights` (Hansen / Mailloux §3.1.4 using `scipy.special.jn_zeros(1, n_bar)` and `scipy.special.j0`).
   - 1D Taylor line-source illumination already lives in `src/antfieldbench/formulation/rwg_satcom.py:_taylor_weights` (Balanis §7.6).
   - **Consolidation:** move/export both from `src/antfieldbench/analysis/array_taper.py` (with thin re-exports in `rwg_airborne.py` / `rwg_satcom.py` for zero regressions), and add Dolph–Chebyshev and cosine-on-pedestal tapers alongside them.
2. **Circular Taylor formula & SLL sign convention fix:**
   - The exact Hansen circular Taylor coefficient has $J_0(\pi u_m)$ in the **denominator** (where $u_m = \mu_m / \pi$ and $\mu_m$ is the $m$-th positive root of $J_1(\mu)=0$), matching `rwg_airborne.py:87`:
     $$g(r_k) = 1 + \sum_{m=1}^{\bar{n}-1} \frac{-1}{J_0(\pi u_m)} \frac{\prod_{n=1}^{\bar{n}-1} \left(1 - u_m^2 / z_n^2\right)}{\prod_{n \neq m} \left(1 - u_m^2 / u_n^2\right)} J_0(\pi u_m r_k)$$
   - Existing templates (`rwg_meshes.py`, `rwg_satcom.py`, `rwg_airborne.py`) store positive SLL magnitudes (`taylor_sll_db = 28.0` for −28 dB SLL). `array_taper.py` and CLI `--sll` MUST accept both signed (`-28`) and positive (`28`) inputs cleanly by normalizing `sll_mag_db = abs(float(sll_db))` while preserving existing preset hashes and schema keys.
3. **Existing `hex_patch_aesa` & 3D multi-port anchors:**
   - `hex_patch_aesa` currently caps `n_rings` at `1..3` (`rwg_meshes.py:550`, `rwg_satcom.py:327`) and already supports `taylor_sll_db`, `taylor_nbar`, `scan_theta_deg`, `scan_phi_deg`, `dual_beam_sep_deg`, and `monopulse_mode`.
   - 3D RWG multi-port S-parameters & MIMO (`AFB-05`) are already supported for multi-feed RWG meshes; Module B wires `port_mode="multiport_per_element"` directly into the existing integral-port RWG pipeline.
4. **Schema strictness (`model/document.py`):**
   - `SurfaceSpec` enforces `_no_unknown_keys`. Adding `imported_mesh` fields (`source_format`, `unit_scale_m`, `vertices_m` / `vertices_b64`, `triangles` / `triangles_b64`, `feeds`) MUST be strictly additive and backward-compatible with `antfieldbench/project@0.1`, preserving exact `document_model_hash()` determinism.

---

## 1. Goals & Architectural Invariants

1. **Strict Headless Core:** All `.stl`/`.obj` parsing, vertex welding, topological RWG validation, aperture taper calculation, and mesh generation reside strictly in `io/`, `analysis/`, and `formulation/` using pure `numpy`/`scipy` and the Python standard library — zero imports from `PySide6`, `pyvista`, `vtk`, or heavy external mesh libraries (`trimesh`).
2. **Honest Refusals:** Ill-posed CAD meshes (degenerate zero-area triangles, non-manifold edges, disconnected floating shells without ports, `NaN`/`Inf` vertices, or edges violating electrical size limits $\Delta < \lambda/2000$) raise explicit named errors (`MeshValidationError` in `model/errors.py`) with actionable diagnostics — never silent geometry mutations.
3. **CLI ↔ GUI Parity:** Every CAD mesh import and custom AESA generation workflow maps deterministically to an exact reproducible `antfieldbench` CLI command logged in the workbench `Logs` tab.

---

## 2. Module A: External 3D CAD Surface Mesh Import (`.stl` / `.obj` → `rwg_surface`)

### 2.1. Supported File Formats & Parser (`src/antfieldbench/io/cad_mesh.py`)

* **STL (ASCII & Binary):**
  * Parses triangle vertices and facet normals (`float32` / ASCII float).
  * Performs deterministic spatial vertex deduplication (**vertex welding**, tolerance `tol = 1e-7 m` after unit scaling) to reconstruct shared interior edges required by Rao–Wilton–Glisson (RWG) basis functions.
* **Wavefront OBJ:**
  * Parses `v` (vertex coordinates), `f` (triangular faces; quad/n-gon faces are explicitly rejected with instructions to triangulate on CAD export), and `g` / `o` (named groups/objects to distinguish ground/bus chassis from radiating elements).
* **Explicit Unit Scaling (`--unit mm|cm|m|in`):**
  * Mandatory unit specification on import (defaulting to `mm` in the GUI import dialog for standard mechanical CAD exports).

### 2.2. RWG-3D Topology Validation Pipeline (`validate_rwg_mesh`)

Before constructing a `SurfaceSpec`, every imported mesh passes four validation gates:

1. **Finiteness & Non-Degeneracy:**
   * All vertex coordinates must pass `np.isfinite`.
   * Minimum triangle area $A_i > 10^{-14}\text{ m}^2$ and minimum interior vertex angle $> 2^\circ$ (rejects sliver triangles that degrade MoM matrix conditioning).
2. **RWG Interior Edge Connectivity:**
   * Extracts all edges shared by exactly two triangles (interior RWG basis edges).
   * If `num_rwg_edges == 0` (unwelded triangle soup), refuses by name with welding tolerance guidance.
   * Non-manifold edges (shared by $\ge 3$ triangles) raise a named topological error identifying the offending edge coordinates.
3. **Consistent Triangle Winding:**
   * Verifies consistent local normal orientation across connected manifold patches so RWG reference directions ($T_n^+ \to T_n^-$) remain well-defined.
4. **Electrical Size & Memory Guard:**
   * Emits a warning if maximum edge length $> \lambda/6$ at the active solve frequency; refuses if edge length $> \lambda/2$ or $< \lambda/2000$.
   * Computes exact complex FP64 dense matrix footprint ($16 \cdot N_{\text{edges}}^2$ bytes) and enforces configured RAM / VRAM limits (`docs/SOLVER_SELECTION.md`).

### 2.3. Excitation Port Assignment on Imported Meshes

Because raw `.stl`/`.obj` files do not encode RF ports, three delta-gap feed assignment methods are supported:

1. **Nearest Coordinates (`--feed-xyz x y z`):** Selects the closest interior RWG edge midpoint to $(x, y, z)$, refusing if distance exceeds `max_edge_length`.
2. **Interactive Edge Pick in 3D Editor:** Clicking an interior RWG edge in the 3D viewport highlights the shared edge between $T^+$ and $T^-$ and attaches a `Source` (`voltage_v`, `phase_deg`).
3. **Two-Group Gap / Bridge Detection:** When an `.obj` file defines two named groups (`arm_a`, `arm_b`) joined by a feed bridge strip, automatically locates the interior RWG edge(s) spanning the group boundary.

### 2.4. `.afb.json` Schema Extension (`SurfaceSpec`)

```json
"surface": {
  "template": "imported_mesh",
  "source_format": "stl",
  "unit_scale_m": 0.001,
  "vertices_m": [[0.0, 0.0, 0.0], ...],
  "triangles": [[0, 1, 2], ...],
  "feeds": [
    {"edge_idx": 142, "voltage_v": 1.0, "phase_deg": 0.0}
  ]
}
```

*(For large meshes with $N_{\text{tri}} > 5000$, optional deterministic `zlib` + `base64` array encoding `vertices_b64` / `triangles_b64` is supported while preserving exact `document_model_hash()` parity.)*

---

## 3. Module B: Parametric Arbitrary-Ring Custom AESA Builder

### 3.1. Expanded Array Parameters (`formulation/rwg_meshes.py` & `model/builders.py`)

Expands the existing `hex_patch_aesa` builder from its `1..3` ring cap into a full custom phased-array synthesizer:

| Parameter | Type / Range | Description |
| :--- | :--- | :--- |
| `lattice` | `hex` \| `rect` \| `circular_rings` | Array grid topology: equilateral triangular (hexagonal), rectangular, or concentric rings. |
| `rings` | `int` (`1..12`, no artificial cap at 3) | Concentric rings around center element ($N_{\text{el}} = 1 + 3R(R+1)$ for `hex`: `7, 19, 37, 61, 91, 127…`). |
| `pitch_m` | `float` (`> 0`) | Center-to-center element spacing $d$ (live $\lambda$ readout + grating-lobe warning when $d > \frac{\lambda}{1 + \sin|\theta_{\max}|}$). |
| `element_type` | `truncated_patch` \| `dual_feed_patch` \| `stacked_patch` | Corner-truncated CP patch, quadrature dual-pin CP patch, or wideband parasitic stacked patch. |
| `taper_type` | `uniform` \| `taylor` \| `chebyshev` \| `cosine_pedestal` | Aperture amplitude illumination law (`analysis/array_taper.py`). |
| `taylor_sll_db` | `float` (`15.0 .. 50.0 dB` magnitude; accepts `-15..-50`) | Target peak sidelobe level (SLL) for Taylor / Chebyshev synthesis. |
| `taylor_nbar` | `int` (`2..10`) | Taylor $\bar{n}$ parameter (number of nearly equal-level adjacent sidelobes). |
| `scan_theta_deg` | `float` (`-75.0° .. +75.0°`) | Elevation scan angle $\theta_0$ off boresight. |
| `scan_phi_deg` | `float` (`0.0° .. 360.0°`) | Azimuth scan plane $\phi_0$. |
| `port_mode` | `superposed_single` \| `multiport_per_element` | **Superposed:** single weighted excitation $w_k = A_k e^{j\psi_k}$ for fast pattern/active-Z solve; **Multi-port:** independent port per element for full $N\times N$ S-matrix & mutual coupling (`AFB-05`). |

### 3.2. Aperture Illumination (`src/antfieldbench/analysis/array_taper.py`)

For each radiating element $k$ at $(x_k, y_k)$, normalized radial coordinate $r_k = \sqrt{x_k^2 + y_k^2} / R_{\max} \in [0, 1]$:

- **Circular Taylor (`circular_taylor_weights`, consolidated from `rwg_airborne.py`):**
  Let $\mu_m$ be the $m$-th positive root of $J_1(\mu) = 0$ (`scipy.special.jn_zeros(1, n_bar)`), $u_m = \mu_m / \pi$, $A = \frac{1}{\pi}\operatorname{arccosh}(10^{|\text{SLL}_{\text{dB}}|/20})$, $\sigma = u_{\bar{n}} / \sqrt{A^2 + (\bar{n} - 0.5)^2}$, and $z_n = \sigma\sqrt{A^2 + (n - 0.5)^2}$:
  $$g(r_k) = 1 + \sum_{m=1}^{\bar{n}-1} F_m J_0(\pi u_m r_k), \quad F_m = \frac{-1}{J_0(\pi u_m)} \cdot \frac{\prod_{n=1}^{\bar{n}-1}\left(1 - u_m^2 / z_n^2\right)}{\prod_{\substack{n=1 \\ n \neq m}}^{\bar{n}-1}\left(1 - u_m^2 / u_n^2\right)}$$
  Normalized so $\max_k g(r_k) = 1.0$.
- **Dolph–Chebyshev (`chebyshev_weights`):** discrete Chebyshev polynomial weights for 1D/rectangular separable or radial-sampled apertures.
- **Cosine-on-Pedestal (`cosine_pedestal_weights`):** $A(r_k) = C + (1 - C)\cos^p(\pi r_k / 2)$ with edge pedestal $C = 10^{-\text{edge\_dB}/20}$.

### 3.3. Progressive Phase Steering & Circular Polarization Weights

For element $k$ at $(x_k, y_k, z_k)$ steered toward $(\theta_0, \phi_0)$ at wavenumber $k_0 = 2\pi / \lambda$:

$$\psi_k^{\text{scan}} = -k_0 \left( x_k \sin\theta_0 \cos\phi_0 + y_k \sin\theta_0 \sin\phi_0 + z_k \cos\theta_0 \right)$$

For dual-feed circularly polarized elements under the frozen $e^{+j\omega t}$ phasor convention (`RHCP`: $p = -1$, `LHCP`: $p = +1$):

$$w_{k,1} = A_k e^{j\psi_k^{\text{scan}}}, \quad w_{k,2} = A_k e^{j\left(\psi_k^{\text{scan}} + p \cdot \frac{\pi}{2}\right)}$$

### 3.4. Memory Footprint & Solver Guidance (`docs/SOLVER_SELECTION.md`)

Before generating large arrays, both the CLI and `Editor` UI display live mesh complexity and FP64 dense RAM estimates ($16 \cdot N_{\text{edges}}^2$ bytes):

* **4 Rings (`61` elements, `subdiv=2`):** $\approx 3900$ triangles / $\approx 5400$ RWG edges ($\approx 460\text{ MB}$ FP64 dense matrix).
* **6 Rings (`127` elements, `subdiv=2`):** $\approx 8100$ triangles / $\approx 11\,200$ RWG edges ($\approx 2.0\text{ GB}$ FP64 dense matrix — recommends `gpu_dense` CUDA FP64 / `gpu_metal` or `subdiv=1`).

---

## 4. CLI & Workbench GUI Integration

### 4.1. New CLI Subcommands & Flags

```bash
# Import an external CAD STL/OBJ mesh and assign a feed edge by XYZ coordinates
antfieldbench import-mesh satellite_bus.stl out.afb.json --unit mm --feed-xyz 0 0 1.5 --freq 11.7e9

# Build a custom 61-element (4-ring) hexagonal AESA with -28 dB Taylor taper and 30 deg beam scan
antfieldbench build aesa-custom custom_61el.afb.json \
  --freq 14.25e9 --lattice hex --rings 4 --pitch-mm 12.5 \
  --taper taylor --sll -28 --nbar 4 \
  --scan-theta 30 --scan-phi 45 --pol rhcp --subdiv 1
```

### 4.2. Workbench GUI Enhancements (EN/RU + 4 Themes)

1. **`File ▸ Import ▸ 3D Surface Mesh (.stl / .obj)…`:**
   * Modal preview dialog displaying triangle count, RWG interior edge count, physical bounding box after unit conversion (`mm`/`cm`/`m`/`in`), highlighted nearest feed edge, and topology quality warnings before import.
2. **`3D Surface` Inspector (`Geometry` / `Editor`):**
   * Unlocks `Rings (1..12)` with live element/edge/RAM readout (`e.g., 61 el · 5,380 RWG edges · ~463 MB`) and grating-lobe warning.
   * Adds `Aperture Taper` (`Uniform`, `Taylor`, `Chebyshev`, `Cosine-Pedestal`) + `Target SLL [dB]` and `Taylor n̄` spinboxes.
   * Adds `Export Elements to Multi-Port` action to inspect active scan impedance and mutual coupling matrix in the `Multi-Port / MIMO` tab (`AFB-05`).

---

## 5. Verification Pyramid Test Plan

1. **Analytical Taper Oracles (`tests/test_array_taper.py`):**
   * Verifies circular Taylor weight symmetry, peak normalization $A(0) = 1$, exact parity with legacy `rwg_airborne.circular_taylor_weights`, signed/unsigned `sll_db` equivalence, Chebyshev & cosine-pedestal properties, and achieved first-sidelobe suppression matching target $\text{SLL}_{\text{dB}}$ within $\pm 0.5\text{ dB}$ on a 37-element hexagonal array.
2. **CAD Mesh Import & Tamper Gates (`tests/test_cad_mesh_import.py`):**
   * **Tamper refusals:** asserts named `MeshValidationError` on degenerate zero-area facets, unwelded disconnected triangle soup, non-manifold triple-shared edges, quad/n-gon `.obj` faces, `NaN` coordinates, and sub-$\lambda/2000$ micro-triangles.
   * **Round-trip equivalence:** exports a built-in `rwg_surface` patch to `.stl` (ASCII & binary) and `.obj`, re-imports via `import_cad_mesh`, and asserts FP64 parity ($|\Delta Z_{\text{in}}| / |Z_{\text{in}}| < 10^{-12}$) against the native template.
3. **CLI & Offscreen GUI Gates:**
   * `antfieldbench import-mesh` & `antfieldbench build aesa-custom` parity + exit `2` guard checks, `test_m9c_i18n.py`, `test_context_help_and_docs.py`, headless purity (`0` GUI/VTK imports in `io/cad_mesh.py` & `analysis/array_taper.py`), and `ruff check`.
