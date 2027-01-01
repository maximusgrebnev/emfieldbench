# EMFieldBench User Guide (`v0.3.0`)

This practical guide walks you through designing, solving, matching, verifying, and automating antennas in **EMFieldBench** — from your first 60-second preset solve to multilayer 2.5D PCB stackups, external 3D CAD imports, multi-port MIMO arrays, and AI Copilot / MCP workflows.

> **Reference companions:** For full CLI flags see [CLI_REFERENCE.md](CLI_REFERENCE.md); for electromagnetic equations see [NUMERICAL_CONVENTIONS.md](NUMERICAL_CONVENTIONS.md); for solver selection & benchmarks see [SOLVER_SELECTION.md](SOLVER_SELECTION.md) and [GPU_BASELINE.md](GPU_BASELINE.md); for AI Copilot & MCP details see [AI_MCP.md](AI_MCP.md).

---

## 1. First 60 Seconds: Launch, Solve, Inspect, Verify

### Launching EMFieldBench

* **Desktop GUI:** Open `/Applications/EMFieldBench.app` (macOS), `EMFieldBench.exe` (Windows), `.AppImage` (Linux), or run from source:
  ```bash
  uv run emfieldbench gui              # English UI (default)
  uv run emfieldbench gui --lang ru    # Russian UI
  ```
* **Headless CLI:** Every GUI action logs its exact CLI equivalent in the **Logs** tab and runs identically without `PySide6` or `PyVista`.

### Workspace Anatomy

<p align="center">
  <img src="images/workbench_ku_aesa.png" alt="EMFieldBench Workbench Layout" width="92%" />
</p>

1. **Top Toolbar:** `▶ Solve` (`Ctrl/Cmd+Return`), `New / Open / Save`, `Undo / Redo` (`Ctrl+Z` / `Ctrl+Shift+Z`), quick preset dropdown + `+ / −` user preset buttons, live impedance/SWR readout pill, **4 layout modes** (`Split`, `Stack`, `Model`, `Chart`), `Docs` (`F1`), sidebar toggles, and `Settings` (`Ctrl/Cmd+,`).
2. **Status & Trust Banner:** Shows sync state, solve wall time, mesh/grid summary, optional Limit Mask `PASS/FAIL` badge, and the clickable **`Trusted` / `Caution` / `Warning`** Validity Audit pill.
3. **Left Pane — 7 Model & Solve Tabs:** `Geometry`, `Elements`, `Ground`, `Solve / Sweep`, `Presets`, `History`, `Logs`.
4. **Right Pane — 5 Result Tabs:** `Pattern` (2D polar/elevation), `3D View` (`Pattern 3D | Currents | Mesh/Wires`), `Smith`, `Sweep` (Impedance/SWR, TDR, Wavelet, 3D Waterfall, VNA overlay), `Multi-Port / MIMO`.
5. **Sidebars (Configurable in Settings):**
   * **Left (default):** **Context Help** (`Shift+F1`) — automatically updates as you click tabs or controls, with 12 quick-topic chips and shortcut tips.
   * **Right (default):** **AI Copilot** — interactive antenna engineering assistant with 18 `/` slash commands.
6. **Multi-Monitor & Themes:**
   * Press `Ctrl/Cmd+Shift+D` (**Detach**) to float Results onto a second monitor, or `F11` / `Esc` for **Full Screen**.
   * Open `Settings ▸ Appearance` (`Ctrl/Cmd+,`) to pick from **5 base themes** (`Dark`, `Dark Gray`, **`Sodium Vapor`** 589 nm amber instrument mode, `Light`, `Light Gray`) and **8 studio color schemes**.

### Your First Complete Run

1. Open the top preset selector (or the **Presets** tab) and pick a preset — e.g., **5-element long-boom Yagi-Uda (20 m)** or **LEO Ku-Band Hexagonal Patch AESA (19-El)**.
2. EMFieldBench loads and auto-solves immediately (or press `Ctrl/Cmd+Return` anytime after edits).
3. Inspect the **3D View** tab: drag to orbit, scroll to zoom, toggle **Currents** + `▶ Animate` to watch surface/wire current phase and inductive/capacitive hotspots (`J#1–J#3`, `Q#1–Q#3`).
4. Check the green **`Trusted`** pill in the status banner, then click **Verify Mesh** on the **Solve / Sweep** tab to confirm `~1.4×` discretization convergence.

---

## 2. Preset Library & Parametric Builders (113 Presets)

EMFieldBench ships with **113 verified built-in presets across 11 engineering groups** (including **25 native 3D RWG / PMCHWT / 2.5D substrate templates**):

| Group | Count | Highlights |
|---|---:|---|
| **Dielectric & PCB Substrates** (`v0.3.0`) | 14 | Rogers RT/duroid 5880, FR-4, RO3003 28 GHz, RO3010 GPS, GOST FAF-4D X-band, Alumina 3.5 GHz DRA, 8 multi-layer / Dual-PCB Satcom, FPV & UAV stacks |
| **Phased Arrays** | 18 | 19-el Ku Hex AESA, Ka SOTM Taylor, 37-el LEO DRA, X-band weather & monopulse Σ/Δ AESAs, fuselage satcom AESA, 5G mmWave, 77 GHz ADAS, PESA/DBF/Butler/Conformal |
| **Driven Arrays** | 9 | Dual-Pol Vivaldi Egg-Crate (6–18 GHz), 4-el Vivaldi TSA, TCDA, 4-Square, 40m phased verticals, Curtain HR 4/2, End-Fire, UHF collinear |
| **Microstrip & Patch** | 12 | 4×4 stacked satcom subarray, S-band Isoflux TT&C, GNSS choke-ring, conformal UAV cylindrical array, 2×2 seq-rot CP, 77 GHz 1×8 series array, 1×4 corporate array, 1-to-2 & 1-to-4 dividers |
| **Dipoles** | 13 | 3U/6U CubeSat UHF turnstile, 144 MHz solid strip dipole, half-wave, folded, fan, OCFD Windom, inverted-V |
| **Monopoles & Verticals** | 8 | ADS-B 1090 MHz spider, LoRa 868 MHz, J-Pole, Slim Jim, 5-bay Franklin collinear, inverted-L |
| **Loops** | 8 | 5.8 GHz FPV Cloverleaf & Skew-Planar Wheel, square/triangular/circular/elliptical loops |
| **Yagi-Uda & Parasitic** | 8 | 3/5/7/10-el Yagis, ISS crossed-Yagi RHCP, Moxon, 2-el Cubical Quad |
| **Reflector & Aperture** | 7 | X/Ka-band offset dish + horn, 5×5 reflectarray, 90° solid/wire corner reflectors, parabolic dishes, BiQuad |
| **Helical & Spiral** | 6 | Spacecraft S-band QFH, NOAA 137 MHz QFH, GPS L1 & 2.45 GHz 6-turn helices, planar/conical spirals |
| **Broadband & Traveling-Wave** | 10 | Solid bowtie plate, UHF LPDA, VHF discone, biconical, monocone, rhombic, V-beams, spherical cages |

### Saving Custom Presets & Starting from CLI

* Click **`+`** next to the top preset selector to save your modified design under **User Presets** (stored in `~/.emfieldbench/`); click **`−`** to delete a user preset.
* Right-click a preset in the **Presets** tab (or pick **Apply on New Branch**) to test a preset inside a new Git-like **History** branch without overwriting your current work.
* From CLI:
  ```bash
  emfieldbench presets list
  emfieldbench presets build satcom_ku_dual_pcb_array_12ghz --out ku_array.emfb.json --force
  ```

---

## 3. Wire Modeling, Hybrid CAD Editor & Real Ground (`PWS-3.0`)

### Building and Editing Wires

1. **Geometry Tab:** Edit wire endpoints `(x1, y1, z1) → (x2, y2, z2)` (meters), wire radius (`mm`), and segment count directly in the table.
   * Select multiple rows to **Scale**, **Translate**, or **Rotate** as a group.
   * Use **Import / Export CSV or Excel** for external spreadsheet sizing.
2. **4-Viewport Hybrid CAD Editor:** Click **Edit Wires** to open synchronized `3D + XY / XZ / YZ` viewports with axis-locked dragging, wire-ID badges, and magnetic endpoint snapping (`Σ I_k = 0` exact KCL junctions).
3. **Elements Tab:**
   * Open the unified **Build / Add Element Wizard** to add straight wires, **stepped/telescoping tubes**, or parametric curves (circle, ellipse, spiral, helix, arc) with live 3D preview.
   * Add voltage **Feeds** using pulse addressing: `C0` (center of an odd-segment wire), `B±k` (from `p1`), or `E±k` (from `p2`).
   * Add **Lumped Loads** (`R`, `X`, `L`, `C`, `Q`) in the 9-column table or click nodes directly on the **Interactive Circuit Schematic** — live `Z(f)` updates immediately.
   * For multi-source arrays, use **Vector Phasing / Beam Alignment** to steer beams with coax delay or phase at zero re-solve cost.

### Ground & Terrain Modeling

Open the **Ground** tab to select:
* **Free Space** — unbounded 3D Green's function.
* **Perfect (PEC Image)** — ideal conducting plane at `z = ground_z`.
* **Real Ground (ITU-R P.527)** — pick from **10 physical terrains** (`Average`, `Sea`, `Fresh Water`, `Farmland`, `Forest`, `Suburban`, `City`, `Rocky`, `Desert`, `Ice`) or enter custom `εr` and conductivity (`mS/m`). Elevated wires use exact Fresnel reflection; near-ground wires use Sommerfeld composed ground (accelerated `70×–162×` by Rust native kernels).
* Use the **3D Move / Rotate** controls and **Center XY / Z** buttons to elevate or tilt the entire antenna cleanly above `z = 0` (wires at or below real ground are refused honestly).

---

## 4. 3D Metallic Surfaces, Custom AESAs & CAD Import (`RWG-3D` & `hmat`)

### Parametric 3D Templates & Layered Surface Editor

1. Load any 3D surface preset (e.g., `leo_ku_hex_aesa_19el`, `vivaldi_eggcrate_dualpol_uwb`, `patch_corp_1x4_5800`) or build via `emfieldbench build surface` / `emfieldbench build aesa-custom`.
2. In **Geometry**, edit typed physical dimensions (patch length/width, pitch, height, feed offset, scan angles `θ`/`φ`, Taylor/Chebyshev SLL, monopulse `Σ/Δ`, mesh subdivisions) and press `Ctrl/Cmd+Return`.
3. Click **Editor** to open the **4-Viewport 3D Surface Editor** — toggle visibility of individual structural layers (patches, grounds, probes, skirts), drag the vertical **Explode** slider to inspect stacked sub-assemblies, and verify feed-port markers.

### Importing External `.stl` / `.obj` CAD Meshes

1. Open **File ▸ Import 3D Surface Mesh (.stl / .obj)…** (or run `emfieldbench import-mesh`).
2. Select CAD units (`mm`, `cm`, `m`, `in`) and optional vertex-weld tolerance.
3. Review the **4-gate watertight RWG check** (manifold interior edges, degenerate triangles, edge length vs `λ`).
4. Assign one or more **delta-gap feed edges** by XYZ coordinate (`--feed-xyz`), explicit interior edge index, or named `.obj` bridge groups (`feed_1`, `port_1`).
5. Click **Import** and solve with `rwg_surface`, `gpu_metal`, `gpu_dense`, or `hmat`.

### Scaling to 20k–40k+ RWG Edges (`hmat`)

* Open **Settings ▸ Max 3D Surface RWG Edges (Dense Solvers)** to adjust the hardware-aware cap (`6,000–32,000`, default `8,500`, or env `EMFIELDBENCH_MAX_RWG_EDGES`).
* Meshes exceeding the dense cap (such as 19–469 element AESAs up to `~40,000` edges) automatically route to the **multi-level symmetric Rust H-Matrix (`hmat`)** solver (`39,790` edges in `35.6 s`, `2.71 GB` RAM vs `25.33 GB` dense).

---

## 5. Multilayer PCB Stackups (2.5D MoM) & 3D Dielectrics (`v0.3.0`)

<p align="center">
  <img src="images/multilayer_stackup_25d.png" alt="Multilayer PCB Stackup 2.5D MoM Workbench" width="92%" />
</p>

### Designing Single-Layer, Radome, and Dual-PCB Patches (`multilayer_25d_mom`)

1. Load any of the **14 `Trusted` presets** in the **Dielectric & PCB Substrates** group — for example:
   * Single-layer inset patch: `rogers5880_patch_2450` (2.45 GHz Rogers RT/duroid 5880) or `ro3003_mmwave_patch_28ghz` (28 GHz 5G FR2).
   * Embedded patch + radome: `multilayer_radome_patch_2450` (2-layer RO4003C + 1.5 mm ABS radome).
   * 3-layer Dual-PCB Satcom array: `satcom_ku_dual_pcb_array_12ghz` (12.25 GHz 2×2 RHCP on `RO4350B / Air / RT5880`).
2. In **Geometry ▸ Stackup**, use the interactive layer bar:
   * Click any layer pill (`L1`, `L2`, `L3`…) from bottom (ground plane) to top.
   * Click **`+ Layer`** or **`−`** to add or remove dielectric layers (up to 6).
   * Choose from the **22-material commercial & GOST RF catalog** (Rogers RT/duroid 5880, RO3003/RO3006/RO3010/TMM10i, RO4003C/RO4350B, Taconic TLY-5, Isola I-Tera MT40, Panasonic Megtron 6, GOST FAF-4D / FLAN-5 / FLAN-10, FR-4 Standard & High-Freq, PTFE, Alumina 99.6%, Polycor 99.7%, Quartz, High-K DRA, Air, ABS/PC), or type custom `εr` and `tan δ`.
   * Click a **Std h [mm]** chip (e.g., `0.101`, `0.254`, `0.508`, `0.762`, `1.524`) to snap to standard commercial laminate thicknesses.
   * Watch the **`≤ max_freq`** rating badge — if your operating frequency exceeds a material's rated band, the Validity Audit warns you automatically.
3. Press `Ctrl/Cmd+Return`. EMFieldBench automatically dispatches `multilayer_25d_mom` (`AFB-MPIE-25D-SUBSTRATE-1.0`: Michalski–Zheng Formulation C, deformed Sommerfeld contour, and `TM₀` surface-wave power closure).

### Homogeneous 3D Dielectric Resonator Antennas (`pmchwt_rwg`)

* Load `alumina_dra_3500` (3.5 GHz 5G Alumina Cylindrical DRA, `εr = 9.8`) to run the coupled electric/magnetic surface-current **`pmchwt_rwg`** solver (`AFB-PMCHWT-RWG-3D-1.0`).
* Verify the dielectric kernel against the exact analytical Mie (1908) scattering oracle anytime:
  ```bash
  emfieldbench mie-rcs --freq-mhz 3000 --radius-mm 23.873 --eps-r 4.0 --subdiv 2 --json
  ```

> **Operating Envelope & Honest Refusals:** `multilayer_25d_mom` assumes infinite lateral planar dielectric slabs over an infinite PEC ground; `pmchwt_rwg` handles homogeneous 3D dielectric bodies and probe-fed DRAs. Arbitrary inhomogeneous 3D enclosures or shielded multi-body PCBs are refused cleanly by name rather than approximated (tracked for upcoming volumetric FEM/FDTD adapters).

---

## 6. Choosing the Right Solver

| Geometry / Problem Size | Best Solver | Notes |
|---|---|---|
| Thin wires (`N ≤ 300`) | `galerkin_pws` (default) | Fastest (`5–30 ms`, Rust native FP64, zero GPU launch overhead) |
| Medium–large wire arrays (`N ≥ 250`) | `gpu_metal` (macOS) / `gpu_dense` (NVIDIA CUDA FP64) | Identical PWS-3.0 physics accelerated on GPU |
| 3D metallic surfaces (`E ≤ 8,500`) | `gpu_metal` / `gpu_dense` / `rwg_surface` | Full-wave RWG-3D; Rust CPU gives `12×–23×` over 1T Python |
| Large 3D RWG arrays (`8,500–40,000+` edges) | `hmat` (Internal) | Auto-routed above dense cap; `9.35×` RAM compression |
| Grounded single/multi-layer PCB patches | `multilayer_25d_mom` | Auto-dispatched for substrate templates (22 RF materials) |
| Homogeneous 3D dielectric / DRA | `pmchwt_rwg` | Auto-dispatched for `dielectric_dra` & Mie scatterers |
| Quick rough wire sweeps | `galerkin_dense` | Fast linear-rooftop Galerkin basis |
| RAM-limited huge wire arrays | `matrix_free` *(Experimental)* | `O(N)` RAM GMRES + RCM preconditioner (Rust accelerated `19×–23×`) |
| Independent thin-wire cross-check | `nec2c` *(External)* | User-installed NEC-2 subprocess (1-click install in Settings) |

* **CPU Threads & Pure-Python Toggle:** Set worker cores in **Settings ▸ CPU Parallel Threads** (`EMFB_CPU_THREADS`), or disable Rust kernels for diagnostics via `EMFB_NATIVE_RUST=0`.
* **Compare Solvers:** Click **Compare…** on the Solve tab to run multiple backends side by side against literature/textbook targets (`ΔZin`, `ΔGain`, solve time) with an optional `2×` mesh-refinement pass.

---

## 7. Engineering Trust: The 3-Step Verification Checklist (`v0.3.0`)

Before trusting numbers for fabrication or publication, run this built-in workflow:

1. **Check the Banner Trust Pill (`Trusted` / `Caution` / `Warning`):**
   * Click the pill to open **Validity Audit** — inspects thin-wire radius/segment ratios, RWG edge length vs `λ`, power balance (`|P_rad + P_loss − P_acc| / P_acc`), reciprocity, and substrate frequency limits.
2. **Run 1-Click Mesh Convergence (`~1.4×`):**
   * Click **Verify Mesh** on the **Solve / Sweep** tab (or **Tools ▸ Verify Mesh & Trust…**).
   * EMFieldBench refines the mesh by `~1.4×`, compares baseline vs refined `Zin`, `|S11|`, `Gain`, `AR`, and power balance, and reports `PASS`, `MARGINAL`, or `FAIL`.
   * If `MARGINAL`, click **Apply Refined Mesh** to adopt the converged discretization immediately.
3. **Inspect Hardware Benchmarks & Export a Verified Dossier:**
   * Switch to the **Hardware Benchmarks** tab to run all **9 SHA-256 measured IEEE/NBS cards** (`hw-001`..`hw-009`: 8 PASS with live `nec2c` & Mie cross-validation + 1 honest volumetric refusal `hw-009`), and optionally save the error-bar overlay plot.
   * Export a full PDF engineering dossier with embedded mesh-convergence proof:
     ```bash
     emfieldbench report my_antenna.emfb.json --verify-mesh --out dossier.pdf --lang en
     ```

---

## 8. Matching, Sweeps, TDR, 3D Waterfall, MIMO & VNA Overlay

### Interactive Smith Chart & Impedance Matching

* Open the **Smith** tab: click or drag anywhere inside `|Γ| ≤ 1` to preview a series `r + jX` proposal; releasing runs a fresh solver verification before enabling **Apply** (non-passive `r < 0` targets are refused).
* **1-Click Match Tools:** **Resonate** (cancel `jX` with lossless `L`/`C`), **Pad → Zref** (reports radiation efficiency and dissipated power), and **Series Ladder** (multi-pulse lossless reactances along the wire).
* **Reference Plane (Coax & Balun):** On the **Solve / Sweep** tab, select a catalog coax cable (`RG-58`, `RG-213`, `LMR-400`, etc.), cable length, and ideal balun (`1:1`, `4:1`, `9:1`, `1:4`) to view impedance at the transmitter end with zero re-solve cost.

### Frequency Sweeps, Limit Masks, TDR & 3D Waterfall

1. On **Solve / Sweep**, set **Start / Stop / Points** and click **Sweep**.
2. Click **Limits…** to add Pass/Fail rules (`SWR ≤ 1.5`, `|S11| ≤ -10 dB`, `Gain ≥ 12 dBi`, `AR ≤ 3 dB`) — violations shade red on the Sweep chart and toggle the banner **`PASS` / `FAIL`** badge.
3. Inside the **Sweep** chart toolbar:
   * **TDR:** transforms wideband `Γ(f)` into distance-domain `Z(x)` and `ρ(x)` (`Δx = c·vf / (2·BW)`) with discontinuity peak callouts. Switch to **Wavelet / Waterfall** for a Morlet CWT (`ω₀ = 6`) ringing spectrogram.
   * **3D Waterfall:** renders full-wave `Gain(Angle, Frequency)` as a 3D surface or solid body across the band.
   * **Dynamic Parameter Scrub:** run **Tools ▸ Dynamic Parameter Scrub…** (or right-click a geometry row) to precompute a guarded 1D grid, then hold **`Alt + Mouse Wheel`** over Smith or 3D View to tune interactively at zero latency.
   * **VNA `.s1p` Live Overlay:** load a measured Touchstone `.s1p` file to overlay directly on **Sweep** and **Smith** with live `Δf₀`, `ΔSWR_min`, and `ΔZin` readouts, optional **Live VNA Watch** auto-reload, and **Trace Math** (`A−B`, `XPD`, `|Z_A − Z_B|`).

### Multi-Port S-Parameters & MIMO

* Open the **Multi-Port / MIMO** tab on any multi-source array (or toggle multi-port excitation on a 3D AESA) and click **Compute S-Params**.
* Inspect full `N×N` `S`/`Z`/`Y` mutual coupling, active SWR, IEEE `Z0`-terminated **ECC**, **Diversity Gain (DG)**, and **TARC**.
* Adjust per-port amplitude/phase steppers to steer beams or place interference nulls in real time without re-solving, and export standard Touchstone **`.sNp`** files.

---

## 9. Optimization, Tolerance Yield & In-File Revisions

* **SWR Optimizer:** Open **Tools ▸ Optimize…** — wire models run bounds-constrained Nelder-Mead minimization (every evaluation is a full gated solve); 3D surfaces run Global→Local optimization with band-edge limit checks and realized-gain/AR diagnostics.
* **Tolerance & Monte Carlo Yield:** Open **Tools ▸ Tolerance & Monte Carlo…** — assign manufacturing tolerances (e.g. `±0.2 mm` or `±1%`), inspect the **OAT Sensitivity Tornado** ranking (`ΔSWR`, parabolic `Δf₀`), and run seeded multi-core Monte Carlo trials strictly against your `setup.limits`.
* **Git-Like In-File History (`Ctrl/Cmd+Shift+H`):**
  * Click **Commit** before major edits and **+ Branch** to explore competing designs inside the same `.emfb.json` file.
  * Click any commit to view its geometry & metric diff card; double-click to **Checkout**; click **Pin** to overlay dashed reference curves on **Pattern**, **Smith**, and **Sweep**.

---

## 10. AI Copilot & External MCP Agents

### Built-In AI Copilot Sidebar

1. Open **Settings ▸ AI Copilot & MCP** (`Ctrl/Cmd+,`).
2. Add any OpenAI-compatible provider (local Ollama / vLLM / LM Studio / llama.cpp, OpenRouter, OpenAI, Anthropic-compatible proxy, etc.) or click **Import `opencode.json`**.
3. Open the right-hand **AI Copilot** sidebar and type `/` to trigger any of **18 slash commands**:
   * **8 RF Engineering Workflows:** `/tune-match`, `/sweep-bw`, `/wideband`, `/make-cp`, `/scale-band`, `/subarray`, `/substrate`, `/verify`.
   * **10 Session & Workspace Tools:** `/new`, `/undo`, `/compact`, `/fork`, `/export`, `/cd`, `/open`, `/model`, `/settings`, `/clear`.
4. Watch the live context-usage ring (auto-compacts cleanly at 80%), export transcripts to Markdown, and configure granular 4-scope tool permissions (`Read`, `Edit`, `Write`, `Web`).

### Connecting External AI Agents via MCP (8 One-Click Clients)

EMFieldBench ships a local MCP server (`emfieldbench mcp`) exposing **26 unified EM tools**, **5 live RF methodology guides**, and **9 workflow prompts** over `stdio`, `streamable-http`, or `sse`.

* **In GUI:** Open **Settings ▸ AI Copilot & MCP ▸ External MCP Clients** and click **Install** beside any of the **8 supported harnesses**: **OpenCode**, **Claude Code**, **Claude Desktop**, **Codex CLI**, **Antigravity**, **Cursor**, **DeepSeek Harness**, or **ZCode (Z.ai)**.
* **In CLI:**
  ```bash
  emfieldbench mcp --status                      # detect installed harnesses & status
  emfieldbench mcp --install claude_code         # install into a single harness
  emfieldbench mcp --install deepseek_harness    # install into DeepSeek Harness
  emfieldbench mcp --install zcode               # install into ZCode (Z.ai)
  emfieldbench mcp --install all                 # install into all detected harnesses
  ```

See [AI_MCP.md](AI_MCP.md) for the complete 26-tool reference and HTTP transport examples.

---

## 11. Troubleshooting & Common Honest Refusals

EMFieldBench refuses ill-posed models explicitly instead of silently returning inaccurate numbers. Common messages and quick fixes:

| Message / Symptom | Cause | Fix |
|---|---|---|
| **Wire touches or lies below real ground (`z ≤ 0`)** | Real/Sommerfeld ground requires elevated segments (`z > a`) | Open **Ground ▸ 3D Move / Rotate** and raise `Z`, or switch to `perfect` PEC image ground for ground-mounted monopoles |
| **Thin-wire / segmentation warning (`a / ΔL` too large)** | Segment length too short relative to wire radius | Reduce segment count on short wires or thin the wire radius; check **Validity Audit** |
| **Non-passive match target refused (`r < 0`)** | Dragged Smith target requires negative resistance | Drag inside the passive region or use **Series Ladder** / **Optimizer** |
| **Dense RWG edge cap exceeded** | Mesh has more RWG edges than dense cap (default `8,500`) | Allow automatic `hmat` routing, lower mesh subdivisions, or raise the cap in **Settings ▸ Max 3D Surface RWG Edges** |
| **`gpu_dense` refused — CUDA unavailable** | No NVIDIA CUDA runtime / CuPy detected | Use `galerkin_pws` / `rwg_surface` / `hmat` (Rust CPU), `gpu_metal` (macOS), or install the CUDA portable bundle on Windows |
| **Inhomogeneous dielectric / volumetric shield refused** | Structure mixes arbitrary 3D dielectrics/enclosures outside 2.5D planar or homogeneous PMCHWT | Use planar `multilayer_25d_mom` for grounded PCB stacks or `pmchwt_rwg` for homogeneous DRAs (volumetric FEM/FDTD planned in M11) |
| **Sub-`f₀` TDR DC extrapolation warning** | Sweep start frequency `f₀` is well above `Δf` | Widen sweep start frequency downward for cleaner DC-referenced TDR impedance |

---

## 12. Quick Keyboard Shortcuts Reference

| Shortcut | Action |
|---|---|
| `Ctrl / Cmd + Return` | Solve at current frequency |
| `Ctrl / Cmd + N / O / S` | New / Open / Save project |
| `Ctrl / Cmd + Shift + S` | Save project as… |
| `Ctrl / Cmd + Z` / `Ctrl / Cmd + Shift + Z` | Undo / Redo model edits |
| `Ctrl / Cmd + Shift + H` | Jump to **History & Revisions** tab |
| `Ctrl / Cmd + Shift + D` | Detach / dock Results window (2nd monitor) |
| `F11` / `Esc` | Toggle / exit **Full Screen** chart |
| `Alt + Mouse Wheel` | Scrub precomputed Dynamic Parameter grid |
| `Shift + F1` | Toggle **Context Help** sidebar |
| `F1` | Open 6-tab bilingual **Documentation** dialog |
| `Ctrl / Cmd + ,` | Open **Settings** (Themes, Language, Threads, RWG Cap, AI/MCP) |
