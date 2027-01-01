<h1 align="center">EMFieldBench</h1>

<p align="center">
  <strong>Full-Wave Wire, 3D Surface &amp; Dielectric Substrate Electromagnetic Workbench</strong><br/>
  PWS-3.0 · RWG-3D · PMCHWT &amp; 2.5D Multilayer PCB MoM · Rust Native Kernels &amp; 40k-Edge H-Matrix · Apple Metal &amp; NVIDIA CUDA FP64 · 1-Click Verification · TDR · MIMO · AI Copilot &amp; MCP
</p>

<p align="center">
  <a href="https://github.com/maximusgrebnev/emfieldbench/releases/latest"><strong>Downloads (v0.3.1)</strong></a> &nbsp;·&nbsp;
  <a href="CHANGELOG.md"><strong>Changelog</strong></a> &nbsp;·&nbsp;
  <a href="ROADMAP.md"><strong>Roadmap</strong></a> &nbsp;·&nbsp;
  <a href="docs/AI_MCP.md"><strong>AI Copilot &amp; MCP</strong></a> &nbsp;·&nbsp;
  <a href="LICENSE"><strong>Apache-2.0</strong></a>
</p>

<p align="center">
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/version-0.3.1-111113.svg" alt="Version 0.3.1" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-3776ab.svg" alt="Python 3.12+" /></a>
  <a href="#measured-benchmarks"><img src="https://img.shields.io/badge/compute-Rust%20%7C%20Apple%20Metal%20%7C%20CUDA%20FP64-76b900.svg" alt="Compute Backends" /></a>
  <a href="#architecture--verification-discipline"><img src="https://img.shields.io/badge/interface-PySide6%20%2B%20VTK%20%7C%20Headless%20CLI%20%2B%20MCP-555555.svg" alt="Interface" /></a>
</p>

**EMFieldBench** is an open-source, self-verifying full-wave Method-of-Moments (MoM) electromagnetic and antenna engineering workbench. It combines exact thin-wire formulations (**PWS-3.0**), full-wave 3D solid metallic surfaces (**RWG-3D**), **homogeneous 3D dielectric PMCHWT-RWG**, and **2.5D multilayer/Dual-PCB grounded-substrate MPIE** with Rust native CPU kernels, multi-level **40k-edge H-Matrix** compression, multi-core CPU parallelization, and full-GPU acceleration (**Apple Silicon Metal** & **NVIDIA CUDA FP64**), 1-click mesh convergence & hardware benchmarks, Time-Domain Reflectometry (**TDR**), multi-port **S-parameters & MIMO**, feedline/balun cascades, pass/fail limit masks, dynamic parameter scrubbing, and in-file Git-like revision trees — all behind a strict **Headless Core + Identical CLI / Bilingual (EN/RU) Desktop GUI** architecture.

<p align="center">
  <img src="docs/images/workbench_ku_aesa.png" alt="EMFieldBench Workbench — LEO Ku-Band 19-Element Hexagonal Patch AESA solved on Apple Metal GPU with 3D RHCP Radiation Pattern and Sweep Table" width="100%" />
  <br/>
  <sub><strong>Full-Wave Workbench:</strong> 19-element Ku-band hexagonal patch AESA (<code>leo_ku_hex_aesa_19el</code>, 11.7 GHz RHCP, +18.08 dBic, F/B 31.1 dB) solved on Apple Metal GPU in 249 ms with 3° 3D radiation pattern, antenna overlay, and wideband sweep table.</sub>
</p>

<p align="center">
  <img src="docs/images/multilayer_stackup_25d.png" alt="EMFieldBench v0.3.0 — 3-Layer Dual-PCB Ku-Band 2×2 RHCP Satcom Array solved via 2.5D Multilayer MoM with Interactive Stackup Editor and Trusted Validation Badge" width="100%" />
  <br/>
  <sub><strong>Multilayer PCB Stackup (2.5D MoM, New in <code>v0.3.0</code>):</strong> 3-layer Dual-PCB Ku-band 2×2 RHCP satcom terminal array (<code>satcom_ku_dual_pcb_array_12ghz</code>, <code>RO4350B 0.381 mm / Air 1.5 mm / RT5880 0.254 mm</code>, +12.94 dBic, AR 0.0 dB) with interactive <strong>Stackup</strong> editor, standard-thickness chips, 22-material RF catalog, and <code>Trusted</code> validity badge.</sub>
</p>

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/surface_currents_js.png" alt="3D RWG Surface Current Density |J_s| with Inductive and Capacitive Hotspot Callouts" width="100%" /><br/>
      <sub><strong>3D Surface Currents <code>|J_s|</code> &amp; Hotspots:</strong> RWG triangular-patch current density map with inductive (<code>J#1–J#3</code>) and charge (<code>Q#1–Q#3</code>) hotspot callouts and phase animation.</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/pattern_waterfall_3d.png" alt="3D Pattern Waterfall Gain(Angle, Frequency) on 5-Element 20m DX Yagi" width="100%" /><br/>
      <sub><strong>3D Pattern Waterfall:</strong> Full-wave <code>Gain(Angle, Frequency)</code> 3D surface across 13.4–14.8 MHz (5-element DX Yagi, <code>galerkin_pws</code>, 3° step), highlighting in-band back-lobe nulling.</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/images/cad_editor_4pane.png" alt="4-Viewport Hybrid CAD Editor (3D + XY / XZ / YZ) with Exploded Structural Layers" width="100%" />
  <br/>
  <sub><strong>4-Viewport CAD Editor (<code>3D + 3×2D</code>):</strong> Synchronized 3D perspective and XY / XZ / YZ orthographic projections with structural layer visibility, vertical explode slider, feed-port markers, and live parametric sizing.</sub>
</p>

---

## Key Capabilities

* **Hybrid Full-Wave MoM Solvers:**
  * **Thin Wires (`galerkin_pws`, `AFB-EFIE-PWS-3.0`):** Piecewise-sinusoidal Galerkin basis functions with exact elliptic-integral cylindrical surface kernels, flat metallic end-cap physics, Kelvin/Bessel skin-effect conductor losses, and exact KCL at arbitrary multi-wire junctions.
  * **3D Solid Metallic Surfaces (`rwg_surface`, `AFB-EFIE-RWG-3D-1.0`):** Rao–Wilton–Glisson triangular-patch EFIE with exact Wilton (1984) `1/R` singularity extraction across **25 parametric solid 3D templates** (patches, inset/stacked PCB substrate patches, dielectric DRAs, corporate-feed arrays, hexagonal AESAs, Taylor-tapered Ka-band SOTM arrays, 37-element DRA, Vivaldi TSAs & egg-crate UWB arrays, 77 GHz series-fed radar arrays, airborne conformal cylindrical & adaptive nulling arrays, GNSS choke-rings, corner reflectors, and parabolic dishes), plus CAD `.stl`/`.obj` import & custom arbitrary-ring AESA (`1..12` rings, `AFB-11`), interactive 3D Surface Editor (layer visibility, explode slider, 3D surface current animation), and a hardware-aware configurable RWG dense edge cap (`6,000–32,000`, default `8,500`).
  * **Native Dielectric & Multilayer PCB MoM (`AFB-15`):**
    * **`pmchwt_rwg` (`AFB-PMCHWT-RWG-3D-1.0`):** Coupled `(J_s, M_s)` homogeneous 3D dielectric RWG MoM with exact Wilton `1/R` + Graglia `∇(1/R)` + cubic Duffy quadrature, analytical Mie (1908) oracle (`emfieldbench mie-rcs`), and coupled PEC-probe DRA (`dielectric_dra`).
    * **`multilayer_25d_mom` (`AFB-MPIE-25D-SUBSTRATE-1.0`):** Arbitrary $L$-layer grounded dielectric stackups and multi-elevation Dual-PCB/embedded conductors (exact Michalski–Zheng Formulation C, deformed Sommerfeld contour, $\text{TM}_0$ surface-wave power closure) backed by a **22-material commercial & GOST RF substrate catalog** (Rogers RT/duroid 5880, RO3003/RO3006/RO3010/TMM10i, RO4003C/RO4350B, Taconic TLY-5, Isola I-Tera MT40, Panasonic Megtron 6, GOST FAF-4D / FLAN-5 / FLAN-10, FR-4 Standard & High-Freq, PTFE, Alumina 99.6%, Polycor 99.7%, Quartz, High-K DRA, ABS/PC, Air) and an interactive multi-layer **Stackup** editor.
  * **Large-Scale Multi-Level 3D RWG H-Matrix (`hmat`, `AFB-13`):** Symmetric complex-reciprocal ($Z=Z^T$) cluster tree + Rust ABI v3 ACA/matvec + diagonal-equilibrated near-block ILU GMRES solving **469-element / 39,790-edge AESAs in `35.6 s` (`2.71 GB` vs `25.33 GB` dense, `9.35×` compression)** with automatic `AutoBackend` overflow routing.
  * **Real-Ground Physics & Cross-Check:** PEC image ground, Fresnel reflection half-space, Sommerfeld composed ground (`NEC-2 gn-2` semantics), **10 ITU-R P.527 terrain profiles**, user-installed `nec2c` subprocess cross-verification, fast linear-rooftop `galerkin_dense`, and experimental `matrix_free` (`O(N)` RAM GMRES).
* **Multi-Core CPU, Rust Native Kernels & Full-GPU Acceleration:**
  * **Rust Native CPU Kernels (`AFB-12`, `native/emfieldbench_native/`):** Zero-dependency `std` Rust `cdylib` loaded via zero-copy `ctypes` (`core/native_rust.py`, automatic pure-Python NumPy fallback, `EMFB_NATIVE_RUST=0` toggle) delivering FP64 parity `< 1e-12` across 3D RWG assembly (**12.2×–15.5× vs 1T / 3.5×–3.9× vs 10T** on M5; **19.6×–22.6× vs 1T** on Windows), PWS thin wires (**4.4×–5.6× vs 1T**), Sommerfeld real-ground `Q` assembly (**70.1×–161.5×**), `hmat` (**6.4×**) / `matrix_free` (**19.0×–22.8×**), fused 3D far-field & 288k-dir radiation power, and 3D `RwgHierarchicalOperator`.
  * **Multi-Core CPU (`core/parallel.py`):** Persistent reentrancy-safe thread pool across RWG/PWS/Galerkin/Sommerfeld assembly, 3D far-field/near-field/radiation power, sweeps, S-parameters, and parameter scrubs (`3.6×–4.1×` on 10-core Apple Silicon with bit-exact parity; configurable in Settings or via `EMFB_CPU_THREADS`).
  * **`gpu_metal` (macOS Apple Silicon):** Full end-to-end Metal GPU 3D RWG assembly (far-field + exact Wilton `1/R` + edge accumulation), PWS far-field offload, Apple Accelerate LU/IR solve, and GPU 3D far-field evaluation.
  * **`gpu_dense` (Windows / Linux NVIDIA CUDA):** Native IEEE `FP64` CUDA C++ `RawKernel`s + cuSOLVER with zero `(M, M)` host round-trips on RWG surfaces, matching CPU FP64 to `~1e-14`.
* **RF Post-Processing, Design-Iteration & AI Workbench (`v0.2.0` Track — 10/10 Shipped):**
  * **Git-Like In-File Revisions (`AFB-01`):** Branching, commits, branch-preset seeding, visual diff cards, and dashed comparison overlays on Pattern, Smith, and Sweep charts stored cleanly inside `.emfb.json`.
  * **Pass/Fail Specification Limit Masks (`AFB-02`):** Declarative `setup.limits` rules with Sweep violation shading and live header `PASS`/`FAIL` badge.
  * **Feedline, Balun, 3D Phase Animation & Hotspots (`AFB-03`):** Skin-effect coax loss cascades, ideal `1:1`/`4:1`/`9:1`/`1:4` baluns, zero-solve 3D wire & surface current phase animation, and inductive/capacitive hotspot callouts.
  * **Dynamic Parameter Scrub (`AFB-04`):** Precomputed guarded 1D grids with `Alt+Wheel` tuning over Smith and 3D viewports at zero re-solve latency.
  * **Multi-Port S-Parameters & MIMO (`AFB-05`):** Full $N \times N$ $Y/Z/S$ extraction, Touchstone `.sNp` export, IEEE `Z0`-terminated ECC, Diversity Gain, TARC, and interactive zero-solve beam-steering weight steppers.
  * **Tolerance Sensitivity & Monte Carlo Yield (`AFB-06`):** OAT sensitivity tornado ranking (`ΔSWR`, parabolic `Δf₀`) and deterministic seeded multi-core Monte Carlo production yield evaluated strictly against `setup.limits`.
  * **Time-Domain Reflectometry (`AFB-07`):** Low-pass Hermitian IFFT impedance $Z(x)$ and reflection $\rho(x)$ profiling with discontinuity peak callouts and Morlet CWT ringing spectrogram.
  * **Interactive Charts & 3D Waterfall (`AFB-08`):** 2-row interactive legend strip with crosshair readouts, amateur/ISM band ribbon, collapsible lumped-load sparkline cards, and GPU/multi-core PyVista/VTK 3D Pattern Waterfall (surface or solid 3D body fill).
  * **VNA `.s1p` Live Overlay & Vector Beam Alignment (`AFB-09`):** Touchstone 1.0 `.s1p` import & renormalization, live Sweep/Smith measurement overlays, trace math (`|ΔZ|`, `ΔSWR`), and multi-port vector phasing.
  * **Built-In AI Copilot & Local MCP Server (`AFB-10` / `v0.3.0`):** OpenAI-compatible sidebar AI Copilot (default **Right** sidebar; **Left** = Context Help) with **18 `/` slash commands** (including `/substrate` & `/verify`), live context usage ring & 80% auto-compaction, per-thread artifact folders, granular file/network permissions, plus **`emfieldbench mcp`** (`stdio` / `streamable-http` / `sse`) exposing **26 unified EM tools**, **5 live RF methodology guide resources**, **9 workflow prompts**, and **1-click setup for 8 MCP clients** (OpenCode, Claude Code/Desktop, Codex, Antigravity, Cursor, DeepSeek Harness, ZCode) ([docs/AI_MCP.md](docs/AI_MCP.md)).
  * **Engineering Trust, 1-Click Mesh Convergence & Hardware Benchmarks (`AFB-14`):** 1-click `~1.4×` refinement convergence verification (`verify-mesh`, GUI `VerifyMeshDialog`, PDF `report --verify-mesh`), pre/post-solve Validity Envelope audit (`trust-audit`, banner `TRUSTED / CAUTION / WARNING` pill), and **9 SHA-256 measured-hardware benchmark cards** (`hw-bench`: 8 PASS with live `nec2c` & Mie cross-validation + 1 honest volumetric refusal `hw-009` awaiting `AFB-16`).
* **Desktop Workbench & Strict CLI Parity:**
  * Hybrid 2D/3D wire editor & layered 3D surface editor (explode + animation), interactive circuit schematic, 9-column lumped-loads table, Compare Solvers dialog with literature targets, **5 studio themes** (Dark, Dark Gray, **Sodium Vapor 589 nm** amber mode, Light, Light Gray) + **8 accent color schemes**, detachable/full-screen 3D viewport, Left Context Help (`Shift+F1`), Right AI Copilot, bilingual (EN/RU) UI & 6-tab Docs (`F1`), and **35 CLI subcommands** mirroring every GUI action verbatim in the `Logs` tab.

---

## Measured Benchmarks

All benchmarks measure **end-to-end wall time** (discretization, matrix assembly, linear solve, and field evaluation) against verified double-precision (`FP64`) reference solutions. Full methodology and hardware notes: [docs/GPU_BASELINE.md](docs/GPU_BASELINE.md).

### Apple M5 (10-Core CPU Python vs. Rust Native vs. Metal Full-GPU — End-to-End)

| <sub>Workload</sub> | <sub>1T&nbsp;Py&nbsp;[s]</sub> | <sub>10T&nbsp;Py&nbsp;[s]</sub> | <sub>10T&nbsp;Rust&nbsp;[s]</sub> | <sub>Metal&nbsp;[s]</sub> | <sub>Rust&nbsp;(1T/10T)</sub> | <sub>Metal&nbsp;(1T/10T)</sub> | <sub>Rel.&nbsp;Err&nbsp;(Rust/Metal)</sub> |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| <sub>`leo_ku_hex_aesa_19el`</sub><br/><sub>1,600&nbsp;RWG</sub> | <sub>2.708</sub> | <sub>0.692</sub> | <sub>**0.177**</sub> | <sub>**0.075**</sub> | <sub>**15.3×**/3.9×</sub> | <sub>**36.3×**/9.3×</sub> | <sub>`3.09e‑14`/`6.16e‑06`</sub> |
| <sub>`ka_sotm_array_tapered`</sub><br/><sub>2,657&nbsp;RWG</sub> | <sub>4.845</sub> | <sub>1.377</sub> | <sub>**0.391**</sub> | <sub>**0.183**</sub> | <sub>**12.4×**/3.5×</sub> | <sub>**26.4×**/7.5×</sub> | <sub>`4.76e‑15`/`1.17e‑06`</sub> |
| <sub>`spacecraft_leo_dra_37el`</sub><br/><sub>3,250&nbsp;RWG</sub> | <sub>7.612</sub> | <sub>2.189</sub> | <sub>**0.625**</sub> | <sub>**0.274**</sub> | <sub>**12.2×**/3.5×</sub> | <sub>**27.8×**/8.0×</sub> | <sub>`1.26e‑14`/`8.23e‑06`</sub> |
| <sub>`reflectarray_5x5`</sub><br/><sub>272&nbsp;wire</sub> | <sub>0.087</sub> | <sub>0.043</sub> | <sub>**0.016**</sub> | <sub>0.034</sub> | <sub>**5.4×**/2.6×</sub> | <sub>**2.6×**/1.3×</sub> | <sub>`5.78e‑15`/`7.49e‑08`</sub> |
| <sub>`1° 3D Far-Field`</sub><br/><sub>37‑el&nbsp;DRA,&nbsp;65k&nbsp;dirs</sub> | <sub>1.558</sub> | <sub>0.384</sub> | <sub>**0.175**</sub> | <sub>**0.032**</sub> | <sub>**8.9×**/2.2×</sub> | <sub>**48.0×**/11.8×</sub> | <sub>`2.80e‑15`/`8.07e‑06`</sub> |
| <sub>`11-pt RWG Sweep`</sub><br/><sub>2×2&nbsp;CP,&nbsp;1,200&nbsp;RWG</sub> | <sub>15.380</sub> | <sub>3.826</sub> | <sub>**0.991**</sub> | <sub>**0.383**</sub> | <sub>**15.5×**/3.9×</sub> | <sub>**40.1×**/10.0×</sub> | <sub>`2.28e‑14`/`1.05e‑05`</sub> |
| <sub>`Sommerfeld Q`</sub><br/><sub>`reflectarray_5x5`</sub> | <sub>2.640</sub> | <sub>2.640</sub> | <sub>**0.038**</sub> | <sub>—</sub> | <sub>**70.1×**</sub> | <sub>—</sub> | <sub>`1.22e‑16`</sub> |
| <sub>`matrix_free` GMRES</sub><br/><sub>`reflectarray_5x5`</sub> | <sub>—</sub> | <sub>2.195</sub> | <sub>**0.116**</sub> | <sub>—</sub> | <sub>**19.0×**&nbsp;(10T)</sub> | <sub>—</sub> | <sub>`4.49e‑15`</sub> |

### Windows 11 Desktop (32-Thread CPU [16T Auto] Python vs. Rust Native vs. RTX 4090 CUDA FP64)

| <sub>Workload</sub> | <sub>1T&nbsp;Py&nbsp;[s]</sub> | <sub>16T&nbsp;Py&nbsp;[s]</sub> | <sub>16T&nbsp;Rust&nbsp;[s]</sub> | <sub>4090&nbsp;[s]</sub> | <sub>Rust&nbsp;(1T/16T)</sub> | <sub>4090&nbsp;(1T/16T)</sub> | <sub>Rel.&nbsp;Err&nbsp;(Rust/CUDA)</sub> |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| <sub>`leo_ku_hex_aesa_19el`</sub><br/><sub>1,600&nbsp;RWG</sub> | <sub>5.727</sub> | <sub>2.167</sub> | <sub>**0.253**</sub> | <sub>**0.072**</sub> | <sub>**22.6×**/8.6×</sub> | <sub>**79.5×**/30.1×</sub> | <sub>`3.33e‑14`/`2.59e‑14`</sub> |
| <sub>`ka_sotm_array_tapered`</sub><br/><sub>2,657&nbsp;RWG</sub> | <sub>10.376</sub> | <sub>3.540</sub> | <sub>**0.529**</sub> | <sub>**0.128**</sub> | <sub>**19.6×**/6.7×</sub> | <sub>**81.1×**/27.7×</sub> | <sub>`2.11e‑14`/`4.04e‑14`</sub> |
| <sub>`spacecraft_leo_dra_37el`</sub><br/><sub>3,250&nbsp;RWG</sub> | <sub>16.003</sub> | <sub>5.712</sub> | <sub>**0.797**</sub> | <sub>**0.184**</sub> | <sub>**20.1×**/7.2×</sub> | <sub>**87.0×**/31.0×</sub> | <sub>`4.92e‑15`/`1.81e‑14`</sub> |
| <sub>`reflectarray_5x5`</sub><br/><sub>272&nbsp;wire</sub> | <sub>0.242</sub> | <sub>0.168</sub> | <sub>**0.110**</sub> | <sub>0.150</sub> | <sub>**2.2×**/1.5×</sub> | <sub>**1.6×**/1.1×</sub> | <sub>`3.36e‑15`/`5.73e‑15`</sub> |
| <sub>`1° 3D Far-Field`</sub><br/><sub>37‑el&nbsp;DRA,&nbsp;65k&nbsp;dirs</sub> | <sub>4.879</sub> | <sub>1.042</sub> | <sub>**0.226**</sub> | <sub>**0.073**</sub> | <sub>**21.6×**/4.6×</sub> | <sub>**66.8×**/14.3×</sub> | <sub>`2.06e‑15`/`3.02e‑14`</sub> |
| <sub>`11-pt RWG Sweep`</sub><br/><sub>2×2&nbsp;CP,&nbsp;1,200&nbsp;RWG</sub> | <sub>31.483</sub> | <sub>10.191</sub> | <sub>**1.538**</sub> | <sub>**0.356**</sub> | <sub>**20.5×**/6.6×</sub> | <sub>**88.4×**/28.6×</sub> | <sub>`4.41e‑14`/`1.08e‑13`</sub> |
| <sub>`Sommerfeld Q`</sub><br/><sub>`reflectarray_5x5`</sub> | <sub>5.598</sub> | <sub>5.598</sub> | <sub>**0.035**</sub> | <sub>—</sub> | <sub>**161.5×**</sub> | <sub>—</sub> | <sub>`1.25e‑16`</sub> |
| <sub>`matrix_free` GMRES</sub><br/><sub>`reflectarray_5x5`</sub> | <sub>—</sub> | <sub>5.705</sub> | <sub>**0.250**</sub> | <sub>—</sub> | <sub>**22.8×**&nbsp;(16T)</sub> | <sub>—</sub> | <sub>`4.77e‑15`</sub> |

> **Honest Scaling Discipline:** Reproducible via `uv run python scripts/bench_mac_desktop.py`. For small thin-wire models ($N < 300$), GPU launch overhead dominates and native Rust CPU (`galerkin_pws` + `emfieldbench_native`) beats both Metal (`16 ms` vs `34 ms`) and RTX 4090 (`110 ms` vs `150 ms`). On CPU-only hosts, Rust delivers **12×–23×** over 1T Python (**3.5×–8.6×** over multi-core Python) on 3D RWG surfaces and sweeps, **19×–23×** on `matrix_free`, and **70×–162×** on Sommerfeld `Q`. For large 3D RWG arrays, 1° far-field grids, and wideband sweeps, Apple Metal (**26×–48× vs. 1T**) and NVIDIA CUDA FP64 (**67×–88× vs. 1T**, `~1e-14` parity) remain fastest. Pure-Python CPU-only operation remains 100% supported.

---

## Engineering Capability Matrix

| Area | Classical Thin-Wire MoM | EMFieldBench (`v0.3.1`) |
| :--- | :--- | :--- |
| **Thin-Wire Formulation** | Pulse / point-matching | **PWS-3.0 Galerkin + exact cylindrical kernel & end-caps** |
| **3D Surfaces & Dielectrics** | Wire-grid / air-only approximations | **RWG-3D (25 templates + `.stl`/`.obj`), PMCHWT 3D Dielectric & 2.5D Multilayer/Dual-PCB MoM (22 RF materials)** |
| **Real Ground & Terrain** | Single reflection or deck-only Sommerfeld | **Fresnel + Sommerfeld + 10 ITU-R P.527 profiles** |
| **Parallel, H-Matrix & GPU** | Single-threaded CPU | **Rust Native CPU + 40k-Edge 3D H-Matrix + Apple Metal & NVIDIA CUDA FP64/Mixed-IR** |
| **Verification & Trust** | Manual mesh checks | **1-click `~1.4×` mesh convergence, pre/post Validity Audit pill & 9 SHA-256 measured hardware cards** |
| **Post-Processing & TDR** | Basic tabular exports | **TDR $Z(x)$, Morlet CWT, 3D waterfall, feedline/balun cascade, limit masks, tolerance MC, VNA `.s1p` overlay** |
| **Multi-Port & MIMO** | Single-feed or basic multi-source | **Full $N \times N$ $S$-matrix, `.sNp`, ECC, Diversity Gain, TARC, beam alignment & weights** |
| **Workflow & Automation** | Legacy desktop UI or text decks | **Cross-platform GUI + 35-command Headless CLI + Git revisions + AI Copilot & 26-tool MCP server** |

---

## Built-In Parametric Preset Library

EMFieldBench ships with **113 guarded built-in antenna & array presets across 11 engineering categories** (including **25 native 3D RWG / PMCHWT / 2.5D substrate templates**). Every preset rebuilds cleanly via CLI and is verified against model-hash parity:

* **Dielectric & PCB Substrates (14 `Trusted` presets — New in `v0.3.0`):** Single-layer Rogers RT/duroid 5880 (2.45 GHz), FR-4 (5.8 GHz), RO3003 mmWave (28 GHz), RO3010 GPS L1 (1.575 GHz), GOST FAF-4D X-Band (10 GHz), Alumina 3.5 GHz DRA (`pmchwt_rwg`), plus 8 multi-layer / Dual-PCB stackups (`2-Layer Embedded RO4003C+ABS Radome`, `3-Layer Stacked Dual-PCB 5.8 GHz`, `Ku-Band 12 GHz` & `Ka-Band 20 GHz` 2×2 RHCP Satcom SOTM PCB arrays, `L-Band 1.62 GHz Iridium Dual-PCB CP`, `FPV 5.8 GHz 2×2 Seq-Rot RHCP Array` & radome patch, and `UAV 915 MHz ELRS Dual-PCB CP`).
* **Phased, Airborne, Radar & Satcom Arrays (18 presets):** `LEO Ku-Band Hexagonal Patch AESA (19-El, RHCP)`, `Ka-Band SOTM Phased Array (20/30 GHz, Taylor Tapered)`, `Spacecraft LEO Multi-Beam DRA (37-El Hex)`, `X-Band Airborne Weather Radar Circular AESA (9.375 GHz)`, `Airborne Ku-Band Fuselage Satcom AESA`, `X-Band Circular Radar AESA (Monopulse Σ/Δ, Taylor −35 dB)`, `Adaptive Null-Steering Array`, `12 GHz Ku-Band LEO Satcom 4×4 Planar AESA`, `28 GHz 5G NR mmWave Hybrid Phased Subarray`, `77 GHz Automotive ADAS Linear Phased Array`, plus PESA 1D Linear, AESA 2D Planar, DBF Dual-Beam, Smart/Adaptive Null, Butler Matrix, Conformal 3D Circular Ring, Sparse/Thinned, and Phased Stacked Yagi (`2×4`).
* **Driven Arrays (9 presets):** `Dual-Pol Vivaldi Notch Array (Egg-Crate, 6–18 GHz)`, `Vivaldi Tapered Slot Array (4-El UWB)`, `Tightly Coupled Dipole Array (TCDA 6-El)`, `5.8 GHz WISP / Wi-Fi 4-El Sector`, `Curtain HR 4/2 Broadside`, `End-Fire Hansen-Woodyard`, `2-El Phased Vertical Array (40m Cardioid)`, `4-Square Vertical Array (20m)`, and `Collinear 4-El UHF`.
* **Microstrip & Patch (12 presets):** `Stacked Dual-Layer Ku/Ka Satcom Patch Subarray (4×4)`, `Spacecraft S-Band Isoflux TT&C`, `Spacecraft GNSS POD Choke-Ring Patch`, `Conformal Cylindrical UAV Patch Array (4-El)`, `2×2 Sequential-Rotation CP Patch Array`, `77 GHz Automotive Radar Series-Fed Patch Array (1×8)`, `1×4 Corporate-Fed Patch Array`, `1-to-2` & `1-to-4 Corporate Power Dividers`, `E-Shaped Wideband 5.8 GHz Patch`, `Truncated-Corner 915 MHz CP Patch`, and `2.45 GHz Finite-Ground Patch`.
* **Dipoles, Verticals, Loops, Yagis, Reflectors, Helical & Broadband (60 presets across 7 groups):** Dipoles (`13`, incl. `3U/6U CubeSat Deployable UHF Turnstile`, `144 MHz Solid Strip Dipole`, half-wave, fan, folded & OCFD Windom), Monopoles & Verticals (`8`, incl. ADS-B 1090 MHz, LoRa 868 MHz, J-Pole / Slim Jim, Franklin collinear), Loops (`8`, incl. FPV Cloverleaf & Skew-Planar Wheel), Yagi-Uda & Parasitic (`8`, incl. `ISS Crossed-Yagi RHCP`, Moxon, Cubical Quad, 3–10 el Yagis), Reflector & Aperture (`7`, incl. `Spacecraft X/Ka-Band Offset Dish + Horn`, `5×5 Planar Reflectarray`, 90° Corner Reflector, Parabolic Dishes, BiQuad), Helical & Spiral (`6`, incl. `Spacecraft S-Band QFH`, NOAA QFH, GPS L1 Helix, spirals), and Broadband & Traveling-Wave (`10`, incl. `2.45 GHz Solid Bowtie Plate`, LPDA, Discone, Biconical, Rhombic & V-Beams).

---

## Quickstart

### 1. Prebuilt Desktop & CLI Releases (macOS · Windows · Linux)

* **macOS (Homebrew — Apple Silicon & Intel):** installs both `/Applications/EMFieldBench.app` and the `emfieldbench` CLI on your `PATH`:
  ```bash
  brew install --cask --no-quarantine maximusgrebnev/tap/emfieldbench
  ```
* **Direct Downloads:** grab prebuilt `.dmg` (macOS `arm64` / `x86_64`), portable `.exe` / `.zip` (Windows x64), or `.AppImage` / `.tar.gz` (Linux `x86_64`) from **[GitHub Releases](https://github.com/maximusgrebnev/emfieldbench/releases/latest)**. See [First Launch & Unsigned Release Notes](#first-launch--unsigned-release-notes) below if macOS Gatekeeper or Windows SmartScreen prompts on first run.

### 2. From Source (`uv`)

```bash
# Headless core + dev tools (Python 3.12+, numpy/scipy/matplotlib, CPU-only)
uv sync --group dev

# Add desktop GUI (PySide6 + PyVista/VTK)
uv sync --group dev --extra gui

# Optional: add NVIDIA CUDA FP64 support on Windows / Linux and AI MCP extra
uv sync --group dev --extra gui --extra gpu --extra ai
```

### 3. Launch Desktop Workbench, Headless CLI, or MCP Server

```bash
# Launch interactive bilingual desktop workbench (--lang en|ru)
uv run emfieldbench gui

# Launch MCP server (stdio / streamable-http / sse) or install into external AI clients
uv run emfieldbench mcp
uv run emfieldbench mcp --status              # detect & install into 8 supported harnesses

# Build a preset, solve on CPU or GPU, run sweeps/S-params/TDR, and export reports headlessly
uv run emfieldbench presets build leo_ku_hex_aesa_19el array.emfb.json --force
uv run emfieldbench solve array.emfb.json --backend gpu_metal --json     # or gpu_dense / rwg_surface
uv run emfieldbench farfield array.emfb.json --out out/pattern
uv run emfieldbench sweep array.emfb.json --range 11.2e9 12.2e9 11 --out out/sweep.csv
uv run emfieldbench tdr dipole.emfb.json --range 5e6 35e6 121 --vf 0.66 --out out/tdr.csv
uv run emfieldbench s-params phased.emfb.json --mimo --out out/array.s4p
uv run emfieldbench report array.emfb.json --out report.pdf --figs figs
uv run emfieldbench hw-bench                                             # 9 SHA-256 hardware cards
uv run emfieldbench bench benchmarks/cards/*-v2.json                    # frozen accuracy gates

# Run the full regression suite
uv run pytest -q
```

---

## Documentation

Browse the complete **[Documentation Bundle Index](docs/README.md)**:

1. **[docs/USER_GUIDE.md](docs/USER_GUIDE.md)** — step-by-step practical guide covering your first 60-second solve, wires, 3D surfaces, CAD `.stl`/`.obj` import, multilayer 2.5D PCB stackups, verification/trust audit, sweeps/TDR/MIMO, and AI Copilot & MCP setup.
2. **[PLAN.md](PLAN.md)** & **[ROADMAP.md](ROADMAP.md)** — master engineering plan, living roadmap (shipped `v0.3.0` **40k-edge H-Matrix**, **1-click mesh convergence & hardware benchmarks**, and **native PMCHWT / 2.5D multilayer PCB MoM**, plus upcoming external **Palace FEM / openEMS FDTD** adapters, **PCB / enclosure / chip-routing** EDA integrations, and **first-party native Rust/Metal/CUDA 3D FEM & FDTD** engines), and **[v0.2.0 Agent Plan](docs/plans/v0.2.0/README.md)**.
3. **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** & **[docs/MODULES_REFERENCE.md](docs/MODULES_REFERENCE.md)** — layered architecture and complete module catalog.
4. **[docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md)**, **[docs/AI_MCP.md](docs/AI_MCP.md)** & **[docs/BATCH_AND_PRODUCTION.md](docs/BATCH_AND_PRODUCTION.md)** — all 35 CLI subcommands, built-in AI Copilot & 26-tool MCP server (`emfieldbench mcp`), headless batch pipelines, CUDA runs, and CI gates.
5. **[docs/FILE_FORMATS.md](docs/FILE_FORMATS.md)** — native `.emfb.json`, clean-room `.maa` interop, Excel/CSV wire tables, Touchstone `.s1p`/`.sNp`, and PDF reports.
6. **[docs/NUMERICAL_CONVENTIONS.md](docs/NUMERICAL_CONVENTIONS.md)**, **[docs/HARDWARE_BENCHMARKS.md](docs/HARDWARE_BENCHMARKS.md)**, **[docs/M1_VALIDATION.md](docs/M1_VALIDATION.md)**, **[docs/VERIFICATION.md](docs/VERIFICATION.md)** & **[docs/VALIDATED_MODELS.md](docs/VALIDATED_MODELS.md)** — physics conventions, 9 SHA-256 measured hardware cards, 6-layer verification pyramid, and operating envelopes.
7. **[docs/SOLVER_SELECTION.md](docs/SOLVER_SELECTION.md)**, **[docs/HIERARCHICAL.md](docs/HIERARCHICAL.md)** & **[docs/GPU_BASELINE.md](docs/GPU_BASELINE.md)** — complexity bake-off, 40k-edge 3D RWG H-Matrix, Apple M5 Metal & RTX 4090 CUDA FP64 measured benchmarks, and portable CUDA builds.
8. **[docs/RELEASE.md](docs/RELEASE.md)**, **[docs/DEPENDENCIES.md](docs/DEPENDENCIES.md)**, **[SECURITY.md](SECURITY.md)** & **[CODE_SIGNING_POLICY.md](CODE_SIGNING_POLICY.md)** — release gates, licenses, and offline privacy policy.

---

## Architecture & Verification Discipline

1. **Strict Headless Core / Optional GUI Boundary:** All physics, MoM kernels, multi-core/GPU engines, field integrals, TDR, and S-parameter routines depend solely on `numpy`, `scipy`, and `matplotlib`. `PySide6` and `PyVista/VTK` live strictly in `src/emfieldbench/ui/`.
2. **Honest Refusals Over Silent Approximations:** Ill-posed geometries, thin-wire violations, non-passive loads, missing CUDA stacks, or unsupported ground contacts raise named errors with physical diagnostics rather than silently altering the model.
3. **6-Layer Verification Pyramid:** Every solver and post-processor is gated by analytical oracles, mesh convergence asymptotics, power-balance & reciprocity invariants, `nec2c` cross-validation, CLI ↔ GUI parity tests, and negative physics tamper gates. See [docs/VERIFICATION.md](docs/VERIFICATION.md) and [docs/VALIDATED_MODELS.md](docs/VALIDATED_MODELS.md).

---

## Desktop Packaging & Local Builds

### macOS Application Bundle (`.app` / `.dmg` — Apple Silicon & Intel)

Install directly via Homebrew (installs both `/Applications/EMFieldBench.app` and the `emfieldbench` CLI):

```bash
brew install --cask --no-quarantine maximusgrebnev/tap/emfieldbench
```

To upgrade later: `brew upgrade --cask --no-quarantine maximusgrebnev/tap/emfieldbench`.

Or build native macOS `.app` bundles and compressed drag-to-Applications `.dmg` installers directly on macOS (`arm64`, Intel `x86_64` natively or via Rosetta 2, or `both`):

```bash
./packaging/build_macos_dmg.sh --arch both
```

Outputs `dist/release/EMFieldBench-v0.3.1-macos-arm64.dmg` and `dist/release/EMFieldBench-v0.3.1-macos-x86_64.dmg`. Inside a macOS `.app` bundle, settings, custom presets, and AI workspace data persist in `~/.emfieldbench/` and `~/Library/Application Support/emfieldbench/` across upgrades without modifying the `.app` bundle. Automated CI builds for both architectures run via [.github/workflows/build-macos.yml](.github/workflows/build-macos.yml).

### Windows Portable (`.exe` / `.zip` — x64, Optional CUDA)

EMFieldBench supports zero-install portable packaging for Windows 10/11 (x64):

- **Portable storage:** Frozen builds automatically store `settings.json`, custom presets, and caches inside `EMFieldBench_Data\` right beside `EMFieldBench.exe` (falling back to `%LOCALAPPDATA%\EMFieldBench` on read-only media) — no installer and no registry writes.
- **Build locally on Windows:** double-click [packaging/build_windows_portable.bat](packaging/build_windows_portable.bat) or run:
  ```powershell
  .\packaging\build_windows_portable.ps1 -Mode both
  ```
  Outputs both a single-file portable executable (`dist\release\EMFieldBench-Portable-v0.3.1-win64.exe`) and a fast-launch portable archive (`dist\release\EMFieldBench-Portable-v0.3.1-win64.zip`) with `SHA256SUMS-windows.txt` (pass `-HostCuda` or `-BundleCuda` to include NVIDIA CUDA FP64 support).
- **Automated Cloud Build:** [.github/workflows/build-windows-portable.yml](.github/workflows/build-windows-portable.yml) builds and smoke-tests native Windows x64 binaries on `windows-latest`.

### Linux (`.AppImage` & Portable `.tar.gz`)

EMFieldBench supports native Linux packaging (Ubuntu/Debian/Fedora/Arch, X11 & Wayland):

- **Build locally on Linux:**
  ```bash
  ./packaging/build_linux.sh --mode both
  ```
  Outputs a fast-launch portable archive (`dist/release/EMFieldBench-v0.3.1-linux-<arch>.tar.gz`) and a self-contained `dist/release/EMFieldBench-v0.3.1-linux-<arch>.AppImage` with `SHA256SUMS-linux.txt`.
- **Desktop launcher & file associations:** Extract the tarball and run `./install_desktop_entry.sh` (no `sudo` needed) to register the application icon, launcher, and `.emfb.json` / `.maa` MIME associations under `~/.local/share/`.
- **Data persistence:** Extracted portable tarballs store user data inside `EMFieldBench_Data/` beside the binary; `.AppImage` builds persist settings and caches under `~/.emfieldbench/` across upgrades.
- **Automated Cloud Build:** [.github/workflows/build-linux.yml](.github/workflows/build-linux.yml) builds and smoke-tests Linux x86_64 `.AppImage` and `.tar.gz` artifacts on `ubuntu-24.04`.

---

## First Launch & Unsigned Release Notes

Prebuilt desktop releases are currently **unsigned / ad-hoc signed** (not yet Apple-notarized or Windows Authenticode-signed). Before launching a downloaded binary, verify its integrity against the release checksum files (`SHA256SUMS`, `SHA256SUMS-windows.txt`, `SHA256SUMS-linux.txt`) on the **[GitHub Release](https://github.com/maximusgrebnev/emfieldbench/releases/latest)**:

- **macOS Gatekeeper:** macOS `.dmg` builds are ad-hoc signed. Installing with Homebrew `--no-quarantine` avoids the first-launch quarantine block. If installing manually from a `.dmg`, drag `EMFieldBench.app` to `/Applications` and, if macOS reports the app cannot be opened or is damaged, clear the download quarantine attribute:
  ```bash
  xattr -cr /Applications/EMFieldBench.app
  ```
- **Windows Defender SmartScreen:** Until Authenticode signing is active, Windows may display *"Windows protected your PC"* / *"Unknown publisher"* on newly downloaded releases. Verify the SHA-256 checksum against `SHA256SUMS-windows.txt`, then click **More info → Run anyway**.
- **Linux `.AppImage`:** Verify against `SHA256SUMS-linux.txt`, mark executable, and run:
  ```bash
  chmod +x EMFieldBench-v0.3.1-linux-x86_64.AppImage
  ./EMFieldBench-v0.3.1-linux-x86_64.AppImage
  ```

## Code Signing Policy & Privacy

EMFieldBench runs **100% locally and offline** with zero telemetry or background network calls. See [CODE_SIGNING_POLICY.md](CODE_SIGNING_POLICY.md) and [SECURITY.md](SECURITY.md) for build provenance, checksum verification, team roles, privacy guarantees, and vulnerability reporting.

---

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for full third-party attribution and algorithm literature references. All file-format parsers are clean-room implementations; no proprietary third-party code, binaries, or antenna-library assets are used or distributed.
