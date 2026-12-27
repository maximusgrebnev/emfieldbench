<p align="center">
  <img src="src/emfieldbench/ui/assets/emfieldbench_icon.png" alt="EMFieldBench" width="112" />
</p>

<h1 align="center">EMFieldBench</h1>

<p align="center">
  <strong>Full-Wave Wire &amp; 3D Surface Electromagnetic Workbench</strong><br/>
  PWS-3.0 · RWG-3D · Rust Native Kernels · Multi-Core CPU · Apple Metal &amp; NVIDIA CUDA FP64 · TDR · Multi-Port MIMO · NanoVNA Overlay · In-File Revisions · AI Copilot &amp; MCP
</p>

<p align="center">
  <a href="https://github.com/maximusgrebnev/emfieldbench/releases/latest"><strong>Downloads (v0.2.0)</strong></a> &nbsp;·&nbsp;
  <a href="CHANGELOG.md"><strong>Changelog</strong></a> &nbsp;·&nbsp;
  <a href="ROADMAP.md"><strong>Roadmap</strong></a> &nbsp;·&nbsp;
  <a href="docs/AI_MCP.md"><strong>AI Copilot &amp; MCP</strong></a> &nbsp;·&nbsp;
  <a href="LICENSE"><strong>Apache-2.0</strong></a>
</p>

<p align="center">
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/version-0.2.0-111113.svg" alt="Version 0.2.0" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-3776ab.svg" alt="Python 3.12+" /></a>
  <a href="#measured-benchmarks"><img src="https://img.shields.io/badge/compute-Rust%20%7C%20Apple%20Metal%20%7C%20CUDA%20FP64-76b900.svg" alt="Compute Backends" /></a>
  <a href="#architecture--verification-discipline"><img src="https://img.shields.io/badge/interface-PySide6%20%2B%20VTK%20%7C%20Headless%20CLI%20%2B%20MCP-555555.svg" alt="Interface" /></a>
</p>

**EMFieldBench** is an open-source, self-verifying Method-of-Moments (MoM) electromagnetic and antenna engineering workbench — a modern, cross-platform replacement for the functionality of [MMANA-GAL PRO](http://gal-ana.de/promm/) built on the engineering contract of [FilterBench](https://github.com/maximusgrebnev/filterbench). It combines exact thin-wire formulations (**PWS-3.0**) and full-wave 3D solid metallic surface solvers (**RWG-3D**) with multi-core CPU parallelization and full-GPU acceleration (**Apple Silicon Metal** & **NVIDIA CUDA FP64**), Time-Domain Reflectometry (**TDR**), multi-port **S-parameters & MIMO**, feedline/balun cascades, pass/fail limit masks, dynamic parameter scrubbing, and in-file Git-like revision trees — all behind a strict **Headless Core + Identical CLI / Bilingual (EN/RU) Desktop GUI** architecture.

---

## Key Capabilities

* **Hybrid Full-Wave MoM Solvers:**
  * **Thin Wires (`galerkin_pws`, `AFB-EFIE-PWS-3.0`):** Piecewise-sinusoidal Galerkin basis functions with exact elliptic-integral cylindrical surface kernels, flat metallic end-cap physics, Kelvin/Bessel skin-effect conductor losses, and exact KCL at arbitrary multi-wire junctions.
  * **3D Solid Metallic Surfaces (`rwg_surface`, `AFB-EFIE-RWG-3D-1.0`):** Rao–Wilton–Glisson triangular-patch EFIE with exact Wilton (1984) `1/R` singularity extraction across **20 parametric solid 3D templates** (patches, stacked apertures, hexagonal AESAs, Taylor-tapered Ka-band SOTM arrays, 37-element DRA, Vivaldi TSAs & egg-crate UWB arrays, 77 GHz series-fed radar arrays, airborne conformal cylindrical & adaptive nulling arrays, GNSS choke-rings, corner reflectors, and parabolic dishes), plus CAD `.stl`/`.obj` import & custom arbitrary-ring AESA core (`AFB-11`), interactive 3D Surface Editor (layer visibility, explode slider, 3D surface current animation), and a hardware-aware configurable RWG dense edge cap (`6,000–32,000`, default `8,500`).
  * **Real-Ground Physics:** PEC image ground, Fresnel reflection half-space, Sommerfeld composed ground (`NEC-2 gn-2` semantics), and **10 ITU-R P.527 terrain profiles** (Average, Sea, Fresh Water, Farmland, Forest, Suburban, City, Rocky, Desert, Ice).
  * **Independent Cross-Check & Experimental Solvers:** External user-installed `nec2c` subprocess adapter, fast linear-rooftop `galerkin_dense`, and experimental `hmat` (`~O(N log N)` ACA) & `matrix_free` (`O(N)` RAM GMRES).
* **Multi-Core CPU, Rust Native Kernels & Full-GPU Acceleration:**
  * **Rust Native CPU Kernels (`AFB-12`, `native/emfieldbench_native/`):** Zero-dependency `std` Rust `cdylib` loaded via zero-copy `ctypes` (`core/native_rust.py`, automatic pure-Python NumPy fallback, `EMFB_NATIVE_RUST=0` toggle) delivering FP64 parity `< 1e-12` across 3D RWG assembly (**11.9×–18.8× vs 1T / 3.4×–5.2× vs 10T**), PWS thin wires (**4.4×–5.6× vs 1T**), Sommerfeld real-ground `Q` assembly (**66×–69×**), `hmat` (**6.3×**) / `matrix_free` (**18.6×**), fused 3D far-field & 288k-dir radiation power, and 3D `RwgHierarchicalOperator`.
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
  * **REW-Grade Interactive Charts & 3D Waterfall (`AFB-08`):** 2-row interactive legend strip with crosshair readouts, amateur/ISM band ribbon, collapsible lumped-load sparkline cards, and GPU/multi-core PyVista/VTK 3D Pattern Waterfall (surface or solid 3D body fill).
  * **NanoVNA `.s1p` Live Overlay & Vector Beam Alignment (`AFB-09`):** Touchstone 1.0 `.s1p` import & renormalization, live Sweep/Smith measurement overlays, trace math (`|ΔZ|`, `ΔSWR`), and multi-port vector phasing.
  * **Built-In AI Copilot & Local MCP Server (`AFB-10`):** OpenCode-compatible sidebar AI Copilot (default **Right** sidebar; **Left** = Context Help) with **16 `/` slash commands**, live context usage ring & 80% auto-compaction, per-thread artifact folders, granular file/network permissions, plus local stdio **`emfieldbench mcp`** exposing **19 unified EM tools**, **3 live RF methodology guide resources**, and **7 workflow prompts** ([docs/AI_MCP.md](docs/AI_MCP.md)).
* **Desktop Workbench & Strict CLI Parity:**
  * Hybrid 2D/3D wire editor & layered 3D surface editor (explode + animation), interactive circuit schematic, 9-column lumped-loads table, Compare Solvers dialog with literature targets, detachable/full-screen 3D viewport, Left Context Help (`Shift+F1`), Right AI Copilot, bilingual (EN/RU) UI & 6-tab Docs (`F1`), and **30 CLI subcommands** mirroring every GUI action verbatim in the `Logs` tab.

---

## Measured Benchmarks

All benchmarks measure **end-to-end wall time** (discretization, matrix assembly, linear solve, and field evaluation) against verified double-precision (`FP64`) reference solutions. Full methodology and hardware notes: [docs/GPU_BASELINE.md](docs/GPU_BASELINE.md).

### Apple M5 (10-Core CPU Python vs. Rust Native vs. Metal Full-GPU — End-to-End)

| Workload | 1T Python | 10T Python | 10T Rust (`AFB-12`) | Metal Full-GPU | Rust vs 1T / 10T | Metal vs 1T / 10T | Rust / Metal Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `leo_ku_hex_aesa_19el` ($M = 1{,}600$ RWG) | 2.708 s | 0.692 s | **0.177 s** | **0.075 s** | **15.3× / 3.9×** | **36.3× / 9.3×** | `3.09e-14` / `6.16e-06` |
| `ka_sotm_array_tapered` ($M = 2{,}657$ RWG) | 4.845 s | 1.377 s | **0.391 s** | **0.183 s** | **12.4× / 3.5×** | **26.4× / 7.5×** | `4.76e-15` / `1.17e-06` |
| `spacecraft_leo_dra_37el` ($M = 3{,}250$ RWG) | 7.612 s | 2.189 s | **0.625 s** | **0.274 s** | **12.2× / 3.5×** | **27.8× / 8.0×** | `1.26e-14` / `8.23e-06` |
| `reflectarray_5x5` ($N = 272$ wire) | 0.087 s | 0.043 s | **0.016 s** | 0.034 s | **5.4× / 2.6×** | **2.6× / 1.3×** | `5.78e-15` / `7.49e-08` |
| `1° 3D Far-Field` (37-el DRA, 65k dirs) | 1.558 s | 0.384 s | **0.175 s** | **0.032 s** | **8.9× / 2.2×** | **48.0× / 11.8×** | `2.80e-15` / `8.07e-06` |
| `11-pt RWG Sweep` (2×2 CP Array, $M = 1{,}200$) | 15.380 s | 3.826 s | **0.991 s** | **0.383 s** | **15.5× / 3.9×** | **40.1× / 10.0×** | `2.28e-14` / `1.05e-05` |
| `Sommerfeld Q` (`reflectarray_5x5`, $N = 272$) | 2.640 s | 2.640 s | **0.038 s** | — | **70.1×** | — | `1.22e-16` |
| `matrix_free` GMRES (`reflectarray_5x5`) | — | 2.195 s | **0.116 s** | — | **19.0×** (vs 10T) | — | `4.49e-15` |

### Windows 11 Desktop (32-Thread CPU [16T Auto] Python vs. Rust Native vs. RTX 4090 CUDA FP64)

| Workload | 1T Python | 16T Python | 16T Rust (`AFB-12`) | RTX 4090 FP64 | Rust vs 1T / 16T | RTX 4090 vs 1T / 16T | Rust / CUDA Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `leo_ku_hex_aesa_19el` ($M = 1{,}600$ RWG) | 5.727 s | 2.167 s | **0.253 s** | **0.072 s** | **22.6× / 8.6×** | **79.5× / 30.1×** | `3.33e-14` / `2.59e-14` |
| `ka_sotm_array_tapered` ($M = 2{,}657$ RWG) | 10.376 s | 3.540 s | **0.529 s** | **0.128 s** | **19.6× / 6.7×** | **81.1× / 27.7×** | `2.11e-14` / `4.04e-14` |
| `spacecraft_leo_dra_37el` ($M = 3{,}250$ RWG) | 16.003 s | 5.712 s | **0.797 s** | **0.184 s** | **20.1× / 7.2×** | **87.0× / 31.0×** | `4.92e-15` / `1.81e-14` |
| `reflectarray_5x5` ($N = 272$ wire) | 0.242 s | 0.168 s | **0.110 s** | 0.150 s | **2.2× / 1.5×** | **1.6× / 1.1×** | `3.36e-15` / `5.73e-15` |
| `1° 3D Far-Field` (37-el DRA, 65k dirs) | 4.879 s | 1.042 s | **0.226 s** | **0.073 s** | **21.6× / 4.6×** | **66.8× / 14.3×** | `2.06e-15` / `3.02e-14` |
| `11-pt RWG Sweep` (2×2 CP Array, $M = 1{,}200$) | 31.483 s | 10.191 s | **1.538 s** | **0.356 s** | **20.5× / 6.6×** | **88.4× / 28.6×** | `4.41e-14` / `1.08e-13` |
| `Sommerfeld Q` (`reflectarray_5x5`, $N = 272$) | 5.598 s | 5.598 s | **0.035 s** | — | **161.5×** | — | `1.25e-16` |
| `matrix_free` GMRES (`reflectarray_5x5`) | — | 5.705 s | **0.250 s** | — | **22.8×** (vs 16T) | — | `4.77e-15` |

> **Honest Scaling Discipline:** Reproducible via `uv run python scripts/bench_mac_desktop.py`. For small thin-wire models ($N < 300$), GPU launch overhead dominates and native Rust CPU (`galerkin_pws` + `emfieldbench_native`) beats both Metal (`16 ms` vs `34 ms`) and RTX 4090 (`110 ms` vs `150 ms`). On CPU-only hosts, Rust delivers **12×–23×** over 1T Python (**3.5×–8.6×** over multi-core Python) on 3D RWG surfaces and sweeps, **19×–23×** on `matrix_free`, and **70×–162×** on Sommerfeld `Q`. For large 3D RWG arrays, 1° far-field grids, and wideband sweeps, Apple Metal (**26×–48× vs. 1T**) and NVIDIA CUDA FP64 (**67×–88× vs. 1T**, `~1e-14` parity) remain fastest. Pure-Python CPU-only operation remains 100% supported.

---

## Comparison with Classic Wire Solvers

| Feature | MMANA-GAL | 4nec2 / NEC-2 | EMFieldBench (`v0.2.0`) |
| :--- | :--- | :--- | :--- |
| **Thin-Wire Formulation** | MININEC-3 | Point-matching NEC-2 | **PWS-3.0 Galerkin + exact cylindrical kernel & end-caps** |
| **3D Solid Metallic Surfaces** | Wire grids only | Wire grids only | **Native RWG-3D triangular surface MoM (20 templates + CAD `.stl`/`.obj` import)** |
| **Real Ground & Terrain** | Fresnel reflection only | Sommerfeld / Norton | **Fresnel + Sommerfeld + 10 ITU-R P.527 profiles** |
| **Parallel & GPU Compute** | Single-threaded CPU | Single-threaded CPU | **Multi-core CPU + Apple Metal & NVIDIA CUDA FP64** |
| **Post-Processing & TDR** | Manual CSV export | Limited | **TDR $Z(x)$, Morlet CWT, 3D waterfall, feedline/balun cascade, limit masks, tolerance MC, NanoVNA `.s1p` overlay** |
| **Multi-Port & MIMO** | Single-feed focus | Basic multi-source | **Full $N \times N$ $S$-matrix, `.sNp`, ECC, Diversity Gain, TARC, beam alignment & weights** |
| **Workflow & Automation** | Win32 GUI only | Text cards + Win32 GUI | **Cross-platform GUI + 30-command Headless CLI + Git revisions + AI Copilot & MCP server** |

---

## Built-In Parametric Preset Library

EMFieldBench ships with **96 guarded built-in antenna & array presets across 10 engineering categories** (including **20 native 3D RWG solid-surface templates**). Every preset rebuilds cleanly via CLI and is verified against model-hash parity:

* **Phased, Airborne, Radar & Satcom Arrays:** `LEO Ku-Band Hexagonal Patch AESA (19-El, RHCP)`, `Stacked Dual-Layer Ku/Ka Satcom Patch Subarray (4×4)`, `Ka-Band SOTM Phased Array (Taylor -28 dB)`, `Spacecraft LEO Multi-Beam DRA (37-El)`, `Airborne X-Band Fire-Control Fighter AESA (Circular Taylor)`, `Maritime S-Band Planar AESA`, `UAV Conformal Cylindrical Fuselage Patch Array`, `UWB Dual-Pol Vivaldi Egg-Crate AESA`, `Adaptive Nulling AESA`, `Spacecraft S-Band Isoflux TT&C`, `GNSS L1/L2 Choke-Ring POD`, `3U CubeSat Deployable Turnstile`, PESA/AESA/DBF/Hybrid 5G mmWave/Butler/Conformal Ring/TCDA/Reflectarray.
* **Driven Arrays:** `2-El Phased Vertical Array (40m Cardioid)`, `4-Square Vertical Array (20m)`, `Collinear 4-El UHF`, `Vivaldi Tapered Slot Array (4-El UWB)`, Curtain HR 4/2, End-Fire Hansen-Woodyard, Phased Stacked Yagi, Crossed-Yagi RHCP.
* **Microstrip & Patch:** `Wi-Fi 2.45 GHz Patch`, `E-Shaped Wideband 5.8 GHz Patch`, `Truncated-Corner 915 MHz CP Patch`, `2×2 Sequential-Rotation CP Patch Array`, `77 GHz Automotive Radar Series-Fed Patch Array (1×8)`, Bowtie & Strip dipoles.
* **Dipoles, Verticals, Loops, Yagis, Reflectors, Helical & Broadband:** Half-wave & fan dipoles, OCFD Windom, ground-plane & elevated verticals, J-Pole / Slim Jim, Moxon, Cubical Quad, BiQuad, 3–10 el Yagis, 90° Corner Reflector, Parabolic & Offset Dishes, NOAA QFH, GPS L1 Helix, LPDA, FPV Cloverleaf / Skew-Planar Wheel, ADS-B 1090 MHz, LoRa 868 MHz.

---

## Quickstart

### 1. Installation (`uv`)

```bash
# Headless core + dev tools (Python 3.12+, numpy/scipy/matplotlib, CPU-only)
uv sync --group dev

# Add desktop GUI (PySide6 + PyVista/VTK)
uv sync --group dev --extra gui

# Optional: add NVIDIA CUDA FP64 support on Windows / Linux and AI MCP extra
uv sync --group dev --extra gui --extra gpu --extra ai
```

### 2. Launch Desktop Workbench, Headless CLI, or MCP Server

```bash
# Launch interactive bilingual desktop workbench (--lang en|ru)
uv run emfieldbench gui

# Launch local stdio MCP server for OpenCode / Cursor / Claude Desktop
uv run emfieldbench mcp

# Build a preset, solve on CPU or GPU, run sweeps/S-params/TDR, and export reports headlessly
uv run emfieldbench presets build leo_ku_hex_aesa_19el array.emfb.json --force
uv run emfieldbench solve array.emfb.json --backend gpu_metal --json     # or gpu_dense / rwg_surface
uv run emfieldbench farfield array.emfb.json --out out/pattern
uv run emfieldbench sweep array.emfb.json --range 11.2e9 12.2e9 11 --out out/sweep.csv
uv run emfieldbench tdr dipole.emfb.json --range 5e6 35e6 121 --vf 0.66 --out out/tdr.csv
uv run emfieldbench s-params phased.emfb.json --mimo --out out/array.s4p
uv run emfieldbench report array.emfb.json --out report.pdf --figs figs
uv run emfieldbench bench benchmarks/cards/*-v2.json                    # frozen accuracy gates

# Run the regression suite (948 tests across 78 suites)
uv run pytest -q
```

---

## Documentation

Browse the complete **[Documentation Bundle Index](docs/README.md)**:

1. **[PLAN.md](PLAN.md)** & **[ROADMAP.md](ROADMAP.md)** — master engineering plan, living roadmap, **[v0.2.0 Agent Plan](docs/plans/v0.2.0/README.md)**, and interactive **[Progress Dashboard](docs/PROGRESS_DASHBOARD.html)**.
2. **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** & **[docs/MODULES_REFERENCE.md](docs/MODULES_REFERENCE.md)** — layered architecture and complete module catalog.
3. **[docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md)**, **[docs/AI_MCP.md](docs/AI_MCP.md)** & **[docs/BATCH_AND_PRODUCTION.md](docs/BATCH_AND_PRODUCTION.md)** — all 30 CLI subcommands, built-in AI Copilot & MCP server (`emfieldbench mcp`), headless batch pipelines, CUDA runs, and CI gates.
4. **[docs/FILE_FORMATS.md](docs/FILE_FORMATS.md)** — native `.emfb.json`, clean-room `.maa` interop, Excel/CSV wire tables, Touchstone `.s1p`/`.sNp`, and PDF reports.
5. **[docs/NUMERICAL_CONVENTIONS.md](docs/NUMERICAL_CONVENTIONS.md)**, **[docs/M1_VALIDATION.md](docs/M1_VALIDATION.md)**, **[docs/VERIFICATION.md](docs/VERIFICATION.md)** & **[docs/VALIDATED_MODELS.md](docs/VALIDATED_MODELS.md)** — physics conventions, 6-layer verification pyramid, and operating envelopes.
6. **[docs/SOLVER_SELECTION.md](docs/SOLVER_SELECTION.md)** & **[docs/GPU_BASELINE.md](docs/GPU_BASELINE.md)** — complexity bake-off, Apple M5 Metal & RTX 4090 CUDA FP64 measured benchmarks, and portable CUDA builds.
7. **[docs/RELEASE.md](docs/RELEASE.md)**, **[docs/DEPENDENCIES.md](docs/DEPENDENCIES.md)**, **[SECURITY.md](SECURITY.md)** & **[CODE_SIGNING_POLICY.md](CODE_SIGNING_POLICY.md)** — release gates, licenses, and offline privacy policy.

---

## Architecture & Verification Discipline

1. **Strict Headless Core / Optional GUI Boundary:** All physics, MoM kernels, multi-core/GPU engines, field integrals, TDR, and S-parameter routines depend solely on `numpy`, `scipy`, and `matplotlib`. `PySide6` and `PyVista/VTK` live strictly in `src/emfieldbench/ui/`.
2. **Honest Refusals Over Silent Approximations:** Ill-posed geometries, thin-wire violations, non-passive loads, missing CUDA stacks, or unsupported ground contacts raise named errors with physical diagnostics rather than silently altering the model.
3. **6-Layer Verification Pyramid:** Every solver and post-processor is gated by analytical oracles, mesh convergence asymptotics, power-balance & reciprocity invariants, `nec2c` cross-validation, CLI ↔ GUI parity tests, and negative physics tamper gates. See [docs/VERIFICATION.md](docs/VERIFICATION.md) and [docs/VALIDATED_MODELS.md](docs/VALIDATED_MODELS.md).

---

## End-to-End RF Engineering Ecosystem

EMFieldBench is designed as the electromagnetic and antenna counterpart to **[FilterBench](https://github.com/maximusgrebnev/filterbench)** (open-source analog, RF, and digital filter synthesis & analysis workbench — read-only sibling reference):

* **FilterBench:** Circuit-level filter synthesis, LC/active/RF topologies, S-parameter cascades, and component tolerance Monte Carlo.
* **EMFieldBench:** Full-wave wire & 3D surface antenna modeling, matching networks, feedlines, TDR, MIMO, and 3D radiation patterns.

Together, both workbenches share a unified architecture, CLI ↔ GUI parity doctrine, bilingual (EN/RU) interface, and rigorous verification standards.

---

## License

Apache-2.0, with attribution notices for modules adapted from FilterBench (Apache-2.0) and references to public-domain MININEC / NEC-2 algorithm literature. No MMANA-GAL code, binaries, or model-library files are used or distributed.
