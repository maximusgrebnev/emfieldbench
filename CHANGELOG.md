# Changelog

Format: milestone-level entries (commit-level detail lives in `git log`;
benchmark-card and numerical-conventions changes are governed by the
immutability rules in PLAN/AGENTS and not rewritten here).

## [0.3.1] — 2027-01-01

- **One-Click DeepSeek Harness & ZCode (Z.ai) MCP Installers (8 Clients Total):**
  - Extended `ai/mcp_install.py`, `cli.py`, `mcp_server.py`, and Settings UI (`ui/settings_dialog.py`) with detection, one-click install, and clean removal for **DeepSeek Harness** (`~/.dsh/profiles/desktop/cordis.patch.yml` surgical stdlib YAML patcher) and **ZCode (Z.ai)** (`~/.zcode/cli/config.json` nested `mcp.servers` schema), bringing supported harnesses to **8** (`opencode`, `claude_code`, `claude_desktop`, `codex`, `antigravity`, `cursor`, `deepseek_harness`, `zcode`).
- **Practical User Guide, Complete `v0.3.0` Docs Audit & Bilingual In-App Help Overhaul:**
  - Added [docs/USER_GUIDE.md](docs/USER_GUIDE.md) covering the 60-second quickstart, 113 presets, wires & Hybrid CAD editor, 3D surfaces & `.stl`/`.obj` import, multilayer 2.5D PCB stackups, 3-step Engineering Trust checklist, sweeps/TDR/MIMO/VNA overlay, and AI Copilot & MCP setup.
  - Upgraded bilingual **Context Help** (`ui/context_help.py`, 23 topics incl. `substrate`, `trust`, `multiport`, `ai_copilot` + practical How-to steps) and 6-tab **Documentation (`F1`)** (`ui/docs_dialog.py` EN & RU), fixed dead widget hooks (`btn_compare_solvers`, `sweep_btn`) & right-tab `Multi-Port / MIMO` routing in `ui/main_window.py`, and audited/synced all 23 documentation files across `README.md`, `ROADMAP.md`, `AGENTS.md`, and `docs/*.md` (143 verified internal links).
- **UI Alignment Polish & Fresh `v0.3.0` README Visuals:**
  - Added explicit `QTabWidget::tab-bar { alignment: left; }` in `ui/theme.py` and `setFormAlignment(AlignLeft | AlignTop)` on surface parameter forms (`ui/main_window.py`, `ui/wire_editor.py`, `ui/element_dialog.py`) so tabs and Geometry parameters never center under macOS Qt styles.
  - Re-captured all 4 GitHub README screenshots under `Fusion` with left-aligned tab bars and `v0.3.0` Trust/solve-time banners, and added [docs/images/multilayer_stackup_25d.png](docs/images/multilayer_stackup_25d.png) showcasing the 3-layer Dual-PCB 2.5D MoM stackup.

## [0.3.0] — 2027-01-01

- **AFB-15 — Native Dielectric & Multilayer/Dual-PCB 2.5D Substrate MoM (`pmchwt_rwg` & `multilayer_25d_mom`):**
  - **Track A (`pmchwt_rwg`, `AFB-PMCHWT-RWG-3D-1.0`):** Added full-wave homogeneous 3D dielectric PMCHWT-RWG MoM (`formulation/pmchwt.py`, `solver/pmchwt_rwg/`) with coupled `(J_s, M_s)` surface currents, exact Wilton `1/R`, Graglia `∇(1/R)`, and cubic Duffy edge-clustered quadrature, closed-form analytical Mie (1908) series oracle (`emfieldbench mie-rcs`, MCP `em_mie_rcs`), coupled PEC-probe dielectric resonator antenna (`dielectric_dra` template + `alumina_dra_3500` preset), and `hw-007-mie-dielectric-sphere-ref` PASS (`-29.99` vs `-30.11 dBsm` monostatic, `-15.80` vs `-15.89 dBsm` forward).
  - **Track B (`multilayer_25d_mom`, `AFB-MPIE-25D-SUBSTRATE-1.0`):** Added full-wave 2.5D grounded multilayer planar substrate MPIE (`formulation/substrate_25d.py`, `solver/multilayer_25d_mom/`) supporting arbitrary $L$-layer stackups and multi-elevation embedded/stacked conductors (Michalski–Zheng Formulation C `with_conductor_elevations`, bounded Fresnel `_tl_cascade`, 1st-quadrant deformed Sommerfeld contour avoiding $\text{TM}_0/\text{TE}_1$ poles, quasi-static multi-image + Wilton `1/R` extraction, multi-elevation $\text{TM}_0$ surface-wave power closure `0.16%`, and multi-port edge-group preservation). Verified `< 1e-13` against 3-layer air PEC-image & reciprocity oracles; `hw-008-rogers-patch-substrate-ref` PASS (`SWR 1.11`, `7.08 dBi` vs Balanis `1.15 ± 0.25`, `7.20 ± 0.60 dBi`) and honest `hw-009` volumetric refusal awaiting `AFB-16`.
  - **22-Material RF Substrate Library & Interactive Stackup Editor:** Added curated commercial & GOST RF laminate database (`formulation/materials.py`: Rogers RT/duroid 5880/5870, RO3003/RO3006/RO3010, RO4003C/RO4350B, Taconic TLY-5, Isola I-Tera MT40 / Astra MT77, Panasonic Megtron 6, Arlon AD255C, GOST FAF-4D & FLAN-10, FR-4, PTFE, Alumina, Quartz, ABS/PC radomes with standard thicknesses, `max_freq_ghz`, and applications), CLI `emfieldbench materials` & repeatable `--substrate-layer H_MM:EPS_R:TAN_DELTA[:NAME]`, MCP `em_list_materials`, and interactive GUI **Stackup** row (`L1..Ln` pills, `+ Layer`/`−`, `Std h [mm]` quick-pick chips, `≤ max_freq` badge).
  - **Dedicated `Dielectric & PCB Substrates` Preset Group (14 verified `Trusted` presets; 113 built-in presets across 11 groups, 25 3D templates):** Added `patch_inset_substrate`, `patch_stacked_substrate`, and `dielectric_dra` templates plus 14 presets spanning single-layer Rogers 5880 2.45 GHz, FR-4 5.8 GHz, RO3003 28 GHz mmWave, RO3010 GPS L1, FAF-4D 10 GHz X-band, Alumina 3.5 GHz DRA, 2-layer embedded RO4003C+ABS radome, 3-layer Dual-PCB RO4350B+Air+RT5880 5.8 GHz, Ku-Band 12 GHz & Ka-Band 20 GHz 2×2 RHCP Satcom SOTM arrays, L-Band 1.62 GHz Iridium Dual-PCB CP patch, FPV 5.8 GHz 2×2 Seq-Rot RHCP array & radome patch, and UAV 915 MHz ELRS Dual-PCB CP patch.
- **AFB-14 — Engineering Trust, 1-Click Mesh Convergence & Measured Hardware Benchmarks:**
  - Added 1-click mesh convergence verification (`analysis/convergence.py`, CLI `emfieldbench verify-mesh`, MCP `em_verify_mesh`, GUI `VerifyMeshDialog` + `Apply Refined Mesh`, PDF `report --verify-mesh`) with `~1.4×` wire/parametric/conformal-CAD refinement and `CONVERGED / MARGINAL / NOT CONVERGED` verdict stamping.
  - Added deterministic pre/post-solve Validity Envelope & Physics-Regime audit (`analysis/trust.py`, CLI `emfieldbench trust-audit`, MCP `em_validity_audit`, clickable theme-aware banner `TRUSTED / CAUTION / WARNING` pill, substrate optical-thickness `h/λ_d` & rated-frequency checks).
  - Added public SHA-256 Measured-Hardware Benchmark Suite (`benchmarks/hardware/`: `hw-001`..`hw-009` — 8 PASS with live `nec2c` & Mie cross-validation + 1 honest volumetric refusal `hw-009`, CLI `emfieldbench hw-bench`, MCP `em_hardware_benchmarks`, bundled in frozen desktop specs).
- **AFB-13 — Multi-Level 3D RWG H-Matrix Solver (`20k–40k+` edges, Rust ABI v3) & GPU Acceleration:**
  - Implemented multi-level symmetric `RwgHierarchicalOperator` (`solver/hmat/rwg_operator.py` + `native/emfieldbench_native/src/rwg_hmat.rs`) with complex reciprocity ($Z = Z^T$), diagonal-equilibrated sparse near-block ILU + operator-verified `k` escalation, and vectorized pure-Python fallback — solves a 12-ring 469-element AESA (`M = 39,790` edges) in `35.6 s` using `2.71 GB` vs `25.33 GB` dense (`9.35×` compression), wired into `hmat` sweeps, 3D waterfall, and `AutoBackend` overflow routing.
  - Added CUDA mixed-precision `solve_device_mixed_ir` (FP32 cuSOLVER LU + FP64 IR `< 1e-12` parity), single-build invariant 3D surface mesh reuse across sweeps, Rust ABI v3 PWS near-pair offload (`gpu_metal` **2.14×** speedup on thin wires), promoted `[GPU] Dense MoM — CUDA (FP64)` to first-class Internal Solvers, and enabled Rust native kernel builds across the GitHub Actions CI matrix.
- **AFB-11 — Full CAD Mesh Import, Corporate Feed Engine & Custom AESA:**
  - Completed bilingual themed `.stl`/`.obj` CAD Mesh Import dialog (`ui/cad_import_dialog.py`), feed-edge discovery, sample CAD presets, corporate-feed planar patch array templates (`em_corporate_feed`), arbitrary-ring `custom_aesa` (`1..12` rings), and Global→Local 3D surface optimizer with true band-edge limit checks & realized-gain/extent diagnostics.
- **AI Copilot, MCP Server (26 Tools), Sodium Vapor Theme & Desktop UX / Packaging:**
  - Expanded MCP server (`emfieldbench mcp`) to **26 unified EM tools**, **5 live RF methodology guide resources** (`dielectrics_and_trust` added), **9 workflow prompts**, and **18 Copilot `/` slash commands** (`/substrate`, `/verify` added); fixed frozen binary `mcp` & full CLI subcommand dispatch and bundled the `mcp` runtime across macOS/Windows/Linux specs.
  - Added **Sodium Vapor 589 nm** dark amber instrument theme & `sodium_amber` 3D colormap with full mesh/current/basis/UI harmonization.
  - Fixed 3D smooth zoom FOV / mm-scale ground clipping (`ui/viewport_qt.py`, `ui/view3d.py`), added `Translucent` toggle on 3D Currents, widened top preset selector (`540 px`), displayed solve duration in the status banner, and deferred mid-turn AI Copilot `document_mutated` emissions to stop chart/3D blinking.

## [0.2.1] — 2026-12-29

- **Downloadable Markdown / Text Files in AI Copilot:**
  - Added permission-gated `em_write_text_file` tool (`ai/web_tools.py`, `ai/permissions.py`, `ai/client.py`) with inline downloadable file cards (`Save As…` / `Open`), per-reply `Save as .md` button, thread `⋮` menu `Export as Markdown (.md)…`, and `/export` defaulting to Markdown (`format_thread_markdown` in `ai/config.py`).
- **Date-Time Filenames Setting & macOS Finder FileOpen:**
  - Added `timestamp_filenames` setting (`settings.py`, `ui/settings_dialog.py`, `ui/main_window.py`, `ui/waterfall_view.py`) for automatic timestamped default project and export filenames.
  - Added macOS Finder double-click (`QEvent.FileOpen`) handling in `ui/main_window.py` to open `.emfb.json` / `.afb.json` / `.maa` projects directly.
- **UI & Theme Polish:**
  - Fixed transparent right-click context menus on selectable `QLabel`s, Light-theme text selection highlights, and dark-mode standard menu icon contrast (`ui/theme.py`, `ui/controls.py`, `ui/copilot_panel.py`).
  - Fixed `CleanComboBox` width clipping on long Appearance labels, removed unintended translation of Thinking Effort labels, and switched AI tool error header summaries to clean word-boundary truncation with `…`.

## [0.2.0] — 2026-12-27

- **EMFieldBench Rebrand, Monochrome Studio Icon & Appearance System:**
  - Renamed the project, Python package, CLI (`emfieldbench`, `emfieldbench-gui`, `emfieldbench-mcp`), native Rust crate (`emfieldbench_native`), MCP server key, 25 `em_*` AI tools, and `.emfb.json` project extension from `AntFieldBench` to **EMFieldBench**, with seamless backward compatibility for legacy `.afb.json` projects, `antfieldbench/project@*` & `benchmark-card@0.1` schemas, `af_*` tool aliases, `ANTFIELDBENCH_*` / `AFB_*` env vars, and existing user settings / managed `nec2c`.
  - Replaced the application icon with a new studio pure-monochrome 3D sculptural dipole-torus squircle (`1024×1024` master PNG, Retina `.icns`, full-bleed Windows `.ico`, and updated `ui/branding.py` / `packaging/generate_icons.py`).
  - Added dedicated **Appearance** settings (8 curated Dark + Light studio color schemes + custom Accent / Primary Text / Muted swatch pickers with live preview and macOS `NSColorPanel` protection), borderless seamless chart & 3D viewports, crisp uniform disclosure/dropdown arrows, and full non-truncated table column autosizing.
  - Added one-click **External MCP Harness Installer** (`ai/mcp_install.py`, `emfieldbench-mcp --install` + Settings cards for OpenCode, Claude Code, Claude Desktop, Codex CLI, Antigravity, Cursor), generic OpenAI-compatible provider import (`ui/model_import_dialog.py`), dynamic cascading per-model **Thinking Effort** picker, binary 1024-based context formatting (`8K..2M`), and a 3-dot thread context menu with folder actions.
- **AFB-12 — Rust Native Solver Kernels (`emfieldbench_native`, ABI v2 — Complete 5/5):**
  - Added zero-dependency `std` Rust `cdylib` (`native/emfieldbench_native/`: `pool.rs`, `rwg.rs`, `pws.rs`, `farfield.rs`, `radiation.rs`, `sommerfeld.rs`), build helper (`scripts/build_native_rust.py`), and zero-copy `ctypes` bridge (`core/native_rust.py`) with automatic pure-Python NumPy fallback, `EMFB_NATIVE_RUST=0` toggle, and nested-worker thread-budget guarding.
  - Accelerated 3D RWG CPU assembly (**11.9×–18.8× vs 1T / 3.4×–5.2× vs 10T**, eliminating `O(T²)` scratch RAM), PWS thin-wire assembly (**4.4×–5.6× vs 1T**), 3D surface & wire far-field + fused 288k-dir `radiation_power` (**1.8×–2.2× vs 10T**), Sommerfeld real-ground `Q` assembly (**66×–69×** across pulse/galerkin/PWS with automatic `r1 > r1_max` asymptotic fallback), rectangular PWS blocks (`hmat` **6.3×**, `matrix_free` **18.6×**), and added `RwgHierarchicalOperator` (`solver/hmat/rwg_operator.py`) using triangle-grouped `emfb_rwg_eval_block` for sub-block ACA compression.
  - Added 19 FP64 parity (`< 1e-12`), determinism, and fallback tests (`tests/test_native_rust.py`) plus optional native binary bundling in all three PyInstaller platform specs and build scripts (`packaging/`).
- **AFB-11 (Headless Core & CLI — in progress for `v0.3.0`):**
  - Added pure headless ASCII/binary `.stl` and `.obj` CAD mesh importer (`io/cad_mesh.py`) with spatial vertex welding, 4-gate `validate_rwg_mesh` (`MeshValidationError`), `imported_mesh` `SurfaceSpec`, and CLI `emfieldbench import-mesh`.
  - Consolidated Taylor/Chebyshev/cosine-on-pedestal array amplitude tapers in headless `analysis/array_taper.py`, unlocked arbitrary-ring `custom_aesa` (`1..12` rings across `hex`/`rect`/`circular_rings` lattices, `superposed_single`/`multiport_per_element`), and added CLI `emfieldbench build aesa-custom` + bilingual CLI docs.
- **AFB-10 — Built-In AI Copilot Sidebar & Local MCP Server (`emfieldbench mcp`):**
  - Added unified headless AI tool layer (`ai/tools.py`, `ai/tools_core.py`, `ai/tools_extended.py`, `ai/web_tools.py`, `ai/permissions.py`) exposing **19 unified EM tools** (11 core + 8 extended) plus **5 permission-gated interactive tools** (`em_web_search`, `em_web_fetch`, `em_list_folder`, `em_read_text_file`, `em_open_project`) and structured `em_ask_user` cards; added **Layer 1 universal RF methodology guides** (`ai/guides.py`: 3 live MCP resources `emfieldbench://guides/{methodology,templates,workflows}` and 7 parameterized RF workflow prompts).
  - Added stdio MCP server (`mcp_server.py`, `emfieldbench mcp [--core-only]`, `emfieldbench-mcp`) with far-field & polarization metrics (`sense`, `ar_db`, `g_rhcp_dbic`, `g_lhcp_dbic`, `xpd_cp_db`), mesh convergence telemetry, `bw_1p5_hz` sweep bandwidth, shorthand `em_set_limits` aliases, and smooth continuous `patch_ground` `feed_offset_frac` meshing.
  - Added OpenCode-compatible built-in **AI Copilot** (`ui/copilot_panel.py`, `ui/copilot_popovers.py`, `ai/config.py`, `ai/client.py`, `ai/context.py`, `ai/commands.py`) with **16 `/` slash commands** (`/new`, `/compact`, `/fork`, `/undo`, `/clear`, `/export`, `/cd`, `/model`, `/tune-match`, `/sweep-bw`, `/wideband`, `/make-cp`, `/scale-band`, `/array-2x2`, `/design`, `/help`), read-only live context usage pill with progress ring, **80% auto-compaction**, per-thread persistent artifact folders (`AI_Projects`), granular workspace/external/LAN/Internet permissions, and saved-file adoption.
  - Set factory default side panels to **Left = Context Help** and **Right = AI Copilot** (`settings.py`, `settings_dialog.py`, `main_window.py`) with automatic side swap, honest `Custom / Manual` preset sync, and clean wire-table selection/batch reset on project loads.
  - Added hardware-aware configurable RWG dense edge cap (`max_surface_rwg_edges`: `6,000–32,000`, default `8,500`, `EMFIELDBENCH_MAX_RWG_EDGES` override, 23% RAM estimator, linear slider + caution banner in Settings, live mtime-cached sync to running MCP servers).
- **AFB-09 — VNA `.s1p` Live Overlay, Trace Math & Vector Beam Alignment:**
  - Added strict headless Touchstone 1.0 `.s1p` reader (`io/touchstone.py:read_s1p` supporting `S`/`Z` in `RI`/`MA`/`DB`, renormalization, and passivity guards), vector beam phasing (`analysis/alignment.py`), and trace difference math (`analysis/trace_math.py`).
  - Added CLI `emfieldbench vna-import` & `emfieldbench align` plus live Sweep/Smith `.s1p` measurement overlay (`ui/vna_overlay.py`) and interactive vector alignment dialog (`ui/alignment_dialog.py`).
- **Airborne & Radar AESA Presets (90 → 96 built-ins, 17 → 20 3D RWG templates) & 3D Surface Workbench Upgrades:**
  - Added 6 airborne/maritime/radar AESA presets & 3 new 3D RWG templates (`formulation/rwg_airborne.py`: `conformal_cyl_patch`, `vivaldi_eggcrate`, `adaptive_null_array`) plus multi-port surface feed ports (`surf_ports_table`) and surface conductor support.
  - Added interactive **3D Surface Editor** (`ui/surface_viewport.py`, `formulation/surface_layers.py`) with layer visibility toggles, explode slider, 3D surface current phase animation (`tests/test_surface_current_animation.py`), multi-core/GPU PyVista 3D Pattern Waterfall with surface / solid-body fill (`ui/waterfall_view.py`), unified chart export dropdown, and full-screen editors.
- **AFB-08 — Interactive Chart UI (Legend Strip, Band Ribbon, Load Cards, Pattern Waterfall & Morlet CWT Spectrogram):**
  - Added pure headless `analysis/band_strip.py` (frozen 12-band amateur & ISM
    table `160m..ISM 5.8G`, inclusive `overlaps()` with 4% label-suppression
    threshold, and un-clamped linear crosshair interpolation) and
    `analysis/waterfall.py` (`compute_pattern_waterfall` across `az`/`E`/`H`
    cuts for both wire and 3D RWG surfaces + pure-NumPy Morlet CWT
    `cwt_spectrogram` with `ω₀ = 6`, zero `pywt` dependency).
  - Added CLI command `emfieldbench pattern-waterfall` (`--range`, `--cut`,
    `--step`, `--backend`, `--out`, `--force`, `--json`).
  - Upgraded `ui/sweep_plot.py` & `ui/pattern_view.py` with live 2-row
    `ChartLegendStrip` trace visibility toggles & crosshair readouts, coloured
    X/Y axis coordinate pills, and top amateur/ISM band ribbon on Sweep.
  - Added collapsible `LoadCardsStrip` (`ui/load_cards.py`) in the Elements tab
    with solver-matched `X(f)` mini sparklines, undo-snapped `−/+` steppers,
    pending-edit bypass toggle, read-only Laplace cards, and automatic hiding on
    3D solid surfaces.
  - Added `PatternWaterfallWidget` (`Sweep ▸ Pattern Waterfall`, off-thread
    `ComputeWorker` + cache + 3D `Axes3D` surface + CSV/PNG export) and
    `TDR ▸ Wavelet / Waterfall` Morlet CWT ringing spectrogram, plus
    `tests/test_rew_ui_features.py` and EN/RU docs.
- **AFB-06 — Tolerance Sensitivity (Tornado) & Monte Carlo Yield:**
  - Added pure headless `analysis/tolerance.py` (zero PySide6/PyVista/VTK/Matplotlib
    imports) implementing OAT sensitivity tornado analysis (worst-case SWR swing
    + 3-point parabolic resonant-frequency shift `Δf₀`) and deterministic seeded
    Monte Carlo yield simulation (`np.random.default_rng(seed)`, uniform &
    normal `3σ` draws, multi-core CPU parallelism via `core.parallel.parallel_map`,
    cooperative `ComputeCancelled`).
  - Delegated 100% of trial pass/fail evaluation to `analysis/limits.py:evaluate_limits`
    (honest `n_refused` accounting for physically invalid perturbations such as
    wires below ground, honest refusal on 3D solid surfaces, strict explicit
    `--backend gpu_dense` refusal without CUDA, and provenance-recorded auto fallback).
  - Added CLI command `emfieldbench tolerance` (`--spec`, `--trials`,
    `--max-trials`, `--seed`, `--backend`, `--target-swr`, `--range`, `--json`),
    modal read-only GUI dialog `ui/tolerance_dialog.py` (`Tools ▸ Tolerance &
    Monte Carlo…`, surface-gated, draggable table headers, Tornado + SWR histogram
    / P05–P95 band envelope plots, EN/RU + 4 themes), `tests/test_tolerance.py`,
    and synced CLI/Help documentation.
- **Full-GPU 3D RWG Assembly, Fused PWS & 3D Far-Field Acceleration (Apple Metal & NVIDIA CUDA FP64):**
  - **Apple Silicon Metal (`solver/gpu_metal/metal_bridge.py`, `backend.py`):**
    added unified-memory 3-kernel full-GPU 3D RWG impedance assembly
    (`rwg_far_and_near` → `rwg_near_wilton` → `rwg_accumulate_z`) with
    centroid-shifted local moments, compact `near_slot` buffers (~4× less GPU
    RAM), direct 7-pt Dunavant quadrature for well-separated source triangles,
    cancellation-free `-2 sin²(kR/2)` smooth Green's evaluation, safe `atan2`
    guards, and IEEE strict `fastMathEnabled = NO` (`rel |ΔZin| ≤ 5.0e-5`
    across all 18 3D surface presets); fixed coalescing in `pws_far_z2` and
    `rwg_far_s0`, tuned `_MIXED_MIN_DOFS = 512`, and added GPU 3D far-field
    kernels (`metal_rwg_far_field_nvec`, `metal_wire_far_field_nvec`).
    Measured on Apple M5: **27.1×–43.6× vs 1T CPU** (**7.6×–11.1× vs 10T CPU**),
    e.g. `spacecraft_leo_dra_37el` (`M=3,250`) `7.614 s → 0.281 s` and 1° 3D
    far-field `1.608 s → 0.037 s`.
  - **NVIDIA CUDA FP64 (`solver/gpu_dense/kernels.py`, `assembly.py`, `backend.py`):**
    added native IEEE `double` CUDA C++ `RawKernel`s for fused PWS far-field
    (`afb_cuda_pws_far_z2`), full on-device 3D RWG assembly
    (`afb_cuda_rwg_far_and_near`, `afb_cuda_rwg_near_wilton`,
    `afb_cuda_rwg_accumulate_z`, plus sparse sheet loss and on-device
    symmetrization directly into cuSOLVER with zero `(M, M)` host round-trips),
    and FP64 GPU 3D far-field evaluation. Verified live on Windows 11 + NVIDIA
    GeForce RTX 4090 (CuPy 14.3.0 / CUDA 12.9): **55.9×–89.2× vs 1T CPU**
    (**11.5×–32.6× vs 32T desktop CPU**), `rel |ΔZin| ~ 1.8e-14`, e.g.
    `spacecraft_leo_dra_37el` `16.295 s → 0.183 s` and 11-pt RWG sweep
    `11.213 s → 0.344 s`.
  - Added backend-isolated GPU far-field routing in `fields/farfield.py` &
    `formulation/rwg.py` (never perturbs CPU-backend bit-exactness) and
    `tests/test_gpu_acceleration.py`.
- **Multi-Core CPU Parallelization (`core/parallel.py` + Settings CPU Threads):**
  - Added pure-stdlib headless `core/parallel.py` (persistent reentrancy-safe
    `ThreadPoolExecutor`, deterministic ordering, fail-fast errors, cooperative
    `ComputeCancelled`, `EMFB_CPU_THREADS` env override, and Windows OpenBLAS
    16-worker Auto cap).
  - Parallelized RWG/PWS/Galerkin/Sommerfeld matrix assembly (including tiled
    row-stripe `_accumulate_rwg_from_moments` cutting peak RAM ~10×), wire &
    surface 3D far-field, 400×720 radiation power, near-field grids, wire
    frequency sweeps, multi-port S-parameter sweeps, and parametric scrub
    (`3.6×–4.1×` on 10-core Apple Silicon with `0.000e+00` bit-exact parity).
  - Added **CPU Parallel Threads / Потоки CPU** control in `AppSettings` and
    `SettingsDialog` (EN/RU) + `tests/test_cpu_parallel.py`.
- **Driven Arrays & Microstrip/Patch Presets (82 → 90 built-ins, 12 → 17 3D RWG templates):**
  - Added 4 Driven Arrays (`phased_verticals_2el_40m`, `four_square_20m`,
    `collinear_4el_uhf`, `vivaldi_tsa_4el_uwb`) and 4 Microstrip & Patch
    presets (`patch_eshaped_5800`, `patch_truncated_cp_915`,
    `patch_seq_rot_2x2_5800`, `radar_series_patch_1x8_77g`) with 5 new 3D RWG
    surface templates, strict engineering category taxonomy (10 groups),
    context-aware disabled UI controls for non-applicable surface/wire actions,
    and `tests/test_driven_arrays_and_patch_presets.py` +
    `tests/test_ui_capability_states.py`.
- **AFB-01 — In-file Git-like Revisions, History Tree & Compare Overlays:**
  - Added headless `core/revisions.py` (`commit_revision`, `create_branch`,
    `checkout_revision`, `diff_revisions`, `list_revisions`, `is_dirty`) with
    additive optional `head`, `branches`, `revisions` keys in `.emfb.json`.
  - Added CLI subcommand group `emfieldbench rev <log|commit|branch|checkout|diff>`.
  - Added **History / История** left-pane tab (`ui/history_tab.py`) with
    branch-grouped DAG chains, diff card, and dashed Compare Overlays on
    Pattern, Smith, and Sweep charts.
- **AFB-02 — Pass/Fail Specification Limit Masks (`setup.limits`):**
  - Added headless `analysis/limits.py` (`LimitRule`, `RuleResult`, `LimitReport`,
    `parse_limits`, `evaluate_limits`) with `setup.limits` excluded from
    `document_model_hash()` and omitted when empty.
  - Added CLI `emfieldbench check-limits <path> [--range F1 F2 N] [--json]`.
  - Added **Limit Masks** editor dialog (`ui/limits_dialog.py`), Sweep chart
    threshold/violation shading, and live header **PASS/FAIL** status pill.
- **AFB-03 — Post-Processing Trio (Feedline/Balun, 3D Phase Animation, I/Q Hotspots):**
  - Added headless `analysis/feedline.py` (6 catalogue cable presets + custom,
    ideal `1:1`/`4:1`/`9:1`/`1:4` balun, skin-effect `sqrt(f)` attenuation law,
    pole-free overflow-safe ABCD power-delivery cascade) and `analysis/hotspots.py`
    (per-wire finite-volume continuity `|q|` and top inductive/capacitive hotspots).
  - Added CLI `emfieldbench feedline <path> --cable … --length … --balun … [--json]`.
  - Added mirrored **Reference Plane** bars (`ui/feedline_bar.py`) on Smith and
    Sweep tabs (zero mutation of raw `Solution.zin`), 3D Currents phase animation
    (`Re(I·e^{jφ})`, symmetric `coolwarm` range, zero solver calls), Charge `|Q|`
    scalar mode, and inductive/capacitive hotspot callout pins (honestly disabled
    on 3D solid surfaces).
- **AFB-05 — Multi-Port S-Parameters, Isolation & MIMO ECC (M10 part 1):**
  - Added headless `analysis/multiport.py` using the frozen short-circuit
    admittance convention (`Y_port → Z_port = inv(Y_port) → S`), single-solve
    multi-RHS extraction on native wire backends (`unit_currents_per_source`),
    `Z0`-terminated embedded patterns for IEEE MIMO ECC / diversity gain / TARC,
    reciprocity/passivity/power-balance checks, and column-major Touchstone `.sNp`
    writer (`format_touchstone_snp`, `write_touchstone_snp`).
  - Added CLI `emfieldbench s-params <path> [--range F1 F2 N] [--mimo] [--weights …] [--out FILE.sNp] [--json]`.
  - Added **Multi-Port / MIMO** output tab (`ui/multiport_tab.py`) with interactive
    zero-solve excitation weight steppers, N×N S/ECC tables, S11/S21 sweep chart,
    and honest refusal on single-source or 3D surface models.
- **AFB-07 — Time-Domain Reflectometry (TDR) Impedance Profile:**
  - Added headless numpy-only `analysis/tdr.py` (`compute_tdr_profile`,
    `detect_tdr_peaks`, `write_tdr_csv`) using low-pass Hermitian IFFT,
    DC-normalized half-Hann / Kaiser / rectangular windowing, phase-continuous
    sub-`f_0` DC extrapolation with explicit warnings, passive `|Γ| ≤ 1 + 1e-9`
    & uniform-grid guards, and honest resolution reporting (`Δx = c·vf / (2·BW)`).
  - Added CLI `emfieldbench tdr <path> --range F1 F2 N [--vf 1.0] [--window hann] [--out FILE.csv] [--json]`.
  - Added **Sweep ▸ TDR Profile** sub-view (`ui/tdr_view.py`) with dual `Z(x)` /
    `ρ(x)` axes, Log Z toggle, velocity-factor presets, discontinuity peak callouts,
    click-to-pin + `Clear Pins`, and zero extra solver calls.
- **AFB-04 — Dynamic Parameter Scrub (Precomputed Grid + Mouse-Wheel Tuning):**
  - Moved `ComputeCancelled` into headless `model/errors.py` and added headless
    `analysis/param_scrub.py` (`ParamTarget`, `ScrubFrame`, `ParametricCache`,
    `parse_param_target`, `build_parametric_cache`, `apply_scrub_frame`).
  - Added CLI `emfieldbench param-sweep <path> --target SPEC --min V1 --max V2 [--steps N] [--include-3d] [--json]`.
  - Added collapsible **Dynamic Parameter Scrub** bar (`ui/param_scrub_bar.py`,
    `Tools ▸ Dynamic Parameter Scrub…`, plus right-click `"Scrub this parameter…"`
    on Geometry/Elements tables) with `WheelScrubSlider`, `Alt+Wheel` over Smith
    and 3D Viewport, zero-solve sub-millisecond multi-view scrubbing, Smith locus
    overlay, distinct refused-frame banners, undoable Apply + automatic AFB-01
    revision commit, and lossless Cancel.
- **Satellite User Terminals & Spacecraft Onboard Antenna Presets (73 → 82 built-ins, 5 → 12 3D RWG templates):**
  - Added multi-port conjugate-safe `rwg_port_impedance()` across `rwg_surface`,
    `gpu_metal`, and `gpu_dense` plus `DEFAULT_MAX_SURFACE_RWG_EDGES = 4500`.
  - Added headless `formulation/rwg_satcom.py` with 7 watertight full-wave 3D RWG
    templates (`hex_patch_aesa`, `stacked_patch_array`, `sotm_phased_array` with
    Balanis Taylor n̄=4 taper, `isoflux_ttc`, `cubesat_turnstile`,
    `offset_reflector_horn`, `gnss_choke_patch`).
  - Added 9 RHCP satellite/spacecraft presets (`leo_ku_hex_aesa_19el`,
    `stacked_satcom_patch_4x4`, `ka_sotm_array_tapered` with pre-configured
    AFB-02 Ka-band compliance limits, `spacecraft_leo_dra_37el`,
    `spacecraft_sband_isoflux_ttc`, `cubesat_3u_uhf_turnstile`,
    `spacecraft_sband_qfh_2250`, `spacecraft_x_offset_dish_horn`,
    `spacecraft_gnss_choke_ring`) with EN/RU labels, reference specs, and
    physics tests (`tests/test_satcom_spacecraft_presets.py`).
  - Right-aligned Settings dropdown values beside the `↕` chevron (`CleanComboBox(align_right=True)`).
- **Multi-source GPU & Smith Matching fixes:**
  - Fixed `gpu_dense` `ValueError` on Fortran-ordered 2D cuSOLVER outputs for
    multi-source arrays (`tcda_wideband_6el`, phased arrays).
  - Upgraded multi-source Smith **Resonate** and **Pad** to exact Schur-complement
    port-admittance solving (`diagnostics["y_port"]`), converging in 2 EM solves
    across all 18 multi-source presets.

## [0.1.1] — 2026-12-24

- **NVIDIA CUDA FP64 solver upgrade (`gpu_dense`):**
  - Upgraded `gpu_dense` from legacy `AFB-EFIE-PULSE-1.0` to full FP64
    `AFB-EFIE-PWS-3.0` (wires) and `AFB-EFIE-RWG-3D-1.0` (3D solid surfaces)
    via CuPy + cuSOLVER; verified live on Windows 11 + NVIDIA GeForce RTX 4090
    (`rel |Zin| ~ 9.5e-15` vs CPU `galerkin_pws`).
  - Promoted `gpu_dense` to a primary Internal Solver alongside `gpu_metal`
    (macOS) across Settings, Solve/Sweep, and Compare Solvers.
  - Added startup NVIDIA GPU / CUDA 12 detection (`CudaSetupDialog`,
    `AppSettings.suppress_cuda_prompt`, Settings CUDA status row) and compact
    Windows portable `-HostCuda` build mode (`packaging/cuda_runtime_hook.py`,
    `packaging/build_windows_portable.ps1`).
- **Solver UX, labeling & bilingual help:**
  - Standardized canonical English `[CPU]` / `[GPU]` solver labels in both EN
    and RU; enforced single Settings default solver on startup, New Project,
    Preset load, `.maa` import, and unsolved project open.
  - Fixed Settings and Compare Solvers dialog clipping and platform-aware
    Compare Solvers subtitle (`Metal` on macOS, `CUDA` on Windows/Linux).
  - Added solver complexity (`O(N²)`, `O(N³)`, `O(N log N)`, `O(N)` RAM) and
    problem-size selection guide to `docs_dialog.py` and `context_help.py`
    (EN/RU).
- **Documentation & roadmap:**
  - Added audited `v0.2.0` agent implementation plan (`docs/plans/v0.2.0/`,
    `AFB-01`…`AFB-10`) and cross-project documentation parity bundle
    (`SECURITY.md`, `CODE_SIGNING_POLICY.md`, `docs/README.md`,
    `docs/MODULES_REFERENCE.md`, `docs/BATCH_AND_PRODUCTION.md`).

## Unreleased (M9 in progress)

- Major feature wave:
  - **Solvers & physics:** `galerkin_pws` (AFB-EFIE-PWS-3.0) is now the
    default FP64 exact-kernel wire solver and never silently switches to
    experimental backends; added Apple Silicon Metal GPU backend (`gpu_metal`);
    added 3D Solid Surface RWG MoM (`rwg_surface`) with 5 templates.
  - **Ground & environment:** added 10 ITU-R P.527 real-world ground terrain
    profiles and a dedicated Ground tab with interactive 3D Move/Rotate
    steppers and Center XY/Z.
  - **GUI:** fixed `_AutoHeightCard` summary clipping; added Interactive
    Circuit Schematic with scrolling/Fit Width and a 9-column Lumped Loads
    table; added studio Right Context Help sidebar (Shift+F1).
  - **Presets:** 73 built-in presets (+17 new: 5 Real-World Applications and
    12 High-Gain/Phased/Smart/Reflectarray architectures).
  - **Docs:** comprehensive Docs/ROADMAP/PLAN overhaul.
- Full codebase audit + studio GUI overhaul:
  - **Physics, fields & ground:** fixed real-ground near-field H reflection
    dyad (`D_H = -ρ_h(I - p̂p̂) + ρ_v p̂p̂`) and below-ground boundary tolerance;
    guarded lossless real-ground grazing (`eps_t=1`) and lower-hemisphere
    Brewster pole in `formulation/ground.py`; fixed far-field polar bases
    at zenith poles, zenith clamping, and broadside `sinc` cancellation in
    `fields/farfield.py` and `formulation/radiation.py`; fixed `FieldDataset`
    finiteness validation for `e_xyz` and far-field arrays; replaced grid-bin
    junction rounding with metric `cKDTree` + union-find clustering.
  - **Solvers & discretization:** fixed `gpu_dense` junction `T^H @ rhs`
    projection; fixed IEEE-754 RNE rounding, non-contiguous slices, and
    overflow checks in `mixed_precision/precision.py`; clamped
    `BandPreconditioner` width for small `N`; fixed GMRES inner stop
    (`/ nb`), final residual verification on `max_restarts=0`, `max_iterations`
    forwarding, and junction dense-band cap; fixed H-matrix ACA `used_rows`
    pool refill for rank > 16; fixed `nec2c` `B`/`E` pulse mapping,
    lambda-mode design-frequency scaling, per-antenna wire IDs, and punch
    error handling; added Laplace load near-pole guards and finite/non-zero
    feed-current guards across all solvers.
  - **Models, presets, analysis, I/O & CLI:** fixed `build_triangle`
    equilateral geometry, `build_fan` matched-segment center feed bridge
    (restoring dual-band resonance), `build_gp` tilt validation, and preset
    `_halfwave()` / `yagi_3el_20m` 2× factor bug; fixed `hfcalc` velocity
    factor formula; fixed `match_series_ladder` stale `z0` & exact Jacobian
    backtracking; fixed `io/report.py` global gain over ground (eliminating
    the `-296 dBi` horizon-null bug) and PDF metadata; updated Touchstone
    `.s1p` header to compliant `# Hz Z RI R 1`; fixed `cli.py` `--json`
    complex serialization, added `--freq` to `solve`/`farfield`, fixed
    `export` defaults, and enforced atomic writes across presets/settings/exports.
  - **GUI bug fixes & studio redesign:** fixed Smith chart
    constant-X circle centers `(1, ±1/x)`, `"0"` label, and marker cross;
    fixed `PatternPlot` open elevation-cut closure and NaN gap handling;
    fixed `view3d` pattern scalar wrap shear; fixed `viewport_qt` VTK Y-axis
    inversion and wire camera reset; fixed `hf_tools` swapped `(f, len)`
    arguments; fixed `main_window` Save As (`getSaveFileName`), `None` doc/gain
    crashes, stale candidate guards, and non-sequential wire IDs in ladder
    defaults; fixed `wire_editor` split refusal message and multi-antenna lookup;
    added `optimizer_dlg` parameter add/remove buttons. Redesigned the desktop
    workbench with 4 calibrated studio themes (`Dark`, `Dark Gray`,
    `Light`, `Light Gray`), frosted HeaderBar, sync/pending/error banner,
    ground quick-editor, live embedded `Smith` and `Sweep` (R/jX/SWR) tabs,
    File ▸ Export menu, persistent `settings.py` + grouped-card `SettingsDialog`,
    and integrated 6-tab bilingual (EN/RU) `DocsDialog` (`F1`).
  - **Complex presets, top preset bar, auto-compute & quantitative 3D view:**
    added 4 new parametric builders (`build_moxon`, `build_quad`,
    `build_biquad`, `build_corner_reflector`) and elevated/ground options on
    `build_yagi`, expanding `BUILTIN_PRESETS` from 12 to 21 designs (tri-band
    fan, Moxon rectangle, 2-el Cubical Quad, 2.45 GHz BiQuad + 7-wire
    reflector, 5-el & 7-el Yagis, elevated 5-el Yagi over real ground, 14-wire
    90° Corner Reflector, and 10-el long-boom UHF Yagi). Placed a grouped
    grouped `PresetCombo` + `+`/`−` controls in the top HeaderBar;
    selecting a preset or pressing `▶ Solve` automatically computes solve,
    2D/3D patterns, Smith chart, and sweep in one pass, while heavy models
    (≥ 180 segments or ≥ 90 segments over real ground) compute a fast solve +
    2D/3D preview first and surface an amber banner with a 1-click button for
    the full sweep and fine 5° 3D grid. Upgraded `view3d.py` & `viewport_qt.py`
    with `Solid` / `Net (Grid)` / `Triangulated` / `Wireframe` meshes,
    5 colormaps (default `inferno`), selectable `20 / 30 / 40 dB` floor and
    `5° / 10°` angular grid, 3D X/Y/Z axes + equatorial & dBi reference rings
    + meridians, peak & top sidelobe 3D callouts, scaled physical antenna wire
    overlay, VTK scalar colorbar, `Iso / XY / XZ / YZ` camera presets, and an
    always-visible quantitative metrics HUD bar (`Max Gain`, `Peak θ/el/φ`,
    `Floor`, `F/B`, `HPBW Az/El`, `Sidelobe`, `Grid`).
  - **Refactored antenna editing, hybrid 2D/3D editor, on-chart Smith &
    smooth zoom:** added headless `model/elements.py` (real-world dimensions
    `L [m/cm/mm/λ]`, outer diameter `Ø [mm]`, physical bounding box, straight/
    attached/symmetric-or-whip auto-connected stepped-tube builders, and
    exact-XYZ `auto_connect_endpoints`); upgraded Geometry tab with live
    real-world summary bar, `L [m]` & `Ø [mm]` columns, `+ Element / Stepped…`
    dialog (`ui/element_dialog.py`), and `Auto-Connect`; refactored
    `ui/wire_editor.py` into a **Hybrid 2D+3D Editor** with interactive 3D
    perspective orbit/drag, axis-lock (`Free/X/Y/Z`), magnetic endpoint snap,
    real-world scale bars, and bidirectional Length/Ø controls; simplified
    chart toolbars to single segmented mode switches + one `↻ Compute` button
    with automatic recompute on tab/cut/mode switch for non-heavy models;
    moved all interactive Smith matching actions (`Resonate (jX)`,
    `Pad → Zref`, `Ladder…`, `Apply Match`, `Clear`, click/drag target, live
    hover impedance) directly onto the embedded Smith tab; replaced coarse
    stepped zooming with smooth 60 Hz damped continuous wheel/trackpad zoom +
    pan + double-click reset across `Viewport3D`, `SmithPlot`, `PatternPlot`,
    `SweepPlotCanvas`, and the Hybrid 2D/3D editor.
  - **Context-aware element builder, modal editor UX & 3D wire ID sync:**
    unified `AddElementDialog` into a single common element list (simplest
    first: Simple Wire, Attached Branch, Parasitic Director/Reflector, Stepped
    Tube, Closed Loop) with dynamic field adaptation and context-aware
    defaults (`suggest_element_defaults`, `auto_grid_step_m`) scaled to the
    existing antenna (mm/cm on SHF/UHF, m on HF, thin-wire `Δ/a` checks);
    upgraded `wire_editor.py` with compact ~280 px inspector, inline `+`/`−`
    add/remove element controls, click-on-wire selection across 2D & 3D,
    adaptive grid net + auto-connect ON by default, net-point snapping, wire
    ID badges (`#1`, `#2`, …), and rock-steady framing (never zooms on point
    select/drag); simplified the 3D chart `Wires` toolbar to a single `Editor`
    button, moved `↻ Compute` after `ISO/XY/XZ/YZ`, aligned the Geometry
    buttons to uniform height directly above the wire grid with `Apply edits`
    at the right end, added 3D `#ID` wire badges and bidirectional 3D-chart ↔
    Geometry-table sync, plus left-drag diagram panning, `m` / `λ` net step
    modes, a full `Reset` button, camera-aware 3D volumetric grid planes +
    lattice points for complex 3D antennas, and 4-pane `3D+3×2D` quad view;
    expanded HeaderBar/View/Settings layout switcher to 4 modes
    (`Split | Stack | Model | Chart`), added `3°` (`120×61`) angular step to
    3D patterns, removed all redundant chart `Compute` buttons so every
    `Solve` action triggers full chart recalculation while preserving active
    tab, 3D sub-mode, zoom, rotation, and pan, and upgraded the always-visible
    top state banner with color-coded live state badges (`READY` / `PENDING` /
    `SOLVING` / `SYNCED` / `HEAVY` / `ERROR`) and model metadata; upgraded
    preset combos with grouped `PresetComboBox`/`PresetItemDelegate`
    highlighting the last applied preset (`✓`) and auto-centering the popup on
    it; tightened Pattern cut selector width, unified `Editor` `ToolButton`
    styling across Geometry and 3D Wires (without hint text), replaced
    Geometry `+ Element` / `Delete wire` / `Auto-Connect` with compact `+` /
    `−` buttons, set modal title to `Editor`, ordered bottom modal buttons as
    `Reset / Cancel / Apply`, added modal Undo/Redo (`Ctrl+Z` / `Ctrl+Shift+Z`)
    for both pending and structural edits, moved the Transcript into a
    unified `Logs` tab (CLI bar + Copy CLI, entry count, Copy Log,
    Save Log…, Clear) giving full height to Model & Results, and converted the
    `Presets` tab into a clean active-preset description readout driven by the
    single top HeaderBar preset picker.
  - **Wired geometric shapes, complex 3D pattern presets, 1° grid & Elements
    toolbar alignment:** added 10 new parametric antenna builders + CLI `build`
    templates (`build_circle`, `build_ellipse`, `build_star`, `build_spiral`
    covering planar Archimedean spirals, 3D conical spirals & Kraus axial-mode
    helices, `build_parabolic` 3D wire-grid dish + focus dipole, `build_conical`
    discone/biconical/monocone cages, `build_spherical` 3D spherical wire-cage
    dipole, `build_vbeam`, `build_rhombic` with lumped terminating load, and
    `build_collinear` Franklin hairpin array) plus 6 matching composable element
    builders in `model/elements.py` and the unified bilingual `AddElementDialog`;
    expanded `BUILTIN_PRESETS` to 39 CLI-replay-verified designs across two new
    groups (`Geometric & 3D Wire Shapes` and `Complex 3D Patterns`); added `1°`
    (`360 × 181 = 65,160` samples) 3D pattern resolution with chunked BLAS
    far-field vectorization, step-scaled vectorized sidelobe detection, and
    clean 10° net lines over smooth 1° surfaces; moved `Apply elements` into
    the source buttons row on the `Elements` tab for uniform single-row parity
    with `Geometry`.
  - **2D chart 4-way panning, non-overlapping chart plates & 3D
    translucent stability:** added shared curve- and obstacle-aware
    `FreeSpacePlacer` ([chart_plates.py](src/emfieldbench/ui/chart_plates.py))
    and upgraded `PatternPlot`, `SmithPlot`, and `SweepPlotCanvas` with full
    4-direction panning (left/right/top/bottom drag + arrow keys, including
    synchronized vertical panning across `R`, twin `jX`, and `SWR` on `Sweep`
    and plain left-drag panning on `SmithPlot` without triggering accidental
    target scrubs), cursor-centered smooth wheel zoom on `PatternPlot` and
    `SmithPlot` (wheel zoom intentionally disabled on `SweepPlotCanvas`),
    interactive on-chart hover tracking, click-to-pin selected points along
    curves, and non-overlapping description plates (`Max`/`SL`,
    `Best SWR`/`Start`/`Stop`, `X=0` resonance, `min SWR`, `SWR 2:1 BW`, and
    pinned points); fixed `Viewport3D._render_current` to capture the live
    camera pose before re-rendering display toggles (`Translucent`, palette,
    mesh style, overlays) and wire-table selection changes so camera pose
    stays bit-identical, preserved the user's selected 3D sub-mode across
    preset switches without flashing `Wires` first, rendered native
    polygon-offset `1°` grid edges with adaptive `edge_opacity` so the `1°`
    net is crisp with zero z-fighting, and moved all PyVista/VTK scene
    construction (`pattern_scene`, `wires_scene`) strictly onto the GUI main
    thread with deferred `QTimer` worker draining — eliminating the macOS
    Cocoa VTK/QThread deadlock when loading `planar_spiral_70cm` and other
    multi-wire presets.
  - **Banner cleanup, mA/µA currents, batched VTK multi-wire rendering &
    linear progress bar:** removed the redundant top-banner state pill
    (`banner_badge`) and removed the `Editor` button bar from the 3D `Wires`
    chart tab; auto-scaled `Currents` colorbars and HUD readouts into `mA` /
    `µA` / `nA` / `A` while keeping canonical SI Amperes in scene data;
    batched multi-wire tubes, endpoint spheres, and 3D antenna overlays into
    minimal VTK actors and vectorized `formulation/radiation.py::_pattern_vector`
    with chunked BLAS + `p_rad` reuse in `analyze_all` (eliminating multi-second
    freezes on 61-wire `spherical_harmonic_70cm` and 81-wire
    `parabolic_dish_2450`, >20× faster Wires/Currents rendering); ensured
    selecting a heavy preset always computes a fast `10°` preview even if
    `1°`/`3°`/`5°` was previously active, fixed the heavy banner button
    (`Compute Full Sweep + 5° 3D`) to switch both combo and 3D diagram from
    `10°` to `5°`, and added real chunk-by-chunk linear progress indicators
    (`banner_progress` and `v3d_progress_bar`) driven by `ComputeWorker.progress`
    for `1°`, `3°`, heavy, and sweep calculations; expanded the 3D `Palette`
    selector to 15 curated EM/RF & scientific colormaps organized into 3 groups
    (`Perceptually Uniform`: `inferno`, `plasma`, `viridis`, `magma`, `cividis`;
    `Classic EM / Rainbow`: `turbo`, `jet`, `rainbow`, `nipy_spectral`,
    `Spectral_r`; `Diverging / Thermal`: `RdYlBu_r`, `coolwarm`, `hot`,
    `gnuplot2`, `YlGnBu`) with Retina gradient swatch previews
    (`make_cmap_swatch_icon`), and tagged all 6 heavy built-in presets
    consistently with `(Heavy)`.
  - **3D Ground plane visualization (On/Off) & 1-action Ground/Altitude
    controls:** added headless `antenna_altitude_m`, `set_antenna_altitude_m`,
    `wavelength_m`, `altitude_to_m`, `altitude_from_m`, `parse_altitude_to_m`,
    and `apply_ground_and_altitude` in `model/elements.py` (translating physical
    wire `z` coordinates relative to `z = 0` while keeping `add_height_m = 0`
    and auto-lifting `z <= 0` or `z = 0`-plane wires cleanly across all 39
    presets when switching to `real`/`perfect` ground); added `ground_plane_scene`
    (`view3d.py`) and a `Ground` On/Off toggle (`v3d_chk_ground`) rendering a
    translucent gridded `z = 0` ground plane + vertical altitude stem in
    `Wires`/`Currents` and a circular horizon ground disk in `Pattern 3D` while
    clipping ground-mode 3D radiation surfaces to the physical upper hemisphere
    (`z >= 0`, removing the invalid below-ground core sphere) and positioning the
    scaled antenna overlay cleanly above `z = 0` (with ground & altitude
    `h [m / λ]` in the 3D HUD); added a `"Ground"` label + 1-action Ground mode
    and `h` controls with synchronized `m` / `λ` unit selectors (plus direct
    `0.5λ` suffix input and dual-unit tooltips) on the 3D View toolbar, Geometry
    tab, and Hybrid 2D/3D Editor (with modal Undo/Redo), disabling inapplicable
    ground toggles, height inputs/units, and ground planes whenever
    `ground = free`.
  - **Ground-relative antenna orientation switcher & enhanced 3D Wires ground
    projection:** added headless `antenna_ground_orientation` (length-weighted
    wire covariance PCA), `rotate_antenna_3d`, and `set_antenna_orientation`
    (`parallel` ∥, `perpendicular` ⊥, `slant_45` ∠45°, `tilt_90`, `roll_90`,
    `turn_90`) in `model/elements.py` with automatic physical-clearance
    preservation above `z = 0` across all 39 presets × 3 ground modes; added a
    dedicated always-visible Ground, Altitude (`m` / `λ`), and `Orient` bar on
    the 3D View (`Pattern 3D`, `Currents`, and `Wires`), `rx`/`ry`/`rz` +
    `Orient` on the Geometry tab, and `Orient` + projected wire shadow on `z = 0`
    inside the Hybrid 2D/3D Editor (with modal Undo/Redo); upgraded 3D `Wires`
    ground visualization (`view3d.py`, `viewport_qt.py`) with exact orthographic
    wire shadows on `z = 0`, vertical height/elevation drop lines, dual-unit
    `m / λ` altitude stem labels, cardinal `+X / +Y` ground labels, broken-axis
    ground reference sheets for extreme far-field heights, and orientation angle
    readouts in the 3D HUD; fixed 1:1 physical antenna-to-height scaling across
    `Pattern 3D` (`wires_overlay_scene` exact 1:1 up to `6×` antenna span),
    `Wires`, and `Currents` (`ground_plane_scene` exact 1:1 up to `25×` span),
    and added smart bounds-aware camera tracking (`_adapt_camera_for_bounds` +
    explicit `show_grid(bounds=...)` + `reset_camera_clipping_range`) in
    `Viewport3D` so large altitude swings preserve viewing direction without
    stranding the camera or warping VTK axis text.
  - **IEEE polarization decomposition (V/H/RHCP/LHCP/AR), multi-port
    superposition, realistic radial star & Student preset group:** added
    `circular_components`, `axial_ratio_db`, `polarization_gain_db`,
    `polarization_summary_at`, and deterministic tie-breaking
    `canonical_peak_index` in `analysis/derived.py` under the frozen
    `e^{+jωt}` convention (`F_RHCP = (F_θ + j F_φ)/√2`,
    `F_LHCP = (F_θ − j F_φ)/√2`); added simultaneous multi-port current
    superposition (`Solution.currents_total` / `effective_currents()`) across
    all EFIE solvers (preserving the frozen M1 solo-column `Solution.currents`
    contract) and multi-port `accepted_power` summation in `fields/farfield.py`
    with JSON-safe peak polarization extras (`peak_ar_db`, `peak_pol_sense`,
    `peak_g_v/h/rhcp/lhcp`); added synchronized instant zero-re-solve `Pol`
    selectors (`Total`, `V (Eθ)`, `H (Eφ)`, `RHCP`, `LHCP`, `AR [dB]`) in both
    the 2D `Pattern` tab (with `Compare V/H · R/L` overlays, `3 dB CP` AR ring,
    and polarization badge) and `3D View` (`dBi` / `dBic` / `AR [dB]` lobe
    coloring, reversed AR colormap, active-polarization F/B, and `Pol:` HUD
    readout) with full EN/RU localization; replaced the closed zig-zag star in
    `build_star` / `add_star_element` / `AddElementDialog` with a realistic
    open-center radial multi-dipole star (single-feed wideband fan-star &
    `--phased` quadrature CP crossed-dipole Turnstile), added the resonant
    90°-phased RHCP `turnstile_2m` preset (40 built-in CLI-replay-verified
    presets), and reorganized `PRESET_GROUPS` so practical antennas stay in
    practical groups (`Wideband & 3D Practical`, `Directional beams`,
    `Verticals & ground-plane`) while 6 classroom/theory pattern-study presets
    sit cleanly in `Theory & Reference Shapes` at the bottom right above
    `Custom User Presets`.
  - **Collapsible persisted preset groups, CAD-style 3D Height indicator &
    Real-World Application presets library (51 built-ins):** upgraded
    `PresetComboBox` / `PresetItemDelegate` (`ui/controls.py`) with interactive
    collapsible/expandable group headers (`▾` / `▸` chevron, item count badge,
    collapsed active-preset `✓` indicator, click-to-toggle without closing the
    popup, and dynamic popup height resizing) persisted across sessions via
    `AppSettings.collapsed_preset_groups` (`settings.py`); separated the
    altitude stem out of `wires_overlay_scene` into a dedicated
    `height_indicator_scene` (`view3d.py`, `viewport_qt.py`) rendered in warm
    amber as a dashed CAD dimension line with T-cap witness ticks and an
    explicit `Height: <h> m (<h_wl> wl)` pill across `Pattern 3D`, `Currents`,
    and `Wires` so it is never mistaken for an antenna wire; added 6 new
    guarded real-world parametric builders + CLI `build` templates
    (`build_jpole` J-Pole & Slim Jim, `build_folded_dipole`, `build_ocfd`
    multi-band Windom, `build_lpda` Carrel physical twin-boom Log-Periodic
    Dipole Array, `build_qfh` Quadrifilar Helix, and `build_cloverleaf`
    3-lobe Cloverleaf / 4-lobe Skew-Planar Wheel) plus 11 solver-verified
    real-world application presets (`qfh_noaa_137`, `cloverleaf_5800`,
    `spw_5800`, `gps_l1_helix`, `adsb_1090`, `lora_868`, `lpda_uhf`,
    `folded_dipole_2m`, `ocfd_40_20_10m`, `jpole_2m`, `slim_jim_2m`) —
    expanding the CLI-replay-verified preset library to 51 designs.
  - **Unicode `λ` in VTK, 3D `Focus` mode, full-screen preset popup, Log
    separators & streamlined auto-apply Ground/Orient row:** rendered true
    Unicode `λ` / `θ` / `φ` / `µ` in 3D VTK labels & colorbars via matplotlib's
    bundled `DejaVuSans.ttf`, added a `Focus` toggle (`v3d_chk_focus`) on
    `Currents` & `Wires` tabs to frame antenna details tightly, upgraded the
    top `PresetComboBox` popup (`combobox-popup: 0;`) to span full screen
    height cleanly anchored below the HeaderBar with theme-calibrated Light
    hover, renamed the bottom reference group to `Theory & Reference Shapes`,
    appended a clean blank separator line (`_log_blank_line`) in `Logs` after
    every completed calculation (`analyze`, `solve`, `sweep`, `pattern`, `3d`,
    `match`, `optimize`, or error), removed the redundant `Apply ground` button
    so Geometry `Ground` / `h` / `εr` / `σ` / `Orient` controls auto-apply only
    when a value actually changes, moved `Orient` onto the same single row as
    capitalized `Ground` (`Земля` in RU), and removed redundant ground value
    controls from the `3D View` chart toolbar while keeping only the `Ground`
    visibility checkbox.
  - **Unified 5°/3°/1° full auto-compute, Full-Screen Chart & Detachable
    Multi-Monitor Results Window:** removed heavy-model deferral throttling,
    the `Compute Full Sweep + 5° 3D` banner button, and all `(Heavy)` preset
    tags/group naming (`High-gain & complex arrays`) so every preset computes
    full sweep + 3D at `5°` by default and preserves user-selected `3°` / `1°` /
    `10°` across preset switches with live linear progress indicators; added
    `Detach` / `Dock` (`Ctrl+Shift+D`) to pop `Results` out into an independent
    themed second-monitor window (`_DetachedChartWindow`, auto-re-docking on
    close or layout switch while Monitor 1 expands `Model & Solve` to 100%) and
    `Full Screen` / `Exit Full Screen` (`F11` / `Esc`) max-viewport chart mode
    working both attached (hiding chrome) and on the detached chart window;
    added cooperative worker cancellation (`ComputeCancelled`) and a 15-second
    delayed right-side banner `Stop` button (`banner_stop_btn`) for long-running
    calculations.
  - **Typed dependent-fields Build Antenna wizard (30 templates, zero JSON) &
    Tools audit:** replaced the legacy raw JSON kwargs dialog in
    `Tools ▸ Build antenna…` with `BuildAntennaDialog` / `AntennaBuilderWidget`
    ([build_dialog.py](src/emfieldbench/ui/build_dialog.py)) providing typed
    spinboxes, dropdowns, checkboxes, MHz/kHz/Hz frequency switcher with live
    `λ` readout, interactive Yagi element & Fan arm tables, live dependent
    fields (`ground_mode` → height/`εr`/`σ`, `arm_mode` → helix/radials), and
    live validation preview across all 30 parametric builders; integrated the
    same 30-template wizard directly into the Geometry & Modal Editor `+`
    dialog (`AddElementDialog`) with `Add wires to current antenna (X/Y/Z)`
    (`add_template_element`) and `Replace project` modes; audited and polished
    all remaining `Tools` dialogs (fixed `optimize_start` `res.swr`/`res.evals`
    logging bug, added smart band-aware initial bounds & doc refresh in
    `Optimize SWR`, live theme sync across all Tools dialogs, clean
    `QFormLayout` & placeholders in `HF calculators` / `Series ladder` /
    `Lossy pad`, and auto-recompute after applying match networks); restored
    full ground method labels (`Free space`, `Perfect (PEC)`, `Real (Fresnel)` /
    RU equivalents) in Geometry and Modal Editor; removed the separate
    `Transform` and `Apply edits` buttons so delta transforms (`dx`–`rz`) and
    single-click inline table edits (`wire_table`, `src_table`, `ld_table`)
    auto-apply and recalculate charts on change (silently ignoring unchanged
    values / `Esc` and reverting invalid input via the shared guards), while
    double-clicking a wire row opens the modal `Editor` without turning on
    inline cell editing; upgraded `Solve / Sweep`, `Settings`, and
    `Optimize SWR` solver method pickers (`BackendComboBox`) to display
    localized human-readable method names (`Auto (Best Verified MoM)`,
    `Dense MoM — Direct LU (FP64)`, `Mixed-Precision MoM (FP32 + FP64)`,
    `Matrix-Free MoM — GMRES Iterative`, `Hierarchical MoM — H-Matrix (ACA)`,
    `External NEC-2 Engine (nec2c)`) while keeping canonical CLI codes; removed
    the redundant separate `Solve` and bottom `Plot Smith chart` buttons from
    `Solve / Sweep` (using HeaderBar `▶ Solve` and the live `Smith` tab) and
    made `sweep_table` read-only; upgraded the `Elements` tab with clear
    `Feed Sources` / `Lumped Loads` headers, typed zero-JSON `SourceEditDialog`
    and `LoadEditDialog` (`elements_dialog.py`, with live RLC impedance and
    LC-trap resonance readouts), single-click inline edit vs. double-click
    dialog disambiguation, and immediate auto-apply on add/edit/remove (removing
    the separate `Apply elements` button); consolidated `Tools ▸ Build antenna…`
    and Geometry / Modal Editor `+` into one single wider merged wizard
    (`AddElementDialog` + `ElementPreviewWidget` in
    [element_preview.py](src/emfieldbench/ui/element_preview.py)) featuring a
    live interactive 3D/XY/XZ/YZ geometry preview on the left (showing new wires
    with optional dimmed existing-antenna context, feedpoint markers, ground
    plane, and axis triad), a top `Add to current antenna` (default) |
    `Create new antenna` action switcher, and one unified categorized 34-item
    selector (4 basic wire elements + all 30 parametric antenna templates with
    zero duplicates); upgraded 3D Pattern ground-mode framing and camera
    navigation ([view3d.py](src/emfieldbench/ui/view3d.py),
    [viewport_qt.py](src/emfieldbench/ui/viewport_qt.py),
    [main_window.py](src/emfieldbench/ui/main_window.py)): clipped `reference_net_scene`
    to `z >= 0` over PEC/real ground and shifted default + `ISO`/`XZ`/`YZ`
    camera bounds and focal point cleanly into the upper hemisphere (`z_c > 0`),
    added free scene panning (Right-drag pan, `[Orbit | Pan]` toolbar toggle,
    Shift+drag, and Arrow-key panning with `Space` mode switch), one-click
    `Peak` main-lobe framing (`P`, moving the orbit pivot onto the main beam),
    and an `Ortho` parallel-projection toggle; added external solver
    availability gating and one-click `nec2c` management
    ([engine.py](src/emfieldbench/solver/nec2c/engine.py),
    [controls.py](src/emfieldbench/ui/controls.py),
    [settings_dialog.py](src/emfieldbench/ui/settings_dialog.py),
    [main_window.py](src/emfieldbench/ui/main_window.py),
    [optimizer_dlg.py](src/emfieldbench/ui/optimizer_dlg.py)): when `nec2c` is
    not installed, `External NEC-2 Engine (nec2c)` is disabled and grayed out
    (`— Not installed` / `— не установлен`) across `Solve / Sweep`, `Settings`,
    and `Optimize SWR` (automatically falling back to `auto` if removed while
    selected), while `Settings` now provides a live `External NEC-2 Engine
    (nec2c)` status row with one-click `Install` (downloads and compiles
    upstream public-domain `KJ7LNW/nec2c` into the per-user EMFieldBench bin
    directory with no sudo or autotools) and `Remove` (cleanly deletes only
    EMFieldBench-managed binaries while leaving system `PATH`/`EMFIELDBENCH_NEC2C`
    installs untouched); added high-accuracy built-in Galerkin MoM v2 solver
    (`galerkin_dense`, formulation `AFB-EFIE-GALERKIN-2.0` in
    [galerkin.py](src/emfieldbench/formulation/galerkin.py),
    [sommerfeld.py](src/emfieldbench/formulation/sommerfeld.py),
    [galerkin_dense/backend.py](src/emfieldbench/solver/galerkin_dense/backend.py))
    using continuous piecewise-linear rooftop basis functions with zero open-end
    current (eliminating the `+1`-segment `O(1/N)` elongation of Pulse v1),
    exact KCL at arbitrary junctions, closed-form static near-singularity
    extraction (`arcsinh`), PEC grounded monopoles, exact Galerkin Sommerfeld
    real-ground remainder, and energy-conserving lumped loads — achieving
    NEC-2-class `O(1/N^2)` accuracy on coarse meshes (`yagi_5el_20m` `seg=19`:
    `40.34 − 28.98j Ω`, `9.23 dBi`, F/B `16.7 dB` vs `nec2c` `40.56 − 27.69j Ω`,
    `9.24 dBi`, F/B `17.0 dB` in ~3 ms); fixed `nec2c` card generator bugs
    ([cardgen.py](src/emfieldbench/solver/nec2c/cardgen.py),
    [punch.py](src/emfieldbench/solver/nec2c/punch.py),
    [backend.py](src/emfieldbench/solver/nec2c/backend.py)): switched PEC
    ground from erroneous `GN 0` (finite ground `NaN`) to `GN 1` (+ `GE 1` for
    ground-contact monopoles), fixed `>120`-char `GW` line overflow on
    `biquad_2450`, and added `LD 4` lumped-load + multi-source `EX` support so
    all 51/51 built-in presets solve in both `galerkin_dense` and `nec2c`; added
    a bilingual side-by-side `Compare Solvers…` dialog
    ([compare_dialog.py](src/emfieldbench/ui/compare_dialog.py), accessible
    from `Solve / Sweep` `Compare…` and `Tools ▸ Compare Solvers…`) with live
    `ΔZ` / `ΔGain` readouts, optional `2×` mesh convergence check, and 1-click
    `Use Selected Method`; set `galerkin_dense` as the default solver method for
    new GUI sessions (`AppSettings.default_backend` & `Reset to Defaults`, while
    keeping CLI / M1–M9 benchmark parity on `reference_dense`) and refined the
    default segmentation of multi-wavelength presets (`dipole_35wl_20m` → 105,
    `vbeam_ground_20m` → 61/leg, `vbeam_25wl_20m` → 75/leg, `~30 seg/λ`) for
    out-of-the-box convergence across all 51 built-in presets; added next-generation
    **PWS Exact-Kernel MoM** (`galerkin_pws`, formulation `AFB-EFIE-PWS-3.0` in
    [pws.py](src/emfieldbench/formulation/pws.py),
    [galerkin_pws/backend.py](src/emfieldbench/solver/galerkin_pws/backend.py))
    combining Piecewise-Sinusoidal (`sin(kΔ)`) standing-wave Galerkin basis
    functions with exact elliptic-integral (`scipy.special.ellipk`) cylindrical
    surface-kernel integration + closed-form logarithmic singularity extraction
    (20× lower coarse-mesh reactance error on multi-wavelength wires, solving all
    51/51 presets in 1.09 s with `3.48%` median `|ΔZ|/|Z|` vs `nec2c`) and set
    `galerkin_pws` as the new default GUI solver while marking legacy Pulse v1
    methods `(Experimental)`; added **finite wire & surface conductivity
    skin-effect loss** ([conductor.py](src/emfieldbench/formulation/conductor.py):
    exact Schelkunoff/Bessel `I₀(γa)/I₁(γa)` wire internal impedance + metallic
    sheet `Z_s`, backward-compatible `SolveSetup.wire_conductivity_s_per_m`
    omitted when PEC, NEC-2 `LD 5` export, Geometry `Wire` material picker for
    PEC/Copper/Aluminum/Brass/Stainless Steel with Undo/Redo, and live
    `Efficiency η` readout in `Solve Results`); added built-in **Full-Wave 3D
    Surface MoM (RWG)** (`rwg_surface`, formulation `AFB-EFIE-RWG-3D-1.0` in
    [rwg.py](src/emfieldbench/formulation/rwg.py),
    [rwg_meshes.py](src/emfieldbench/formulation/rwg_meshes.py),
    [rwg_surface/backend.py](src/emfieldbench/solver/rwg_surface/backend.py))
    implementing Rao–Wilton–Glisson (1982) triangle-mesh EFIE with exact Wilton
    (1984) `1/R` singularity extraction, PEC image ground, and metallic sheet
    loss — solving both extruded 3D wire tubes (matching `nec2c` on `dipole_20m`,
    `vertical_20m`, `yagi_5el_20m`, and `folded_dipole_2m`) and 5 solid 3D
    metallic surface antennas (Air-Dielectric Microstrip Patch over Finite 3D
    Ground, Solid Bowtie Plate, Solid Strip Dipole, Solid 90° Corner Reflector,
    Solid Parabolic Dish) unified directly into the main workbench (removed the
    redundant standalone `Tools ▸ 3D Surface / Patch Solver…` dialog; added
    backward-compatible `SurfaceSpec` on `AntennaModel`, CLI `emfieldbench build
    surface`, 5 built-in presets under *3D Solid Surfaces & Patch Antennas*,
    inline Geometry 3D Surface Parameters editor with Undo/Redo & `Reset λ
    Defaults`, automatic `rwg_surface` solver selection with wire-only method
    gating, native PyVista 3D triangle mesh + `|J_s|` surface-current rendering
    and `Pattern 3D` solid antenna overlay, full 2D/3D Pattern, Smith, and
    frequency sweep support, and `+` wizard integration), plus upgraded
    `Compare Solvers…` to benchmark all 5 engines side by side
    (sorted with Reference first, then best-to-worst by `|ΔZ|`); added
    first-principles **flat metallic wire end-cap physics** (`add_wire_end_caps`
    with exact `sinh`-substituted disk-to-cylinder scalar coupling and uniform
    disk self-energy `16/(3πa) − jk` in `galerkin_pws` and `galerkin_dense`, plus
    exact Schwarz–Christoffel conformal capacitance radius and closed end-cap
    triangles in `rwg_surface`), cutting 51-preset median `|ΔZ|/|Z|` vs `nec2c`
    to `2.87%` and eliminating the `-4.5 Ω` reactance / `2.5 dB` shorter `-X`
    rear-tail offset on thick UHF Yagi rods (`yagi_10el_70cm` now agrees within
    `0.19 Ω` and `0.13 dB` on the `180°` tail across `nec2c`, `galerkin_pws`,
    `galerkin_dense`, and `rwg_surface`).
  - **Preset defaults, custom `+`/`−` presets, Documents-folder project
    workflow, grouped Internal/External solvers, CUDA gating & editable tool
    paths:** kept the HeaderBar `+`/`−` custom preset add/remove controls (plus
    `File ▸ Save current as custom preset…` and delete confirmation for user
    presets while protecting built-ins); selecting any preset always resets
    geometry, frequency, `Zref`, sweep range/points (`11`), transform fields,
    altitude unit (`m`), 2D cut, polarization (`Total`), overlay toggle, and
    wire material back to clean preset defaults, while subsequent edits track as
    a new unsaved `Untitled Project*` (with `*` dirty indicator, synced live
    freq/`Zref` on save, and Save/Discard/Cancel close prompt on interactive
    launches) while keeping the top preset selector showing the last selected
    preset; aligned project `New`/`Open`/`Save`/`Save as…` with default Documents-folder
    `Documents` folder convention (`default_documents_dir()`, keeping project
    paths separate from `last_export_dir`, smart default `.emfb.json` names, and
    `.maa` import via Open); fixed macOS `Settings` `Browse…` cancel focus
    handling and routed all modeless dialog launchers through `_present_dialog()`
    so dialogs always raise & activate cleanly; split every solver `Method`
    combo (`Solve / Sweep`, `Settings`, `Optimize SWR`) into **Internal
    Solvers** (top) and **External Solvers** (bottom) with `NEC-2 / nec2c
    (External)` (`NEC-2 / nec2c (внешний)` in RU); added `gpu_dense`
    (`GPU Dense MoM — CUDA (Experimental)`) with live CUDA detection
    (`cuda_status` / `is_cuda_available` in
    [device.py](src/emfieldbench/solver/gpu_dense/device.py)) automatically
    disabling & graying out CUDA on macOS and non-CUDA Linux/Windows hosts;
    added editable persisted `nec2c_path`, `brew_path`, and `git_path` fields
    with `Browse…` pickers and live status hints under `Settings ▸ External
    Solvers & Tool Paths` ([settings.py](src/emfieldbench/settings.py),
    [engine.py](src/emfieldbench/solver/nec2c/engine.py),
    [settings_dialog.py](src/emfieldbench/ui/settings_dialog.py)), plus Windows
    MSYS2/MinGW-w64 compiler discovery and `git clone` fallback in
    `install_nec2c`.
- M9u (fix, motivated by the user's first on-screen macOS run): the
  3D viewport's WHOLE GL branch was untested code — every CI run is
  offscreen, and on the Mac it showed the fallback label. Three
  real bugs, all on the previously-dead path: (1) pyvistaqt >= 0.9
  interactors ARE the plotter (no .plotter attribute — the old
  hasattr check always failed); (2) pyvista >= 0.49 refuses to wrap
  bare lists in add_points (handles crashed); (3) no deterministic
  honesty gate — Viewport3D now refuses the offscreen Qt platform
  explicitly instead of pretending VTK might work. Fixed in
  ui/viewport_qt.py; verified RENDERING on macOS (Apple Silicon,
  VTK 9.7/Qt 6.12) and gated by a new on-screen end-to-end test
  (real GL context + scenes + handles) that skips honestly on
  headless CI — the skip bucket is now 26, named. Lesson recorded:
  a fallback path exercised by 100% of tests is a code path tested
  by ZERO of them.
- M9t (harvest from an external MININEC-style prototype the user
  supplied): physics-layer negative pair — the tamper gate proving
  our power/passivity gates are NOT vacuous. Flipping the kernel
  conjugation against the phasor coefficients (k → −k, ω kept: the
  classic exp(±jωt) convention mix-up) drives P_accepted negative,
  gated. The prototype's literal tamper (freq → −freq = conj(Z))
  is REFUTED and gated as such: Re(V/I) is conjugation-invariant
  for real excitation, so their premise tests nothing — Zin_tampered
  == conj(Zin) exactly. What did NOT transfer (documented, not
  guessed): MININEC node-collocation formulation (conflicts with
  frozen AFB-EFIE-PULSE-1.0 and the immutable cards; its own Zin
  oracle is looser than our analytic + nec2c + card gates), the
  seg/radius<2 warning (we hard-guard ≥8), and the λ/10 coarse
  advisory (we already warn at Δ>λ/4 with pinned gates and frozen
  §7 constants — threshold philosophy, not a missing feature).
- M9s: preset library + dual side-panel workbench layout. Core
  presets.py (headless): 12 grouped built-in designs that REBUILD
  through the guarded builders at the solver-measured physics
  anchors (never dead JSON), and user presets storing FULL
  validated documents (from_dict guards on save AND load;
  malformed stores refuse to half-load). THE honesty gate: every
  built-in's printed CLI command is replayed through the real CLI
  parser and must hit the SAME model hash — the specs card is not
  decoration (floats print via repr for exact round-trip). CLI
  `presets list|show|build|save|rm`; GUI Presets tab with grouped
  combo + honesty card (badge/summary/specs/$cli), Load/Save/
  Delete (built-ins protected). Layout: work area is now a
  left-work / right-charts QSplitter with captioned WorkPanes
  (split left-work / right-charts layout) and
  the transcript as a bottom panel — log semantics unchanged.
- M9r: lossy-pad match — one series r+jX lands Zin EXACTLY on zref
  (fresh-solve verified, rel err ~3e-13 measured on the 2 m deck),
  and the EFFICIENCY is reported, never hidden: the deck pads to
  50 ohm at 3.4% efficiency (96.6% dissipated — that is the honest
  headline). Refusal by physics, gated: when Re(Zin) > zref a
  series pad cannot help (it only raises Re; lowering needs a
  shunt arm the wire kernel does not model) — refused with the
  reason, not approximated. CLI `match --pad`, GUI Tools ▸ Lossy
  pad…, verified-before-Apply + hash-pin + undo as everywhere.
- M9q: series-ladder wiring in the GUI — Tools ▸ "Series ladder
  (reactances)…": target Zin, pulse positions (defaults derived from
  the source wire: 25%/75% along it) and the solve budget are user
  inputs; Run shows the per-element x and the FRESH-SOLVE-verified
  Zin, and Apply only arms after that verification. The applied
  document is bit-identical to the core path's (deterministic;
  gated), hash-pinned against staleness, undoable through the one
  guarded path. Small-deck refusal is fast (measured ~0.1 s at the
  default budget) and honest: Apply never enables.
- M9p (spike, result POSITIVE with honest limits): series-LADDER
  matching — several lossless reactances at DISTINCT wire pulses.
  Position-dependent coupling moves Re(Zin) (60.8 → 50.0 measured,
  series-only), which one element provably cannot. Sensitivities
  are probed by unit-reactance SOLVE passes (no analytic antenna
  model), Newton with recomputed Jacobian + backtracking, final
  fresh-solve verification or refusal. MEASURED COST stated:
  ~80 solver passes for a full 50-ohm match (LM measured ~126 —
  the cost surface IS a valley; no optimizer magic claimed).
  Unreachability quantified as PHYSICS, not optimizer failure:
  the 2 m deck's |dRe/dx| is ~1e-4 per ohm — electrically-small
  antenna territory; refusal is gated and honest. GUI wiring:
  follow-on (spike lives in core + CLI).
- M9o: drag-scrub on the chart — press (one solver pass captures
  the base Zin), move (LIVE proposal from pure circuit math, ZERO
  solver calls, labelled "NOT verified yet" and Apply CANNOT arm),
  release inside the disc (solver verification arms Apply). A
  release outside aborts cleanly. Chose "no solver mid-drag" over
  "throttled solver": nothing unverified can ever look verified.
- M9n: interactive chart redesign — click a target on the Smith
  chart; the required ONE series r+jX element is computed, REFUSED
  by name when it would need negative resistance (non-passive — the
  load guards decide, we don't pretend), and VERIFIED by a fresh
  solve (rel err <= 1e-6) before the Apply button enables. The
  applied document is bit-identical to the core path's
  (ULP-honest: the comparison follows the exact inverse-transform
  arithmetic the widget performed), undoable through the shared
  guarded path; a mutated document makes the candidate stale and
  the Apply refuses.
- M9m: match candidate ON the Smith chart — the advisor's document
  is RE-SWEPT by the real engine on the same grid (dashed trace,
  gold design-frequency marker) and hash-pinned: if the current
  model differs from the one the advisor saw, the candidate is
  dropped (gated). Never an interpolated or in-place fiction; a
  refused candidate re-sweep logs and skips honestly.
- M9l: Smith chart view of the sweep (Solve tab ▸ Plot Smith chart) —
  QPainter canvas, no new dependencies, pattern_view's seam doctrine:
  the plotted gammas ARE the engine sweep dataset (pinned rel
  1e-12), the chart math is gated against hand-computed reflection
  coefficients (z=jX sits ON |Γ|=1 exactly), passive solutions never
  leave the unit disc (outside-count in the footnote, no silent
  clipping), a document mutation provably invalidates the stale
  plot, and RU chrome passes the leak scan.
- M9k: matching advisor (CLI `match` + GUI Tools ▸ Match advisor…) —
  SERIES-REACTANCE only, and honestly so: the frozen M2b load
  semantics make an rjx load on the source pulse PORT-TRANSPARENT —
  Zin_after == Zin_before + jX exactly — a fact pinned by an exact
  gate, not assumed. The value is chosen by the solver (secant
  fallback for future perturbing backends) and verified by a fresh
  solve; already-resonant is an honest no-op (no zero load added);
  multi-source / existing-load / budget refusals change nothing.
  L/pi/T networks with shunt arms need a two-terminal path to ground
  the wire kernel does not model: refused with reason, never
  approximated. One wrong assumption caught mid-slice: I called the
  raw 2 m deck "anchored resonant" — the anchor is the OPTIMIZED
  deck; the gate now asserts the raw deck really is far off
  resonance and gets a real match through the guarded GUI path.
- M9j: more builder forms — vquad, triangle (delta), fan, gp,
  inverted-V, inverted-L (CLI + GUI + core). Three findings kept in
  the record: (1) radials ON real ground are formulation-degenerate
  here — the reflection path refuses contact, the Sommerfeld path
  refuses edges lying in the plane (R1=0 divergence, momwire makes
  the same refusal) — so build_gp emits ELEVATED radials (validated
  M2d-A clearance class) and refuses on-ground layouts BY NAME at
  build time; (2) the textbook "top-loading makes an inverted-L less
  capacitive" shorthand was REFUTED by our own solves at these
  dimensions (the vertical section dominates) — inverted-L gates are
  sign-agnostic coupling gates, the refutation is documented;
  (3) CLI --seg defaulted to -1/taper which silently overrode the
  builders' odd-count defaults — fixed to "omit = builder default".
  Physics gates are independent expectations: loop radiation
  resistance orientation invariance (measured 0.3% agreement),
  small-loop inductive input, inverted-V feed-resistance drop
  (76.7 → 38.4 Ω, textbook), exact junction clusters, coupling
  presence. The thin-wire §7 guard also refused a micro-length test
  probe — guard right, probe wrong.
- M9i: parametric builders (core `model/builders.py` + CLI `build`
  subcommand + GUI Tools ▸ Build antenna…) — dipole, loop, vertical,
  Yagi. The schema guards ARE the builder contract (every template
  returns `from_dict(...)`), and two findings are kept in the record:
  the book shorthand defaults were WRONG against our own measurements
  (0.47λ default dipole came out +31 Ω imaginary; geometric λ/4
  monopole was strongly inductive at 556+j1187) — defaults now use
  the SOLVER-MEASURED resonance 0.4745λ (and half of it for the
  monopole), and SEG defaults are ODD because the frozen §5 audit
  rule rejects centre pulses on even auto-N wires. Physics-window
  gates (never tuned-to-output): junction exactness, image-theory
  factor ~2, parasitic coupling > 10 Ω shift, refusal-by-name,
  determinism, and GUI build == core build model hash exactly.
- M9h: GUI Elements tab — sources (wire/pulse/V/phase) and loads
  (kind/JSON params) edited in the workbench through the shared
  guarded commit; tables are a VIEW over the schema (garbage pulses,
  invalid trap params and feed removal are refused BY NAME and the
  tables revert); the equivalence gate pins a GUI-built document to
  BIT-IDENTICAL solve results vs the core-built equivalent.
- M9g: 3D viewport editing — drag wire endpoints in the PyVista
  viewport. Doctrine keeps it honest: the whole edit path (handle
  projection, 12-px pick, screen-plane drag, guarded commit) is PURE
  DATA, gated headless without any GL; the VTK interactor style only
  forwards pointer events into it where windowed GL exists. Refused
  drags (e.g. zero-length) change nothing and push no history;
  successful drags commit through the shared apply_candidate path and
  undo exactly. v1 drag plane = screen plane through the grabbed
  endpoint; axis-lock/snap in 3D: follow-on.
- M9f: modal wire editor — three 2D projections (XY/XZ/YZ) with
  draggable endpoint handles, numeric fields, grid step + snap,
  connect-to-nearest (EXACT-XYZ junction equality, asserted with ==),
  split-into-N. Two real findings surfaced by the guards during the
  slice: split initially broke the C0 centre-pulse audit rule (even N
  → refusal — the first sub-wire now preserves the feed wire's id AND
  odd manual count), and connect refuses to pollute history when the
  junction already exists. All commits share one guarded path
  (apply_candidate) with the M9d undo history.
- M9e: GUI optimizer window (Tools ▸ Optimize SWR…) — thin shell over
  the frozen M8b contract: bounded endpoint params, every evaluation
  a full gated solve (history rows == engine eval count), budget
  overrun a visible refusal that applies nothing, displayed best is
  the fresh verification solve (gated at the M8b 10.1254 m = 0.4745 λ
  anchor), Apply-best routed through the M9d undo history, and the
  exact CLI line logged.
- M9d: deep wire editing — undo/redo (bounded snapshot history,
  hash-exact round-trips, refusals push nothing), add wire (extends
  the feed wire at an exact-XYZ junction), delete wire (a wire a
  source/load references is refused BY NAME, never re-pointed),
  rigid rotate-about-z + translate; every path runs the solve's own
  guard chain, and the transform gate is a PHYSICS gate: Zin of the
  free-space deck invariant under rigid motion (rel < 1e-9).
- M9c: GUI i18n — EN/RU workbench chrome (Tools ▸ Language live
  switch, `gui --lang`), HF-calculator and 2D-canvas prose translated;
  action log + core diagnostics English BY DECISION (CLI-parity
  transcript); verification layer 5 leak scan ACTIVE
  (`test_m9c_i18n.py`): catalog parity, Cyrillic-or-whitelisted-token
  rules, anti-hiding whitelist audit, bidirectional live widget scans.
- M9a: verification-pyramid audit (`docs/VERIFICATION.md`),
  validated-model envelopes (`docs/VALIDATED_MODELS.md`), CI gui-smoke
  extension + packaging job — with open gaps stated, not papered over
  (i18n leak scan pending i18n; hosted CI run pending hosting; native
  installers not built).

## M8 — Product GUI, editors, interop, optimizer (all landed)

- M8a `nearfield` CLI: points/box window, ground masking as visible
  masked-invalid rows, canonical long-form CSV — its gates caught and
  fixed an M2a-era writer bug that had silently dropped every H
  component row from CSV exports.
- M8b `optimize`: bounded wire-coordinate SWR optimization; every
  evaluation is a full gated solve; resonance cross-verified against
  an independent Im(Z)=0 root (0.06 mm agreement; 0.4745 λ measured).
- M8c `convert`: clean-room `.maa` ↔ project interop (both surveyed
  structural variants; honest-report contract; L/C loads refused by
  name; round-trip pinned at identical model hashes).
- M8d `gui` workbench: project I/O incl. `.maa`, worker-thread
  solve/sweep with the auto-policy reason displayed, 2D polar pattern
  cuts gated against the canonical dataset, parity log; PyVista 3D
  viewport deferred honestly (not pinned in dev env).
- M8e `report`: bilingual (EN/RU) vector PDF dossier + PNG/SVG
  figures; one-payload contract (`--json` prints exactly what the
  dossier renders); matplotlib pinned as core dependency.
- M8f wire editor (in-table): apply runs the same guard chain a solve
  runs (from_dict → audit → discretization); refusal reverts the
  table — no partial state reaches a solve.
- M8g Tools ▸ HF calculators: closed-form v1 surface with
  hand-computed gates; solver-vs-calculator anchor documented.
- M8h packaging smoke: build → fresh venv → installed console script
  runs headless CLI; PySide6 provably absent from the base install.

## M7 — Algorithm bake-off + solver selection

- Measured decision deck (`benchmarks/bakeoffs/`), frozen `auto`
  policy + audit trail, `docs/SOLVER_SELECTION.md`, reproducible
  dashboard artifacts.

## M6 — Hierarchical prototype (+ self-audit #37)

- Single-level H/ACA with **exact-operator polish and exact residual
  gate**; measured far-block rank stability vs N; memory 9.3× below
  dense at N=6401.
- **Register #37:** the M5 wall-time column was a broken bench
  artifact — retracted; matrix_free is ~130× slower wall-time than
  dense LU on this CPU; timing gates now use structural inequalities
  only.

## M5 — Matrix-free iterative (Strategy D)

- GMRES(m=30) + band LU over the tiled frozen-kernel operator
  (byte-identical kernel source); measured scaling and the memory
  story (Z never materialized).

## M4 — Mixed precision (Strategy C)

- TF32/BF16/FP16-mode factorization + FP64 refinement; accuracy
  envelope vs conditioning measured; only modes passing all checks
  promoted (`docs/MIXED_PRECISION.md`).

## M3 — GPU baseline (Strategy B)

- `gpu_dense` via lazy CuPy import; bitwise-verified frozen-kernel
  refactor so CPU/GPU share one kernel source; honest rc-3 refusals
  on CUDA-less machines; 4090 runbook ready (`docs/GPU_BASELINE.md §3`).

## M2e — NEC-2 engine adapter (Strategy H spike)

- `nec2c` subprocess backend (never bundled) + `nec-export`; live
  cross-solve gates behind `EMFIELDBENCH_NEC2C=…`; refuted variants
  registered (incl. #31: nec2c NAN on some PEC configs).

## M2d-A/B — Ground models

- Real ground with Fresnel reflection-coefficient fields + PEC-image
  Z (PEC-image semantics); Sommerfeld composed ground (NEC2 gn-2
  semantics) with its own composition inside Z.
- Fix: near-field adaptive bisection mis-pairing (latent since M2a).

## M2a–M2c — Field engine, loads, tapering

- Far/near field engine on the canonical `FieldDataset`, derived
  analysis, sweeps, CSV/Touchstone/JSON exports (cards 004–005).
- Signed pulse offsets + rjx/LC/S loads, passivity enforced (card 006).
- Tapered wire segmentation, frozen OK1M recipe, full SEG code set
  (card 007).

## M1 — Formulation frozen

- `AFB-EFIE-PULSE-1.0` (NUMERICAL_CONVENTIONS §4) + dense CPU FP64
  reference solver; analytic/NEC/paper cross-validation
  (`docs/M1_VALIDATION.md`).

## M0 — Foundation

- Repo, packaging (uv+hatchling), CI, `.emfb.json` schema v0, CLI/GUI
  skeletons, numerical conventions, benchmark-card format,
  dependency/license inventory.
