# EMFieldBench — Components & Modules Reference (`v0.3.0`)

Complete file-by-file catalog of `src/emfieldbench/`, `native/emfieldbench_native/`, and `packaging/`. All modules outside `ui/` are strictly **headless** (zero `PySide6`, `pyvista`, or `vtk` imports).

---

## 1. Top-Level Entry Points & Configuration (`src/emfieldbench/`)

| Module | Responsibility & Key Symbols | Paired Tests |
|---|---|---|
| `__init__.py` | Package version (`__version__` = `0.3.0` from `importlib.metadata` / fallback). | `test_m8h_packaging.py` |
| `constants.py` | Physical constants (`C0`, `MU0`, `EPS0`, `ETA0`). | `test_constants.py`, `test_m1_*.py` |
| `cli.py` | Complete **35-subcommand** headless CLI (`new`, `build`, `presets`, `import-mesh`, `solve`, `farfield`, `sweep`, `nearfield`, `match`, `optimize`, `convert`, `report`, `export`, `nec-export`, `bench`, `bakeoff`, `check`, `info`, `rev`, `check-limits`, `feedline`, `s-params`, `tdr`, `param-sweep`, `tolerance`, `pattern-waterfall`, `vna-import`, `align`, `verify-mesh`, `trust-audit`, `hw-bench`, `materials`, `mie-rcs`, `mcp`, `gui`). | `test_cli.py`, `test_m8*.py`, `test_revisions.py`, `test_limits.py`, `test_postproc_trio.py`, `test_multiport_mimo.py`, `test_tdr.py`, `test_param_scrub.py`, `test_tolerance.py`, `test_rew_ui_features.py`, `test_vna_alignment.py`, `test_afb14_trust_convergence_benchmarks.py`, `test_afb15_dielectric_mom.py`, `test_mcp_server.py` |
| `mcp_server.py` | MCP server (`emfieldbench mcp`, `emfieldbench-mcp`) over `stdio` / `streamable-http` / `sse` + 1-click installer CLI exposing **26** unified EM tools, **5** live RF guide resources, and **9** workflow prompts (`[ai]` extra). | `test_mcp_server.py` |
| `presets.py` | **113** grouped built-in presets across **11** engineering categories (incl. 14 `Trusted` `Dielectric & PCB Substrates`) + custom user presets (`BUILTIN_PRESETS`, `PRESET_GROUPS`, `find_preset`, `preset_document`, `save_user_preset`, `delete_user_preset`). | `test_parametric_curves_and_presets.py`, `test_satcom_spacecraft_presets.py`, `test_driven_arrays_and_patch_presets.py`, `test_airborne_radar_presets.py`, `test_afb15_dielectric_mom.py` |
| `preset_references.py` | Literature benchmark reference targets (`preset_reference_spec`) displayed in Compare Solvers. | `test_audit_regressions.py` |
| `settings.py` | Persistent user settings (`AppSettings`: `left_panel_mode="help"`, `right_panel_mode="copilot"`, 5 themes + 8 color schemes, `cpu_threads`, `max_surface_rwg_edges` `6000..32000` default `8500`, `ai_opencode_config`, `ai_workspace_dir`, `ai_permissions`, `suppress_cuda_prompt`). | `test_gpu_metal_and_ui_stage1.py`, `test_ground_presets_and_popup_hover.py`, `test_cpu_parallel.py`, `test_mcp_server.py` |
| `runtime.py` | Frozen PyInstaller / portable runtime helper (`is_frozen`, `is_portable_mode`, `portable_data_dir`, `ui_assets_dir`, `ensure_utf8_stdio`, `configure_portable_environment`). | `test_runtime_portable.py` |

---

## 2. Core Runtime, Native Rust & Domain Model (`core/`, `native/`, `model/`, `discretization/`, `operators/`)

| Module | Responsibility & Key Symbols | Paired Tests |
|---|---|---|
| `core/native_rust.py` & `native/emfieldbench_native/` | Zero-dependency `std` Rust `cdylib` (ABI v3: `src/{lib,pool,rwg,rwg_hmat,pws,sommerfeld,farfield,radiation}.rs`) loaded via zero-copy `ctypes` with automatic pure-Python fallback (`EMFB_NATIVE_RUST=0`) — accelerates 3D RWG, PWS, Sommerfeld `Q`, 3D H-Matrix, `matrix_free`, and 3D far-fields at `< 1e-12` FP64 parity. | `test_native_rust.py`, `test_rwg_hmat_solver.py` |
| `core/parallel.py` | Pure-stdlib headless multi-core CPU worker pool (`parallel_for_ranges`, `parallel_map`, `get_cpu_threads`, `set_cpu_threads`, `resolved_cpu_workers`, reentrancy guard, `EMFB_CPU_THREADS`). | `test_cpu_parallel.py` |
| `core/revisions.py` | Headless in-file Git-like revision control (`commit_revision`, `create_branch`, `checkout_revision`, `diff_revisions`, `list_revisions`, `is_dirty`). | `test_revisions.py` |
| `model/document.py` | Strict schema-validated project model (`AntennaDocument`, `ProjectMeta`, `GroundSpec`, `SolveSetup` incl. `limits`, `AntennaModel`, `Wire`, `Source`, `Load`, `SurfaceSpec`, `SurfaceSubstrateSpec`, `ParametricSpec`, `_no_unknown_keys`, `audit()`). | `test_schema.py`, `test_revisions.py`, `test_limits.py`, `test_afb15_dielectric_mom.py` |
| `model/errors.py` | Named headless error hierarchy (`ModelGuardError`, `ProjectFileError`, `ComputeCancelled`). | `test_schema.py`, `test_param_scrub.py` |
| `model/hashing.py` | Canonical JSON serialization & `document_model_hash()` (raw 64-char SHA-256 hex). | `test_schema.py` |
| `model/builders.py` | Parametric antenna & array builders (**34** `build` templates: 32 wire/array incl. 16 phased-array architectures + `surface` [25 3D kinds] + `aesa-custom` 1..12 rings). | `test_parametric_curves_and_presets.py`, `test_array_taper.py`, `test_driven_arrays_and_patch_presets.py` |
| `model/circuit.py`, `model/elements.py` | Headless circuit schematic IR and wire dimension helpers (`wire_real_dimensions`). | `test_audit_regressions.py` |
| `model/ground_presets.py` | **10 ITU-R P.527** real-world ground terrain profiles (`GROUND_PRESETS`, `ε_r`, `σ`). | `test_ground_presets_and_popup_hover.py` |
| `model/parametric.py` | Parametric curved-wire & mesh-surface generators (`regenerate_parametric_wires`). | `test_parametric_curves_and_presets.py` |
| `discretization/segment.py`, `operators/junction.py` | Thin-wire segmentation, tapered meshing, pulse codes (`C0`, `B±k`, `E±k`), validity guards, and exact KCL junction basis builder. | `test_m1_*.py`, `test_pws_iterative_hmat.py`, `test_audit_regressions.py` |

---

## 3. EM Formulations (`formulation/`)

| Module | Responsibility & Key Symbols | Paired Tests |
|---|---|---|
| `formulation/efie.py` | Frozen `AFB-EFIE-PULSE-1.0` xp-parameterized EFIE blocks (`assemble_impedance`, `free_z_block`, `image_z_block`). | `test_m1_*.py`, `test_m3_gpu_dense.py` |
| `formulation/pws.py` | Primary `AFB-EFIE-PWS-3.0` Piecewise-Sinusoidal Galerkin formulation with exact cylindrical-surface elliptic-integral kernel, Rust near-pair overwrite, and GPU far-block hook (`assemble_pws_impedance`). | `test_pws_iterative_hmat.py`, `test_audit_regressions.py`, `test_m3_gpu_dense.py` |
| `formulation/galerkin.py` | `AFB-EFIE-GALERKIN-2.0` piecewise-linear rooftop Galerkin formulation. | `test_audit_regressions.py` |
| `formulation/rwg.py` | `AFB-EFIE-RWG-3D-1.0` full-wave 3D triangular-patch RWG EFIE with Wilton `1/R` singularity extraction, Rust/multi-core assembly, and Metal/CUDA hooks. | `test_rwg_hmat_solver.py`, `test_surface_ports_and_multiport.py`, `test_cpu_parallel.py`, `test_gpu_acceleration.py` |
| `formulation/rwg_meshes.py`, `rwg_satcom.py`, `rwg_arrays_patches.py`, `rwg_airborne.py`, `surface_layers.py` | **25** parametric 3D solid/dielectric/substrate mesh templates (`SURFACE_TEMPLATES`), `imported_mesh`, `custom_aesa` (1..12 rings), corporate-feed arrays, and structural layer decomposition / explode offsets. | `test_ux_polish_wizard_surfaces_3d.py`, `test_satcom_spacecraft_presets.py`, `test_driven_arrays_and_patch_presets.py`, `test_airborne_radar_presets.py`, `test_surface_editor_viewport.py` |
| `formulation/materials.py` | **22-material** commercial & GOST RF dielectric/substrate catalog (`DIELECTRIC_MATERIALS`, `list_materials`, `find_material`, `max_freq_ghz`, standard thicknesses, datasheet citations). | `test_afb15_dielectric_mom.py` |
| `formulation/pmchwt.py` | `AFB-PMCHWT-RWG-3D-1.0` coupled `(J_s, M_s)` homogeneous 3D dielectric RWG MoM (Wilton `1/R` + Graglia `∇(1/R)` + cubic Duffy quadrature), coupled PEC-probe DRA, and analytical Mie (1908) oracle. | `test_afb15_dielectric_mom.py` |
| `formulation/substrate_25d.py` | `AFB-MPIE-25D-SUBSTRATE-1.0` arbitrary $L$-layer grounded dielectric stackups & multi-elevation Dual-PCB MPIE (Michalski–Zheng Formulation C, deformed Sommerfeld contour, `TM₀` surface-wave power closure). | `test_afb15_dielectric_mom.py` |
| `formulation/kernels.py`, `loads.py`, `conductor.py`, `ground.py`, `sommerfeld.py`, `radiation.py` | Thin-wire Green's kernels, lumped loads (`rlc`, `trap`, `rjx`, `laplace`), Kelvin/Bessel skin-effect loss (PEC, Cu, Al, Brass, Steel), PEC image & Fresnel ground, Sommerfeld surface integrals, and exact radiation integrals. | `test_m1_*.py`, `test_m2_*.py`, `test_native_rust.py` |

---

## 4. Solver Backends (`solver/` — 13 Registered Backends)

| Backend Package | Formulation & Hardware Role | Paired Tests |
|---|---|---|
| `solver/protocol.py`, `solver/__init__.py`, `solver/selection.py` | Canonical `SolveProblem`, `SolverOptions`, `Solution`, `Provenance` contract, 13-backend registry, and deterministic `--backend auto` selector (dielectric → 2.5D PCB → 3D RWG/`hmat` → wire policy). | `test_protocol.py`, `test_m7_selection.py`, `test_rwg_hmat_solver.py` |
| `solver/galerkin_pws/` | **`[CPU] PWS Exact-Kernel MoM (FP64)`** (`AFB-EFIE-PWS-3.0`) — default CPU wire solver. | `test_pws_iterative_hmat.py`, `test_audit_regressions.py` |
| `solver/rwg_surface/` | **`[CPU] Full-Wave 3D Surface MoM — RWG (FP64)`** (`AFB-EFIE-RWG-3D-1.0`) — 3D metallic surfaces & CAD meshes. | `test_rwg_hmat_solver.py`, `test_surface_ports_and_multiport.py` |
| `solver/hmat/` | **`[CPU] Hierarchical MoM — H-Matrix ACA (PWS & 3D RWG)`** (`aca.py`, `partition.py`, `pws_operator.py`, **`rwg_operator.py`** — multi-level 40k-edge 3D RWG H-Matrix + Rust ABI v3 ILU GMRES, `AFB-13`). | `test_m6_hmat.py`, `test_pws_iterative_hmat.py`, `test_rwg_hmat_solver.py` |
| `solver/multilayer_25d_mom/` | **`[CPU] 2.5D Multilayer / Dual-PCB Substrate MoM`** (`AFB-MPIE-25D-SUBSTRATE-1.0`, auto-dispatched). | `test_afb15_dielectric_mom.py` |
| `solver/pmchwt_rwg/` | **`[CPU] 3D Homogeneous Dielectric MoM — PMCHWT`** (`AFB-PMCHWT-RWG-3D-1.0`, auto-dispatched). | `test_afb15_dielectric_mom.py` |
| `solver/galerkin_dense/` | **`[CPU] Galerkin MoM — Linear Rooftop (FP64)`** (`AFB-EFIE-GALERKIN-2.0`). | `test_audit_regressions.py` |
| `solver/gpu_dense/` | **`[GPU] Dense MoM — CUDA (FP64 / Mixed-IR)`** (`AFB-EFIE-PWS-3.0` + `AFB-EFIE-RWG-3D-1.0`) via native FP64 CUDA `RawKernel`s, cuSOLVER, and `solve_device_mixed_ir` (`M ≥ 2048`). | `test_m3_gpu_dense.py`, `test_gpu_acceleration.py` |
| `solver/gpu_metal/` | **`[GPU] Dense MoM — Metal (MPS / Accelerate)`** (`AFB-EFIE-PWS-3.0` + `AFB-EFIE-RWG-3D-1.0`) for macOS Apple Silicon (`metal_bridge.py` 3-kernel RWG + GPU far-field + Accelerate fallback). | `test_gpu_metal_and_ui_stage1.py`, `test_gpu_acceleration.py` |
| `solver/matrix_free/` | **`[CPU] PWS Matrix-Free MoM — GMRES (Experimental)`** (`operator.py`, `pws_operator.py`, `gmres.py`, `O(N)` RAM, Rust accelerated `19×–23×`). | `test_m5_matrix_free.py`, `test_pws_iterative_hmat.py` |
| `solver/reference_dense/`, `solver/mixed_dense/`, `solver/mixed_precision/` | Frozen M1 `AFB-EFIE-PULSE-1.0` CPU oracle and M4 mixed-precision iterative refinement (`precision.py`, `refine.py`). | `test_m1_*.py`, `test_m4_mixed_precision.py` |
| `solver/nec2c/` | **`[CPU] NEC-2 / nec2c (External)`** subprocess adapter (`cardgen.py`, `punch.py`, `engine.py`, `backend.py`). | `test_m2e_nec_adapter.py` |

---

## 5. Fields, Analysis, AI, Benchmarks & I/O (`fields/`, `analysis/`, `ai/`, `benchmarks/`, `io/`)

| Module | Responsibility & Key Symbols | Paired Tests |
|---|---|---|
| `fields/dataset.py`, `farfield.py`, `nearfield.py`, `pec_image.py` | Canonical `FieldDataset`, Rust/multi-core CPU + GPU (Metal/CUDA) 2D/3D far-field integration (wires, RWG surfaces, PMCHWT, 2.5D substrates), CP axial ratio, parallel near-field, PEC image fields. | `test_m2_fields.py`, `test_cpu_parallel.py`, `test_gpu_acceleration.py` |
| `analysis/derived.py`, `sweep.py`, `matching.py`, `optimizer.py`, `hfcalc.py`, `bakeoff.py` | SWR/gain/F-B helpers, mesh-cached sweeps, series reactance/ladder/pad matching, Nelder-Mead & Global→Local 3D optimizers, HF calculators, and bake-off harness. | `test_m2_*.py`, `test_m7_selection.py`, `test_m8*.py` |
| `analysis/limits.py`, `feedline.py`, `hotspots.py`, `multiport.py`, `tdr.py`, `param_scrub.py` | Pass/fail limit masks (`AFB-02`), balun/coax feedline cascade & wire/surface hotspots (`AFB-03`), N-port `Y`/`Z`/`S` & MIMO ECC/DG/TARC (`AFB-05`), TDR (`AFB-07`), and guarded 1D scrub (`AFB-04`). | `test_limits.py`, `test_postproc_trio.py`, `test_multiport_mimo.py`, `test_surface_ports_and_multiport.py`, `test_tdr.py`, `test_param_scrub.py` |
| `analysis/tolerance.py`, `band_strip.py`, `waterfall.py`, `alignment.py`, `trace_math.py`, `array_taper.py`, `corporate_feed.py` | OAT tornado + Monte Carlo yield (`AFB-06`), band ribbon & 3D pattern waterfall + Morlet CWT (`AFB-08`), vector phasing & trace math (`AFB-09`), Taylor/Chebyshev/cosine tapers, and corporate-feed patch synthesis (`AFB-11`). | `test_tolerance.py`, `test_rew_ui_features.py`, `test_vna_alignment.py`, `test_array_taper.py` |
| `analysis/convergence.py`, `analysis/trust.py` | 1-click `~1.4×` mesh-refinement convergence verification (`verify_mesh_convergence`) and pre/post-solve Validity Envelope audit (`run_validity_audit`, `AFB-14`). | `test_afb14_trust_convergence_benchmarks.py` |
| `ai/tools.py`, `tools_core.py`, `tools_extended.py`, `web_tools.py`, `guides.py`, `config.py`, `client.py`, `context.py`, `commands.py`, `permissions.py`, `mcp_install.py` | Headless AI Copilot & MCP stack: **26** unified EM tools, **6** permission-gated interactive tools, **5** live RF guide resources & **9** workflow prompts, **18** `/` slash commands, OpenCode config/thread persistence, token context meter & 80% auto-compaction, 4-scope permission gates, and **1-click MCP config installer for 8 harnesses** (incl. `deepseek_harness` & `zcode`). | `test_mcp_server.py` |
| `benchmarks/card.py`, `benchmarks/runner.py`, `benchmarks/hardware.py` | Immutable v2 benchmark-card schema/runner (`emfieldbench bench`) and **9 SHA-256 measured-hardware cards** (`hw-001`…`hw-009`, `emfieldbench hw-bench`, `AFB-14`/`AFB-15`). | `test_benchmark_cards.py`, `test_afb14_trust_convergence_benchmarks.py`, `test_afb15_dielectric_mom.py` |
| `io/project.py`, `maa.py`, `exports.py`, `wires_table.py`, `touchstone.py`, `cad_mesh.py`, `report.py` | Atomic `.emfb.json` I/O, clean-room `.maa` interop, Touchstone `.s1p`/`.sNp` & CSV exports, Excel/CSV wire tables, `.stl`/`.obj` CAD importer with 4-gate RWG validation (`AFB-11`), and EN/RU vector PDF dossier (`report --verify-mesh`). | `test_schema.py`, `test_m8c_maa.py`, `test_m8e_report.py`, `test_vna_alignment.py`, `test_cad_mesh_import.py` |

---

## 6. Desktop GUI (`src/emfieldbench/ui/`) & Packaging (`packaging/`)

| Module | Responsibility |
|---|---|
| `ui/main_window.py` | Main `QMainWindow` workbench (default Left = Context Help, Right = AI Copilot; 7 left tabs: Geometry + Stackup editor, Elements, Ground, Solve/Sweep, Presets, History, Logs; 5 output tabs: Pattern, 3D View, Smith, Sweep/TDR/Waterfall, Multi-Port/MIMO; banner Trust pill; detachable results window; undo/redo). |
| `ui/history_tab.py`, `limits_dialog.py`, `feedline_bar.py`, `multiport_tab.py`, `tdr_view.py`, `param_scrub_bar.py`, `tolerance_dialog.py`, `chart_legend_strip.py`, `load_cards.py`, `waterfall_view.py`, `vna_overlay.py`, `alignment_dialog.py` | `v0.2.0` workbench widgets (`AFB-01`…`AFB-09`): History DAG tab, Limit Masks, Reference Plane bar, Multi-Port/MIMO tab, TDR & Morlet CWT, Dynamic Parameter Scrub, Tolerance Tornado/MC, 2-row interactive legend strip, load sparkline cards, 3D Waterfall, VNA `.s1p` overlay, and Vector Alignment. |
| `ui/cad_import_dialog.py`, `ui/model_import_dialog.py`, `ui/verify_mesh_dialog.py` | `v0.3.0` bilingual themed dialogs (`AFB-11` / `AFB-14`): `.stl`/`.obj` CAD mesh import wizard with 4-gate check & feed-edge picker, external model import dialog, and 3-tab **Engineering Trust, Mesh Convergence (`~1.4×`) & Hardware Benchmarks** dialog. |
| `ui/copilot_panel.py`, `ui/copilot_popovers.py`, `ui/surface_viewport.py` | Built-in OpenCode-style AI Copilot sidebar (18 `/` slash commands, context ring meter, compacted cards, interactive `em_ask_user` & permission cards) and layered 3D Surface Editor viewport (layers, explode slider, 3D current phase animation). |
| `ui/i18n.py`, `ui/theme.py`, `ui/controls.py`, `ui/branding.py` | Bilingual EN/RU catalog (`CATALOG`, `TECHNICAL_TOKENS`), **5 studio themes** (`dark`, `dark_gray`, **`sodium_amber`** [Sodium Vapor 589 nm], `light`, `light_gray`) + **8 color schemes** (`test_sodium_vapor_theme.py`), custom Qt controls, vector icons. |
| `ui/pattern_view.py`, `ui/smith_view.py`, `ui/sweep_plot.py`, `ui/chart_plates.py`, `ui/viewport_qt.py`, `ui/view3d.py` | 2D Pattern (`QPainter`), Smith chart (`QPainter` + 3-phase target scrub), Sweep chart (`Matplotlib`), collision-free callouts (`FreeSpacePlacer`), and PyVista/VTK 3D viewport (`Pattern 3D`, `Currents`, `Wires`/`Mesh`). |
| `ui/wire_editor.py`, `ui/circuit_widget.py`, `ui/build_dialog.py`, `ui/element_dialog.py`, `ui/element_preview.py`, `ui/elements_dialog.py` | 4-viewport Hybrid 2D/3D Wire Editor, interactive `AntennaCircuitWidget`, unified Add/Build wizard, typed Source/Load editors. |
| `ui/compare_dialog.py`, `ui/optimizer_dlg.py`, `ui/hf_tools.py`, `ui/settings_dialog.py`, `ui/cuda_setup_dialog.py`, `ui/docs_dialog.py`, `ui/context_help.py`, `ui/workers.py` | Compare Solvers, SWR/3D optimizers, HF tools, grouped Settings (incl. 8 one-click MCP installers), CUDA Setup dialog, 6-tab EN/RU Docs (`F1`), Context Help (`Shift+F1`, 23 bilingual topics), and `ComputeWorker` threads. |
| `packaging/` | PyInstaller specs (`emfieldbench_win_portable.spec`, `emfieldbench_macos.spec`, `emfieldbench_linux.spec`), `emfieldbench_entry.py`, `cuda_runtime_hook.py`, `version_info.txt`, build scripts (`build_windows_portable.ps1` / `.bat`, `build_macos_dmg.sh`, `build_linux.sh`), `linux/` desktop/MIME metadata, `generate_icons.py`. |
