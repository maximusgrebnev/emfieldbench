# EMFieldBench — Components & Modules Reference

Complete file-by-file catalog of `src/emfieldbench/` and `packaging/` as verified on 2026-12-26. All modules outside `ui/` are strictly **headless** (zero `PySide6`, `pyvista`, or `vtk` imports).

---

## 1. Top-Level Entry Points & Configuration (`src/emfieldbench/`)

| Module | Responsibility & Key Symbols | Paired Tests |
|---|---|---|
| `__init__.py` | Package version (`__version__` from `importlib.metadata` / fallback). | `test_m8h_packaging.py` |
| `constants.py` | Physical constants (`C0`, `MU0`, `EPS0`, `ETA0`). | `test_m1_*.py` |
| `cli.py` | Complete 30-subcommand headless CLI (`new`, `build`, `presets`, `import-mesh`, `solve`, `farfield`, `sweep`, `nearfield`, `match`, `optimize`, `convert`, `report`, `export`, `nec-export`, `bench`, `bakeoff`, `check`, `info`, `rev`, `check-limits`, `feedline`, `s-params`, `tdr`, `param-sweep`, `tolerance`, `pattern-waterfall`, `vna-import`, `align`, `mcp`, `gui`). | `test_m8*.py`, `test_revisions.py`, `test_limits.py`, `test_postproc_trio.py`, `test_multiport_mimo.py`, `test_tdr.py`, `test_param_scrub.py`, `test_tolerance.py`, `test_rew_ui_features.py`, `test_vna_alignment.py`, `test_mcp_server.py` |
| `mcp_server.py` | Local stdio MCP server (`emfieldbench mcp`, `emfieldbench-mcp`) exposing 19 unified EM tools, 3 live RF methodology guide resources, and 7 RF workflow prompts (`[ai]` extra). | `test_mcp_server.py` |
| `presets.py` | 96 grouped built-in presets across 10 engineering categories (`BUILTIN_PRESETS`, `find_preset`, `preset_document`) + custom user presets (`save_user_preset`, `delete_user_preset`). | `test_parametric_curves_and_presets.py`, `test_gpu_metal_and_ui_stage1.py`, `test_satcom_spacecraft_presets.py`, `test_driven_arrays_and_patch_presets.py`, `test_airborne_radar_presets.py` |
| `preset_references.py` | Literature benchmark reference targets (`preset_reference_spec`) displayed in Compare Solvers. | `test_audit_regressions.py` |
| `settings.py` | Persistent user settings (`AppSettings` incl. `left_panel_mode="help"`, `right_panel_mode="copilot"`, `cpu_threads`, `max_surface_rwg_edges` `6000..32000` default `8500` with RAM estimator & mtime cache, `ai_workspace_dir`, `ai_permissions`, `suppress_cuda_prompt`, `load_settings`, `save_settings`). | `test_gpu_metal_and_ui_stage1.py`, `test_ground_presets_and_popup_hover.py`, `test_cpu_parallel.py`, `test_mcp_server.py` |
| `runtime.py` | Frozen PyInstaller / portable runtime helper (`is_frozen`, `is_portable_mode`, `portable_data_dir`, `ui_assets_dir`, `ensure_utf8_stdio`, `configure_portable_environment`). | `test_runtime_portable.py` |

---

## 2. Domain Model & Discretization (`model/`, `discretization/`, `operators/`)

| Module | Responsibility & Key Symbols | Paired Tests |
|---|---|---|
| `core/parallel.py` | Pure-stdlib headless multi-core CPU worker pool (`parallel_for_ranges`, `parallel_map`, `get_cpu_threads`, `set_cpu_threads`, `resolved_cpu_workers`, reentrancy guard, `EMFB_CPU_THREADS` env override, Windows OpenBLAS 16-worker Auto cap). | `test_cpu_parallel.py` |
| `core/revisions.py` | Headless in-file Git-like revision control (`commit_revision`, `create_branch`, `checkout_revision`, `diff_revisions`, `list_revisions`, `is_dirty`, `validate_revision_fields`). | `test_revisions.py` |
| `model/document.py` | Strict schema-validated project model (`AntennaDocument`, `ProjectMeta`, `GroundSpec`, `SolveSetup` incl. `limits`, `AntennaModel`, `Wire`, `Source`, `Load`, `SurfaceSpec`, `ParametricSpec`, `_no_unknown_keys`, `audit()`). | `test_m0_schema.py`, `test_revisions.py`, `test_limits.py` |
| `model/errors.py` | Named headless error hierarchy (`ModelGuardError`, `ProjectFileError`, `ComputeCancelled`). | `test_m0_schema.py`, `test_param_scrub.py` |
| `model/hashing.py` | Canonical JSON serialization & `document_model_hash()` (raw 64-char SHA-256 hex). | `test_m0_schema.py` |
| `model/builders.py` | Parametric antenna & array builders (31+ templates: dipoles, Yagis, quads, helices, QFH, phased arrays, reflectarrays, 3D solid surfaces). | `test_parametric_curves_and_presets.py`, `test_array_architectures.py` |
| `model/circuit.py` | Headless circuit schematic IR mapping wires, sources, and lumped loads onto visual rails. | `test_audit_regressions.py` |
| `model/elements.py` | Wire dimension helpers (`wire_real_dimensions`, length/radius/transform utilities). | `test_audit_regressions.py` |
| `model/ground_presets.py` | 10 ITU-R P.527 real-world ground terrain profiles (`GROUND_PRESETS`, `ε_r`, `σ`). | `test_ground_presets_and_popup_hover.py` |
| `model/parametric.py` | Parametric curved-wire & mesh-surface generators (`regenerate_parametric_wires`) for dynamic segment density. | `test_parametric_curves_and_presets.py` |
| `discretization/segment.py` | Thin-wire segmentation, tapered wire meshing, pulse-code mapping (`C0`, `B1`, `E0`), junction detection, and validity guards (`discretize_document` → `DiscretizedModel`). | `test_m1_*.py`, `test_audit_regressions.py` |
| `operators/junction.py` | Kirchhoff Current Law (KCL) junction basis matrix builder for arbitrary multi-wire junctions. | `test_pws_iterative_hmat.py` |

---

## 3. EM Formulations (`formulation/`)

| Module | Responsibility & Key Symbols | Paired Tests |
|---|---|---|
| `formulation/efie.py` | Frozen `AFB-EFIE-PULSE-1.0` xp-parameterized EFIE blocks (`assemble_impedance`, `free_z_block`, `image_z_block`). | `test_m1_*.py`, `test_m3_gpu_dense.py` |
| `formulation/pws.py` | Primary `AFB-EFIE-PWS-3.0` Piecewise-Sinusoidal Galerkin formulation with exact cylindrical-surface elliptic-integral kernel and external `far_z2_fn` GPU hook (`assemble_pws_impedance`). | `test_galerkin_pws.py`, `test_m3_gpu_dense.py` |
| `formulation/galerkin.py` | `AFB-EFIE-GALERKIN-2.0` piecewise-linear rooftop Galerkin formulation. | `test_galerkin.py` |
| `formulation/rwg.py` | `AFB-EFIE-RWG-3D-1.0` full-wave 3D triangular-patch RWG EFIE with Wilton `1/R` singularity extraction, multi-core row-stripe accumulation, `far_s0_fn` & `nvec_fn` GPU hooks (`assemble_rwg_impedance`, `rwg_far_field`, `rwg_port_impedance`). | `test_rwg_surface.py`, `test_m3_gpu_dense.py`, `test_cpu_parallel.py`, `test_gpu_acceleration.py` |
| `formulation/rwg_meshes.py` | Parametric 3D triangle mesh builders (`build_surface_mesh_from_spec`: 20 parametric templates across core, satcom, driven/patch, and airborne/radar AESA modules, plus `imported_mesh` and `custom_aesa`). | `test_rwg_surface.py`, `test_ux_polish_wizard_surfaces_3d.py`, `test_satcom_spacecraft_presets.py`, `test_driven_arrays_and_patch_presets.py`, `test_airborne_radar_presets.py` |
| `formulation/rwg_airborne.py`, `formulation/surface_layers.py` | Airborne/radar AESA 3D RWG mesh builders (`conformal_cyl_patch`, `vivaldi_eggcrate`, `adaptive_null_array`) and logical layer decomposition + explode offsets for 3D surface inspection. | `test_airborne_radar_presets.py`, `test_surface_editor_viewport.py` |
| `formulation/rwg_arrays_patches.py` | Headless 3D solid RWG mesh builders for 4-el UWB Vivaldi TSA, E-shaped wideband 5.8 GHz patch, 915 MHz truncated-corner CP patch, 2×2 sequential-rotation CP array, and 77 GHz 1×8 series-fed automotive radar patch array. | `test_driven_arrays_and_patch_presets.py` |
| `formulation/rwg_satcom.py` | Headless 3D solid RWG mesh builders for LEO hexagonal patch AESA / multi-beam DRA, stacked dual-layer satcom patch subarray, Taylor-tapered Ka-band SOTM array, spacecraft isoflux TT&C cup, 3U/6U CubeSat chassis + tape-spring turnstile, offset parabolic dish + 3D pyramidal horn, and GNSS POD λ/4 choke-ring patch. | `test_satcom_spacecraft_presets.py` |
| `formulation/kernels.py` | Thin-wire & cylindrical-surface Green's kernel evaluations (`psi_mat`). | `test_m1_*.py` |
| `formulation/loads.py` | Lumped load impedance evaluators (`rlc`, `trap`, `rjx`, `laplace`). | `test_m2_*.py` |
| `formulation/conductor.py` | Finite wire conductivity skin-effect impedance via Kelvin/Bessel functions (PEC, Cu, Al, Brass, Steel). | `test_galerkin_pws.py` |
| `formulation/ground.py` | Perfect PEC image & real-ground Fresnel reflection coefficients. | `test_m2_*.py` |
| `formulation/sommerfeld.py` | Sommerfeld real-ground surface-integral correction (NEC-2 `gn-2` semantics). | `test_m2_*.py` |
| `formulation/radiation.py` | Exact radiated-power & surface-current radiation helpers. | `test_m2_*.py` |

---

## 4. Solver Backends (`solver/`)

| Backend Package | Formulation & Hardware Role | Paired Tests |
|---|---|---|
| `solver/protocol.py`, `solver/__init__.py`, `solver/selection.py` | Canonical `SolveProblem`, `SolverOptions`, `Solution`, `Provenance` contract, backend registry, and frozen `--backend auto` selector. | `test_m7_selection.py` |
| `solver/galerkin_pws/` | **`[CPU] PWS Exact-Kernel MoM (FP64)`** (`AFB-EFIE-PWS-3.0`) — default CPU wire solver. | `test_galerkin_pws.py` |
| `solver/rwg_surface/` | **`[CPU] Full-Wave 3D Surface MoM — RWG (FP64)`** (`AFB-EFIE-RWG-3D-1.0`) — 3D metallic surfaces & extruded wire tubes. | `test_rwg_surface.py` |
| `solver/galerkin_dense/` | **`[CPU] Galerkin MoM — Linear Rooftop (FP64)`** (`AFB-EFIE-GALERKIN-2.0`). | `test_galerkin.py` |
| `solver/gpu_dense/` | **`[GPU] Dense MoM — CUDA (FP64)`** (`AFB-EFIE-PWS-3.0` + `AFB-EFIE-RWG-3D-1.0`) via native FP64 CUDA C++ `RawKernel`s + cuSOLVER (`kernels.py`, `assembly.py` with zero-round-trip `assemble_rwg_impedance_device`, `backend.py`, `device.py` with `detect_nvidia_gpu`, `find_host_cuda_12`, `cuda_setup_diagnosis`, `trigger_cuda_install`). | `test_m3_gpu_dense.py`, `test_gpu_acceleration.py` |
| `solver/gpu_metal/` | **`[GPU] Dense MoM — Metal (MPS / Accelerate)`** (`AFB-EFIE-PWS-3.0` + `AFB-EFIE-RWG-3D-1.0`) for macOS Apple Silicon (`metal_bridge.py` full-GPU 3-kernel RWG Wilton/assembly + GPU far-field `.dylib` + Accelerate fallback). | `test_gpu_metal_and_ui_stage1.py`, `test_gpu_acceleration.py` |
| `solver/matrix_free/` | **`[CPU] PWS Matrix-Free MoM — GMRES (Experimental)`** (`operator.py`, `pws_operator.py`, `gmres.py`, `O(N)` RAM). | `test_m5_matrix_free.py`, `test_pws_iterative_hmat.py` |
| `solver/hmat/` | **`[CPU] PWS Hierarchical MoM — H-Matrix ACA (Experimental)`** (`aca.py`, `partition.py`, `pws_operator.py`). | `test_m6_hmat.py`, `test_pws_iterative_hmat.py` |
| `solver/reference_dense/`, `solver/mixed_dense/`, `solver/mixed_precision/` | Frozen M1 `AFB-EFIE-PULSE-1.0` CPU oracle and M4 mixed-precision iterative refinement (`precision.py`, `refine.py`). | `test_m1_*.py`, `test_m4_mixed_precision.py` |
| `solver/nec2c/` | **`[CPU] NEC-2 / nec2c (External)`** subprocess adapter (`cardgen.py`, `punch.py`, `engine.py`, `backend.py`). | `test_m2e_nec2c.py` |

---

## 5. Fields, Analysis, Benchmarks & I/O (`fields/`, `analysis/`, `benchmarks/`, `io/`)

| Module | Responsibility & Key Symbols | Paired Tests |
|---|---|---|
| `fields/dataset.py`, `farfield.py`, `nearfield.py`, `pec_image.py` | Canonical `FieldDataset`, multi-core CPU + backend-isolated GPU (Metal/CUDA) 2D/3D far-field integration (wires & RWG surfaces), polarization sense / axial ratio, parallel near-field 3D box sampling, PEC ground image fields. | `test_m2_*.py`, `test_rwg_surface.py`, `test_cpu_parallel.py`, `test_gpu_acceleration.py` |
| `analysis/derived.py` | `swr_from_zin`, `reflection_coefficient`, gain/F/B/beamwidth helpers. | `test_m2_*.py` |
| `analysis/limits.py` | Pass/fail specification limit masks evaluator (`LimitRule`, `RuleResult`, `LimitReport`, `parse_limits`, `evaluate_limits`). | `test_limits.py` |
| `analysis/feedline.py` | Zero-mutation balun + lossy feedline transform (`CABLE_PRESETS`, `FeedlineSpec`, `FeedlineResult`, `transform`, `sweep_transform`). | `test_postproc_trio.py` |
| `analysis/hotspots.py` | Finite-volume wire continuity charge density `\|q\|` and top inductive/capacitive hotspot detector (`charge_density_per_wire`, `find_hotspots`). | `test_postproc_trio.py` |
| `analysis/multiport.py` | Multi-port `Y`/`Z`/`S` matrices, active impedance/SWR, Touchstone `.sNp`, and `Z0`-terminated 3D-pattern MIMO ECC / DG / TARC (`compute_s_params`, `compute_mimo_from_doc`). | `test_multiport_mimo.py` |
| `analysis/tdr.py` | Headless low-pass Hermitian IFFT Time-Domain Reflectometry (`TDRProfile`, `compute_tdr_profile`, `detect_tdr_peaks`, `write_tdr_csv`) with passive/uniform guards and honest resolution warnings. | `test_tdr.py` |
| `analysis/param_scrub.py` | Headless guarded 1D parametric grid cache (`ParamTarget`, `ScrubFrame`, `ParametricCache`, `parse_param_target`, `build_parametric_cache`, `apply_scrub_frame`). | `test_param_scrub.py` |
| `analysis/tolerance.py`, `analysis/band_strip.py`, `analysis/waterfall.py`, `analysis/alignment.py`, `analysis/trace_math.py`, `analysis/array_taper.py` | OAT tornado + Monte Carlo yield (`AFB-06`), amateur/ISM band ribbon & 3D pattern waterfall + Morlet CWT (`AFB-08`), vector phasing & trace math (`AFB-09`), and unified Taylor/Chebyshev/cosine-on-pedestal array tapers (`AFB-11`). | `test_tolerance.py`, `test_rew_ui_features.py`, `test_vna_alignment.py` |
| `ai/tools.py`, `ai/tools_core.py`, `ai/tools_extended.py`, `ai/web_tools.py`, `ai/guides.py`, `ai/config.py`, `ai/client.py`, `ai/context.py`, `ai/commands.py`, `ai/permissions.py` | Headless AI Copilot & MCP stack: 19 unified EM tools, 5 permission-gated interactive tools, 3 Layer 1 RF guide resources & 7 workflow prompts, OpenCode config/thread persistence, token context meter & 80% auto-compaction, 16 `/` slash commands, and workspace/external/LAN/Internet permission checks. | `test_mcp_server.py` |
| `analysis/sweep.py` | Frequency sweeps (`sweep_frequencies`, `SweepDataset`, `SweepPoint`, surface-aware). | `test_m2_*.py` |
| `analysis/matching.py` | Series reactance, L-ladder, and resistive pad impedance matching (`match_series_reactance`, `match_series_ladder`, `pad_match`). | `test_m8*.py` |
| `analysis/optimizer.py` | Bounded coordinate SWR optimizer (`optimize_swr`, `WireCoordParam`). | `test_m8*.py` |
| `analysis/hfcalc.py` | HF calculators (wavelength, LC resonance, coil inductance, coax stubs). | `test_audit_regressions.py` |
| `analysis/bakeoff.py` | Multi-backend timing/accuracy bake-off harness. | `test_m7_selection.py` |
| `benchmarks/card.py`, `runner.py` | Immutable benchmark-card schema and acceptance runner (`emfieldbench bench`). | `test_m2_*.py` |
| `io/project.py` | Atomic `.emfb.json` save/load (`load_project`, `save_project`). | `test_m0_schema.py` |
| `io/maa.py` | Clean-room legacy `.maa` wire-geometry importer & exporter (`maa_to_document`, `document_to_maa`). | `test_m8c_maa.py` |
| `io/exports.py` | Touchstone `.s1p` writer (`# Hz Z RI R 1`), CSV sweep/pattern/current exports. | `test_m8*.py` |
| `io/wires_table.py` | Excel (`.xlsx`) & CSV wire-table import/export. | `test_audit_regressions.py` |
| `io/touchstone.py`, `io/cad_mesh.py` | Strict Touchstone 1.0 `.s1p` reader (`read_s1p`, `AFB-09`) and ASCII/binary `.stl` & `.obj` CAD mesh importer with spatial vertex welding and 4-gate RWG validation (`AFB-11`). | `test_vna_alignment.py` |
| `io/report.py` | Multi-page Matplotlib PDF engineering report generator. | `test_m8e_report.py` |

---

## 6. Desktop GUI (`src/emfieldbench/ui/`) & Packaging (`packaging/`)

| Module | Responsibility |
|---|---|
| `ui/main_window.py` | Main `QMainWindow` workbench (default Left = Context Help, Right = AI Copilot; 7 left tabs: Geometry, Elements, Ground, Solve/Sweep, Presets, History, Logs; 5 output tabs: Pattern, 3D View, Smith, Sweep/TDR/Waterfall, Multi-Port / MIMO; Dynamic Parameter Scrub bar; live PASS/FAIL limit pill; detachable results window; undo/redo snapshots). |
| `ui/history_tab.py`, `ui/limits_dialog.py`, `ui/feedline_bar.py`, `ui/multiport_tab.py`, `ui/tdr_view.py`, `ui/param_scrub_bar.py`, `ui/tolerance_dialog.py`, `ui/chart_legend_strip.py`, `ui/load_cards.py`, `ui/waterfall_view.py`, `ui/vna_overlay.py`, `ui/alignment_dialog.py` | `v0.2.0` workbench widgets (`AFB-01`…`AFB-09`): History DAG tab, Limit Masks dialog, Reference Plane feedline bar, Multi-Port / MIMO tab, TDR & Morlet CWT plot, Dynamic Parameter Scrub bar, Tolerance Tornado/MC dialog, 2-row interactive legend strip, lumped-load sparkline cards, PyVista 3D Pattern Waterfall, VNA `.s1p` overlay, and Vector Alignment dialog. |
| `ui/copilot_panel.py`, `ui/copilot_popovers.py`, `ui/surface_viewport.py` | Built-in OpenCode-style AI Copilot sidebar (slash-command palette, read-only context ring meter, compacted summary cards, interactive `em_ask_user` & permission cards, floating popovers) and layered 3D Surface Editor viewport (layers, explode slider, 3D surface current phase animation). |
| `ui/i18n.py`, `ui/theme.py`, `ui/controls.py`, `ui/branding.py` | Bilingual EN/RU catalog (`CATALOG`, `TECHNICAL_TOKENS`), 4 calibrated themes (`dark`, `dark_gray`, `light`, `light_gray`), custom Qt controls (`BackendComboBox`, `ToggleSwitch`, `CleanComboBox`, `ToastNotification`), vector icons. |
| `ui/pattern_view.py`, `ui/smith_view.py`, `ui/sweep_plot.py`, `ui/chart_plates.py` | 2D Pattern (`QPainter`), Smith chart (`QPainter` + 3-phase target scrub), Sweep chart (`Matplotlib`), and collision-free floating callouts (`FreeSpacePlacer`). |
| `ui/viewport_qt.py`, `ui/view3d.py` | PyVista/VTK 3D viewport (`Pattern 3D`, `Currents`, `Wires`/`Mesh`, camera presets, axes/net/sources toggles). |
| `ui/wire_editor.py`, `ui/circuit_widget.py`, `ui/build_dialog.py`, `ui/element_dialog.py`, `ui/element_preview.py`, `ui/elements_dialog.py` | Hybrid 2D/3D Wire Editor (multi-select scaling, split/merge), interactive `AntennaCircuitWidget`, unified Add/Build wizard, typed Source/Load editors. |
| `ui/compare_dialog.py`, `ui/optimizer_dlg.py`, `ui/hf_tools.py`, `ui/settings_dialog.py`, `ui/cuda_setup_dialog.py`, `ui/docs_dialog.py`, `ui/context_help.py`, `ui/workers.py` | Side-by-side Compare Solvers dialog, SWR optimizer, HF tools, grouped Settings, startup NVIDIA CUDA Setup dialog, 6-tab EN/RU Docs (`F1`), Right Context Help (`Shift+F1`), and `ComputeWorker` threads. |
| `packaging/` | PyInstaller specs (`emfieldbench_win_portable.spec`, `emfieldbench_macos.spec`, `emfieldbench_linux.spec`), `cuda_runtime_hook.py` (bundled + host CUDA 12 discovery), build scripts (`build_windows_portable.ps1` with `-HostCuda`/`-BundleCuda`, `build_macos_dmg.sh`, `build_linux.sh`), `generate_icons.py`. |
