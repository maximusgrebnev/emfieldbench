# EMFieldBench Feature Matrix & Capability Map

Source of truth for *what* EMFieldBench delivers across milestones M0–M12:
core solver capabilities, wire & 3D surface modeling, planned volumetric FEM/FDTD
& commercial PCB/dielectric/enclosure/chip workflows, analysis, optimization,
I/O, and desktop/CLI workbench workflows.

**Milestone tags follow the revised roadmap in [PLAN.md §7](../PLAN.md) & [ROADMAP.md](../ROADMAP.md) (M0–M12).**
Solver-research milestones M3–M7 run in parallel with product work and feed
integration in M8–M9; `v0.2.0` (`AFB-01`…`AFB-10`) and **`v0.3.0`** (`AFB-11`…`AFB-15`:
CAD import & custom AESA, Rust native kernels, 40k-edge 3D RWG H-Matrix, 1-click
mesh convergence & 9 hardware benchmarks, and native PMCHWT / 2.5D multilayer PCB
MoM) have shipped; upcoming tracks cover external volumetric FEM/FDTD (`Palace` /
`openEMS`) + commercial PCB/dielectric/enclosure/chip-routing ecosystem (`v0.4.0`,
M11), and first-party native Rust/Metal/CUDA 3D FEM & FDTD engines (`v1.0+`, M12).

Legend: **M0–M12** = milestones · 🆕 = modern workbench extension · ⚠️ = semantic
difference to document · ❌ = deliberately out of scope (see notes).

## Recent Shipped Updates

- **PWS-3.0** — `galerkin_pws` is the default wire solver; FP64 multi-core CPU parallel reference path (`core/parallel.py`).
- **3D RWG solid surfaces & CAD Import (`AFB-11`)** — `rwg_surface` backend with **25 parametric templates** (patches, inset & Dual-PCB stacked substrate patches, ceramic DRA, corporate-feed arrays & power dividers, E-shaped & truncated-corner CP patches, 2×2 sequential-rotation CP array, 77 GHz series-fed radar array, Vivaldi TSA & egg-crate UWB array, airborne conformal cylindrical & adaptive nulling arrays, bowtie, strip, corner reflector, parabolic dish, hexagonal patch AESA, Taylor-tapered SOTM phased array, isoflux TT&C, CubeSat turnstile, offset reflector + horn, GNSS choke-ring patch), layered 3D Surface Editor (layers, explode slider, 3D surface current phase animation), hardware-aware configurable RWG dense edge cap (`6,000–32,000`, default `8,500`), plus GUI & CLI `.stl`/`.obj` CAD import (`ui/cad_import_dialog.py`) and custom arbitrary-ring AESA (`1..12` rings).
- **Native Rust Kernels (`AFB-12`) & 40k-Edge 3D RWG H-Matrix (`AFB-13`)** — zero-dependency Rust `cdylib` (`native/emfieldbench_native/`, ABI v3: `12.2×–22.6×` RWG, `70.1×–161.5×` Sommerfeld `Q`, `19.0×–22.8×` `matrix_free`) + multi-level symmetric 3D RWG H-Matrix (`hmat`) solving 469-el / 39,790-edge AESAs in `35.6 s` (`2.71 GB` vs `25.33 GB` dense) with automatic `AutoBackend` overflow routing.
- **Engineering Trust, 1-Click Mesh Convergence & 9 Hardware Benchmarks (`AFB-14`)** — clickable banner `Trusted / Caution / Warning` Validity Audit pill, `verify-mesh` (`~1.4×` refinement + `Apply Refined Mesh`), `report --verify-mesh` PDF dossier, and 9 SHA-256 measured IEEE/NBS hardware cards (`hw-001`…`hw-009`: 8 PASS + 1 honest volumetric refusal `hw-009`).
- **Native Dielectric PMCHWT & 2.5D Multilayer PCB MoM (`AFB-15`)** — coupled `(J_s, M_s)` homogeneous 3D dielectric `pmchwt_rwg` (`dielectric_dra` + analytical Mie 1908 oracle `mie-rcs`) and arbitrary $L$-layer grounded-substrate / Dual-PCB `multilayer_25d_mom` (Michalski–Zheng Formulation C + deformed Sommerfeld contour + $\text{TM}_0$ closure) backed by a **22-material commercial & GOST RF substrate catalog**, interactive GUI **Stackup** editor, and **14 `Trusted` presets** in `Dielectric & PCB Substrates`.
- **Full-GPU Acceleration** — Apple Silicon Metal (`gpu_metal`) and NVIDIA CUDA FP64 / Mixed-IR (`gpu_dense`) across PWS wires, RWG 3D surfaces, and 3D far-field evaluation.
- **113 presets** across **11** antenna-type groups (Dielectric & PCB Substrates, Phased Arrays, Driven Arrays, Microstrip & Patch, Dipoles, Monopoles & Verticals, Loops, Yagi-Uda & Parasitic, Reflector & Aperture, Helical & Spiral, Broadband & Traveling-Wave).
- **`v0.2.0` Design-Iteration Workbench (`AFB-01`…`AFB-10`, 10/10 shipped)** — In-file Git revisions (`History` tab), Pass/Fail limit masks, Feedline/Balun & 3D phase animation/hotspots, Dynamic Parameter Scrub, Multi-Port `S`-parameters & MIMO ECC/DG/TARC, Tolerance Tornado & Monte Carlo yield, TDR & Morlet CWT spectrogram, interactive legend strip / band ribbon / load sparkline cards / PyVista 3D Pattern Waterfall, VNA `.s1p` live overlay & vector phasing alignment, and built-in **AI Copilot** (default Right sidebar; Left = Context Help; **18** `/` commands) + **MCP server** (`emfieldbench mcp`: `stdio`/`streamable-http`/`sse`, **26** tools, **5** RF guide resources, **9** workflow prompts, **1-click installer for 8 clients**).
- **Dedicated Ground tab** — 10 ITU-R P.527 terrain profiles + 3D Move/Rotate steppers.
- **Interactive Circuit Schematic** + 9-column Lumped Loads table + Excel/CSV wire I/O + Compare Solvers + Detach / Full-Screen charts + unified Export dropdown.

## 1. Engine & scale

| Capability | EMFieldBench | Milestone | Notes |
|---|---|---|---|
| Thin-wire MoM core | Thin-wire MoM (pulse/PWS Galerkin), public-domain algorithm family (MININEC PDS / NEC2 literature) | M1 | Clean-room; formulation frozen & documented (PLAN §3.1) |
| Standard dense problem scale | Reference CPU FP64 dense/oracle path; size envelope established from benchmarks | M1 | Documented validity envelope, not a headline number |
| Large-scale & accelerated solves | Strategy portfolio: Rust native CPU, GPU dense, mixed precision, matrix-free, FMM/MLFMA, hierarchical, NEC adapter — same `SolverBackend` protocol & canonical `Solution` | M3–M7 | Limits come from measured accuracy/memory/stability (PLAN §4, §5.5); **NEC adapter landed M2e** (`--backend nec2c`, external subprocess only, docs/NEC_ADAPTER.md); **GPU dense backend + bitwise parity gates landed M3** (`--backend gpu_dense`, docs/GPU_BASELINE.md); **mixed precision landed M4** (`--backend mixed_dense --precision …`, docs/MIXED_PRECISION.md); **matrix-free iterative landed M5** (`--backend matrix_free`, GMRES + band LU without materializing Z, docs/MATRIX_FREE.md); **hierarchical low-rank landed M6** (`--backend hmat`, ACA far blocks + exact-operator polish + exact residual gate, docs/HIERARCHICAL.md); **selection policy + bake-off landed M7** (`--backend auto`, `emfieldbench bakeoff`, docs/SOLVER_SELECTION.md) |
| Solver speed benchmarking | Algorithm bake-off + hybrid solver selection by problem class | M7 | Decision report per geometry/frequency/size class |
| Memory & problem-size limits | Preflight memory estimates + auto segment/memory budget advisor + hard guards | M2 | Honest refusal contract (PLAN §12) |

## 2. Model definition

| Capability | EMFieldBench | Milestone | Notes |
|---|---|---|---|
| Geometry table: X1,Y1,Z1,X2,Y2,Z2,R(mm),SEG | Same IR (`model/` document), table editor — in-table editing (M8f), deep editing (M9d: undo/redo, add/delete wire, rigid transform), ground quick-editor, and modal 3-projection wire editor (M9f: drag, grid snap, connect-closest, split-N) — every path runs the solve's guard chain | M8–M9 | Identical column semantics; Zin invariance under rigid transform gated (physics, rel < 1e-9) |
| Equations in cells: `+ - * / ( )`, constants `R`=λ, `I`=1", `F`=1 ft | Same equation engine, evaluated at edit time, stored as expression + value | M8 | `.emfb.json` keeps both |
| λ-mode vs metre-mode (radius mm) | Same two unit modes per project | M8 | Stored in project header |
| Wire connection = exactly equal XYZ | Same connectivity rule + graph analysis | M2 | Auto-check builds on it |
| R = 0 → insulated element; negative R → taper marker | Same semantics | M2c | Negative R **delivered M2c** (absolute value used, geometry bit-identical); R = 0 insulated stays an honest refusal. ⚠️ document |
| Tapering segmentation DM1/DM2/SC/EC (stored in model CSV) | Same parameters in `.emfb.json` (`seg` codes + `seg_expr`/`seg_defaults`) + `.maa` round-trip; modern auto-segmentation default (λ/10 + junction refinement) | M2c | **Engine delivered M2c** — frozen OK1M recipe (docs/NUMERICAL_CONVENTIONS.md §7), full SEG set −3…+∞, convergence-validated (docs/M1_VALIDATION.md §5.1); **`.maa` round-trip delivered M8c** (docs/FILE_FORMATS.md §2); modern auto-default still pending |
| Sources: pulse `W#C(n)/W#B(n)/W#E(n)`, phase°, voltage V | Same pulse-reference convention + phase/voltage; signed offsets C/B/E+nn delivered M2b (B=first, C=centre, E=last; out-of-range refused, not clamped) | M1 (offsets M2b) | Multi-source (phased arrays) |
| Loads: LC trap (L µH, C pF, Q; resonance-keeping), R+jX, Laplace S-parameter (A0..An/B0..Bn) | Same three load kinds delivered M2b (diagonal insertion, solve-frequency evaluation); resonance-keeping UX + trap self-resonance display M8 | M1–M2 (solver M2b) | S-load = Z(s) rational load; passivity/frequency-dependence conventions frozen (PLAN §3.1, NUMERICAL_CONVENTIONS §6). **GUI Elements tab landed M9h**: sources + loads edited through the shared guarded path; GUI-built documents solve BIT-IDENTICAL to core-built equivalents (gated) |
| Ground: perfect / real (ε, σ mS/m, multi-type, add-height, virtual) | Same modes; multi-layer ground; image/Sommerfeld treatment documented | M2 | **Real ground delivered M2d-A** (reflection-coefficient fields, PEC-image Z — MININEC semantics kept & documented, docs/M1_VALIDATION.md §10); **Sommerfeld compose Z delivered M2d-B** (ground loss inside Z, contact-capable, NEC2 gn-2 semantics via `ground_impedance_mode: "sommerfeld"` — docs/M1_VALIDATION.md §11, card bench-009); multi-layer + add-height/virtual still pending |
| Add height offset | Same (`add_height` in setup) | M2 | |

## 3. Calculation & results

| Capability | EMFieldBench | Milestone | Notes |
|---|---|---|---|
| Start → Z (R, jX), SWR@Zref, Ga, Gh, F/B, currents | CLI `solve` + GUI Calculate tab, same outputs | M1–M2 | Gh shown only w/o ground (same rule) |
| F/B rear-sector angle configurable (Setup) | Same setting | M2 | |
| SWR reference Z configurable (+hairpin/capacitive match helper) | Same + integrated HF-component tools | M2, M8 | |
| Sweep modes: Speculation (linear approx), All-points (5), Detail (21), Resonance search | Same four modes + arbitrary user grid 🆕; GPU-resident sweeps evaluated as experiment | M2 | Speculation accuracy caveats documented |
| Resonance button → fo written back to table | `emfieldbench sweep --resonance` + GUI action | M2 | |
| Current distribution (per segment, real/imag/abs/phase) | Same + canonical currents CSV export | M2 | |
| Worst-case F/B search | Same | M2 | |

## 4. Far field

| Capability | EMFieldBench | Milestone | Notes |
|---|---|---|---|
| 2D horizontal (az) + vertical (el) cuts, 1° az / 0.1° el resolution | Same default grids, configurable; canonical `FieldDataset` | M2 | Elevation-slice semantics (XZ plane) preserved |
| Polarization: H / V / Total / Superposed (V+H) | Same four views | M2 | |
| Elevation change → recompute F/B etc. | Same (live recompute) | M8 | |
| Measurement vector (double-click, drag, right-click off) | Same interaction; 🆕 readout in dB/dBi + marker persistence | M8 | |
| Auto 45°-el fallback when peak el > 87° | Same heuristic, documented | M2 | |
| High-frequency sharp-lobe warning (> ~1.2 GHz) | Step-density advisor (auto-refine slices) 🆕 | M8 | |
| Print / bitmap copy | PNG/SVG/PDF export (vector) — **delivered M8e** (`report --out PDF --figs STEM [--fig-format svg]`, bilingual dossier) | M8 | 3D-view figures pending with the 3D viewport |
| PRO 3D window: step 0.5–50°, ARRL/dB/linear, set-min-dB, mono gradient/color, reference grid (100), slices (el/az) w/ cursor gain readout, 2D coordinate "footprint" mode, antenna overlay (as-is/centered, min-height/center), line width, zoom, rotate/pan, save image | **3D baseline delivered M8i** (PyVista+VTK+pyvistaqt in `[gui]`): wire geometry, |I|-colored wires, closed gain surface (dB-floor radius mapping, documented); scene arrays gated equal to engine dataset; **endpoint dragging in 3D (M9g)** — guarded + undoable, edit path headless-gated | M8 | VTK objects kept out of solver/model (now import-gated). PRO options (scales ARRL/dB/linear, set-min-dB, slices + cursor readout, antenna overlay, grid): follow-on; 3D drag axis-lock/snap: follow-on |

## 5. Near field

| Capability | EMFieldBench | Milestone | Notes |
|---|---|---|---|
| Calc grid: start/stop/step X,Y,Z; field E/H/E+H; power list | CLI `nearfield` delivered M8a (points/box window, ground masking, canonical CSV); GUI dialog pending | M8 | Canonical `FieldDataset` (PLAN §9) |
| Scales: dB / linear / dBµV; Normalized/Auto; Selected-slice auto-max | Same | M8 | |
| X/Y/Z slice sliders + cursor, flat 2D view, 3D surface/grid | Same | M8 | |
| `.nfd` save/open; CSV export (X,Y,Z,Re,Im,\|E\|,phase) | Own documented format first (`.emfb.nf.json` + binary sidecars); `.nfd` compatibility later after format evidence; canonical CSV now | M8 | PLAN §9 policy |
| Standalone Near Field Viewer | GUI "open result file" mode (no calc) 🆕-simpler | M8 | One app, two modes |

## 6. Editors & model tools

| Capability | EMFieldBench | Milestone | Notes |
|---|---|---|---|
| Wire editor: 3D + XY/XZ/YZ views, zoom, new wire/loop, edit, connect/disjoint-to-closest, split-into-N, grid step/origin, centering, shift/ctrl constraints, Len readout | **Modal wire editor delivered M9f**: three 2D projection views (XY/XZ/YZ) with draggable endpoint handles, numeric fields, grid step + snap-to-grid, connect-to-nearest (EXACT-XYZ junction rule, asserted with ==), split-into-N (first sub keeps the wire id so feed references survive; centre-pulse odd-N audit rule honored), all commits guarded + undoable | M9 | 3D-viewport editing, centering/origin controls, constraint modifiers, live length readout: follow-on |
| Element editor: parametric forms (H-line, V-quad, triangle, loops…), width/length/perimeter/spacing, base element, add/delete/change-form, endpoints-only vs proportional, spacing vs from-first, λ checkbox, CSV save/print | Parametric generators delivered M9i+M9j (CLI `build` + GUI Build…): dipole, loop, vertical, Yagi, vquad, triangle, fan, gp (ELEVATED radials — on-ground radials refused by name, formulation-degenerate, documented), inverted-V, inverted-L — defaults use the SOLVER-MEASURED resonance 0.4745λ; documents guard-valid by construction (from_dict IS the contract) | M8 | Remaining forms (gamma match, rhombic…), per-form spacing controls, CSV save: follow-on; builders emit IR wires |
| Search & Replace (mirror-aware, axis swap) | Same | M8 | |
| Wire Scale (rescale to freq, keep-connected, axis select) | Same | M8 | |
| Round values (2–5 digits) | Same + global precision setting 🆕 | M8 | |
| Make Stack: H×V ≤ 64, WL/m spacing, offset positions, V=1/N sources, "new antenna" commit | Same + non-destructive (stack = IR transform, undoable) 🆕 | M8 | Fully undoable IR transform |
| Auto check wires (crossed/duplicate, error list, Tab-to-wire) | Same diagnostics + connectivity/insulation/ground-proximity checks 🆕 | M2 | Jump-to-wire in GUI |
| Undo/Redo unlimited (disk-backed) | Command-stack undo/redo, memory-capped, unlimited by default | M8 | |
| Merge multiple `.maa` antennas (combined solve) | Multi-antenna document (n antennas, no hard cap) | M8 | |
| Starter antenna library | Own original starter library (113 guarded built-in presets across 11 groups) + user folders + import own `.maa` / `.stl` / `.obj` | M8–v0.3 | ❌ Proprietary third-party libraries never distributed |

## 7. Optimization

| Capability | EMFieldBench | Milestone | Notes |
|---|---|---|---|
| Goals: jX, SWR, gain, F/B, elevation, current, matching (hairpin/cap/Z-target) | Same goal set + arbitrary Z target w/ `*` ignore-markers | M8 | |
| Matching tools (hairpin/cap; network design) | **Series-reactance matching advisor M9k** (CLI `match` + GUI Match advisor…): the element value is chosen AND verified by fresh solver passes (budgeted, refusal changes nothing); port transparency of an rjx load on the source pulse pinned as EXACT algebra; already-resonant input = honest no-op. M9p spike: series LADDER at distinct pulses moves Re(Zin) (60.8→50.0 gated), solver-probed sensitivities + verified or refused; small-antenna unreachability quantified as physics; M9q: ladder wired into the GUI (Tools ▸ Series ladder…); M9r: LOSSY PAD — series r+jX to exact zref, efficiency reported (deck: 3.4%), Re-above-zref refused with the physics reason | M8 | Shunt arms: ground terminal unrepresentable — refused with reason, permanent; within the wire kernel's series-only world the matching story is COMPLETE (advisor + ladder + pad) |
| Parametric preset library | 🆕 M9s presets: grouped built-ins REBUILT through the guarded builders at the physics anchors + user presets as full guarded documents; printed CLI replay gate (same hash or the card is a lie); GUI Presets tab (grouped combo, honesty card, Load/Save/Delete, built-ins protected) | M8 | Cloud sync of presets: not in scope (local store only, documented) |
| Multi-pane workbench layout | 🆕 M9s workbench layout: left-work / right-charts splitter with captioned WorkPanes + bottom transcript panel (log stays English CLI-parity) | M8 | Dockable/floatable panels: follow-on |
| Interactive Smith chart | 🆕 Smith chart of the last sweep (M9l): gammas plotted ARE the engine dataset (seam-pinned), exact chart math gates, \|Γ\|>1 honesty footnote, stale-plot invalidation on mutation, EN/RU canvas; M9m: advisor CANDIDATE as a real second sweep (dashed, gold design-f marker), hash-pinned; M9n+M9o: CLICK and DRAG-SCRUB design — live proposal marked unverified (zero solver calls mid-drag, Apply cannot arm), release verifies by solver before arming | M8 | Multi-element re-design: follow-on |
| Priority sliders per goal; Advanced goals; multi-band + band-edge | Same (weighted scalarization, explicit) | M8 | |
| Up to 128 variables: wire coords/radius, polar len/az/el, element params, loads, height, frequency, source V/phase, stack spacing | Same variable taxonomy, no hard 128 cap 🆕 | M8 | |
| Association: 0 free / ±n linked / equations (`1*1.05`, `2-1.5`…) | Same expression-based association engine | M8 | |
| Pitch (absolute/%), Min/Max (incl. `#var` refs), All-elements auto-register, element-selection registration (view click) | Same + bounds from element generator metadata 🆕 | M8 | |
| Optimization log (128 steps), pick & restore a step, manual tuning after | Same + full history in `.emfb.json` (unlimited) 🆕 | M8 | |
| Live view during optimization | Same (worker thread/process, non-blocking GUI) | M8 | |
| Element resonance trick (source on element, vary f, jX→0) | Same workflow + one-click "element resonance" tool 🆕 | M8 | |
| `.mao` binary history file | Superseded by `.emfb.json` history | M8 | |

## 8. Results comparison & reporting

| Capability | EMFieldBench | Milestone | Notes |
|---|---|---|---|
| Result snapshot comparison | Result snapshots in project + overlay comparison (2D cuts, 3D, Z/SWR curves) + metric diff table | M8 | Provenance per result: solver, precision, backend, convergence, env, model hash (PLAN §9) |
| Frequency characteristics CSV (f, R, jX, SWR, Ga, F/B) | Same CSV + Touchstone `.s1p`/`.sNp` 🆕 | M2 | |
| Printable PDF report | Multi-page vector PDF dossier (EN/RU) | M8 | |

## 9. HF components (Tools)

| Capability | EMFieldBench | Milestone | Notes |
|---|---|---|---|
| Closed-form RF calculators | **Closed-form calculators delivered M8g** (`analysis/hfcalc.py` + GUI Tools ▸ HF calculators): λ↔f, electrical length (velocity factor), λ/2 dipole (k-factor; anchors against the M8b measured 0.4745 λ), LC resonance, λ/4 transformer Z0, coax Z0 (public textbook forms, hand-computed gates) | M8 | Coil designer, stub/section matching networks, Smith-chart views, auto-fill from current Z: follow-on |
| Resonance L/C calculator (auto-filled from current Z) | Same, auto-filled | M8 | |
| Single-layer air-core coil designer (dia, length, turns, wire dia/spacing → L) | Same + Wheeler/Nagaoka cross-check 🆕 | M8 | |
| LC match / hairpin / capacitive match | Same + Smith-chart view | M8 | |
| Line match (series-section transformers), Q-match section | Same (lossless-line assumption documented) | M8 | |
| Line match 2 (shorted+open stub parallel) | Same | M8 | |
| Stub match w/ twin-line & coax library (Vf, Z0 lookups, e.g. RG213) | Same + editable/extensible line library 🆕 | M8 | |
| Data file generator | CSV/Touchstone/NEC-card export | M2 | **NEC `.in` (nec2c-dialect) export landed M2e**: `emfieldbench nec-export` (docs/NEC_ADAPTER.md §2) |
| Add-on utilities (run external programs) | Plugin/add-on system (Python API) 🆕 | post-1.0 | Not in revised roadmap; backlog |

## 10. UX, language, setup

| Capability | EMFieldBench | Milestone | Notes |
|---|---|---|---|
| Cross-platform desktop support | Win/macOS/Linux native | M8–M9 | Packaging smoke tests from M8; release artifacts M9 |
| Localization packs | JSON locale catalogs, EN/RU first, community packs later | M8, M9 | |
| Preferences & setup | Persisted preferences (`settings.py` + grouped-card `SettingsDialog`: language, 5 studio themes incl. Sodium Vapor 589 nm + 8 color schemes, Split/Stack/Model/Chart layout, default backend, CPU threads, dense RWG cap, default Zref, AI/MCP installers) | M2, M8–v0.3 | Atomic JSON persistence |
| Licensing & privacy | ❌ none — Apache-2.0, zero telemetry, offline | — | Open-source |
| Main workbench layout | Multi-pane workbench (`Model & Solve` \| `Results` [Pattern, 3D View, Smith, Sweep, Multi-Port / MIMO] + Left Context Help & Right AI Copilot sidebars + Logs tab) + frosted HeaderBar + integrated bilingual Docs (`F1`) | M8–v0.3 | Dark / Dark Gray / Sodium Vapor 589 nm / Light / Light Gray themes |
| Parametric optimizer | CLI `optimize` (M8b frozen contract) + GUI Optimizer window (M9e): bounded endpoint params (add/remove rows), EVERY eval a full gated solve, budget overrun = visible refusal (nothing applied), Apply-best through undoable history with stale-document guard, displayed answer = fresh verification solve | M8/M9 | Non-SWR goals, radius/polar variables, evolutionary explore: ARCHITECTURE optimizer taxonomy, follow-on |
| Interface localization (EN/RU) | Workbench chrome + Settings + 6-tab Docs EN/RU (`Settings ▸ Language`, `--lang`), live switch, leak-scan gated; action log + core diagnostics English BY DESIGN (CLI parity transcript) | M9c | 2D/Sweep canvas prose translated too; report dossier EN/RU since M8e |

## 11. Planned Multi-Physics & Commercial RF Hardware Roadmap (M11 – M12)

| Capability | Planned Design / Scope | Target | Notes |
|---|---|---|---|
| **Trust & 1-Click Mesh Convergence (`AFB-14`)** | Automated refined-mesh `verify-mesh` (`Δ\|S11\|`, `ΔZin`, `ΔGain`, `ΔAR`), banner Validity Envelope pill, and 9 SHA-256 measured IEEE/NBS hardware cards (`hw-001`…`hw-009`) | **Shipped `v0.3.0`** ✅ | CLI (`verify-mesh`, `trust-audit`, `hw-bench`, `report --verify-mesh`), GUI `VerifyMeshDialog`, and MCP tools live |
| **Native Dielectric & Planar Substrate MoM (`AFB-15`)** | PMCHWT homogeneous 3D dielectric `(J_s, M_s)` RWG MoM (`pmchwt_rwg`, Mie oracle) + 2.5D multilayer/Dual-PCB MPIE (`multilayer_25d_mom`, 22 RF materials, interactive Stackup editor, 14 `Trusted` presets) | **Shipped `v0.3.0`** ✅ | Arbitrary inhomogeneous enclosures/shields remain honestly refused pending M11 FEM/FDTD |
| **External Volumetric 3D FEM & FDTD (`AFB-16`)** | Subprocess-only **Palace (AWS/MFEM) + Gmsh** 3D tetrahedral FEM (`--backend palace_fem`) and **openEMS** graded Yee FDTD (`--backend openems_fdtd`) with PML/CPML, inhomogeneous/dispersive dielectrics, wave/lumped ports, Stratton-Chu/NF2FF | `v0.4.0` (M11) | Zero GPL linking; honest absence refusal; maps into canonical `Solution` / `MultiPortResult` / `FieldDataset` & 3D slice viewer |
| **Commercial RF Presets: PCBs, Dielectrics, Enclosures & Chips (`AFB-18`)** | Multilayer PCB patches/GCPW/SIW/chip-antenna eval boards; radomes/DRAs/lenses/body phantoms; handheld/IoT/automotive enclosures & RF shield cans; QFN/BGA/wirebond RFIC launches & SMD matching channels | `v0.4.0` (M11) | Expands preset library beyond open-boundary metal antennas |
| **EDA, Mechanical CAD & Chip Integrations (`AFB-18`)** | KiCad `.kicad_pcb`, IPC-2581, ODB++, Gerber RS-274X + Excellon drill; STEP/IGES 3D assemblies with per-body material groups; Touchstone `.sNp` SMD/IC black-box blocks, IBIS/SPICE port coupling, EM–circuit cascade, dispersive RF material/stackup catalog | `v0.4.0` (M11) | Headless `io/` parsers + CLI + MCP tools |
| **PCB Stackup, Enclosure & RF Routing Editors (`AFB-18`)** | Visual Multilayer PCB Stackup & Via-Pair Editor; 3D Solid/Enclosure/Dielectric Boolean & Material Editor; interactive microstrip/CPW/stripline RF Router with live `Z0`, automatic via-fence stitching, wave/lumped/coax/IC-pad ports, and 3D E/H/SAR slice/isosurface viewers | `v0.4.0` (M11) | Full GUI/CLI parity and EN/RU localization |
| **First-Party Native 3D FDTD & FEM Engines (`AFB-17`)** | Apache-2.0 first-party Rust + Apple Metal + NVIDIA CUDA **`fdtd_native`** (graded Yee, CPML, dispersive materials, NTFF) and **`fem_native`** (higher-order Nédélec `H(curl)`, adaptive `h`-refinement `Δ\|S_ij|` loop, AMG/sparse solve, Hybrid FEM–BI radiation coupling) | `v1.0+` (M12) | Zero external solver dependencies; gated against analytical oracles, measured hardware, and Palace/openEMS parity |

## 12. Explicit non-goals / semantic notes

- ❌ Distributing proprietary third-party antenna libraries, vendor PDKs, or closed-source binaries.
- ❌ Email-activation/proprietary licensing model or online telemetry.
- 🆕 **M10 Part 2 (`v0.3.x`, [ROADMAP.md](../ROADMAP.md)):** External 2-port L / Pi / T / stub ABCD & Touchstone `.s2p` matching network synthesis (M10 Part 1 multi-port `Y`/`Z`/`S` & MIMO shipped in `v0.2.0` `AFB-05`).
- ⚠️ MININEC PEC-ground impedance semantics for low antennas: kept for
  compatibility — M2d-A ships PEC-image Z semantics (Z on the PEC
  image, ground contact refused); real-ground-Z (NEC2-style Sommerfeld
  compose) **shipped M2d-B** as the explicit `ground_impedance_mode:
  "sommerfeld"` option (contact-capable, ground loss inside Z —
  docs/M1_VALIDATION.md §11, card bench-009), and the docs tell users
  when it matters (wires < 0.2λ above ground, NUMERICAL_CONVENTIONS §11
  #22's measured contact numbers).
