# SPDX-License-Identifier: Apache-2.0
"""Bilingual (EN/RU) context help catalog for the EMFieldBench sidebar.

The Context Help sidebar (default Left; swappable with AI Copilot in Settings)
provides per-topic help pages, quick-jump topic chips, and a compact
keyboard-shortcut tips card. This module is pure Python with zero Qt imports
so it can be unit-tested and reused headlessly.
"""

from __future__ import annotations

HELP: dict[str, str] = {
    "geometry": (
        "<p><b>Geometry</b> defines the wire or 3D surface model the solver radiates.</p>"
        "<ul>"
        "<li><b>Wire models:</b> edit segment endpoints in the table (meters), "
        "import/export Excel or CSV, multi-select rows to scale/rotate/translate, "
        "or click <b>Edit Wires</b> for the 4-viewport Hybrid CAD Editor.</li>"
        "<li><b>3D surfaces &amp; PCBs:</b> adjust parametric dimensions, "
        "<b>Stackup</b> dielectric layers, or open the layered 3D Surface Editor.</li>"
        "<li><b>Undo / Redo:</b> <code>Ctrl+Z</code> / <code>Ctrl+Shift+Z</code>.</li>"
        "</ul>"
        "<p><b>How to use:</b> pick a preset or build a template, edit any dimension "
        "or wire row, then press <code>Ctrl+Return</code> to re-solve.</p>"
    ),
    "wire_editor": (
        "<p><b>4-Viewport Hybrid CAD Editor</b> edits wires and 3D surfaces "
        "in synchronized <code>3D + XY / XZ / YZ</code> projections.</p>"
        "<ul>"
        "<li><b>Wire CAD:</b> drag endpoints with axis-lock and magnetic endpoint "
        "snapping, inspect wire-ID badges, and sync live with the Geometry table.</li>"
        "<li><b>3D Surface Editor:</b> toggle structural layers (patches, grounds, "
        "feeds, probes), adjust the vertical <b>Explode</b> slider, and resize "
        "parametric dimensions live.</li>"
        "<li><b>External CAD:</b> use <i>File ▸ Import 3D Surface Mesh (.stl / .obj)…</i> "
        "to check watertightness and pick delta-gap feed edges.</li>"
        "</ul>"
        "<p>Press <code>Shift+F1</code> anywhere to toggle contextual help.</p>"
    ),
    "elements": (
        "<p><b>Feeds &amp; Loads</b> attach excitations and passive lumped elements.</p>"
        "<ul>"
        "<li><b>Feed:</b> delta-gap voltage source (wire pulse <code>C0</code> / "
        "<code>B±k</code> / <code>E±k</code> or 3D RWG port edge) with amplitude and phase.</li>"
        "<li><b>Lumped Loads (9 columns):</b> live <code>R / X / L / C / Q / Z(f)</code> "
        "editing synchronized with the interactive Circuit Schematic and collapsible "
        "load sparkline cards.</li>"
        "<li><b>Vector Phasing / Beam Alignment:</b> steer multi-source arrays "
        "by coax delay or phase from cached per-port fields — zero solver calls "
        "while dragging. <b>Apply Weights to Sources</b> converts delay to phase "
        "at the design frequency only.</li>"
        "</ul>"
        "<p><b>How to use:</b> click a component in the schematic or edit a row "
        "directly, then press <code>Ctrl+Return</code>. At least one feed is required.</p>"
    ),
    "ground": (
        "<p><b>Ground / Soil</b> models the half-space below the antenna.</p>"
        "<ul>"
        "<li><b>Free space</b>, <b>Perfect (PEC image)</b>, or <b>Real ground</b> "
        "with <b>10 ITU-R P.527</b> terrain profiles (Average, Sea, Fresh Water, "
        "Farmland, Forest, Suburban, City, Rocky, Desert, Ice).</li>"
        "<li><b>Real-ground physics:</b> Fresnel reflection for elevated wires "
        "and Sommerfeld composed ground near the interface (accelerated up to "
        "70×–162× by Rust native kernels).</li>"
        "<li><b>Units &amp; radials:</b> UI conductivity is in <code>mS/m</code> "
        "(<code>0.03–5000 mS/m</code>); add elevated or ground-mounted radials "
        "and reposition the antenna with 3D Move/Rotate steppers.</li>"
        "</ul>"
        "<p><b>How to use:</b> pick a ground mode and terrain preset, verify "
        "height above <code>z = 0</code>, and re-solve.</p>"
    ),
    "transform": (
        "<p><b>3D Move / Rotate</b> repositions the whole structure in space.</p>"
        "<ul>"
        "<li>Enter X/Y/Z translation (meters) and Euler rotations in <b>degrees</b> "
        "about the origin, or use <b>Center XY / Z</b> helpers.</li>"
        "<li>Use orientation presets to tilt dipoles, elevate antennas over real "
        "ground, or align slanted links.</li>"
        "<li>Reset restores the original pose; edits stay undoable via <code>Ctrl+Z</code>.</li>"
        "</ul>"
        "<p>Repositioning changes pattern orientation and ground height, not the "
        "internal wire/surface geometry.</p>"
    ),
    "solvers": (
        "<p><b>Solvers</b> — pick by geometry, dielectric stackup &amp; size:</p>"
        "<ul>"
        "<li><b><code>[CPU] galerkin_pws</code></b> (default wires): multi-core + "
        "Rust native FP64 exact-kernel wire MoM (<code>AFB-EFIE-PWS-3.0</code>). "
        "Fastest for <code>N ≤ 300</code>.</li>"
        "<li><b><code>[CPU] rwg_surface</code></b> &amp; <b><code>[GPU] gpu_metal</code> "
        "/ <code>gpu_dense</code> (CUDA FP64)</b>: full-wave 3D solid metallic RWG "
        "surfaces (<code>AFB-EFIE-RWG-3D-1.0</code>); GPU accelerates large arrays "
        "and 3D far-fields.</li>"
        "<li><b><code>[CPU] hmat</code></b> (Internal): multi-level symmetric Rust "
        "H-Matrix ACA + ILU GMRES for <b>20k–40k+ edge 3D RWG arrays</b> and large "
        "wire arrays (auto-routed when exceeding the dense RWG edge cap).</li>"
        "<li><b><code>multilayer_25d_mom</code></b> &amp; <b><code>pmchwt_rwg</code></b> "
        "(auto-dispatched): 2.5D multilayer/Dual-PCB grounded substrates and "
        "homogeneous 3D dielectric DRAs.</li>"
        "<li><b><code>galerkin_dense</code></b> (quick linear wire basis), "
        "<b><code>matrix_free</code></b> (Experimental <code>O(N)</code> RAM GMRES), "
        "and <b><code>nec2c</code></b> (External NEC-2 cross-check).</li>"
        "</ul>"
        "<p><b>How to use:</b> press <code>Ctrl+Return</code> to solve, check the "
        "banner <b>Trust</b> pill, and click <b>Verify Mesh</b> to confirm convergence.</p>"
    ),
    "compare": (
        "<p><b>Compare Solvers</b> cross-checks backends on the active model.</p>"
        "<ul>"
        "<li>Runs selected internal, GPU, and external (<code>nec2c</code>) "
        "backends side by side on the current antenna.</li>"
        "<li>Reports <code>Zin</code>, <code>SWR</code>, <code>Gain</code>, "
        "<code>F/B</code>, delta vs reference, and solve time alongside "
        "<b>textbook / literature targets</b>.</li>"
        "<li>Optional 2× mesh-refinement check catches under-meshed designs early.</li>"
        "<li>To overlay different design variants on charts, pin a commit in the "
        "<b>History</b> tab instead.</li>"
        "</ul>"
        "<p><b>How to use:</b> click <b>Compare…</b> on the Solve tab, run the "
        "comparison, then click <b>Use Selected Method</b> if you want to switch.</p>"
    ),
    "sweep": (
        "<p><b>Sweep, TDR, Waterfall &amp; Parameter Scrub</b> analyze wideband "
        "and parametric behavior.</p>"
        "<ul>"
        "<li><b>Impedance / SWR:</b> frequency sweep with <b>Reference Plane</b> "
        "(coax loss + <code>1:1/4:1/9:1/1:4</code> balun), Pass/Fail <b>Limit Masks</b> "
        "(<code>setup.limits</code>), and amateur/ISM band ribbon.</li>"
        "<li><b>TDR &amp; Morlet Wavelet:</b> converts wideband <code>Γ(f)</code> to "
        "<code>Z(x)</code>/<code>ρ(x)</code> from the feed plane (<code>t = 0</code>, "
        "<code>Δx = c·vf / (2·BW)</code>) plus CWT ringing spectrogram.</li>"
        "<li><b>3D Pattern Waterfall:</b> full-wave <code>Gain(Angle, Frequency)</code> "
        "surface or solid body across the sweep band.</li>"
        "<li><b>Dynamic Parameter Scrub:</b> precompute a guarded 1D grid "
        "(<i>Tools ▸ Dynamic Parameter Scrub…</i>) and tune with <code>Alt+Wheel</code> "
        "at zero re-solve latency.</li>"
        "<li><b>VNA .s1p Live Overlay:</b> import a measured <code>.s1p</code> file, "
        "enable <b>Live VNA Watch</b> for auto-reload, and compare traces with "
        "Trace Math (<code>A−B</code>, XPD, <code>|Z_A−Z_B|</code>).</li>"
        "</ul>"
        "<p><b>How to use:</b> set Start/Stop/Points on the Solve tab and click "
        "<b>Sweep</b>, then toggle TDR, Waterfall, or VNA overlay in the chart bar.</p>"
    ),
    "pattern_2d": (
        "<p><b>2D Pattern</b> shows polar and elevation far-field radiation cuts.</p>"
        "<ul>"
        "<li>Switch azimuth/elevation cuts and polarization (<code>Total</code>, "
        "<code>V/H</code>, <code>RHCP/LHCP</code>, or Compare overlays).</li>"
        "<li>Reads out peak gain, 3 dB HPBW, front-to-back ratio, sidelobe level, "
        "and axial ratio (AR) automatically.</li>"
        "<li>Pin a revision in <b>History</b> to overlay dashed comparison lobes.</li>"
        "</ul>"
        "<p><b>How to use:</b> pick the desired cut and polarization; hover over "
        "the plot for exact angle/gain readouts or export via <b>Export</b>.</p>"
    ),
    "view_3d": (
        "<p><b>3D View</b> renders the 3D Pattern, Currents <code>|J_s|</code>, "
        "and Mesh/Wires in PyVista/VTK.</p>"
        "<ul>"
        "<li><b>Pattern 3D:</b> orbit/pan/zoom, set angular step (<code>1°–10°</code>), "
        "dB floor, polarization (<code>RHCP/LHCP</code>), antenna overlay, and "
        "<b>Translucent</b> mode.</li>"
        "<li><b>Currents:</b> zero-solve phase animation (<code>▶ Animate</code>) "
        "for wires and 3D RWG surfaces with inductive (<code>J#1–J#3</code>) and "
        "charge (<code>Q#1–Q#3</code>) hotspot callouts.</li>"
        "<li><b>Mesh / Wires:</b> inspect color-coded structural layers, ports, "
        "vertical <b>Explode</b> slider, and ground plane.</li>"
        "</ul>"
        "<p><b>How to use:</b> drag to orbit, wheel to zoom, double-click or click "
        "<code>ISO / XY / XZ / YZ / Peak</code> to frame the view.</p>"
    ),
    "smith": (
        "<p><b>Smith / Match</b> analyzes input impedance and solver-verified matching.</p>"
        "<ul>"
        "<li>Click or drag inside <code>|Γ| ≤ 1</code> to preview a series "
        "<code>r + jX</code> match; releasing runs a fresh solve before arming "
        "<b>Apply</b> (non-passive <code>r &lt; 0</code> targets are refused).</li>"
        "<li><b>1-Click tools:</b> <b>Resonate</b> (cancel <code>jX</code>), "
        "<b>Pad → Zref</b> (reports radiation efficiency), and <b>Series Ladder</b>.</li>"
        "<li><b>VNA .s1p Live Overlay:</b> overlay a measured <code>.s1p</code> "
        "trace with live <code>Δf₀</code>, <code>ΔSWR_min</code>, and "
        "<code>ΔZ_in</code> deltas plus Trace Math (<code>A−B</code>, XPD, "
        "<code>|Z_A−Z_B|</code>).</li>"
        "</ul>"
        "<p><b>How to use:</b> aim for the chart center (<code>Zref</code>, "
        "typically <code>50 Ω</code>), verify the match, then click <b>Apply</b>.</p>"
    ),
    "presets": (
        "<p><b>Presets</b> ship <b>113 verified built-in designs across 11 groups</b> "
        "(including <b>25 native 3D RWG / PMCHWT / 2.5D templates</b>).</p>"
        "<ul>"
        "<li><b>11 groups:</b> Dielectric &amp; PCB Substrates (14 <code>Trusted</code>), "
        "Phased Arrays (18), Driven Arrays (9), Microstrip &amp; Patch (12), "
        "Dipoles (13), Monopoles &amp; Verticals (8), Loops (8), Yagi-Uda &amp; "
        "Parasitic (8), Reflector &amp; Aperture (7), Helical &amp; Spiral (6), "
        "and Broadband &amp; Traveling-Wave (10).</li>"
        "<li>Every preset rebuilds cleanly via CLI with verified model-hash parity.</li>"
        "<li>Use <b>+ / −</b> beside the top preset bar to save or remove your own "
        "custom user presets, or apply a preset onto a new <b>History</b> branch.</li>"
        "</ul>"
        "<p><b>How to use:</b> choose a preset from the top selector or this tab; "
        "it loads and auto-solves immediately.</p>"
    ),
    "arrays": (
        "<p><b>Phased Arrays &amp; Custom AESAs</b> model steered multi-element arrays.</p>"
        "<ul>"
        "<li><b>16 wire/array architectures</b> (PESA, AESA, DBF Dual-Beam, 5G "
        "Hybrid mmWave, Butler, Adaptive Null, Conformal Ring, Sparse, Curtain, "
        "End-Fire, TCDA, Phased/Crossed Yagi, Phased Verticals, 4-Square, Collinear) "
        "plus Reflectarray and <b>3D Custom AESA (1..12 rings)</b>.</li>"
        "<li>Set lattice (<code>hex</code>/<code>rect</code>/<code>circular_rings</code>), "
        "Taylor/Chebyshev/cosine tapers, monopulse <code>Σ/Δ</code>, and scan "
        "angles <code>(θ, φ)</code>.</li>"
        "<li>Switch to <b>Multi-Port / MIMO</b> for active S-parameters and "
        "zero-solve beam-steering weights.</li>"
        "</ul>"
        "<p><b>How to use:</b> keep element pitch below <code>λ / (1 + sin θ_max)</code> "
        "to suppress grating lobes, and use <code>gpu_metal</code>/<code>gpu_dense</code> "
        "or <code>hmat</code> for large arrays.</p>"
    ),
    "surfaces_3d": (
        "<p><b>3D Surfaces &amp; CAD Import</b> solve solid metallic, dielectric, "
        "and PCB structures natively via full-wave MoM.</p>"
        "<ul>"
        "<li><b>25 parametric 3D templates:</b> patches, inset &amp; stacked Dual-PCB "
        "substrates, Alumina DRAs, corporate-feed arrays, hexagonal/SOTM AESAs, "
        "Vivaldi TSAs &amp; egg-crate arrays, GNSS choke-rings, corners, and dishes.</li>"
        "<li><b>CAD Import:</b> load watertight <code>.stl</code> / <code>.obj</code> "
        "meshes via <i>File ▸ Import 3D Surface Mesh…</i> with unit scaling, "
        "vertex welding, and delta-gap feed-edge picking.</li>"
        "<li><b>Scaling:</b> adjust the Dense RWG Edge Cap (<code>6,000–32,000</code>, "
        "default <code>8,500</code>) in Settings; larger meshes (up to 40k+ edges) "
        "route automatically to multi-level <code>hmat</code>.</li>"
        "</ul>"
        "<p><b>How to use:</b> edit dimensions in the left card, press "
        "<code>Ctrl+Return</code>, and run <b>Verify Mesh</b> to confirm convergence.</p>"
    ),
    "substrate": (
        "<p><b>Multilayer PCB Stackup (2.5D MoM)</b> models grounded single-layer, "
        "radome-covered, and multi-elevation Dual-PCB patches.</p>"
        "<ul>"
        "<li><b>Stackup bar:</b> click layer pills (<code>L1</code>, <code>L2</code>, "
        "<code>L3</code>…) to edit each dielectric layer's material, thickness "
        "<code>h [mm]</code>, <code>εr</code>, and <code>tan δ</code>, or use "
        "<b>+ Layer / −</b> to add/remove layers (up to 6).</li>"
        "<li><b>22 RF materials:</b> Rogers RT/duroid &amp; RO3000/4000, Taconic, "
        "Isola, Megtron 6, GOST FAF-4D / FLAN-5/10, FR-4, PTFE, Alumina, Quartz, "
        "and ABS — with commercial <b>Std h [mm]</b> quick-pick chips and a "
        "<b>≤ max_freq</b> operating badge.</li>"
        "<li><b>Exact physics:</b> Michalski–Zheng Formulation C, deformed Sommerfeld "
        "contour, and <code>TM₀</code> surface-wave power closure "
        "(<code>AFB-MPIE-25D-SUBSTRATE-1.0</code>).</li>"
        "</ul>"
        "<p><b>How to use:</b> load any preset from <b>Dielectric &amp; PCB Substrates</b>, "
        "click a layer pill, pick a substrate and standard thickness chip, and solve.</p>"
    ),
    "materials": (
        "<p><b>Materials</b> set conductor skin-effect losses and dielectric properties.</p>"
        "<ul>"
        "<li><b>Conductors (5):</b> Lossless (PEC), Copper, Aluminum, Brass, and "
        "Steel via exact Kelvin/Bessel RF skin-effect surface impedance.</li>"
        "<li><b>RF Substrates &amp; Dielectrics (22):</b> commercial laminates "
        "(Rogers, Taconic, Isola, Megtron 6, FR-4, PTFE), GOST (FAF-4D, FLAN-5/10), "
        "ceramics (Alumina, Polycor, Quartz, High-K DRA), Air, and ABS radome.</li>"
        "<li><b>Soil (10 ITU-R P.527 profiles):</b> permittivity and conductivity "
        "in <code>mS/m</code> for real-ground solves.</li>"
        "</ul>"
        "<p><b>How to use:</b> select conductor in Geometry and substrate in the "
        "<b>Stackup</b> bar (or query all 22 via <code>emfieldbench materials</code>).</p>"
    ),
    "trust": (
        "<p><b>Engineering Trust, Mesh Convergence &amp; Hardware Benchmarks</b> "
        "verify whether a numerical result is publication-ready.</p>"
        "<ul>"
        "<li><b>Banner Trust Pill:</b> green <b>Trusted</b>, amber <b>Caution</b>, "
        "or red <b>Warning</b> summarizes live pre/post-solve Validity Envelope "
        "checks (thin-wire ratios, RWG edge lengths, power balance, reciprocity, "
        "substrate frequency limits). Click it to open the full audit.</li>"
        "<li><b>1-Click Mesh Convergence (<code>~1.4×</code>):</b> refines the "
        "mesh and checks <code>ΔZin</code>, <code>Δ|S11|</code>, <code>ΔGain</code>, "
        "<code>ΔAR</code>, and power balance; click <b>Apply Refined Mesh</b> if "
        "baseline was marginal.</li>"
        "<li><b>Hardware Benchmarks (9 SHA-256 cards):</b> live comparison against "
        "measured IEEE/NBS hardware (8 PASS with <code>nec2c</code>/Mie checks + "
        "1 honest volumetric refusal <code>hw-009</code> awaiting FEM/FDTD).</li>"
        "</ul>"
        "<p><b>How to use:</b> click the banner Trust pill or <b>Verify Mesh</b> "
        "(or <i>Tools ▸ Verify Mesh &amp; Trust…</i>) before signing off a design.</p>"
    ),
    "multiport": (
        "<p><b>Multi-Port / MIMO</b> computes full <code>N×N</code> port matrices "
        "and diversity metrics for multi-feed arrays.</p>"
        "<ul>"
        "<li>Extracts exact mutual coupling <code>Y / Z / S</code> matrices, "
        "active impedance / active SWR, and exports Touchstone <code>.sNp</code>.</li>"
        "<li>Computes IEEE <code>Z0</code>-terminated <b>ECC</b>, <b>Diversity Gain "
        "(DG)</b>, and <b>TARC</b> across frequency.</li>"
        "<li>Adjust per-port amplitude/phase weights interactively to steer beams "
        "or place nulls at zero re-solve latency.</li>"
        "</ul>"
        "<p><b>How to use:</b> load a multi-port array (or enable multi-port mode "
        "on a surface AESA), click <b>Compute S-Params</b>, and export <code>.sNp</code>.</p>"
    ),
    "optimizer": (
        "<p><b>Optimizer &amp; Tolerance</b> tune parameters and check yield.</p>"
        "<ul>"
        "<li><b>Wire Optimizer:</b> choose wire-endpoint parameters and bounds; "
        "uses bounded Nelder-Mead optimization minimizing SWR where every "
        "evaluation is a full gated solve.</li>"
        "<li><b>3D Surface Optimizer:</b> Global→Local tuning with band-edge "
        "limit checks and realized-gain/AR diagnostics.</li>"
        "<li><b>Tolerance &amp; Monte Carlo:</b> open <i>Tools ▸ Tolerance &amp; "
        "Monte Carlo…</i> for OAT sensitivity tornado ranking and seeded production "
        "yield against <code>setup.limits</code>.</li>"
        "</ul>"
        "<p><b>How to use:</b> start with wide physical bounds, commit a baseline "
        "in <b>History</b> first, then tighten around the optimum.</p>"
    ),
    "ai_copilot": (
        "<p><b>AI Copilot &amp; Local MCP Server</b> assist with interactive "
        "antenna design, tuning, and verification.</p>"
        "<ul>"
        "<li><b>AI Copilot sidebar</b> (default Right; swappable in Settings): "
        "connects to any OpenAI-compatible provider (or imports <code>opencode.json</code>) "
        "with live context usage ring, 80% auto-compaction, and granular permissions.</li>"
        "<li><b>18 <code>/</code> slash commands:</b> <code>/tune-match</code>, "
        "<code>/sweep-bw</code>, <code>/wideband</code>, <code>/make-cp</code>, "
        "<code>/scale-band</code>, <code>/subarray</code>, <code>/substrate</code>, "
        "<code>/verify</code>, plus session tools (<code>/new</code>, <code>/fork</code>, "
        "<code>/compact</code>, <code>/export</code>…).</li>"
        "<li><b>External MCP (<code>emfieldbench mcp</code>):</b> 26 EM tools, "
        "5 live RF guide resources, 9 prompts, and <b>1-click install</b> in "
        "Settings for <b>8 clients</b> (OpenCode, Claude Code/Desktop, Codex, "
        "Antigravity, Cursor, DeepSeek Harness, ZCode).</li>"
        "</ul>"
        "<p><b>How to use:</b> open <b>Settings ▸ AI Copilot &amp; MCP</b> to add "
        "a model or connect an external harness, then type <code>/</code> in chat.</p>"
    ),
    "layout": (
        "<p><b>Workspace Layout, Themes &amp; Multi-Monitor</b> customize your screen.</p>"
        "<ul>"
        "<li><b>4 layout modes:</b> top toolbar switches <code>Split</code>, "
        "<code>Stack</code>, <code>Model</code>, and <code>Chart</code>.</li>"
        "<li><b>Multi-monitor:</b> click <b>Detach</b> (<code>Ctrl+Shift+D</code>) "
        "to move Results to a second monitor, or <b>Full Screen</b> "
        "(<code>F11</code> / <code>Esc</code>) for maximum viewport area.</li>"
        "<li><b>Sidebars:</b> toggle Left Context Help (<code>Shift+F1</code>) and "
        "Right AI Copilot independently, or swap sides in Settings.</li>"
        "<li><b>Appearance:</b> 5 base themes (Dark, Dark Gray, <b>Sodium Vapor "
        "589 nm</b> amber mode, Light, Light Gray) + 8 studio color schemes.</li>"
        "</ul>"
        "<p>Layout, sidebar visibility, and theme preferences persist automatically.</p>"
    ),
    "history": (
        "<p><b>History &amp; Revisions</b> tracks in-file Git-like design snapshots.</p>"
        "<ul>"
        "<li>Click <b>Commit</b> with a message before major edits, or <b>+ Branch</b> "
        "to test alternative geometries without losing your baseline.</li>"
        "<li>Click any revision to inspect timestamp, impedance/gain metrics, and "
        "structural diff; double-click to check out an older state.</li>"
        "<li>Click <b>Pin</b> to overlay a revision's dashed curves directly onto "
        "live Pattern, Smith, and Sweep charts.</li>"
        "</ul>"
        "<p><b>Shortcut:</b> <code>Ctrl+Shift+H</code> jumps straight to History.</p>"
    ),
    "logs": (
        "<p><b>Logs &amp; CLI Parity</b> record solver provenance and exact CLI commands.</p>"
        "<ul>"
        "<li>Every GUI action prints its exact reproducible <code>emfieldbench</code> "
        "CLI command, backend provenance, segment/edge count, and wall time.</li>"
        "<li>Warnings and honest refusals explain thin-wire, segmentation, or "
        "ground-contact violations with actionable fixes.</li>"
        "<li>Right-click to copy or export the full transcript for scripts or reports.</li>"
        "</ul>"
        "<p>Check the Logs tab first whenever a solve is refused or looks unexpected.</p>"
    ),
}

HELP_RU: dict[str, str] = {
    "geometry": (
        "<p><b>Геометрия</b> задаёт проволочную или 3D-поверхностную модель антенны.</p>"
        "<ul>"
        "<li><b>Проволочные модели:</b> редактируйте координаты в таблице (метры), "
        "импортируйте/экспортируйте Excel или CSV, масштабируйте/поворачивайте "
        "выделенные строки или откройте 4-оконный <b>Гибридный CAD-редактор</b>.</li>"
        "<li><b>3D-поверхности и ПП:</b> меняйте параметрические размеры, слои "
        "<b>Стека ПП</b> или откройте слоистый 3D-редактор поверхностей.</li>"
        "<li><b>Отмена / Повтор:</b> <code>Ctrl+Z</code> / <code>Ctrl+Shift+Z</code>.</li>"
        "</ul>"
        "<p><b>Как использовать:</b> выберите пресет или шаблон, измените любой "
        "размер или провод и нажмите <code>Ctrl+Return</code> для пересчёта.</p>"
    ),
    "wire_editor": (
        "<p><b>4-оконный гибридный CAD-редактор</b> правит провода и 3D-поверхности "
        "в синхронных проекциях <code>3D + XY / XZ / YZ</code>.</p>"
        "<ul>"
        "<li><b>CAD проводов:</b> перетаскивание концов с блокировкой осей и "
        "магнитным притягиванием узлов, бейджи ID и живая синхронизация с таблицей.</li>"
        "<li><b>Редактор 3D-поверхностей:</b> видимость конструктивных слоёв "
        "(патчи, земля, порты, зонды), ползунок вертикального разнесения "
        "<b>Explode</b> и живое изменение размеров.</li>"
        "<li><b>Внешний CAD:</b> <i>Файл ▸ Импорт 3D-сетки (.stl / .obj)…</i> "
        "с проверкой замкнутости и выбором ребра питания.</li>"
        "</ul>"
        "<p>Нажмите <code>Shift+F1</code> в любом месте для контекстной справки.</p>"
    ),
    "elements": (
        "<p><b>Питание и нагрузки</b> задают источники и сосредоточенные элементы.</p>"
        "<ul>"
        "<li><b>Питание:</b> источник напряжения в зазоре (импульс провода "
        "<code>C0</code> / <code>B±k</code> / <code>E±k</code> или ребро 3D RWG) "
        "с амплитудой и фазой.</li>"
        "<li><b>Таблица нагрузок (9 колонок):</b> живая правка "
        "<code>R / X / L / C / Q / Z(f)</code> в синхронизации со схемой цепи и "
        "сворачиваемыми карточками нагрузок.</li>"
        "<li><b>Векторное фазирование / выравнивание луча:</b> направляйте "
        "многоисточниковые решётки задержкой кабеля или фазой по кэшированным "
        "полям портов без перезапуска решателя. <b>Apply Weights to Sources</b> "
        "переводит задержку в фазу только на рабочей частоте.</li>"
        "</ul>"
        "<p><b>Как использовать:</b> кликните элемент на схеме или правьте строку "
        "в таблице, затем нажмите <code>Ctrl+Return</code>. Нужен хотя бы один порт.</p>"
    ),
    "ground": (
        "<p><b>Земля / Почва</b> моделирует полупространство под антенной.</p>"
        "<ul>"
        "<li><b>Свободное пространство</b>, <b>Идеальная (PEC)</b> или <b>Реальная "
        "земля</b> с <b>10 профилями ITU-R P.527</b> (средняя, море, пресная вода, "
        "пашня, лес, пригород, город, скалы, пустыня, лёд).</li>"
        "<li><b>Физика реальной земли:</b> отражение Френеля для поднятых антенн и "
        "составная земля Зоммерфельда у границы раздела (ускорена Rust-ядрами в "
        "70×–162×).</li>"
        "<li><b>Единицы и противовесы:</b> проводимость в интерфейсе задаётся в "
        "<code>мСм/м</code> (<code>0.03–5000 мСм/м</code>); доступны радиальные "
        "противовесы и 3D-сдвиг/поворот.</li>"
        "</ul>"
        "<p><b>Как использовать:</b> выберите модель земли и профиль грунта, "
        "проверьте высоту над <code>z = 0</code> и выполните расчёт.</p>"
    ),
    "transform": (
        "<p><b>3D-сдвиг / поворот</b> перемещает всю конструкцию в пространстве.</p>"
        "<ul>"
        "<li>Задайте сдвиг по X/Y/Z (метры) и углы поворота в <b>градусах</b> "
        "вокруг начала координат, либо используйте кнопки <b>Центр XY / Z</b>.</li>"
        "<li>Удобно для наклонных диполей, подъёма над реальной землёй и трасс.</li>"
        "<li>Сброс возвращает исходное положение; правки отменяются через <code>Ctrl+Z</code>.</li>"
        "</ul>"
        "<p>Преобразование меняет ориентацию ДН и высоту над землёй, не искажая "
        "внутреннюю электрическую геометрию.</p>"
    ),
    "solvers": (
        "<p><b>Решатели</b> — выбор по типу геометрии, подложке и размеру:</p>"
        "<ul>"
        "<li><b><code>[CPU] galerkin_pws</code></b> (провода по умолчанию): "
        "многоядерный + Rust FP64 точный проволочный MoM (<code>AFB-EFIE-PWS-3.0</code>). "
        "Быстрее всего при <code>N ≤ 300</code>.</li>"
        "<li><b><code>[CPU] rwg_surface</code></b> и <b><code>[GPU] gpu_metal</code> "
        "/ <code>gpu_dense</code> (CUDA FP64)</b>: полноволновый 3D RWG MoM для "
        "металлических поверхностей (<code>AFB-EFIE-RWG-3D-1.0</code>); GPU "
        "ускоряет крупные решётки и 3D ДН.</li>"
        "<li><b><code>[CPU] hmat</code></b> (Внутренний): многоуровневая симметричная "
        "H-матрица ACA на Rust + ILU GMRES для <b>крупных 3D RWG (20k–40k+ рёбер)</b> "
        "и больших решёток (автопереход выше лимита плотных рёбер).</li>"
        "<li><b><code>multilayer_25d_mom</code></b> и <b><code>pmchwt_rwg</code></b> "
        "(автовыбор): 2.5D многослойные/Dual-PCB подложки и объёмные диэлектрические ДРА.</li>"
        "<li><b><code>galerkin_dense</code></b> (быстрый линейный базис), "
        "<b><code>matrix_free</code></b> (экспериментальный <code>O(N)</code> RAM GMRES) "
        "и <b><code>nec2c</code></b> (внешняя сверка NEC-2).</li>"
        "</ul>"
        "<p><b>Как использовать:</b> нажмите <code>Ctrl+Return</code>, проверьте "
        "индикатор <b>Достоверности</b> в баннере и запустите <b>Проверить сетку</b>.</p>"
    ),
    "compare": (
        "<p><b>Сравнить решатели</b> сверяет разные движки на текущей модели.</p>"
        "<ul>"
        "<li>Запускает выбранные CPU, GPU и внешний (<code>nec2c</code>) решатели "
        "бок о бок на активной антенне.</li>"
        "<li>Показывает <code>Zin</code>, <code>КСВ</code>, усиление, <code>F/B</code>, "
        "дельты к эталону и время расчёта рядом с <b>литературными ориентирами</b>.</li>"
        "<li>Опциональная 2× проверка сетки выявляет грубую дискретизацию.</li>"
        "<li>Для наложения разных вариантов конструкции на графики закрепляйте "
        "ревизии во вкладке <b>История</b>.</li>"
        "</ul>"
        "<p><b>Как использовать:</b> нажмите <b>Сравнить…</b> на вкладке Расчёт, "
        "оцените расхождение и при желании переключите активный решатель.</p>"
    ),
    "sweep": (
        "<p><b>Развёртка, TDR, Водопад и Скраб параметров</b> анализируют "
        "частотный и параметрический отклик.</p>"
        "<ul>"
        "<li><b>Импеданс / КСВ:</b> частотная развёртка с <b>Плоскостью отсчёта</b> "
        "(коаксиал + балун <code>1:1/4:1/9:1/1:4</code>), <b>Масками допусков</b> "
        "(<code>setup.limits</code>) и полосой диапазонов.</li>"
        "<li><b>TDR и вейвлет Морле:</b> переводит широкополосную <code>Γ(f)</code> в "
        "<code>Z(x)</code>/<code>ρ(x)</code> от плоскости питания (<code>t = 0</code>, "
        "<code>Δx = c·vf / (2·BW)</code>) со спектрограммой звона CWT.</li>"
        "<li><b>3D-водопад ДН:</b> полноволновая поверхность "
        "<code>Усиление(Угол, Частота)</code> по всей полосе развёртки.</li>"
        "<li><b>Динамический скраб:</b> предрасчёт 1D-сетки "
        "(<i>Сервис ▸ Динамический скраб…</i>) и настройка через <code>Alt+Колесо</code> "
        "без повторного расчёта.</li>"
        "<li><b>Живой оверлей VNA .s1p:</b> импортируйте измеренный <code>.s1p</code>, "
        "включите <b>Live VNA Watch</b> для автообновления и сравнивайте трассы через "
        "Trace Math (<code>A−B</code>, XPD, <code>|Z_A−Z_B|</code>).</li>"
        "</ul>"
        "<p><b>Как использовать:</b> задайте Начало/Конец/Точки и нажмите "
        "<b>Развёртка</b>, затем переключайте TDR, Водопад или VNA на панели графика.</p>"
    ),
    "pattern_2d": (
        "<p><b>2D-диаграмма</b> показывает полярные и угломестные сечения ДН.</p>"
        "<ul>"
        "<li>Переключайте азимут/угол места и поляризацию (<code>Полная</code>, "
        "<code>V/H</code>, <code>RHCP/LHCP</code> или наложение сравнений).</li>"
        "<li>Автоматически рассчитываются пиковое усиление, ширина луча −3 дБ, "
        "<code>F/B</code>, уровень боковых лепестков и коэффициент эллиптичности (AR).</li>"
        "<li>Закрепите ревизию в <b>Истории</b> для пунктирного наложения ДН.</li>"
        "</ul>"
        "<p><b>Как использовать:</b> выберите плоскость и поляризацию; наведите "
        "курсор для точных отсчётов или сохраните через <b>Экспорт</b>.</p>"
    ),
    "view_3d": (
        "<p><b>3D-вид</b> отображает 3D-ДН, токи <code>|J_s|</code> и сетку/провода "
        "в PyVista/VTK.</p>"
        "<ul>"
        "<li><b>3D-ДН:</b> вращение/зум, шаг сетки (<code>1°–10°</code>), пол дБ, "
        "поляризация (<code>RHCP/LHCP</code>), оверлей антенны и режим "
        "<b>Полупрозрачность</b>.</li>"
        "<li><b>Токи:</b> фазовая анимация без пересчёта (<code>▶ Анимация</code>) "
        "для проводов и 3D RWG с метками горячих точек тока (<code>J#1–J#3</code>) "
        "и заряда (<code>Q#1–Q#3</code>).</li>"
        "<li><b>Сетка / Провода:</b> цветовые слои, порты, вертикальный ползунок "
        "<b>Explode</b> и плоскость земли.</li>"
        "</ul>"
        "<p><b>Как использовать:</b> тяните для вращения, колесо — масштаб, "
        "кнопки <code>ISO / XY / XZ / YZ / Peak</code> быстро выравнивают камеру.</p>"
    ),
    "smith": (
        "<p><b>Смит / Согласование</b> анализирует импеданс и проверенное согласование.</p>"
        "<ul>"
        "<li>Кликните или перетащите цель внутри <code>|Γ| ≤ 1</code> для предпросмотра "
        "последовательного <code>r + jX</code>; отпускание запускает проверку "
        "решателем перед активацией <b>Применить</b> (<code>r &lt; 0</code> отклоняются).</li>"
        "<li><b>В один клик:</b> <b>Резонанс</b> (гасит <code>jX</code>), "
        "<b>Делитель → Zref</b> (с отчётом КПД излучения) и <b>Лестница</b>.</li>"
        "<li><b>Живой оверлей VNA .s1p:</b> наложите измеренный <code>.s1p</code> "
        "с панелью дельт <code>Δf₀</code>, <code>ΔSWR_min</code>, <code>ΔZ_in</code> "
        "и Trace Math (<code>A−B</code>, XPD, <code>|Z_A−Z_B|</code>).</li>"
        "</ul>"
        "<p><b>Как использовать:</b> ведите точку к центру (<code>Zref</code>, "
        "обычно <code>50 Ом</code>), проверьте расчёт и нажмите <b>Применить</b>.</p>"
    ),
    "presets": (
        "<p><b>Пресеты</b> — <b>113 проверенных конструкций в 11 группах</b> "
        "(включая <b>25 нативных 3D RWG / PMCHWT / 2.5D шаблонов</b>).</p>"
        "<ul>"
        "<li><b>11 групп:</b> Диэлектрики и подложки ПП (14 <code>Trusted</code>), "
        "Фазированные решётки (18), Активные решётки (9), Микрополосковые и патчи (12), "
        "Диполи (13), Монополи и вертикалы (8), Рамки (8), Яги-Уда и паразитные (8), "
        "Зеркальные и апертурные (7), Спиральные (6), Широкополосные (10).</li>"
        "<li>Каждый пресет воспроизводится через CLI с точным совпадением хэша.</li>"
        "<li>Кнопки <b>+ / −</b> в верхней панели сохраняют и удаляют ваши пресеты, "
        "а также позволяют применить пресет на новую ветку в <b>Истории</b>.</li>"
        "</ul>"
        "<p><b>Как использовать:</b> выберите пресет сверху или в этой вкладке — "
        "модель сразу загрузится и пересчитается.</p>"
    ),
    "arrays": (
        "<p><b>ФАР и пользовательские АФАР</b> моделируют сканируемые решётки.</p>"
        "<ul>"
        "<li><b>16 архитектур решёток</b> (PESA, AESA, DBF, 5G Hybrid, Батлер, "
        "адаптивный нуль, конформное кольцо, прореженная, завеса, Хансен-Вудиард, "
        "TCDA, Яги-стек, перекрёстная Яги, 2-эл вертикалы, 4-Square, коллинеар), "
        "отражающая решётка и <b>3D АФАР (1..12 колец)</b>.</li>"
        "<li>Настройка решётки (<code>hex</code>/<code>rect</code>/<code>circular_rings</code>), "
        "спада Тейлора/Чебышёва/косинуса, моноимпульса <code>Σ/Δ</code> и углов "
        "сканирования <code>(θ, φ)</code>.</li>"
        "<li>Вкладка <b>Порты / MIMO</b> даёт активные S-параметры и живое "
        "управление весами луча без пересчёта.</li>"
        "</ul>"
        "<p><b>Как использовать:</b> держите шаг меньше <code>λ / (1 + sin θ_max)</code> "
        "против дифракционных лепестков и используйте GPU или <code>hmat</code>.</p>"
    ),
    "surfaces_3d": (
        "<p><b>3D-поверхности и импорт CAD</b> решают сплошные металлические, "
        "диэлектрические и печатные антенны нативным полноволновым MoM.</p>"
        "<ul>"
        "<li><b>25 параметрических 3D-шаблонов:</b> патчи, одно- и многослойные "
        "Dual-PCB подложки, керамические ДРА, корпоративные делители и решётки, "
        "гексагональные/SOTM АФАР, Vivaldi TSA/Egg-Crate, GNSS-дроссели и зеркала.</li>"
        "<li><b>Импорт CAD:</b> <i>Файл ▸ Импорт 3D-сетки (.stl / .obj)…</i> с "
        "единицами, сваркой вершин, 4-этапной проверкой замкнутости и выбором порта.</li>"
        "<li><b>Масштабирование:</b> лимит плотных рёбер RWG (<code>6,000–32,000</code>, "
        "по умолч. <code>8,500</code>) в Настройках; более крупные сетки (до 40k+ рёбер) "
        "автоматически решаются через <code>hmat</code>.</li>"
        "</ul>"
        "<p><b>Как использовать:</b> измените размеры слева, нажмите <code>Ctrl+Return</code> "
        "и проверьте сходимость кнопкой <b>Проверить сетку</b>.</p>"
    ),
    "substrate": (
        "<p><b>Многослойный стек ПП (2.5D MoM)</b> моделирует заземлённые "
        "однослойные, закрытые обтекателем и двухплатные (Dual-PCB) патчи.</p>"
        "<ul>"
        "<li><b>Панель Stackup:</b> кликайте слои (<code>L1</code>, <code>L2</code>, "
        "<code>L3</code>…) для правки материала, толщины <code>h [мм]</code>, "
        "<code>εr</code> и <code>tan δ</code>; <b>+ Слой / −</b> добавляют и "
        "удаляют слои (до 6).</li>"
        "<li><b>22 ВЧ-материала:</b> Rogers RT/duroid и RO3000/4000, Taconic, "
        "Isola, Megtron 6, ГОСТ ФАФ-4Д / ФЛАН-5/10, FR-4, PTFE, Alumina, кварц и "
        "ABS — со стандартными чипами <b>Std h [мм]</b> и бейджем <b>≤ max_freq</b>.</li>"
        "<li><b>Точная физика:</b> формулировка Михальского–Чжэна C, деформированный "
        "контур Зоммерфельда и баланс поверхностной волны <code>TM₀</code> "
        "(<code>AFB-MPIE-25D-SUBSTRATE-1.0</code>).</li>"
        "</ul>"
        "<p><b>Как использовать:</b> загрузите пресет из группы <b>Диэлектрики и "
        "подложки ПП</b>, выберите слой, материал, чип толщины и запустите расчёт.</p>"
    ),
    "materials": (
        "<p><b>Материалы</b> задают потери проводников и свойства диэлектриков.</p>"
        "<ul>"
        "<li><b>Проводники (5):</b> PEC, медь, алюминий, латунь и сталь через "
        "точное бесселево ядро скин-эффекта.</li>"
        "<li><b>ВЧ-подложки и диэлектрики (22):</b> коммерческие ламинаты (Rogers, "
        "Taconic, Isola, Megtron 6, FR-4, PTFE), ГОСТ (ФАФ-4Д, ФЛАН-5/10), керамика "
        "(Alumina, Polycor, кварц, High-K DRA), воздух и обтекатель ABS.</li>"
        "<li><b>Почва (10 профилей ITU-R P.527):</b> проницаемость и проводимость "
        "в <code>мСм/м</code> для реальной земли.</li>"
        "</ul>"
        "<p><b>Как использовать:</b> выбирайте проводник в Геометрии и материал в "
        "панели <b>Stackup</b> (весь каталог в CLI: <code>emfieldbench materials</code>).</p>"
    ),
    "trust": (
        "<p><b>Достоверность, сходимость сетки и аппаратные эталоны</b> подтверждают "
        "инженерную точность расчёта.</p>"
        "<ul>"
        "<li><b>Индикатор в баннере:</b> зелёный <b>Trusted</b>, жёлтый "
        "<b>Caution</b> или красный <b>Warning</b> отражает аудит области применимости "
        "(тонкие провода, длина ребра RWG, баланс мощности, взаимность, лимит "
        "частоты подложки). Клик открывает подробный отчёт.</li>"
        "<li><b>Сходимость сетки в 1 клик (<code>~1.4×</code>):</b> измельчает сетку "
        "и проверяет <code>ΔZin</code>, <code>Δ|S11|</code>, <code>ΔGain</code>, "
        "<code>ΔAR</code> и баланс мощности; кнопка <b>Применить сгущённую сетку</b> "
        "фиксирует улучшение.</li>"
        "<li><b>Аппаратные эталоны (9 SHA-256 карточек):</b> сверка с измерениями "
        "IEEE/NBS (8 PASS с <code>nec2c</code>/Ми + 1 честный отказ <code>hw-009</code> "
        "для объёмных экранов до выхода FEM/FDTD).</li>"
        "</ul>"
        "<p><b>Как использовать:</b> кликните индикатор в баннере или кнопку "
        "<b>Проверить сетку</b> перед фиксацией финального проекта.</p>"
    ),
    "multiport": (
        "<p><b>Порты / MIMO</b> рассчитывает полные матрицы <code>N×N</code> и "
        "метрики разнесения для многопортовых решёток.</p>"
        "<ul>"
        "<li>Извлекает точные матрицы взаимной связи <code>Y / Z / S</code>, "
        "активный импеданс / КСВ и экспортирует Touchstone <code>.sNp</code>.</li>"
        "<li>Вычисляет IEEE-нормированные <b>ECC</b>, <b>Diversity Gain (DG)</b> и "
        "<b>TARC</b> по частоте.</li>"
        "<li>Позволяет менять амплитуды и фазы портов для сканирования луча и "
        "нулей без повторного расчёта.</li>"
        "</ul>"
        "<p><b>Как использовать:</b> загрузите многопортовую решётку, нажмите "
        "<b>Рассчитать S-параметры</b> и при необходимости экспортируйте <code>.sNp</code>.</p>"
    ),
    "optimizer": (
        "<p><b>Оптимизатор и допуски</b> настраивают конструкцию и проверяют выход годных.</p>"
        "<ul>"
        "<li><b>Оптимизатор проводов:</b> выберите параметры концов и границы; "
        "минимизирует КСВ ограниченным методом Нелдера–Мида, где каждая оценка — "
        "полный контрольный расчёт.</li>"
        "<li><b>Оптимизатор 3D-поверхностей:</b> глобально-локальный поиск с "
        "контролем краёв полосы, реализуемого усиления и AR.</li>"
        "<li><b>Допуски и Монте-Карло:</b> <i>Сервис ▸ Допуски и Монте-Карло…</i> "
        "строит диаграмму Торнадо и оценивает выход годных по <code>setup.limits</code>.</li>"
        "</ul>"
        "<p><b>Как использовать:</b> сначала сделайте коммит в <b>Истории</b>, "
        "начните с широких границ, затем сузьте их вокруг оптимума.</p>"
    ),
    "ai_copilot": (
        "<p><b>ИИ-помощник и локальный MCP-сервер</b> помогают проектировать, "
        "настраивать и проверять антенны.</p>"
        "<ul>"
        "<li><b>Панель ИИ-помощника</b> (по умолч. справа; настраивается): "
        "работает с любым OpenAI-совместимым API (или импортом <code>opencode.json</code>), "
        "показывает индикатор контекста, автосжатие на 80% и гибкие права доступа.</li>"
        "<li><b>18 слэш-команд <code>/</code>:</b> <code>/tune-match</code>, "
        "<code>/sweep-bw</code>, <code>/wideband</code>, <code>/make-cp</code>, "
        "<code>/scale-band</code>, <code>/subarray</code>, <code>/substrate</code>, "
        "<code>/verify</code> и команды сеанса (<code>/new</code>, <code>/fork</code>, "
        "<code>/compact</code>, <code>/export</code>…).</li>"
        "<li><b>Внешний MCP (<code>emfieldbench mcp</code>):</b> 26 инструментов ЭМ, "
        "5 ВЧ-руководств, 9 промптов и <b>установка в 1 клик</b> в Настройках для "
        "<b>8 клиентов</b> (OpenCode, Claude Code/Desktop, Codex, Antigravity, "
        "Cursor, DeepSeek Harness, ZCode).</li>"
        "</ul>"
        "<p><b>Как использовать:</b> откройте <b>Настройки ▸ ИИ-помощник и MCP</b>, "
        "добавьте модель или подключите агент и введите <code>/</code> в чате.</p>"
    ),
    "layout": (
        "<p><b>Окна, темы и несколько мониторов</b> настраивают рабочее пространство.</p>"
        "<ul>"
        "<li><b>4 режима раскладки:</b> верхняя панель переключает <code>Раздельно</code>, "
        "<code>Стеком</code>, <code>Модель</code> и <code>График</code>.</li>"
        "<li><b>Второй монитор:</b> кнопка <b>Открепить</b> (<code>Ctrl+Shift+D</code>) "
        "выносит графики в отдельное окно; <b>Полный экран</b> — "
        "<code>F11</code> / <code>Esc</code>.</li>"
        "<li><b>Боковые панели:</b> левая Справка (<code>Shift+F1</code>) и правый "
        "ИИ-помощник включаются отдельно и меняются местами в Настройках.</li>"
        "<li><b>Оформление:</b> 5 базовых тем (Тёмная, Тёмно-серая, <b>Sodium Vapor "
        "589 нм</b> янтарная, Светлая, Светло-серая) + 8 цветовых схем.</li>"
        "</ul>"
        "<p>Раскладка, видимость панелей и тема сохраняются автоматически.</p>"
    ),
    "history": (
        "<p><b>История и ревизии</b> хранит встроенные снимки проекта в стиле Git.</p>"
        "<ul>"
        "<li>Нажмите <b>Коммит</b> перед крупными правками или <b>+ Ветка</b> для "
        "проверки альтернативной геометрии без потери базы.</li>"
        "<li>Выберите ревизию для просмотра времени, метрик и отличий геометрии; "
        "двойной клик переключает проект на выбранное состояние.</li>"
        "<li>Кнопка <b>Закрепить</b> накладывает пунктирные кривые ревизии поверх "
        "живых графиков ДН, Смита и Развёртки.</li>"
        "</ul>"
        "<p><b>Клавиша:</b> <code>Ctrl+Shift+H</code> сразу открывает Историю.</p>"
    ),
    "logs": (
        "<p><b>Журнал и паритет CLI</b> фиксируют провенанс и точные CLI-команды.</p>"
        "<ul>"
        "<li>Каждое действие в GUI выводит точную воспроизводимую команду "
        "<code>emfieldbench</code>, решатель, число сегментов/рёбер и время.</li>"
        "<li>Предупреждения и честные отказы указывают нарушения тонких проводов, "
        "разбивки или контакта с землёй с подсказкой исправления.</li>"
        "<li>Правый клик — копировать или экспортировать журнал в скрипт/отчёт.</li>"
        "</ul>"
        "<p>При отказе или неожиданном результате сначала откройте вкладку Журнал.</p>"
    ),
}

HELP_TITLES: dict[str, str] = {
    "geometry": "Geometry",
    "wire_editor": "4-Viewport CAD Editor",
    "elements": "Feeds & Loads",
    "ground": "Ground / Soil",
    "transform": "3D Move / Rotate",
    "solvers": "Solvers",
    "compare": "Compare Solvers",
    "sweep": "Sweep, TDR & Scrub",
    "pattern_2d": "2D Radiation Pattern",
    "view_3d": "3D View (Pattern / Currents / Mesh)",
    "smith": "Smith Chart & Matching",
    "presets": "Antenna Presets (113)",
    "arrays": "Phased Arrays & AESAs",
    "surfaces_3d": "3D Surfaces & CAD Import",
    "substrate": "PCB Stackup (2.5D MoM)",
    "materials": "Conductors & RF Materials",
    "trust": "Trust Audit & Verification",
    "multiport": "Multi-Port S-Params & MIMO",
    "optimizer": "Optimizer & Tolerance",
    "ai_copilot": "AI Copilot & MCP Server",
    "layout": "Layout, Themes & Monitors",
    "history": "History & Revisions",
    "logs": "Logs & CLI Parity",
}

HELP_TITLES_RU: dict[str, str] = {
    "geometry": "Геометрия",
    "wire_editor": "4-оконный CAD-редактор",
    "elements": "Питание и нагрузки",
    "ground": "Земля / Почва",
    "transform": "3D-сдвиг / поворот",
    "solvers": "Решатели",
    "compare": "Сравнение решателей",
    "sweep": "Развёртка, TDR и скраб",
    "pattern_2d": "2D-диаграмма направленности",
    "view_3d": "3D-вид (ДН / Токи / Сетка)",
    "smith": "Диаграмма Смита и согласование",
    "presets": "Пресеты антенн (113)",
    "arrays": "ФАР и пользовательские АФАР",
    "surfaces_3d": "3D-поверхности и импорт CAD",
    "substrate": "Стек ПП (2.5D MoM)",
    "materials": "Проводники и ВЧ-материалы",
    "trust": "Достоверность и проверка сетки",
    "multiport": "Многопортовые S-параметры и MIMO",
    "optimizer": "Оптимизатор и допуски",
    "ai_copilot": "ИИ-помощник и MCP-сервер",
    "layout": "Окна, темы и мониторы",
    "history": "История и ревизии",
    "logs": "Журнал и паритет CLI",
}

HELP_DOCS_TAB: dict[str, str] = {
    "geometry": "overview",
    "wire_editor": "overview",
    "elements": "physics",
    "ground": "physics",
    "transform": "overview",
    "solvers": "solvers",
    "compare": "solvers",
    "sweep": "solvers",
    "pattern_2d": "physics",
    "view_3d": "physics",
    "smith": "matching",
    "presets": "presets",
    "arrays": "physics",
    "surfaces_3d": "physics",
    "substrate": "physics",
    "materials": "physics",
    "trust": "solvers",
    "multiport": "physics",
    "optimizer": "matching",
    "ai_copilot": "cli",
    "layout": "overview",
    "history": "overview",
    "logs": "cli",
}

QUICK_TOPICS: tuple[tuple[str, str, str], ...] = (
    ("geometry", "Geometry", "Геометрия"),
    ("elements", "Feeds & Loads", "Питание/Нагр."),
    ("ground", "Ground / Soil", "Земля / Почва"),
    ("solvers", "Solvers", "Решатели"),
    ("arrays", "Phased Arrays", "ФАР / Решётки"),
    ("surfaces_3d", "3D Surfaces", "3D-поверхн."),
    ("substrate", "PCB Stackup", "Стек ПП 2.5D"),
    ("trust", "Verify & Trust", "Проверка"),
    ("view_3d", "3D Pattern", "3D-вид ДН"),
    ("smith", "Smith / Match", "Смит / Согл."),
    ("presets", "113 Presets", "113 пресетов"),
    ("ai_copilot", "AI & MCP", "ИИ и MCP"),
)

TIPS_HTML_EN = (
    "<p><b>Shortcuts</b></p>"
    "<ul>"
    "<li><code>Ctrl+Return</code> — Solve</li>"
    "<li><code>F1</code> / <code>Shift+F1</code> — Full Docs / Context Help</li>"
    "<li><code>Ctrl+Shift+H</code> — History &amp; Revisions</li>"
    "<li><code>Ctrl+Shift+D</code> — Detach Results (2nd monitor)</li>"
    "<li><code>F11</code> / <code>Esc</code> — Full Screen / Exit</li>"
    "<li><code>Ctrl+,</code> — Settings (Themes, Solver, AI/MCP)</li>"
    "<li><code>Ctrl+Z</code> / <code>Ctrl+Shift+Z</code> — Undo / Redo</li>"
    "<li><code>Alt+Wheel</code> — Dynamic Parameter Scrub</li>"
    "<li>Wheel / Drag / Double-click — Zoom / Orbit / Reset</li>"
    "</ul>"
)

TIPS_HTML_RU = (
    "<p><b>Горячие клавиши</b></p>"
    "<ul>"
    "<li><code>Ctrl+Return</code> — расчёт</li>"
    "<li><code>F1</code> / <code>Shift+F1</code> — Документация / Справка</li>"
    "<li><code>Ctrl+Shift+H</code> — История и ревизии</li>"
    "<li><code>Ctrl+Shift+D</code> — открепить графики (2-й монитор)</li>"
    "<li><code>F11</code> / <code>Esc</code> — полный экран / выход</li>"
    "<li><code>Ctrl+,</code> — Настройки (темы, решатель, ИИ/MCP)</li>"
    "<li><code>Ctrl+Z</code> / <code>Ctrl+Shift+Z</code> — отмена / повтор</li>"
    "<li><code>Alt+Колесо</code> — динамический скраб параметров</li>"
    "<li>Колесо / перетаскивание / 2× клик — масштаб / вращение / сброс</li>"
    "</ul>"
)

# End of context_help.py
