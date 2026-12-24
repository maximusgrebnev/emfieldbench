"""Integrated bilingual (EN/RU) multi-tab Documentation & Examples dialog.

Satisfies AGENTS.md §1.7: every shipped capability, physics boundary,
solver backend, matching tool, preset, and CLI command is documented in
both English and Russian inside the running desktop app, with one-click
preset loading directly into the workbench.

Layout & HTML-shell pattern adapted from FilterBench ``ui/docs_dialog.py``
(Apache-2.0).
"""
from __future__ import annotations

import html
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..presets import BUILTIN_PRESETS
from .theme import DARK_PALETTE, build_qss


def _html_shell(pal: dict[str, Any], body_html: str) -> str:
    return f"""
    <html><head><style>
      body {{
        background-color: {pal['card_bg']};
        color: {pal['text']};
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI",
                     Inter, sans-serif;
        font-size: 13px;
        line-height: 1.55;
        margin: 12px 16px;
      }}
      h2 {{
        color: {pal['accent']};
        font-size: 15.5px;
        margin-top: 14px;
        margin-bottom: 6px;
        border-bottom: 1px solid {pal['border']};
        padding-bottom: 4px;
      }}
      h3 {{
        color: {pal['text']};
        font-size: 13.5px;
        margin-top: 10px;
        margin-bottom: 4px;
      }}
      p {{ margin: 6px 0 8px 0; }}
      ul {{ margin: 4px 0 10px 18px; padding: 0; }}
      li {{ margin-bottom: 4px; }}
      code {{
        background-color: {pal.get('pill_bg', pal['panel_bg'])};
        color: {pal['text']};
        border: 1px solid {pal.get('hairline', pal['border'])};
        font-family: "SF Mono", ui-monospace, Menlo, Consolas, monospace;
        font-size: 11.5px;
        padding: 1px 5px;
        border-radius: 4px;
      }}
      pre {{
        background-color: {pal['input_bg']};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 6px;
        padding: 10px 12px;
        font-family: "SF Mono", ui-monospace, Menlo, Consolas, monospace;
        font-size: 11.5px;
        white-space: pre-wrap;
      }}
      table {{
        border-collapse: collapse;
        width: 100%;
        margin: 8px 0 12px 0;
        font-size: 12px;
      }}
      th {{
        background-color: {pal['panel_bg']};
        color: {pal['accent']};
        text-align: left;
        padding: 6px 8px;
        border: 1px solid {pal['border']};
      }}
      td {{
        padding: 6px 8px;
        border: 1px solid {pal['border']};
        vertical-align: top;
      }}
      .callout {{
        background-color: {pal['panel_bg']};
        border-left: 3px solid {pal['accent']};
        padding: 8px 12px;
        margin: 10px 0;
        border-radius: 4px;
      }}
    </style></head><body>{body_html}</body></html>
    """


_CONTENT: dict[str, dict[str, Any]] = {
    "en": {
        "win_title": f"AntFieldBench {__version__} — Documentation",
        "btn_close": "Close",
        "btn_load": "Load Preset",
        "tabs": {
            "overview": "Overview",
            "physics": "EM Physics",
            "solvers": "Solvers",
            "matching": "Matching && Opt",
            "presets": "Presets",
            "cli": "CLI && Exports",
        },
        "overview": """
        <h2>Welcome to AntFieldBench</h2>
        <p><b>AntFieldBench</b> is an open-source, verification-first
        Method-of-Moments (MoM) antenna modeling workbench with a 100%
        headless core and full CLI/GUI parity. Every solve, sweep, pattern,
        match, and optimization carries its own formulation and model-hash
        provenance — invalid geometry or unsupported physics is refused
        explicitly rather than silently approximated.</p>

        <h2>Left Pane — Six Model &amp; Solve Tabs</h2>
        <ul>
          <li><b>Geometry</b>: the wire table with live real-world
              dimensions (<code>L [m]</code>, <code>Ø [mm]</code>, physical
              envelope), Excel/CSV import &amp; export of the wire table,
              multi-select rows and group scaling (length / radius /
              translate / rotate), and the <b>Hybrid 2D/3D Wire Editor</b>
              with drag, axis-lock, and magnetic endpoint snapping.</li>
          <li><b>Elements</b>: the unified <b>Build / Add Element Wizard</b>
              — straight, attached, or auto-connected <b>Stepped /
              Telescoping Tube</b> elements, parametric curve controls
              (circle, ellipse, spiral, helix, arc) with live preview, and
              auto-connect of nearby endpoints.</li>
          <li><b>Ground</b>: free-space, perfect PEC image, or real-earth
              ground with ITU-R P.527 terrain profiles, plus ground-mounted
              radial controls.</li>
          <li><b>Solve / Sweep</b>: backend picker, design frequency,
              <code>Zref</code>, one-click <b>▶ Solve</b> and frequency
              sweep launch with live progress.</li>
          <li><b>Presets</b>: grouped built-in and user preset browser with
              <b>+ / −</b> custom preset save/remove actions.</li>
          <li><b>Logs</b>: the bottom transcript records the exact English
              <code>antfieldbench</code> CLI equivalent of every GUI action
              so workflows remain reproducible and scriptable.</li>
        </ul>

        <h2>Right Pane — Four Result Tabs</h2>
        <ul>
          <li><b>Pattern</b>: 2D polar far-field cut with dBi rings, peak
              callouts, and antenna overlay.</li>
          <li><b>3D View</b>: segmented <code>Pattern 3D | Currents |
              Wires</code> 3D viewport with drag axis-lock, magnetic
              auto-snap, Solid/Net/Triangulated/Wireframe meshes,
              colormaps, and a live metrics HUD.</li>
          <li><b>Smith</b>: interactive on-chart Smith chart (click/drag
              target, 1-click Resonate, Pad, Ladder, Apply Match).</li>
          <li><b>Sweep</b>: R / jX / SWR frequency-sweep plots.</li>
        </ul>
        <p>All charts auto-compute on preset loads and edits at the active
        3D angular step. The <b>Right Context Help sidebar</b>
        (<code>Shift+F1</code>) explains the selected control in place.</p>

        <h2>Multi-Monitor Charts</h2>
        <ul>
          <li><b>Detach</b> any chart into an independent second-monitor
              window (<code>Ctrl/Cmd+Shift+D</code>).</li>
          <li><b>Full Screen</b> max-viewport mode
              (<code>F11</code> / <code>Esc</code>).</li>
        </ul>

        <h2>Keyboard Shortcuts</h2>
        <table>
          <tr><th>Shortcut</th><th>Action</th></tr>
          <tr>
            <td><code>Ctrl / Cmd + Return</code></td>
            <td>Solve at current frequency</td>
          </tr>
          <tr>
            <td><code>Ctrl / Cmd + N / O / S</code></td>
            <td>New / Open / Save project</td>
          </tr>
          <tr>
            <td><code>Ctrl / Cmd + Shift + S</code></td>
            <td>Save project as…</td>
          </tr>
          <tr>
            <td><code>Ctrl / Cmd + Z</code> / <code>Ctrl / Cmd + Shift + Z</code></td>
            <td>Undo / Redo model edits</td>
          </tr>
          <tr>
            <td><code>Ctrl / Cmd + ,</code></td>
            <td>Open Settings (Themes &amp; Language)</td>
          </tr>
          <tr>
            <td><code>F11</code> / <code>Esc</code></td>
            <td>Toggle / exit Full Screen Chart (max viewport)</td>
          </tr>
          <tr>
            <td><code>Ctrl / Cmd + Shift + D</code></td>
            <td>Detach / dock Results chart window (multi-monitor)</td>
          </tr>
          <tr>
            <td><code>Shift + F1</code></td>
            <td>Toggle the Right Context Help sidebar</td>
          </tr>
          <tr>
            <td><code>F1</code></td>
            <td>Open Documentation</td>
          </tr>
        </table>
        """,
        "physics": """
        <h2>Frozen Formulations</h2>
        <ul>
          <li><b><code>AFB-EFIE-PWS-3.0</code></b> — thin-wire EFIE with
              piecewise-sinusoidal Galerkin testing and the <b>exact
              cylindrical kernel</b> (elliptic-integral surface
              formulation), exact KCL junctions, and Sommerfeld ground.</li>
          <li><b><code>AFB-EFIE-RWG-3D-1.0</code></b> — full-wave 3D solid
              surface MoM on triangular meshes with Rao-Wilton-Glisson
              basis functions and exact Wilton <code>1/R</code>
              singularity extraction.</li>
        </ul>

        <h2>Junctions, Pulses &amp; Ground Models</h2>
        <ul>
          <li><b>Exact-XYZ Junctions</b>: wire endpoints sharing exact
              coordinates (within metric tolerance) are coupled by KCL
              constraints <code>Σ I_k = 0</code>. Use <b>Edit wire… →
              Connect to nearest</b> to snap endpoints cleanly.</li>
          <li><b>Pulse Addressing</b>: feed and load locations use
              <code>C0</code> (wire center, requires odd segment count),
              <code>B±k</code> (from p1), or <code>E±k</code> (from p2).</li>
          <li><b>Ground Formulations</b>:
              <ul>
                <li><code>free</code> — full-space Green's function.</li>
                <li><code>perfect</code> — exact PEC image theory at
                    <code>z = ground_z</code>.</li>
                <li><code>real</code> — <b>ITU-R P.527 real-world ground
                    terrains</b>: 10 physical profiles (average, sea, fresh
                    water, farmland, forest, suburban, city, rocky, desert,
                    ice) with per-profile permittivity and conductivity. Fresnel reflection
                    coefficients for elevated wires; Norton/Sommerfeld
                    surface-wave handling for the ground interface. Wires
                    at or below the ground plane are refused by name.</li>
              </ul></li>
          <li><b>Circular Polarization</b>: RHCP / LHCP axial-ratio (AR)
              components are computed from the complex far-field dyad —
              see the Crossed-Yagi and QFH presets.</li>
          <li><b>Conductor Losses</b>: RF skin-effect losses via the exact
              Bessel surface-impedance wire kernel (PEC, Copper,
              Aluminum, Brass, Steel).</li>
          <li><b>Fields &amp; Gain</b>: far-field gain is evaluated from
              the exact segment radiation integral normalized to accepted
              port power <code>P_acc = ½ Re(V · I*)</code>; near-field
              <code>E</code> and <code>H</code> use the exact dual
              reflection dyads over ground.</li>
        </ul>

        <h2>Antenna Array Architectures</h2>
        <p>The <code>build phased_array</code> wizard and the Presets tab
        ship 13 architectures. Quick comparison:</p>
        <table>
          <tr><th>Architecture</th><th>Code</th><th>Best For</th></tr>
          <tr>
            <td><b>PESA</b> — passive phased linear array</td>
            <td><code>linear</code></td>
            <td>Classic single-feed beam steering with a corporate feed.</td>
          </tr>
          <tr>
            <td><b>AESA</b> — active planar array</td>
            <td><code>planar</code></td>
            <td>Per-element control, 2D azimuth/elevation steering.</td>
          </tr>
          <tr>
            <td><b>DBF</b> — dual-beam formed array</td>
            <td><code>dbf_dual</code></td>
            <td>Simultaneous search + track beams (satcom).</td>
          </tr>
          <tr>
            <td><b>Hybrid mmWave</b> — subarray + digital</td>
            <td><code>hybrid</code></td>
            <td>5G/mmWave trade-off between cost and degrees of freedom.</td>
          </tr>
          <tr>
            <td><b>Switched-Beam Butler</b></td>
            <td><code>butler</code></td>
            <td>Fixed corporate beam network, no phase shifters.</td>
          </tr>
          <tr>
            <td><b>Smart / Adaptive Nulling</b></td>
            <td><code>adaptive_null</code></td>
            <td>Tapered pattern with a deep interference null.</td>
          </tr>
          <tr>
            <td><b>Conformal 3D Circular Ring</b></td>
            <td><code>conformal_ring</code></td>
            <td>360° coverage on curved platforms.</td>
          </tr>
          <tr>
            <td><b>Sparse / Thinned</b></td>
            <td><code>sparse</code></td>
            <td>Grating-lobe study with reduced element count.</td>
          </tr>
          <tr>
            <td><b>Curtain (HR)</b></td>
            <td><code>curtain</code></td>
            <td>High-resolution elevation fan beam (EW curtains).</td>
          </tr>
          <tr>
            <td><b>End-Fire Hansen-Woodyard</b></td>
            <td><code>endfire</code></td>
            <td>Maximum directivity along the array axis.</td>
          </tr>
          <tr>
            <td><b>TCDA</b> — Tightly Coupled Dipole Array</td>
            <td><code>tcda</code></td>
            <td>Strong capacitive tip coupling for ultra-wideband match.</td>
          </tr>
          <tr>
            <td><b>Phased Stacked Yagi</b></td>
            <td><code>phased_yagi</code></td>
            <td>High-gain steered Yagi stacks.</td>
          </tr>
          <tr>
            <td><b>Crossed-Yagi RHCP</b></td>
            <td><code>cross_yagi</code></td>
            <td>Right-hand circular polarization from crossed dipoles.</td>
          </tr>
          <tr>
            <td><b>Spatially Fed Reflectarray</b></td>
            <td><code>reflectarray</code></td>
            <td>Printed lens + feed; beam set by element phase law.</td>
          </tr>
        </table>
        <div class="callout"><b>Guide:</b> start with <code>linear</code>
        (PESA) to learn phase steering, then compare <code>dbf_dual</code>
        and <code>adaptive_null</code> for beam-formed and adaptive
        workflows, and finish with <code>conformal_ring</code> or
        <code>cross_yagi</code> for 3D coverage and polarization.</div>
        """,
        "solvers": """
        <h2>Grouped Solver Portfolio</h2>
        <h3>Internal Solvers</h3>
        <table>
          <tr><th>Backend</th><th>Method</th><th>Best For</th></tr>
          <tr>
            <td><code>galerkin_pws</code> (default)</td>
            <td>Piecewise-Sinusoidal Galerkin + Exact Cylindrical Kernel (FP64)</td>
            <td>Default highest-accuracy wire solver (<code>AFB-EFIE-PWS-3.0</code>):
                exact elliptic-integral cylindrical surface kernel, standing-wave
                <code>sin(kΔ)</code> basis, Bessel skin-effect wire loss (PEC, Copper,
                Aluminum, Brass, Steel), exact KCL junctions, and Sommerfeld ground.</td>
          </tr>
          <tr>
            <td><code>rwg_surface</code></td>
            <td>Full-Wave 3D Surface MoM — RWG Triangle Mesh (FP64)</td>
            <td>True 3D triangular surface EFIE (<code>AFB-EFIE-RWG-3D-1.0</code>)
                with exact Wilton <code>1/R</code> singularity extraction: solves extruded
                3D wire tubes AND solid 3D metallic surfaces directly in the main
                workbench (Presets ▸ <b>3D Solid Surfaces &amp; Patch Antennas</b> or
                the <b>+</b> builder: Air-Dielectric Microstrip Patch over Finite 3D
                Ground, Bowtie Plate, Strip Dipole, 90° Corner Reflector Sheet, and
                Solid Parabolic Dish — with full 2D/3D Pattern, <code>|J_s|</code>
                surface currents, Smith chart, and frequency sweep).</td>
          </tr>
          <tr>
            <td><code>galerkin_dense</code></td>
            <td>Piecewise-linear Galerkin EFIE (v2, FP64)</td>
            <td>Fast linear-rooftop Galerkin wire solver (<code>AFB-EFIE-GALERKIN-2.0</code>)
                with exact KCL junctions, Bessel wire loss, and Sommerfeld ground.</td>
          </tr>
          <tr>
            <td><code>gpu_metal</code></td>
            <td>GPU Dense MoM — Metal (MPS / Accelerate)</td>
            <td>Apple Silicon native hybrid solver: FP32 Metal compute shader
                for <code>O(N²)</code> matrix fill + exact FP64 near-field +
                Accelerate mixed-precision LU refinement (clean CPU Accelerate
                fallback if Metal is unavailable).</td>
          </tr>
        </table>
        <h3>Experimental Solvers (Settings toggle)</h3>
        <table>
          <tr><th>Backend</th><th>Method</th><th>Best For</th></tr>
          <tr>
            <td><code>matrix_free</code> <i>(Experimental)</i></td>
            <td>PWS Matrix-Free GMRES + RCM band precond</td>
            <td><code>AFB-EFIE-PWS-3.0</code> iterative solver without dense
                <code>Z</code>: exact cylindrical kernel, arbitrary KCL junctions,
                finite wire loss, and PEC / real+PEC ground.</td>
          </tr>
          <tr>
            <td><code>hmat</code> <i>(Experimental)</i></td>
            <td>PWS Hierarchical H-Matrix ACA + exact polish</td>
            <td><code>AFB-EFIE-PWS-3.0</code> single-level H-matrix solver with
                ACA far-block compression, arbitrary junctions, and exact PWS
                GMRES polish (<code>≤ 1e-6</code> residual gate).</td>
          </tr>
          <tr>
            <td><code>gpu_dense</code> <i>(Experimental, CUDA)</i></td>
            <td>Dense GPU MoM via CuPy + NVIDIA CUDA</td>
            <td>Experimental NVIDIA CUDA GPU solver. Automatically hidden on
                macOS unless <b>Show experimental solvers</b> is enabled in
                Settings (where it stays disabled / grayed out without CUDA).</td>
          </tr>
        </table>
        <div class="callout"><b>Windows portable CUDA:</b> build with
        <code>packaging/build_windows_portable.ps1 -BundleCuda</code> to include
        CuPy and CUDA 12.9 runtime/math libraries and headers. The target needs
        an NVIDIA driver, not a host CUDA toolkit. Without this option,
        <code>gpu_dense</code> refuses honestly when CuPy/CUDA is unavailable.</div>
        <h3>External Solvers</h3>
        <table>
          <tr><th>Backend</th><th>Method</th><th>Best For</th></tr>
          <tr>
            <td><code>nec2c</code> <i>(External)</i></td>
            <td>NEC-2 / <code>nec2c</code> (External)</td>
            <td>Independent external NEC-2 verification engine (grouped under
                <b>External Solvers</b>). One-click compile in Settings on macOS/Linux
                (or MSYS2 MinGW-w64 on Windows), or point Settings → Custom
                <code>nec2c</code> Path (plus editable <code>brew</code> /
                <code>git</code> paths) to any executable. Remove recompiles
                cleanly from the same panel.</td>
          </tr>
        </table>

        <h2>Compare Solvers</h2>
        <p>The <b>Compare Solvers</b> dialog runs the selected backends on
        the current model side by side and reports impedance, gain, and
        runtime deltas against <b>literature reference targets</b>
        (benchmark cards: published dipole, Yagi, and patch results), so
        every solver is continuously verified against external truth.</p>
        <div class="callout"><b>Honesty Contract:</b> Every solver reports
        relative residual and provenance. Non-finite results, zero port
        current, or unconverged iterative budgets raise an explicit
        refusal instead of returning garbage.</div>
        """,
        "matching": """
        <h2>Matching Tools &amp; SWR Optimizer</h2>
        <ul>
          <li><b>Interactive Circuit Schematic</b>: live schematic of the
              wire, feed, and lumped elements — click to select, drag to
              rearrange, scroll to zoom, and <b>Fit Width</b> to reset the
              view.</li>
          <li><b>Lumped Loads Table (9 columns)</b>:
              <code>Type / Wire / Pulse / R / X / L / C / Q / Z(f)</code>
              — edit resistance, reactance, L, C, and Q per load, with the
              computed <code>Z(f)</code> shown live for every entry.</li>
          <li><b>Match Advisor (Series Reactance)</b>: cancels port
              reactance with a single lossless series <code>L</code> or
              <code>C</code> on the source pulse and verifies the result
              with a fresh solve. Shunt (L/π) networks are not faked
              because a wire port lacks a ground return path.</li>
          <li><b>Interactive Smith Chart (Click / Drag Scrub)</b>:
              embedded in the results pane. Dragging inside the
              <code>|Γ| ≤ 1</code> disc previews an unverified series
              <code>r + jX</code> proposal; releasing runs a fresh solver
              verification before arming Apply. Non-passive targets
              (<code>r &lt; 0</code>) are refused.</li>
          <li><b>One-Click Actions</b>: <b>Resonate</b> cancels jX at the
              design frequency; <b>Pad → Zref</b> lands
              <code>Re(Zin) &lt; Zref</code> exactly on <code>Zref</code>
              with one series <code>r + jX</code> element while explicitly
              reporting radiation efficiency and dissipated fraction.</li>
          <li><b>Series Ladder (Multiple Pulses)</b>: solves for lossless
              series reactances at distinct pulses along the wire to shift
              both <code>Re(Zin)</code> and <code>Im(Zin)</code> via
              current-distribution coupling, verified before Apply.</li>
          <li><b>HF Tools</b>: quick band-planning helpers (wavelength /
              segment-length checks, resonance estimates) alongside the
              matching panel.</li>
          <li><b>SWR Coordinate Optimizer</b>: bounds-constrained
              Nelder-Mead minimization of SWR over wire endpoints where
              <b>every evaluation is a full gated solve</b>. Exhausting
              the budget is a refusal, never a silently truncated guess.</li>
        </ul>
        """,
        "cli": """
        <h2>CLI Commands &amp; Export Formats</h2>
<pre># Project creation and inspection
antfieldbench new model.afb.json --name dipole_20m --freq 14.05e6 --unit m
antfieldbench check model.afb.json --json
antfieldbench info model.afb.json --json
antfieldbench gui model.afb.json --lang en

# Parametric builders — 32 wire/array templates + surface
antfieldbench build phased_array arr.afb.json --architecture dbf_dual \\
    --nx 4 --ny 2 --dx-lambda 0.55 --steer-az 30
antfieldbench build reflectarray ra.afb.json --nx 8 --ny 8 --focal-lambda 0.6
antfieldbench build surface patch.afb.json --surface-kind patch_ground
antfieldbench build dipole dipole.afb.json --freq 14.05e6 --zref 50 --radius-mm 1 --force

# Solve with any backend (galerkin_pws | rwg_surface | gpu_metal | nec2c | ...)
antfieldbench solve model.afb.json --freq 14.05e6 --backend galerkin_pws --json
antfieldbench solve model.afb.json --backend rwg_surface
antfieldbench solve model.afb.json --backend gpu_metal
antfieldbench solve model.afb.json --backend nec2c

# Preset library (grouped built-ins + user designs)
antfieldbench presets list
antfieldbench presets build yagi_3el_20m --out yagi.afb.json --force

# Frequency sweep, far field &amp; exports
antfieldbench sweep model.afb.json --range 13.8e6 14.3e6 11 --out sweep.csv \\
    --zenith-step 10 --azimuth-step 30
antfieldbench export model.afb.json sweep --range 13.8e6 14.3e6 11 \\
    --zenith-step 10 --azimuth-step 30 --out out/sweep
antfieldbench farfield model.afb.json --freq 14.05e6 \\
    --zenith-step 10 --azimuth-step 30 --out out/ant

# Solver-verified matching (series L/C, ladder, lossy pad)
antfieldbench match model.afb.json --freq 14.05e6 --backend galerkin_pws \\
    --pad --apply matched.afb.json --force

# SWR optimizer over bounded wire endpoints
antfieldbench optimize model.afb.json --param 1:p2:y:0.3:6.0 --max-evals 300

# Near-field, conversion, reports, bakeoff, benchmarks &amp; NEC export
antfieldbench nearfield model.afb.json --box=0,0,0,2,0,2 --samples 9,9,9
antfieldbench convert model.maa model.afb.json
antfieldbench report model.afb.json --out report.pdf --lang en --fig-format png
antfieldbench bakeoff model.afb.json --repeat 3 --out dashboard.json
antfieldbench bench benchmarks/cards/*-v2.json --json
antfieldbench nec-export model.afb.json -o model.nec</pre>
        <p>All core operations run completely headlessly without
        <code>PySide6</code> or <code>pyvista</code>. See
        <code>docs/CLI_REFERENCE.md</code> and
        <code>docs/FILE_FORMATS.md</code> for complete specifications.</p>
        """,
    },
    "ru": {
        "win_title": f"AntFieldBench {__version__} — Документация",
        "btn_close": "Закрыть",
        "btn_load": "Загрузить пресет",
        "tabs": {
            "overview": "Обзор",
            "physics": "Физика ЭМ",
            "solvers": "Решатели",
            "matching": "Согласование",
            "presets": "Пресеты",
            "cli": "CLI и экспорт",
        },
        "overview": """
        <h2>Добро пожаловать в AntFieldBench</h2>
        <p><b>AntFieldBench</b> — открытая среда моделирования антенн
        методом моментов (MoM) с полностью автономным вычислительным ядром
        и полным паритетом CLI и GUI. Каждый расчёт, развёртка, ДН,
        согласование и оптимизация имеют провенанс модели и формулировки —
        некорректная геометрия или неподдерживаемая физика явно
        отклоняются без скрытых приближений.</p>

        <h2>Левая панель — шесть вкладок модели и расчёта</h2>
        <ul>
          <li><b>Геометрия</b>: таблица проводов с реальными размерами
              (<code>L [м]</code>, <code>Ø [мм]</code>, габариты), импорт и
              экспорт таблицы в Excel/CSV, множественный выбор строк и
              групповое масштабирование (длина / радиус / сдвиг / поворот),
              а также <b>Гибридный 2D/3D-редактор проводов</b> с
              перетаскиванием, блокировкой осей и магнитным притяжением
              концов.</li>
          <li><b>Элементы</b>: единый <b>мастер построения / добавления
              элемента</b> — прямые, присоединённые и автостыкуемые
              <b>ступенчатые / телескопические трубы</b>, параметрические
              кривые (окружность, эллипс, спираль, винт, дуга) с живым
              предпросмотром и автостык близких концов.</li>
          <li><b>Земля</b>: свободное пространство, идеальная PEC-земля
              или реальная земля с рельефами ITU-R P.527 и управлением
              противовесами на земле.</li>
          <li><b>Расчёт / развёртка</b>: выбор решателя, расчётная
              частота, <code>Zref</code>, запуск <b>▶ Расчёт</b> и
              частотной развёртки с живым прогрессом.</li>
          <li><b>Пресеты</b>: сгруппированный браузер встроенных и
              пользовательских пресетов с кнопками <b>+ / −</b> для
              сохранения и удаления своих пресетов.</li>
          <li><b>Журнал</b>: нижний протокол фиксирует точный эквивалент
              каждого действия в CLI (на английском для воспроизводимости
              и скриптования).</li>
        </ul>

        <h2>Правая панель — четыре вкладки результатов</h2>
        <ul>
          <li><b>ДН</b>: 2D полярная диаграмма дальней зоны с кольцами
              дБи, пиками и наложением антенны.</li>
          <li><b>3D-вид</b>: сегменты <code>3D-ДН | Токи | Провода</code>,
              3D-перетаскивание с блокировкой оси и магнитной привязкой,
              сетка/триангуляция, псевдоцвет, оси и кольца дБи, пики и
              HUD-метрики.</li>
          <li><b>Смит</b>: интерактивная диаграмма Смита прямо на графике
              (клик/перетаскивание цели, Резонанс, Делитель, Лестница,
              Применить).</li>
          <li><b>Развёртка</b>: графики R / jX / КСВ по частоте.</li>
        </ul>
        <p>Все графики автоматически пересчитываются при загрузке пресетов
        и правках с выбранным шагом 3D. <b>Правая панель контекстной
        справки</b> (<code>Shift+F1</code>) поясняет выбранный элемент
        управления прямо на месте.</p>

        <h2>Многомониторные графики</h2>
        <ul>
          <li><b>Открепить</b> любой график в отдельное окно второго
              монитора (<code>Ctrl/Cmd+Shift+D</code>).</li>
          <li><b>Полный экран</b> — режим максимального вида
              (<code>F11</code> / <code>Esc</code>).</li>
        </ul>

        <h2>Горячие клавиши</h2>
        <table>
          <tr><th>Клавиши</th><th>Действие</th></tr>
          <tr>
            <td><code>Ctrl / Cmd + Return</code></td>
            <td>Выполнить расчёт на текущей частоте</td>
          </tr>
          <tr>
            <td><code>Ctrl / Cmd + N / O / S</code></td>
            <td>Новый / Открыть / Сохранить проект</td>
          </tr>
          <tr>
            <td><code>Ctrl / Cmd + Shift + S</code></td>
            <td>Сохранить проект как…</td>
          </tr>
          <tr>
            <td><code>Ctrl / Cmd + Z</code> / <code>Ctrl / Cmd + Shift + Z</code></td>
            <td>Отменить / Повторить правки</td>
          </tr>
          <tr>
            <td><code>Ctrl / Cmd + ,</code></td>
            <td>Открыть настройки (темы и язык)</td>
          </tr>
          <tr>
            <td><code>F11</code> / <code>Esc</code></td>
            <td>Полноэкранный режим графиков / выход</td>
          </tr>
          <tr>
            <td><code>Ctrl / Cmd + Shift + D</code></td>
            <td>Открепить / закрепить окно графиков (второй монитор)</td>
          </tr>
          <tr>
            <td><code>Shift + F1</code></td>
            <td>Показать / скрыть правую панель контекстной справки</td>
          </tr>
          <tr>
            <td><code>F1</code></td>
            <td>Открыть документацию</td>
          </tr>
        </table>
        """,
        "physics": """
        <h2>Замороженные формулировки</h2>
        <ul>
          <li><b><code>AFB-EFIE-PWS-3.0</code></b> — тонкопроволочное EFIE
              с кусочно-синусоидальным Галёркиным и <b>точным
              цилиндрическим ядром</b> (поверхностная формулировка через
              эллиптические интегралы), точный KCL в узлах и земля
              Зоммерфельда.</li>
          <li><b><code>AFB-EFIE-RWG-3D-1.0</code></b> — полноволновый 3D
              MoM сплошных поверхностей на треугольных сетках с базисом
              Рао-Уилтона-Глисона и точным выделением сингулярности
              Уилтона <code>1/R</code>.</li>
        </ul>

        <h2>Узлы, импульсы и модели земли</h2>
        <ul>
          <li><b>Точные XYZ-узлы</b>: концы проводов с совпадающими
              координатами автоматически связываются условием Кирхгофа
              <code>Σ I_k = 0</code>. Используйте <b>Править провод… →
              Присоединить к ближайшему</b> для точного стыка.</li>
          <li><b>Адресация импульсов</b>: источники и нагрузки задаются
              как <code>C0</code> (центр провода, требуется нечётное
              число сегментов), <code>B±k</code> (от p1) или
              <code>E±k</code> (от p2).</li>
          <li><b>Модели земли</b>:
              <ul>
                <li><code>free</code> — свободное пространство.</li>
                <li><code>perfect</code> — идеальная проводящая земля
                    (метод зеркальных изображений на
                    <code>z = ground_z</code>).</li>
                <li><code>real</code> — <b>реальные рельефы земли
                    ITU-R P.527</b>: 10 физических профилей (средняя,
                    городская, пригородная, пашня, холмы, море/соль,
                    пресная вода, пустыня, болото, лес) со своими
                    ε и σ. Коэффициенты Френеля для поднятых проводов;
                    поверхностные волны Зоммерфельда на границе раздела.
                    Провода на уровне земли или ниже явно отклоняются.</li>
              </ul></li>
          <li><b>Circular Polarization</b>: составляющие RHCP / LHCP и
              осевая доля (AR) вычисляются из комплексной диады дальней
              зоны — см. пресеты Crossed-Yagi и QFH.</li>
          <li><b>Потери в проводниках</b>: ВЧ-потери скин-эффекта через
              точное бесселево ядро поверхностного импеданса (PEC, медь,
              алюминий, латунь, сталь).</li>
          <li><b>Поля и усиление</b>: ДН в дальней зоне нормируется на
              подводимую мощность порта
              <code>P_acc = ½ Re(V · I*)</code>; ближнее поле
              <code>E</code> и <code>H</code> использует точные
              дуальные диады отражения над землёй.</li>
        </ul>

        <h2>Архитектуры фазированных решёток</h2>
        <p>Мастер <code>build phased_array</code> и вкладка Пресеты
        содержат 13 архитектур. Краткое сравнение:</p>
        <table>
          <tr><th>Архитектура</th><th>Код</th><th>Назначение</th></tr>
          <tr>
            <td><b>PESA</b> — пассивная линейная ФАР</td>
            <td><code>linear</code></td>
            <td>Классическое фазовое сканирование луча с корпоративным питателем.</td>
          </tr>
          <tr>
            <td><b>AESA</b> — активная планарная ФАР</td>
            <td><code>planar</code></td>
            <td>Индивидуальное управление элементом, 2D-сканирование.</td>
          </tr>
          <tr>
            <td><b>DBF</b> — двухлучевая ФАР</td>
            <td><code>dbf_dual</code></td>
            <td>Одновременные лучи поиск + сопровождение (спутниковая связь).</td>
          </tr>
          <tr>
            <td><b>Гибридная мм-волновая</b> — подрешётка + цифровая</td>
            <td><code>hybrid</code></td>
            <td>Компромисс цена/свобода для 5G и мм-волн.</td>
          </tr>
          <tr>
            <td><b>Переключаемый луч Батлера</b></td>
            <td><code>butler</code></td>
            <td>Фиксированная лучевая сеть без фазовращателей.</td>
          </tr>
          <tr>
            <td><b>Умное / адаптивное подавление</b></td>
            <td><code>adaptive_null</code></td>
            <td>Диаграмма с глубоким нулём против помехи.</td>
          </tr>
          <tr>
            <td><b>Конформное 3D-кольцо</b></td>
            <td><code>conformal_ring</code></td>
            <td>Круговое покрытие 360° на искривлённых платформах.</td>
          </tr>
          <tr>
            <td><b>Разрежённая / прореженная</b></td>
            <td><code>sparse</code></td>
            <td>Изучение дифракционных лепестков при меньшем числе элементов.</td>
          </tr>
          <tr>
            <td><b>Завеса (ВЫС)</b></td>
            <td><code>curtain</code></td>
            <td>Высокоразрешающий узкий луч по азимуту (РЛС завесы).</td>
          </tr>
          <tr>
            <td><b>Продольная решётка Хансена-Вудиарда</b></td>
            <td><code>endfire</code></td>
            <td>Максимальная направленность вдоль оси решётки.</td>
          </tr>
          <tr>
            <td><b>TCDA</b> — сильносвязанная дипольная решётка</td>
            <td><code>tcda</code></td>
            <td>Ёмкостная связь концов для сверхширокополосного согласования.</td>
          </tr>
          <tr>
            <td><b>Фазированный стек Яги</b></td>
            <td><code>phased_yagi</code></td>
            <td>Высокоусиленные сканируемые стеки Яги.</td>
          </tr>
          <tr>
            <td><b>Перекрёстная Яги RHCP</b></td>
            <td><code>cross_yagi</code></td>
            <td>Правая круговая поляризация из перекрёстных диполей.</td>
          </tr>
          <tr>
            <td><b>Пространственно-питаемая отражающая решётка</b></td>
            <td><code>reflectarray</code></td>
            <td>Печатная линза + питатель; луч задаётся фазовым законом.</td>
          </tr>
        </table>
        <div class="callout"><b>Гид:</b> начните с <code>linear</code>
        (PESA), чтобы освоить фазовое сканирование, затем сравните
        <code>dbf_dual</code> и <code>adaptive_null</code> для
        лучеформирования и адаптивных схем, и завершите
        <code>conformal_ring</code> или <code>cross_yagi</code> для 3D
        покрытия и поляризации.</div>
        """,
        "solvers": """
        <h2>Сгруппированный портфель решателей</h2>
        <h3>Внутренние решатели</h3>
        <table>
          <tr><th>Метод</th><th>Алгоритм</th><th>Назначение</th></tr>
          <tr>
            <td><code>galerkin_pws</code> (по умолчанию)</td>
            <td>Кусочно-синусоидальный Галёркин PWS + точное цилиндрическое ядро (FP64)</td>
            <td>Основной высокоточный решатель (<code>AFB-EFIE-PWS-3.0</code>):
                точное ядро через эллиптические интегралы, синусоидальный базис,
                потери скин-эффекта (PEC, медь, алюминий, латунь, сталь),
                точный KCL в узлах и земля Зоммерфельда.</td>
          </tr>
          <tr>
            <td><code>rwg_surface</code></td>
            <td>Полноволновый 3D поверхностный MoM — RWG (FP64)</td>
            <td>Настоящее 3D-поверхностное EFIE на треугольной сетке
                (<code>AFB-EFIE-RWG-3D-1.0</code>) с точным выделением сингулярности
                Уилтона: решает 3D-трубки проводов и сплошные металлические
                3D-поверхности прямо в основном окне (пресеты
                <b>3D Solid Surfaces &amp; Patch Antennas</b> или мастер <b>+</b>:
                воздушный патч над конечной 3D-землёй, плоская бабочка, ленточный
                диполь, сплошной уголок 90°, параболическое зеркало — с 2D/3D ДН,
                поверхностными токами <code>|J_s|</code>, Смитом и развёрткой).</td>
          </tr>
          <tr>
            <td><code>galerkin_dense</code></td>
            <td>Кусочно-линейный Галёркин EFIE (v2, FP64)</td>
            <td>Быстрый линейный Галёркин (<code>AFB-EFIE-GALERKIN-2.0</code>)
                с точным KCL, бесселевым скин-эффектом и землёй Зоммерфельда.</td>
          </tr>
          <tr>
            <td><code>gpu_metal</code></td>
            <td>GPU плотный MoM — Metal (MPS / Accelerate)</td>
            <td>Нативный гибридный решатель для Apple Silicon: вычисление
                дальней зоны <code>O(N²)</code> в шейдере Metal (FP32) + точная
                ближняя зона FP64 + смешанный LU/IR на Accelerate (с плавным
                откатом на CPU Accelerate).</td>
          </tr>
        </table>
        <h3>Экспериментальные решатели (тумблер в Настройках)</h3>
        <table>
          <tr><th>Метод</th><th>Алгоритм</th><th>Назначение</th></tr>
          <tr>
            <td><code>matrix_free</code> <i>(экспериментальный)</i></td>
            <td>PWS безматричный GMRES + RCM ленточный предобусл.</td>
            <td>Итерационный решатель <code>AFB-EFIE-PWS-3.0</code> без плотной
                матрицы <code>Z</code>: точное цилиндрическое ядро, любые узлы
                KCL, потери в проводнике и земля PEC / real+PEC.</td>
          </tr>
          <tr>
            <td><code>hmat</code> <i>(экспериментальный)</i></td>
            <td>PWS иерархическая H-матрица ACA + точная доводка</td>
            <td>Одноуровневый H-матричный решатель <code>AFB-EFIE-PWS-3.0</code>
                со сжатием ACA, поддержкой узлов KCL и точной доводкой GMRES
                (проверка невязки <code>≤ 1e-6</code>).</td>
          </tr>
          <tr>
            <td><code>gpu_dense</code> <i>(экспериментальный, CUDA)</i></td>
            <td>Плотный GPU MoM через CuPy + NVIDIA CUDA</td>
            <td>Экспериментальный CUDA-решатель на GPU NVIDIA. На macOS скрыт
                по умолчанию, пока не включён параметр <b>Показывать
                экспериментальные решатели</b> в Настройках.</td>
          </tr>
        </table>
        <div class="callout"><b>Портативная сборка CUDA для Windows:</b>
        используйте <code>packaging/build_windows_portable.ps1 -BundleCuda</code>,
        чтобы включить CuPy и библиотеки времени выполнения CUDA 12.9 и заголовки.
        На целевом компьютере нужен драйвер NVIDIA, а не toolkit CUDA хоста.
        Без этой опции <code>gpu_dense</code> честно отклоняет запуск при
        отсутствии CuPy/CUDA.</div>
        <h3>Внешние решатели</h3>
        <table>
          <tr><th>Метод</th><th>Алгоритм</th><th>Назначение</th></tr>
          <tr>
            <td><code>nec2c</code> <i>(внешний)</i></td>
            <td>NEC-2 / <code>nec2c</code> (внешний)</td>
            <td>Независимый внешний решатель NEC-2 (в группе <b>Внешние решатели</b>).
                Установка в один клик в Настройках (на Windows через MSYS2
                MinGW-w64) или ручной путь к <code>nec2c</code>, <code>brew</code>
                и <code>git</code>. Удаление и переустановка — из той же панели.</td>
          </tr>
        </table>

        <h2>Сравнение решателей</h2>
        <p>Диалог <b>Сравнить решатели</b> запускает выбранные решатели на
        текущей модели бок о бок и показывает разницы по импедансу, усилению
        и времени счёта относительно <b>литературных эталонных целей</b>
        (карточки бенчмарков: опубликованные результаты диполя, Яги и патча),
        так что каждый решатель непрерывно проверяется по внешней истине.</p>
        <div class="callout"><b>Принцип честности:</b> каждый решатель
        возвращает относительную невязку и провенанс. Неконечные значения,
        нулевой ток порта или исчерпание бюджета итераций приводят к
        явному отказу.</div>
        """,
        "matching": """
        <h2>Инструменты согласования и оптимизатор КСВ</h2>
        <ul>
          <li><b>Интерактивная схема цепи</b>: живая схема провода,
              питания и сосредоточенных элементов — клик для выбора,
              перетаскивание для перестановки, колесо для масштаба и
              <b>Подогнать ширину</b> для сброса вида.</li>
          <li><b>Таблица сосредоточенных нагрузок (9 колонок)</b>:
              <code>Тип / Провод / Импульс / R / X / L / C / Q / Z(f)</code>
              — правьте R, X, L, C и Q каждой нагрузки с живым расчётом
              <code>Z(f)</code> для каждой записи.</li>
          <li><b>Согласующий адаптер (последовательная реактивность)</b>:
              компенсирует реактивную часть импеданса одним элементом
              <code>L</code> или <code>C</code> на импульсе питания с
              последующей проверочной пересимуляцией.</li>
          <li><b>Интерактивная диаграмма Смита (клик / перетаскивание)</b>:
              встроена в панель результатов. Перетаскивание внутри круга
              <code>|Γ| ≤ 1</code> показывает предварительное предложение
              <code>r + jX</code>; отпускание запускает проверочный расчёт
              решателем. Непассивные цели (<code>r &lt; 0</code>)
              отклоняются.</li>
          <li><b>Действия в один клик</b>: <b>Резонанс</b> гасит jX на
              расчётной частоте; <b>Делитель → Zref</b> точно доводит
              <code>Re(Zin) &lt; Zref</code> до <code>Zref</code> одним
              последовательным элементом <code>r + jX</code>, явно показывая
              КПД излучения и долю рассеиваемой мощности.</li>
          <li><b>Лестница реактивностей</b>: подбирает набор реактивностей
              без потерь в разных импульсах провода, меняя и
              <code>Re(Zin)</code> за счёт перераспределения тока.</li>
          <li><b>HF Tools</b>: быстрые справочники КВ-планирования
              (проверки длины волны и сегментов, оценки резонанса) рядом с
              панелью согласования.</li>
          <li><b>Оптимизатор КСВ</b>: минимизация КСВ методом Нелдера–Мида
              по ограниченным координатам концов проводов, где <b>каждая
              оценка — полный контрольный расчёт</b>. Превышение бюджета
              вызывает отказ.</li>
        </ul>
        """,
        "cli": """
        <h2>Команды CLI и форматы экспорта</h2>
<pre># Создание и проверка проекта
antfieldbench new model.afb.json --name dipole_20m --freq 14.05e6 --unit m
antfieldbench check model.afb.json --json
antfieldbench info model.afb.json --json
antfieldbench gui model.afb.json --lang ru

# Параметрические билдеры — 32 шаблона проводов/решёток + поверхность
antfieldbench build phased_array arr.afb.json --architecture dbf_dual \\
    --nx 4 --ny 2 --dx-lambda 0.55 --steer-az 30
antfieldbench build reflectarray ra.afb.json --nx 8 --ny 8 --focal-lambda 0.6
antfieldbench build surface patch.afb.json --surface-kind patch_ground
antfieldbench build dipole dipole.afb.json --freq 14.05e6 --zref 50 --radius-mm 1 --force

# Расчёт любым решателем (galerkin_pws | rwg_surface | gpu_metal | nec2c | ...)
antfieldbench solve model.afb.json --freq 14.05e6 --backend galerkin_pws --json
antfieldbench solve model.afb.json --backend rwg_surface
antfieldbench solve model.afb.json --backend gpu_metal
antfieldbench solve model.afb.json --backend nec2c

# Библиотека пресетов (встроенные группы + пользовательские)
antfieldbench presets list
antfieldbench presets build yagi_3el_20m --out yagi.afb.json --force

# Частотная развёртка, дальнее поле и экспорты
antfieldbench sweep model.afb.json --range 13.8e6 14.3e6 11 --out sweep.csv \\
    --zenith-step 10 --azimuth-step 30
antfieldbench export model.afb.json sweep --range 13.8e6 14.3e6 11 \\
    --zenith-step 10 --azimuth-step 30 --out out/sweep
antfieldbench farfield model.afb.json --freq 14.05e6 \\
    --zenith-step 10 --azimuth-step 30 --out out/ant

# Проверенное решателем согласование (L/C, лестница, делитель)
antfieldbench match model.afb.json --freq 14.05e6 --backend galerkin_pws \\
    --pad --apply matched.afb.json --force

# Оптимизатор КСВ по ограниченным концам проводов
antfieldbench optimize model.afb.json --param 1:p2:y:0.3:6.0 --max-evals 300

# Ближнее поле, конвертация, отчёты, bakeoff, тесты и NEC-экспорт
antfieldbench nearfield model.afb.json --box=0,0,0,2,0,2 --samples 9,9,9
antfieldbench convert model.maa model.afb.json
antfieldbench report model.afb.json --out report.pdf --lang ru --fig-format png
antfieldbench bakeoff model.afb.json --repeat 3 --out dashboard.json
antfieldbench bench benchmarks/cards/*-v2.json --json
antfieldbench nec-export model.afb.json -o model.nec</pre>
        <p>Все вычисления работают без <code>PySide6</code> и
        <code>pyvista</code>. Подробности: <code>docs/CLI_REFERENCE.md</code>
        и <code>docs/FILE_FORMATS.md</code>.</p>
        """,
    },
}


class DocsDialog(QDialog):
    """Bilingual (EN/RU) multi-tab Documentation & Interactive Presets."""

    preset_requested = Signal(str)

    _TAB_KEYS = ("overview", "physics", "solvers", "matching", "presets", "cli")

    def __init__(
        self,
        palette: dict[str, Any] | None = None,
        parent: QWidget | None = None,
        *,
        lang: str = "en",
    ) -> None:
        super().__init__(parent)
        self._pal = palette or DARK_PALETTE
        self._lang = lang if lang in _CONTENT else "en"
        self._browsers: dict[str, QTextBrowser] = {}
        self._preset_btns: list[QPushButton] = []

        self.resize(780, 620)
        self.setMinimumSize(640, 500)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 14, 14, 12)
        outer.setSpacing(10)

        self.tabs = QTabWidget(self)
        outer.addWidget(self.tabs, 1)

        for key in ("overview", "physics", "solvers", "matching"):
            br = QTextBrowser(self)
            br.setOpenExternalLinks(False)
            self._browsers[key] = br
            self.tabs.addTab(br, "")

        # Interactive Presets tab
        self._presets_page = self._build_presets_tab()
        self.tabs.addTab(self._presets_page, "")

        br_cli = QTextBrowser(self)
        br_cli.setOpenExternalLinks(False)
        self._browsers["cli"] = br_cli
        self.tabs.addTab(br_cli, "")

        foot = QHBoxLayout()
        foot.addStretch(1)
        self.btn_close = QPushButton("", self)
        self.btn_close.setObjectName("PrimaryButton")
        self.btn_close.clicked.connect(self.accept)
        foot.addWidget(self.btn_close)
        outer.addLayout(foot)

        self.apply_palette(self._pal)
        self.retranslate_ui(self._lang)

    def select_tab(self, key: str) -> None:
        """Switch to the tab identified by ``key`` (index 0..5)."""
        idx_map = {k: i for i, k in enumerate(self._TAB_KEYS)}
        idx = idx_map.get(key)
        if idx is None:
            return
        self.tabs.setCurrentIndex(idx)

    def _build_presets_tab(self) -> QWidget:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        inner = QWidget(scroll)
        inner.setObjectName("SidebarInner")
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(6, 6, 10, 6)
        lay.setSpacing(10)

        by_group: dict[str, list[dict[str, Any]]] = {}
        for entry in BUILTIN_PRESETS:
            by_group.setdefault(entry["group"], []).append(entry)
        for group, items in by_group.items():
            g_lbl = QLabel(group, inner)
            g_lbl.setObjectName("SettingsSectionTitle")
            lay.addWidget(g_lbl)
            for entry in items:
                card = QFrame(inner)
                card.setObjectName("PresetCard")
                clay = QHBoxLayout(card)
                clay.setContentsMargins(12, 10, 12, 10)
                clay.setSpacing(12)

                col = QVBoxLayout()
                col.setSpacing(3)
                t_lbl = QLabel(
                    f"<b>{html.escape(entry['title'])}</b> "
                    f"<span style='opacity:0.7'>[{html.escape(entry['badge'])}]</span>",
                    card,
                )
                col.addWidget(t_lbl)
                if entry.get("summary"):
                    s_lbl = QLabel(entry["summary"], card)
                    s_lbl.setObjectName("SettingsDesc")
                    s_lbl.setWordWrap(True)
                    col.addWidget(s_lbl)
                if entry.get("cli"):
                    c_lbl = QLabel(f"$ {entry['cli']}", card)
                    c_lbl.setObjectName("MutedLabel")
                    c_lbl.setWordWrap(True)
                    col.addWidget(c_lbl)
                clay.addLayout(col, 1)

                btn = QPushButton("", card)
                btn.setObjectName("ToolButton")
                key = entry["key"]
                btn.clicked.connect(lambda _=False, k=key: self._load_preset(k))
                self._preset_btns.append(btn)
                clay.addWidget(btn, 0)
                lay.addWidget(card)

        lay.addStretch(1)
        scroll.setWidget(inner)
        return scroll

    def _load_preset(self, key: str) -> None:
        self.preset_requested.emit(key)
        self.accept()

    def apply_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self.setStyleSheet(build_qss(palette))
        self._render_html()

    def retranslate_ui(self, lang: str) -> None:
        self._lang = lang if lang in _CONTENT else "en"
        c = _CONTENT[self._lang]
        self.setWindowTitle(c["win_title"])
        self.btn_close.setText(c["btn_close"])
        tab_keys = ("overview", "physics", "solvers", "matching",
                    "presets", "cli")
        for idx, tk in enumerate(tab_keys):
            self.tabs.setTabText(idx, c["tabs"][tk])
        for btn in self._preset_btns:
            btn.setText(c["btn_load"])
        self._render_html()

    def _render_html(self) -> None:
        c = _CONTENT[self._lang]
        for key, br in self._browsers.items():
            br.setHtml(_html_shell(self._pal, c[key]))


__all__ = ["BUILTIN_PRESETS", "DocsDialog"]
