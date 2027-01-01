"""Integrated bilingual (EN/RU) multi-tab Documentation & Examples dialog.

Satisfies AGENTS.md §1.7: every shipped capability, physics boundary,
solver backend, matching tool, preset, and CLI command is documented in
both English and Russian inside the running desktop app, with one-click
preset loading directly into the workbench.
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
from ..presets import BUILTIN_PRESETS, PRESET_GROUPS
from .theme import DARK_PALETTE, build_qss


def _html_shell(pal: dict[str, Any], body_html: str) -> str:
    from .theme import MONO_FONT_FAMILY, UI_FONT_FAMILY

    return f"""
    <html><head><style>
      body {{
        background-color: {pal['card_bg']};
        color: {pal['text']};
        font-family: {UI_FONT_FAMILY};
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
        font-family: {MONO_FONT_FAMILY};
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
        font-family: {MONO_FONT_FAMILY};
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
        "win_title": f"EMFieldBench {__version__} — Documentation",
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
        <h2>Welcome to EMFieldBench</h2>
        <p><b>EMFieldBench</b> is an open-source, self-verifying full-wave
        Method-of-Moments (MoM) electromagnetic and antenna engineering
        workbench with a 100% headless core and full CLI/GUI parity. It
        combines exact thin-wire <b>PWS-3.0</b>, 3D metallic <b>RWG-3D</b>,
        homogeneous dielectric <b>PMCHWT-RWG</b>, and <b>2.5D multilayer /
        Dual-PCB grounded-substrate MPIE</b> with Rust native CPU kernels,
        40k-edge H-Matrix compression, Apple Metal / NVIDIA CUDA FP64 GPUs,
        and 1-click mesh convergence &amp; hardware benchmarks. Invalid
        geometry or unsupported physics is refused explicitly rather than
        silently approximated.</p>

        <h2>Quickstart — Five Everyday Workflows</h2>
        <ol>
          <li><b>60-Second Start (Preset → Solve → Verify):</b> pick any of
              <b>113 built-in presets</b> from the top selector (or the
              <b>Presets</b> tab) → press <code>Ctrl+Return</code> (or
              <b>▶ Solve</b>) → inspect 2D/3D Pattern, Smith, and Sweep →
              check the banner <b>Trusted / Caution</b> pill → click
              <b>Verify Mesh</b> for a 1-click <code>~1.4×</code> convergence
              check.</li>
          <li><b>Multilayer / Dual-PCB Substrate Patch (<code>v0.3.0</code>):</b>
              load a preset from <b>Dielectric &amp; PCB Substrates</b> (e.g.
              <code>satcom_ku_dual_pcb_array_12ghz</code>) → in
              <b>Geometry ▸ Stackup</b>, select layer pills <code>L1..Ln</code>,
              click <b>+ Layer / −</b>, pick from <b>22 RF materials</b>, click
              a commercial <b>Std h [mm]</b> chip, check the
              <code>≤ max_freq</code> badge → press <code>Ctrl+Return</code>
              (<code>multilayer_25d_mom</code> runs automatically).</li>
          <li><b>External 3D CAD Import (<code>.stl</code> / <code>.obj</code>):</b>
              open <i>File ▸ Import 3D Surface Mesh (.stl / .obj)…</i> → choose
              CAD units (<code>mm/cm/m/in</code>) → verify the 4-gate watertight
              check → pick a delta-gap feed edge (XYZ, edge index, or
              <code>.obj</code> bridge groups) → solve with <code>rwg_surface</code>,
              <code>gpu_metal</code>, <code>gpu_dense</code>, or <code>hmat</code>.</li>
          <li><b>Match, Limits, Tolerance &amp; Revisions:</b> drag a target on
              <b>Smith</b> (or click <b>Resonate / Pad / Ladder</b>) → configure
              coax/balun <b>Reference Plane</b> → add Pass/Fail <b>Limit Masks</b>
              → inspect <b>Sweep / TDR / Wavelet / 3D Waterfall</b> → run
              <i>Tools ▸ Tolerance &amp; Monte Carlo…</i> → commit a snapshot in
              <b>History</b> (<code>Ctrl+Shift+H</code>).</li>
          <li><b>AI Copilot &amp; External MCP Agents:</b> open the right-hand
              <b>AI Copilot</b> sidebar → add an OpenAI-compatible provider (or
              import <code>opencode.json</code>) in <i>Settings ▸ AI Copilot &amp;
              MCP</i> → type <code>/</code> for <b>18 slash workflows</b>
              (<code>/substrate</code>, <code>/verify</code>, <code>/tune-match</code>,
              <code>/make-cp</code>…) → or connect any of <b>8 external MCP
              clients</b> in 1 click.</li>
        </ol>
        <div class="callout"><b>Full User Guide:</b> see
        <code>docs/USER_GUIDE.md</code> for an end-to-end illustrated
        walkthrough of every workflow, and <code>docs/AI_MCP.md</code> for AI
        Copilot &amp; MCP configuration.</div>

        <h2>Left Pane — Seven Model &amp; Solve Tabs</h2>
        <ul>
          <li><b>Geometry</b>: wire table with live dimensions
              (<code>L [m]</code>, <code>Ø [mm]</code>, envelope), Excel/CSV
              import &amp; export, multi-select group scaling, <b>4-Viewport
              Hybrid CAD Editor</b> (<code>3D + XY/XZ/YZ</code>), and for 3D
              surfaces/PCBs: interactive <b>Stackup</b> dielectric editor,
              22-material RF catalog, <code>Std h [mm]</code> chips, and
              parametric sizing.</li>
          <li><b>Elements</b>: unified <b>Build / Add Element Wizard</b>
              (straight, telescoping tubes, parametric curves), interactive
              Circuit Schematic, 9-column Lumped Loads table, and zero-solve
              <b>Vector Phasing / Beam Alignment</b>.</li>
          <li><b>Ground</b>: free-space, PEC image, or real-earth ground with
              <b>10 ITU-R P.527</b> terrain profiles, radial controls, and
              3D Move/Rotate steppers.</li>
          <li><b>Solve / Sweep</b>: backend picker, design frequency,
              <code>Zref</code>, <b>▶ Solve</b>, <b>Compare…</b>, <b>Verify
              Mesh</b>, Reference Plane coax/balun bar, Pass/Fail Limit Masks,
              and wideband frequency sweep table.</li>
          <li><b>Presets</b>: <b>113 built-in presets across 11 groups</b>
              (incl. <b>14 Trusted Dielectric &amp; PCB Substrates</b>) plus
              <b>+ / −</b> custom user preset actions.</li>
          <li><b>History</b>: in-file Git-like revision tree (<b>Commit</b>,
              <b>+ Branch</b>, Checkout, structural/metric diff card, and
              dashed Compare Overlays on Pattern/Smith/Sweep charts).</li>
          <li><b>Logs</b>: exact reproducible English <code>emfieldbench</code>
              CLI command, solver provenance, and diagnostics for every GUI
              action.</li>
        </ul>

        <h2>Right Pane — Five Result Tabs</h2>
        <ul>
          <li><b>Pattern</b>: 2D polar/elevation far-field cuts with dBi/dBic
              rings, V/H &amp; RHCP/LHCP polarization, HPBW, F/B, AR, and
              revision overlays.</li>
          <li><b>3D View</b>: segmented <code>Pattern 3D | Currents |
              Mesh/Wires</code> PyVista/VTK viewport with 1°–10° spherical
              patterns, zero-solve 3D current phase animation, inductive/charge
              hotspots (<code>J#1–J#3</code>, <code>Q#1–Q#3</code>),
              <b>Translucent</b> mode, and structural layer explode slider.</li>
          <li><b>Smith</b>: interactive Smith chart (click/drag target, 1-click
              Resonate, Pad, Ladder, Apply Match) plus live VNA
              <code>.s1p</code> overlay and Trace Math.</li>
          <li><b>Sweep</b>: R / jX / SWR frequency sweeps with <b>Limit Masks</b>
              (<code>setup.limits</code>) shading, banner <b>PASS/FAIL</b> pill,
              amateur/ISM band ribbon, <b>TDR &amp; Morlet Wavelet</b>,
              <b>3D Pattern Waterfall</b>, <b>Dynamic Parameter Scrub</b>
              (<code>Alt+Wheel</code>), and live VNA <code>.s1p</code> overlay.
              <i>Note: Smith chart does not draw limit shading — R/X impedance
              masks appear on the Sweep chart.</i></li>
          <li><b>Multi-Port / MIMO</b>: full <code>N×N</code> mutual coupling
              <code>Y/Z/S</code> extraction, Touchstone <code>.sNp</code> export,
              IEEE <code>Z0</code>-terminated <b>ECC</b>, <b>Diversity Gain</b>,
              <b>TARC</b>, and zero-solve interactive beam-steering weights.</li>
        </ul>
        <p>All charts auto-compute on preset loads and edits at the active 3D
        step. Sidebars default to <b>Left = Context Help</b>
        (<code>Shift+F1</code>) and <b>Right = AI Copilot</b> (both toggleable
        and swappable in Settings).</p>

        <h2>Workspace Layout, Themes &amp; Multi-Monitor</h2>
        <ul>
          <li><b>4 Layout Modes:</b> top toolbar switches <code>Split</code>,
              <code>Stack</code>, <code>Model</code>, and <code>Chart</code>.</li>
          <li><b>Detach Results</b> into an independent second-monitor window
              (<code>Ctrl/Cmd+Shift+D</code>), or toggle <b>Full Screen</b>
              (<code>F11</code> / <code>Esc</code>).</li>
          <li><b>Themes:</b> 5 base themes (Dark, Dark Gray, <b>Sodium Vapor
              589 nm</b> amber instrument mode, Light, Light Gray) + 8 studio
              color schemes in Settings.</li>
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
            <td><code>Ctrl / Cmd + Shift + H</code></td>
            <td>Jump to History &amp; Revisions tab</td>
          </tr>
          <tr>
            <td><code>Alt + Wheel</code></td>
            <td>Scrub precomputed Dynamic Parameter grid</td>
          </tr>
          <tr>
            <td><code>Ctrl / Cmd + ,</code></td>
            <td>Open Settings (Themes, Language, CPU Threads, RWG Cap, AI/MCP)</td>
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
            <td>Toggle Context Help sidebar (default Left)</td>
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
              piecewise-sinusoidal Galerkin testing, the <b>exact cylindrical
              surface kernel</b> (elliptic integrals), flat end-cap physics,
              Kelvin/Bessel skin-effect loss, exact KCL junctions, and
              Sommerfeld real ground.</li>
          <li><b><code>AFB-EFIE-RWG-3D-1.0</code></b> — full-wave 3D solid
              metallic surface MoM on triangular meshes with Rao–Wilton–Glisson
              basis functions and exact Wilton (1984) <code>1/R</code>
              singularity extraction across 25 parametric 3D templates and
              imported <code>.stl</code>/<code>.obj</code> CAD meshes.</li>
          <li><b><code>AFB-MPIE-25D-SUBSTRATE-1.0</code></b>
              (<code>multilayer_25d_mom</code>, <code>v0.3.0</code>) —
              arbitrary <i>L</i>-layer grounded dielectric stackups and
              multi-elevation Dual-PCB/embedded conductors using Michalski–Zheng
              Formulation C, deformed 1st-quadrant Sommerfeld contour,
              quasi-static multi-image + Wilton <code>1/R</code> extraction,
              and <code>TM₀</code> surface-wave power closure, backed by a
              <b>22-material commercial &amp; GOST RF substrate catalog</b>.</li>
          <li><b><code>AFB-PMCHWT-RWG-3D-1.0</code></b>
              (<code>pmchwt_rwg</code>, <code>v0.3.0</code>) — coupled electric
              and magnetic surface-current <code>(J_s, M_s)</code> MoM for
              homogeneous 3D dielectric bodies (exact Wilton <code>1/R</code> +
              Graglia <code>∇(1/R)</code> + cubic Duffy quadrature), coupled
              PEC-probe DRA (<code>dielectric_dra</code>), and closed-form Mie
              (1908) scattering verification (<code>emfieldbench mie-rcs</code>).</li>
        </ul>
        <div class="callout"><b>When to Use Which Formulation:</b> use
        <code>PWS-3.0</code> for wire antennas, <code>RWG-3D</code> (or
        <code>hmat</code> for 20k–40k+ edges) for metallic 3D structures in air,
        <code>multilayer_25d_mom</code> for planar single/multi-layer PCB
        patches &amp; radomes over infinite grounded substrates, and
        <code>pmchwt_rwg</code> for homogeneous 3D dielectric bodies/DRAs.
        Arbitrary inhomogeneous 3D enclosures and PCB shields are refused
        honestly pending volumetric FEM/FDTD adapters.</div>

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
        <p>The <code>build phased_array</code> wizard ships <b>16 wire/array
        architectures</b>, alongside standalone <code>reflectarray</code>,
        corporate-feed planar arrays, and arbitrary-ring <b>3D Custom AESA
        (<code>aesa-custom</code>, 1..12 rings)</b>:</p>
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
            <td><b>Phased Verticals / 4-Square / Collinear</b></td>
            <td><code>phased_verticals</code>, <code>four_square</code>, <code>collinear</code></td>
            <td>Cardioid HF verticals, 4-direction DX arrays, and UHF
                base-station collinear stacks.</td>
          </tr>
          <tr>
            <td><b>Spatially Fed Reflectarray</b></td>
            <td><code>reflectarray</code></td>
            <td>Printed lens + feed; beam set by element phase law.</td>
          </tr>
          <tr>
            <td><b>3D Custom Ring AESA (1..12 rings)</b></td>
            <td><code>aesa-custom</code></td>
            <td>Hex/rect/circular-ring 3D RWG patch AESAs with
                Taylor/Chebyshev/cosine tapers and monopulse <code>Σ/Δ</code>.</td>
          </tr>
        </table>
        <div class="callout"><b>Guide:</b> start with <code>linear</code>
        (PESA) to learn phase steering, then compare <code>dbf_dual</code>
        and <code>adaptive_null</code> for beam-formed and adaptive
        workflows, and finish with <code>conformal_ring</code> or
        <code>cross_yagi</code> for 3D coverage and polarization.</div>
        """,
        "solvers": """
        <h2>Choosing the Right Solver (Complexity &amp; Problem Size Guide)</h2>
        <p>Dense Method of Moments (MoM) builds an <code>N×N</code> complex
        FP64 impedance matrix <code>Z</code> in <b><code>O(N²)</code></b> time
        (<code>16·N²</code> bytes of RAM: ~16 MB at <code>N=1000</code>,
        ~400 MB at <code>N=5000</code>, ~1.6 GB at <code>N=10000</code>) and
        factors it via direct LU in <b><code>O(N³)</code></b> time. Pick the
        solver that matches your geometry and segment/edge count:</p>
        <table>
          <tr><th>Scenario / Size</th><th>Recommended Solver</th><th>Why</th></tr>
          <tr>
            <td><b>Most wire antennas</b><br/>
                (<code>N ≤ 300</code>: dipoles, Yagis, verticals, loops)</td>
            <td><code>galerkin_pws</code><br/>
                <code>[CPU] PWS Exact-Kernel MoM (FP64)</code></td>
            <td>Fastest wall time (5–30 ms — zero GPU launch/transfer overhead)
                with exact cylindrical-kernel FP64 reference accuracy.</td>
          </tr>
          <tr>
            <td><b>Medium–large wire arrays</b><br/>
                (<code>N ≈ 200–4000+</code>: phased arrays, wire-grid dishes)</td>
            <td><b>NVIDIA:</b> <code>gpu_dense</code> (<code>[GPU] CUDA FP64</code>)<br/>
                <b>Apple Silicon:</b> <code>gpu_metal</code> (<code>[GPU] Metal</code>)</td>
            <td>Parallelizes both <code>O(N²)</code> matrix fill and
                <code>O(N³)</code> LU solve on GPU; beats CPU above
                <code>N ≈ 200–300</code> with identical PWS-3.0 physics.</td>
          </tr>
          <tr>
            <td><b>3D solid metallic surfaces</b><br/>
                (patches, bowties, Vivaldi, AESAs, CAD <code>.stl/.obj</code>)</td>
            <td><code>rwg_surface</code> (<code>[CPU] RWG FP64</code>)<br/>
                or <code>gpu_dense</code> / <code>gpu_metal</code>
                (<code>E ≥ 400</code>)</td>
            <td>True triangular RWG surface EFIE (<code>O(T²)</code> fill +
                <code>O(E³)</code> LU on <code>E</code> edges); Rust native CPU
                kernels (12×–23×) or GPU accelerate large surface meshes.</td>
          </tr>
          <tr>
            <td><b>Multilayer / Dual-PCB patches &amp; 3D dielectrics</b><br/>
                (grounded substrates, radomes, ceramic DRAs)</td>
            <td><code>multilayer_25d_mom</code> (planar PCBs)<br/>
                <code>pmchwt_rwg</code> (homogeneous 3D dielectrics / DRAs)</td>
            <td>Auto-dispatched for substrate/DRA presets: exact 2.5D
                Sommerfeld MPIE (22 RF materials) or coupled <code>(J_s, M_s)</code>
                PMCHWT-RWG with Mie 1908 verification.</td>
          </tr>
          <tr>
            <td><b>Very large 3D RWG arrays &amp; wire models</b><br/>
                (<code>E ≈ 8,500–40,000+</code> edges or <code>N &gt; 2500</code>)</td>
            <td><code>hmat</code> (Internal, <code>~O(M log M)</code>)<br/>
                or <code>matrix_free</code> (<code>O(N)</code> RAM, Experimental)</td>
            <td>Multi-level symmetric Rust H-Matrix ACA solves 469-el /
                39,790-edge AESAs in 35.6 s (2.71 GB vs 25.33 GB dense);
                auto-routed when exceeding the Dense RWG Edge Cap.</td>
          </tr>
          <tr>
            <td><b>Fast rough sweeps / independent check</b></td>
            <td><code>galerkin_dense</code> (quick linear basis)<br/>
                <code>nec2c</code> (external NEC-2 cross-check)</td>
            <td>Cheaper per-segment assembly for quick scans, or independent
                external engine verification.</td>
          </tr>
        </table>

        <h2>Grouped Solver Portfolio</h2>
        <h3>Internal Solvers</h3>
        <table>
          <tr><th>Backend</th><th>Method</th><th>Complexity &amp; RAM</th><th>Best For</th></tr>
          <tr>
            <td><code>galerkin_pws</code> (default)</td>
            <td>[CPU] PWS Exact-Kernel MoM (FP64)</td>
            <td>Fill: <code>O(N²)</code><br/>Solve: <code>O(N³)</code> LU<br/>
                RAM: <code>O(N²)</code> (16 N² B)</td>
            <td><b>Recommended default (<code>N ≤ 400</code>).</b> Highest-accuracy
                wire solver (<code>AFB-EFIE-PWS-3.0</code>) with Rust native
                acceleration, exact cylindrical kernel, Bessel skin-effect loss,
                exact KCL junctions, and Sommerfeld ground.</td>
          </tr>
          <tr>
            <td><code>rwg_surface</code></td>
            <td>[CPU] Full-Wave 3D Surface MoM — RWG (FP64)</td>
            <td>Fill: <code>O(T²)</code><br/>Solve: <code>O(E³)</code> LU<br/>
                RAM: <code>O(E²)</code> (16 E² B)</td>
            <td><b>3D solid metallic surfaces on CPU.</b>
                True triangular surface EFIE (<code>AFB-EFIE-RWG-3D-1.0</code>)
                with exact Wilton <code>1/R</code> extraction and Rust native
                multi-core kernels (12×–23× over 1T Python).</td>
          </tr>
          <tr>
            <td><code>hmat</code></td>
            <td>[CPU] Hierarchical MoM — H-Matrix ACA (PWS &amp; 3D RWG)</td>
            <td>Build/Solve: <code>~O(k·M log M)</code><br/>
                RAM: <code>~O(M log M)</code></td>
            <td><b>Large 3D RWG arrays (20k–40k+ edges) &amp; sparse wire arrays.</b>
                Multi-level symmetric Rust ABI v3 H-Matrix ACA + near-block ILU
                GMRES (39,790 edges in 35.6 s, 9.35× RAM compression; auto-routed
                above the configurable dense RWG edge cap).</td>
          </tr>
          <tr>
            <td><code>multilayer_25d_mom</code></td>
            <td>[CPU] 2.5D Multilayer / Dual-PCB Substrate MoM</td>
            <td>Fill: <code>O(T²)</code> + Sommerfeld<br/>Solve: <code>O(E³)</code> LU<br/>
                RAM: <code>O(E²)</code></td>
            <td><b>Grounded single/multi-layer PCB patches, radomes &amp; Dual-PCB
                arrays</b> (<code>AFB-MPIE-25D-SUBSTRATE-1.0</code>, auto-dispatched).
                Michalski–Zheng Formulation C + 22-material RF substrate catalog.</td>
          </tr>
          <tr>
            <td><code>pmchwt_rwg</code></td>
            <td>[CPU] 3D Homogeneous Dielectric MoM — PMCHWT</td>
            <td>Fill: <code>O(T²)</code><br/>Solve: <code>O((2E)³)</code> LU<br/>
                RAM: <code>O((2E)²)</code></td>
            <td><b>Homogeneous 3D dielectric bodies &amp; ceramic DRAs</b>
                (<code>AFB-PMCHWT-RWG-3D-1.0</code>, auto-dispatched). Coupled
                <code>(J_s, M_s)</code> currents with Mie (1908) scattering oracle.</td>
          </tr>
          <tr>
            <td><code>galerkin_dense</code></td>
            <td>[CPU] Galerkin MoM — Linear Rooftop (FP64)</td>
            <td>Fill: <code>O(N²)</code> (fast)<br/>Solve: <code>O(N³)</code> LU<br/>
                RAM: <code>O(N²)</code></td>
            <td><b>Quick wire sweeps &amp; cross-checks (<code>N ≤ 1000</code>).</b>
                Piecewise-linear rooftop Galerkin wire solver
                (<code>AFB-EFIE-GALERKIN-2.0</code>) with exact KCL, wire loss,
                and Sommerfeld ground.</td>
          </tr>
          <tr>
            <td><code>gpu_metal</code></td>
            <td>[GPU] Dense MoM — Metal (MPS / Accelerate)</td>
            <td>Fill: <code>O(N²)</code> GPU<br/>Solve: <code>O(N³)</code> Accel.<br/>
                RAM: <code>O(N²)</code></td>
            <td><b>Recommended on macOS Apple Silicon for <code>N ≥ 300</code>
                and 3D surfaces.</b> Full-GPU Metal 3-kernel 3D RWG assembly
                (<code>rel |ΔZin| ≤ 5e-5</code>), coalesced PWS far-field,
                Accelerate LU/IR solve, and GPU 3D far-field (26×–48× vs 1T CPU).</td>
          </tr>
          <tr>
            <td><code>gpu_dense</code></td>
            <td>[GPU] Dense MoM — CUDA (FP64 / Mixed-IR)</td>
            <td>Fill: <code>O(N²)</code> CUDA<br/>Solve: <code>O(N³)</code> cuSOLVER<br/>
                VRAM: <code>O(N²)</code> (on-device)</td>
            <td><b>Recommended on Windows / Linux NVIDIA GPUs for
                <code>N ≥ 200</code> and 3D surfaces.</b> Native FP64 CUDA
                <code>RawKernel</code>s for PWS-3.0 and zero-round-trip 3D RWG
                + cuSOLVER / optional Mixed-Precision IR (67×–88× vs 1T CPU on
                RTX 4090, <code>rel |ΔZin| ~ 1e-14</code>).</td>
          </tr>
        </table>
        <h3>Experimental Solvers (Settings toggle)</h3>
        <table>
          <tr><th>Backend</th><th>Method</th><th>Complexity &amp; RAM</th><th>Best For</th></tr>
          <tr>
            <td><code>matrix_free</code> <i>(Experimental)</i></td>
            <td>[CPU] PWS Matrix-Free MoM — GMRES (Experimental)</td>
            <td>Solve: <code>O(k·N²)</code><br/>RAM: <code>O(N)</code></td>
            <td><b>Memory-bound large wire models</b> where dense <code>Z</code>
                cannot fit in RAM: iterative <code>AFB-EFIE-PWS-3.0</code> GMRES +
                RCM banded preconditioner (19×–23× faster with Rust native).</td>
          </tr>
        </table>
        <div class="callout"><b>Rust Native Kernels, Multi-Core CPU, Dense RWG
        Cap &amp; Portable CUDA:</b>
        The zero-dependency Rust library (<code>emfieldbench_native</code>)
        accelerates RWG assembly (12×–23×), PWS (4.4×–5.6×), Sommerfeld
        <code>Q</code> (70×–162×), <code>hmat</code>, and 3D far-fields with
        <code>&lt; 1e-12</code> FP64 parity (toggle pure-Python fallback via
        <code>EMFB_NATIVE_RUST=0</code>). Adjust CPU threads in <b>Settings ▸
        CPU Parallel Threads</b> (<code>EMFB_CPU_THREADS</code>) and the dense
        3D RWG edge cap (<code>6,000–32,000</code>, default <code>8,500</code>,
        <code>EMFIELDBENCH_MAX_RWG_EDGES</code>; larger meshes overflow
        cleanly to <code>hmat</code>). On Windows, build with
        <code>packaging/build_windows_portable.ps1 -BundleCuda</code> or
        <code>-HostCuda</code>; without CUDA, <code>gpu_dense</code> refuses
        honestly with no silent CPU fallback.</div>
        <h3>External Solvers</h3>
        <table>
          <tr><th>Backend</th><th>Method</th><th>Complexity &amp; RAM</th><th>Best For</th></tr>
          <tr>
            <td><code>nec2c</code> <i>(External)</i></td>
            <td>[CPU] NEC-2 / <code>nec2c</code> (External)</td>
            <td>Fill: <code>O(N²)</code><br/>Solve: <code>O(N³)</code> LU<br/>
                RAM: <code>O(N²)</code></td>
            <td><b>Independent thin-wire verification</b> (grouped under
                <b>External Solvers</b>). One-click compile in Settings on macOS/Linux
                (or MSYS2 MinGW-w64 on Windows), or point Settings → Custom
                <code>nec2c</code> Path to any executable.</td>
          </tr>
        </table>

        <h2>Engineering Trust, 1-Click Mesh Convergence &amp; Hardware Benchmarks</h2>
        <p>Follow this <b>3-step verification checklist</b> before signing off any
        design:</p>
        <ol>
          <li><b>Inspect the Banner Trust Pill:</b> green <b>Trusted</b>, amber
              <b>Caution</b>, or red <b>Warning</b> flags live Validity Envelope
              checks (thin-wire ratios, RWG edge lengths, power balance,
              reciprocity, substrate frequency limits). Click the pill to review
              findings in <b>Validity Audit</b>.</li>
          <li><b>Run 1-Click Mesh Convergence (<code>~1.4×</code>):</b> click
              <b>Verify Mesh</b> on the Solve tab (or <i>Tools ▸ Verify Mesh
              &amp; Trust…</i>) to compare baseline vs refined <code>Zin</code>,
              <code>|S11|</code>, <code>Gain</code>, <code>AR</code>, and power
              balance. If marginal, click <b>Apply Refined Mesh</b>.</li>
          <li><b>Cross-Check Backends &amp; Hardware Benchmarks:</b> use
              <b>Compare Solvers</b> against literature targets, or open the
              <b>Hardware Benchmarks</b> tab to run all <b>9 SHA-256 measured
              IEEE/NBS cards</b> (<code>hw-001</code>..<code>hw-009</code>:
              8 PASS with live <code>nec2c</code> &amp; Mie checks + 1 honest
              volumetric refusal <code>hw-009</code>), then export a verified
              PDF via <code>emfieldbench report --verify-mesh</code>.</li>
        </ol>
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
          <li><b>3D Surface Global→Local Optimizer</b>: tunes parametric 3D
              patch/array dimensions with band-edge limit checks and realized
              gain / axial-ratio diagnostics.</li>
          <li><b>Reference Plane (Coax &amp; Balun)</b>: cascades skin-effect
              coax loss and ideal <code>1:1 / 4:1 / 9:1 / 1:4</code> baluns
              with zero re-solve latency.</li>
          <li><b>Limit Masks &amp; Tolerance Monte Carlo</b>: define declarative
              <code>setup.limits</code> rules, rank dimensional sensitivity with
              a Tornado chart, and compute seeded production yield in
              <i>Tools ▸ Tolerance &amp; Monte Carlo…</i>.</li>
        </ul>
        """,
        "cli": """
        <h2>CLI Commands &amp; Export Formats</h2>
<pre># Project creation and inspection
emfieldbench new model.emfb.json --name dipole_20m --freq 14.05e6 --unit m
emfieldbench check model.emfb.json --json
emfieldbench info model.emfb.json --json
emfieldbench gui model.emfb.json --lang en

# Parametric builders — 34 templates (32 wire/array + 25 3D surface kinds + aesa-custom)
emfieldbench build phased_array arr.emfb.json --architecture dbf_dual \\
    --nx 4 --ny 2 --dx-lambda 0.55 --steer-az 30
emfieldbench build reflectarray ra.emfb.json --nx 8 --ny 8 --focal-lambda 0.6
emfieldbench build surface patch.emfb.json --surface-kind patch_ground
emfieldbench build dipole dipole.emfb.json --freq 14.05e6 --zref 50 --radius-mm 1 --force

# Solve with any backend (galerkin_pws | rwg_surface | gpu_metal | nec2c | ...)
emfieldbench solve model.emfb.json --freq 14.05e6 --backend galerkin_pws --json
emfieldbench solve model.emfb.json --backend rwg_surface
emfieldbench solve model.emfb.json --backend gpu_metal
emfieldbench solve model.emfb.json --backend nec2c

# Preset library (grouped built-ins + user designs)
emfieldbench presets list
emfieldbench presets build yagi_3el_20m --out yagi.emfb.json --force

# Frequency sweep, far field &amp; exports
emfieldbench sweep model.emfb.json --range 13.8e6 14.3e6 11 --out sweep.csv \\
    --zenith-step 10 --azimuth-step 30
emfieldbench export model.emfb.json sweep --range 13.8e6 14.3e6 11 \\
    --zenith-step 10 --azimuth-step 30 --out out/sweep
emfieldbench farfield model.emfb.json --freq 14.05e6 \\
    --zenith-step 10 --azimuth-step 30 --out out/ant

# Solver-verified matching (series L/C, ladder, lossy pad)
emfieldbench match model.emfb.json --freq 14.05e6 --backend galerkin_pws \\
    --pad --apply matched.emfb.json --force

# SWR optimizer over bounded wire endpoints
emfieldbench optimize model.emfb.json --param 1:p2:y:0.3:6.0 --max-evals 300

# Near-field, conversion, reports, bakeoff, benchmarks &amp; NEC export
emfieldbench nearfield model.emfb.json --box=0,0,0,2,0,2 --samples 9,9,9
emfieldbench convert model.maa model.emfb.json
emfieldbench report model.emfb.json --out report.pdf --lang en --fig-format png
emfieldbench bakeoff model.emfb.json --repeat 3 --out dashboard.json
emfieldbench bench benchmarks/cards/*-v2.json --json
emfieldbench nec-export model.emfb.json -o model.nec

# In-file revisions (AFB-01) &amp; pass/fail limit masks (AFB-02)
emfieldbench rev commit model.emfb.json -m "baseline"
emfieldbench rev log model.emfb.json --json
emfieldbench rev branch model.emfb.json tuning
emfieldbench rev checkout model.emfb.json main
emfieldbench rev diff model.emfb.json main tuning --json
emfieldbench check-limits model.emfb.json --range 13.8e6 14.3e6 11 --json

# Постобработка фидера и балуна (AFB-03, без повторного расчёта)
emfieldbench feedline model.emfb.json --cable rg58 --length 20 --balun 4:1 --json

# Multi-port S-parameters, MIMO ECC / diversity gain &amp; Touchstone .sNp (AFB-05)
emfieldbench s-params array.emfb.json --mimo --weights "1,1j" --out array.s2p --json

# Time-Domain Reflectometry impedance profile Z(x) / rho(x) (AFB-07)
emfieldbench tdr model.emfb.json --range 10e6 200e6 32 --vf 0.66 --window hann --out tdr.csv --json

# Guarded 1D parametric grid sweep / Dynamic Parameter Scrub (AFB-04)
emfieldbench param-sweep model.emfb.json --target wire:1:length --min 9.5 --max 10.8 --steps 11

# Tolerance sensitivity tornado &amp; seeded Monte Carlo yield (AFB-06)
emfieldbench tolerance model.emfb.json --spec wire:1:length:±1% --trials 100 --seed 42 --json

# Pattern waterfall Gain(Angle, Frequency) grid (AFB-08)
emfieldbench pattern-waterfall model.emfb.json --range 13.8e6 14.5e6 7 --cut az --step 10 --json

# VNA .s1p measurement import & vector beam alignment (AFB-09)
emfieldbench vna-import bench.s1p --zref 50 --json
emfieldbench align m.emfb.json --weights "1@0deg,1@90deg" --freq 144.2e6 --step 5 --json
emfieldbench align m.emfb.json --weights "1@0,1@45" --backend galerkin_pws --apply o.json --force

# Local MCP server & 1-click external harness installer (8 clients)
emfieldbench mcp
emfieldbench mcp --core-only
emfieldbench mcp --status
emfieldbench mcp --install deepseek_harness
emfieldbench mcp --transport streamable-http --host 127.0.0.1 --port 8765

# AFB-11: External 3D CAD mesh import & arbitrary-ring Custom AESA
emfieldbench import-mesh bus.stl out.emfb.json --unit mm --feed-xyz 0 0 0.01 --freq 11.7e9 --force
emfieldbench build aesa-custom aesa61.emfb.json --freq 14.25e9 --lattice hex --rings 4 \
  --pitch-mm 12.5 --taper taylor --sll -28 --nbar 4 --scan-theta 30 --pol rhcp --force

# AFB-14: Engineering trust audit, 1-click mesh convergence & hardware benchmarks
emfieldbench verify-mesh ant.emfb.json --factor 1.4 --backend auto --json
emfieldbench trust-audit ant.emfb.json --backend auto --json
emfieldbench hw-bench --plot hardware_overlay.png --markdown
emfieldbench report ant.emfb.json --verify-mesh --out dossier.pdf --lang en

# AFB-15: Native Dielectric PMCHWT & 2.5D Multilayer Substrate MoM
emfieldbench materials --json
emfieldbench mie-rcs --freq-mhz 3000 --radius-mm 23.873 --eps-r 4.0 --subdiv 2 --json
emfieldbench build surface patch5880.emfb.json --freq 2.45e9 --surface-kind patch_inset_substrate \
  --substrate-model multilayer_25d --substrate-material rogers_rt5880 --force
emfieldbench build surface dual_pcb.emfb.json --freq 5.8e9 --surface-kind patch_stacked_substrate \
  --substrate-layer 0.508:3.66:0.0037:rogers_ro4350b --substrate-layer 2.4:1.0:0.0:air \
  --substrate-layer 0.508:2.2:0.0009:rogers_rt5880 --force
</pre>
        <p><b>Wavelet / Ringing note (AFB-08):</b> In the TDR view, switching to
        <i>Wavelet / Waterfall</i> applies a pure-NumPy Morlet CWT
        (<code>ω₀ = 6</code>) to the impulse response; high-Q ringing appears as
        a persistent horizontal frequency ridge over time.</p>
        <p><b>TDR note:</b> Distance <code>x = c·vf·t / 2</code> takes the feed
        reference plane as <code>t = 0</code>; sweeps starting at
        <code>f_0 &gt; Δf</code> extrapolate missing sub-<code>f_0</code> bins
        down to DC (flagged in warnings) without synthetic detrending, and
        resolution is strictly <code>Δx = c·vf / (2·BW)</code>.</p>
        <p><b>AI Copilot &amp; MCP Server:</b> The built-in AI Copilot sidebar
        ships <b>18 <code>/</code> slash commands</b> (incl.
        <code>/substrate</code>, <code>/verify</code>, <code>/tune-match</code>,
        <code>/make-cp</code>), while <code>emfieldbench mcp</code> exposes
        <b>26 EM tools</b>, <b>5 live RF guide resources</b>, and <b>9 workflow
        prompts</b> with 1-click installation in Settings or CLI for <b>8
        clients</b> (<code>opencode</code>, <code>claude_code</code>,
        <code>claude_desktop</code>, <code>codex</code>,
        <code>antigravity</code>, <code>cursor</code>,
        <code>deepseek_harness</code>, <code>zcode</code>).</p>
        <p>All core operations run completely headlessly without
        <code>PySide6</code> or <code>pyvista</code>. See
        <code>docs/USER_GUIDE.md</code>, <code>docs/CLI_REFERENCE.md</code>,
        <code>docs/AI_MCP.md</code>, <code>docs/HARDWARE_BENCHMARKS.md</code>,
        <code>docs/SOLVER_SELECTION.md</code>, and
        <code>docs/FILE_FORMATS.md</code> for complete specifications.</p>
        """,
    },
    "ru": {
        "win_title": f"EMFieldBench {__version__} — Документация",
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
        <h2>Добро пожаловать в EMFieldBench</h2>
        <p><b>EMFieldBench</b> — открытая самопроверяемая среда полноволнового
        моделирования антенн методом моментов (MoM) с полностью автономным
        вычислительным ядром и полным паритетом CLI и GUI. Она объединяет
        точный проволочный <b>PWS-3.0</b>, 3D-металлический <b>RWG-3D</b>,
        однородный диэлектрический <b>PMCHWT-RWG</b> и <b>2.5D многослойный /
        Dual-PCB MPIE</b> с нативными Rust-ядрами CPU, 40k-рёберной H-матрицей,
        GPU Apple Metal / NVIDIA CUDA FP64, проверкой сходимости сетки в 1 клик
        и аппаратными эталонами. Некорректная геометрия или неподдерживаемая
        физика явно отклоняются без скрытых приближений.</p>

        <h2>Быстрый старт — пять типовых сценариев</h2>
        <ol>
          <li><b>Старт за 60 секунд (Пресет → Расчёт → Проверка):</b> выберите
              любой из <b>113 встроенных пресетов</b> сверху (или во вкладке
              <b>Пресеты</b>) → нажмите <code>Ctrl+Return</code> (или
              <b>▶ Расчёт</b>) → изучите 2D/3D ДН, Смит и Развёртку → проверьте
              индикатор <b>Trusted / Caution</b> в баннере → нажмите
              <b>Проверить сетку</b> (<code>~1.4×</code>).</li>
          <li><b>Многослойный / Dual-PCB патч на подложке (<code>v0.3.0</code>):</b>
              загрузите пресет из группы <b>Диэлектрики и подложки ПП</b> (напр.
              <code>satcom_ku_dual_pcb_array_12ghz</code>) → в
              <b>Геометрия ▸ Stackup</b> кликайте слои <code>L1..Ln</code>,
              добавляйте/удаляйте слои (<b>+ Слой / −</b>), выбирайте из
              <b>22 ВЧ-материалов</b>, кликайте чип <b>Std h [мм]</b>, следите
              за бейджем <code>≤ max_freq</code> → нажмите <code>Ctrl+Return</code>
              (<code>multilayer_25d_mom</code> запускается автоматически).</li>
          <li><b>Импорт внешней 3D CAD-сетки (<code>.stl</code> / <code>.obj</code>):</b>
              откройте <i>Файл ▸ Импорт 3D-сетки (.stl / .obj)…</i> → выберите
              единицы (<code>mm/cm/m/in</code>) → проверьте 4-этапный аудит
              замкнутости → выберите ребро питания (XYZ, индекс ребра или группы
              <code>.obj</code>) → рассчитайте через <code>rwg_surface</code>,
              <code>gpu_metal</code>, <code>gpu_dense</code> или <code>hmat</code>.</li>
          <li><b>Согласование, допуски, Монте-Карло и ревизии:</b> перетащите
              цель на <b>Смите</b> (или <b>Резонанс / Делитель / Лестница</b>) →
              задайте <b>Плоскость отсчёта</b> (кабель/балун) → включите
              <b>Маски допусков</b> → изучите <b>Развёртку / TDR / Вейвлет /
              3D-водопад</b> → запустите <i>Сервис ▸ Допуски и Монте-Карло…</i> →
              зафиксируйте этап в <b>Истории</b> (<code>Ctrl+Shift+H</code>).</li>
          <li><b>ИИ-помощник и внешние MCP-агенты:</b> откройте правую панель
              <b>ИИ-помощника</b> → настройте OpenAI-совместимый провайдер (или
              импорт <code>opencode.json</code>) в <i>Настройки ▸ ИИ-помощник и
              MCP</i> → введите <code>/</code> для <b>18 рабочих сценариев</b>
              (<code>/substrate</code>, <code>/verify</code>, <code>/tune-match</code>,
              <code>/make-cp</code>…) → либо подключите любой из <b>8 внешних
              MCP-клиентов</b> в 1 клик.</li>
        </ol>
        <div class="callout"><b>Полное руководство пользователя:</b> см.
        <code>docs/USER_GUIDE.md</code> для пошагового обзора всех рабочих
        процессов и <code>docs/AI_MCP.md</code> для настройки ИИ и MCP.</div>

        <h2>Левая панель — семь вкладок модели и расчёта</h2>
        <ul>
          <li><b>Геометрия</b>: таблица проводов с реальными размерами
              (<code>L [м]</code>, <code>Ø [мм]</code>, габариты), импорт и
              экспорт Excel/CSV, групповое масштабирование, <b>4-оконный
              гибридный CAD-редактор</b> (<code>3D + XY/XZ/YZ</code>), а для
              3D-поверхностей и ПП — интерактивный редактор <b>Стека ПП</b>,
              22 ВЧ-материала, чипы <code>Std h [мм]</code> и параметрические
              размеры.</li>
          <li><b>Элементы</b>: единый <b>мастер построения / добавления
              элемента</b> (прямые, телескопические трубы, кривые),
              интерактивная схема цепи, 9-колоночная таблица нагрузок и
              <b>векторное фазирование</b> без пересчёта.</li>
          <li><b>Земля</b>: свободное пространство, идеальная PEC-земля или
              реальная земля с <b>10 профилями ITU-R P.527</b>, противовесами и
              3D-сдвигом/поворотом.</li>
          <li><b>Расчёт / развёртка</b>: выбор решателя, частота,
              <code>Zref</code>, <b>▶ Расчёт</b>, <b>Сравнить…</b>,
              <b>Проверить сетку</b>, панель фидера/балуна, маски допусков и
              таблица частотной развёртки.</li>
          <li><b>Пресеты</b>: <b>113 встроенных пресетов в 11 группах</b>
              (вкл. <b>14 проверенных Диэлектриков и подложек ПП</b>) и кнопки
              <b>+ / −</b> для пользовательских пресетов.</li>
          <li><b>История</b>: встроенное дерево ревизий в стиле Git
              (<b>Коммит</b>, <b>+ Ветка</b>, Checkout, карточка отличий и
              пунктирные наложения сравнения на ДН/Смите/Развёртке).</li>
          <li><b>Журнал</b>: точная воспроизводимая команда
              <code>emfieldbench</code>, провенанс решателя и диагностика для
              каждого действия в GUI.</li>
        </ul>

        <h2>Правая панель — пять вкладок результатов</h2>
        <ul>
          <li><b>ДН</b>: 2D полярные и угломестные сечения с кольцами дБи/дБик,
              V/H и RHCP/LHCP поляризацией, шириной луча, F/B, AR и наложением
              ревизий.</li>
          <li><b>3D-вид</b>: сегменты <code>3D-ДН | Токи | Сетка/Провода</code>
              в PyVista/VTK с шагом 1°–10°, фазовой анимацией токов без
              пересчёта, метками горячих точек (<code>J#1–J#3</code>,
              <code>Q#1–Q#3</code>), <b>полупрозрачностью</b> и ползунком
              разнесения слоёв (Explode).</li>
          <li><b>Смит</b>: интерактивная диаграмма Смита (клик/перетаскивание
              цели, Резонанс, Делитель, Лестница, Применить) плюс живой оверлей
              VNA <code>.s1p</code> и Trace Math.</li>
          <li><b>Развёртка</b>: графики R / jX / КСВ с <b>масками допусков</b>
              (<code>setup.limits</code>), индикатором <b>ГОДЕН/БРАК</b>,
              полосой диапазонов, <b>TDR и вейвлетом Морле</b>, <b>3D-водопадом
              ДН</b>, <b>динамическим скрабом</b> (<code>Alt+Колесо</code>) и
              оверлеем VNA <code>.s1p</code>. <i>Примечание: на диаграмме Смита
              маски не заштриховываются — допуски по R/X отображаются на
              графике развёртки.</i></li>
          <li><b>Порты / MIMO</b>: полные матрицы <code>N×N</code>
              <code>Y/Z/S</code>, экспорт Touchstone <code>.sNp</code>,
              IEEE-нормированные <b>ECC</b>, <b>Diversity Gain</b>, <b>TARC</b>
              и интерактивные веса лучеформирования без пересчёта.</li>
        </ul>
        <p>Все графики автоматически пересчитываются при загрузке пресетов и
        правках. Боковые панели по умолчанию: <b>слева — Контекстная справка</b>
        (<code>Shift+F1</code>), <b>справа — ИИ-помощник</b> (обе отключаются и
        меняются местами в Настройках).</p>

        <h2>Раскладка, темы и несколько мониторов</h2>
        <ul>
          <li><b>4 режима раскладки:</b> верхняя панель переключает
              <code>Раздельно</code>, <code>Стеком</code>, <code>Модель</code>
              и <code>График</code>.</li>
          <li><b>Открепить</b> графики в отдельное окно на второй монитор
              (<code>Ctrl/Cmd+Shift+D</code>) или включить <b>Полный экран</b>
              (<code>F11</code> / <code>Esc</code>).</li>
          <li><b>Темы:</b> 5 базовых тем (Тёмная, Тёмно-серая, <b>Sodium Vapor
              589 нм</b> янтарная, Светлая, Светло-серая) + 8 цветовых схем в
              Настройках.</li>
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
            <td><code>Ctrl / Cmd + Shift + H</code></td>
            <td>Перейти на вкладку История и ревизии</td>
          </tr>
          <tr>
            <td><code>Alt + Колесо</code></td>
            <td>Прокрутка предрассчитанной сетки скраба параметров</td>
          </tr>
          <tr>
            <td><code>Ctrl / Cmd + ,</code></td>
            <td>Открыть настройки (темы, язык, потоки CPU, лимит RWG, ИИ/MCP)</td>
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
            <td>Показать / скрыть панель контекстной справки (по умолч. слева)</td>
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
              с кусочно-синусоидальным Галёркиным, <b>точным цилиндрическим
              ядром</b> (эллиптические интегралы), физикой торцов, скин-эффектом
              Бесселя, точным KCL в узлах и землёй Зоммерфельда.</li>
          <li><b><code>AFB-EFIE-RWG-3D-1.0</code></b> — полноволновый 3D
              MoM сплошных металлических поверхностей на треугольных сетках с
              базисом Рао–Уилтона–Глисона и точным выделением сингулярности
              Уилтона (1984) <code>1/R</code> для 25 параметрических шаблонов и
              импортированных CAD-сеток <code>.stl</code>/<code>.obj</code>.</li>
          <li><b><code>AFB-MPIE-25D-SUBSTRATE-1.0</code></b>
              (<code>multilayer_25d_mom</code>, <code>v0.3.0</code>) —
              произвольный <i>L</i>-слойный заземлённый диэлектрический стек и
              разновысотные Dual-PCB проводники (формулировка Михальского–Чжэна
              C, деформированный контур Зоммерфельда, квазистатические
              изображения + Уилтон <code>1/R</code> и баланс поверхностной волны
              <code>TM₀</code>) на базе <b>каталога из 22 коммерческих и ГОСТ
              ВЧ-подложек</b>.</li>
          <li><b><code>AFB-PMCHWT-RWG-3D-1.0</code></b>
              (<code>pmchwt_rwg</code>, <code>v0.3.0</code>) — связанный
              поверхностный MoM <code>(J_s, M_s)</code> для однородных 3D
              диэлектриков (Уилтон <code>1/R</code> + Гралья <code>∇(1/R)</code>
              + кубическая квадратура Даффи), керамические ДРА со штыревым
              возбуждением (<code>dielectric_dra</code>) и аналитический эталон
              Ми (1908) (<code>emfieldbench mie-rcs</code>).</li>
        </ul>
        <div class="callout"><b>Когда какую формулировку выбрать:</b>
        <code>PWS-3.0</code> — для проволочных антенн, <code>RWG-3D</code> (или
        <code>hmat</code> при 20k–40k+ рёбрах) — для 3D-металла в воздухе,
        <code>multilayer_25d_mom</code> — для планарных одно- и многослойных
        печатных патчей и обтекателей на заземлённой подложке,
        <code>pmchwt_rwg</code> — для однородных 3D диэлектриков и ДРА.
        Неоднородные объёмные корпуса и экраны ПП честно отклоняются до
        подключения объёмных FEM/FDTD решателей.</div>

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
                    морская вода, пресная вода, пашня, лес, пригород,
                    город, скалы, пустыня, лёд) со своими ε и σ.
                    Коэффициенты Френеля для поднятых проводов;
                    поверхностные волны Зоммерфельда на границе раздела.
                    Провода на уровне земли или ниже явно отклоняются.</li>
              </ul></li>
          <li><b>Круговая поляризация</b>: составляющие RHCP / LHCP и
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
        <p>Мастер <code>build phased_array</code> включает <b>16 архитектур
        проволочных решёток</b>, а также отдельные шаблоны
        <code>reflectarray</code>, корпоративные делители и произвольные
        <b>3D АФАР (<code>aesa-custom</code>, 1..12 колец)</b>:</p>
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
            <td><b>Фазированные вертикалы / 4-Square / Коллинеар</b></td>
            <td><code>phased_verticals</code>, <code>four_square</code>, <code>collinear</code></td>
            <td>Кардиоидные КВ-вертикалы, 4-направленные DX-решётки и УКВ-коллинеары.</td>
          </tr>
          <tr>
            <td><b>Пространственно-питаемая отражающая решётка</b></td>
            <td><code>reflectarray</code></td>
            <td>Печатная линза + питатель; луч задаётся фазовым законом.</td>
          </tr>
          <tr>
            <td><b>3D кольцевая АФАР (1..12 колец)</b></td>
            <td><code>aesa-custom</code></td>
            <td>Гекс/прямоуг/кольцевые 3D RWG АФАР со спадами
                Тейлора/Чебышёва и моноимпульсом <code>Σ/Δ</code>.</td>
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
        <h2>Выбор решателя по сложности и размеру задачи</h2>
        <p>Классический плотный метод моментов (MoM) формирует комплексную
        матрицу импедансов <code>Z</code> размера <code>N×N</code> в FP64 за
        <b><code>O(N²)</code></b> (память <code>16·N²</code> байт: ~16 МБ при
        <code>N=1000</code>, ~400 МБ при <code>N=5000</code>, ~1.6 ГБ при
        <code>N=10000</code>) и решает СЛАУ прямым LU-разложением за
        <b><code>O(N³)</code></b>. Выбирайте решатель по типу геометрии и
        числу сегментов/рёбер <code>N</code>:</p>
        <table>
          <tr><th>Сценарий / Размер</th><th>Рекомендуемый решатель</th><th>Почему</th></tr>
          <tr>
            <td><b>Большинство проволочных антенн</b><br/>
                (<code>N ≤ 300</code>: диполи, Яги, штыри, рамки)</td>
            <td><code>galerkin_pws</code><br/>
                <code>[CPU] PWS Exact-Kernel MoM (FP64)</code></td>
            <td>Максимальная скорость (5–30 мс без накладных расходов запуска GPU
                и копирования по PCIe) и эталонная точность FP64.</td>
          </tr>
          <tr>
            <td><b>Средние и крупные решётки / сетки</b><br/>
                (<code>N ≈ 200–4000+</code>: ФАР, проволочные зеркала)</td>
            <td><b>NVIDIA:</b> <code>gpu_dense</code> (<code>[GPU] CUDA FP64</code>)<br/>
                <b>Apple Silicon:</b> <code>gpu_metal</code> (<code>[GPU] Metal</code>)</td>
            <td>Ускоряет на GPU и сборку <code>O(N²)</code>, и LU-решение
                <code>O(N³)</code>; обгоняет CPU уже при <code>N ≈ 200–300</code>
                с той же физикой PWS-3.0.</td>
          </tr>
          <tr>
            <td><b>Сплошные 3D-поверхности</b><br/>
                (патчи, бабочки, Vivaldi, АФАР, CAD <code>.stl/.obj</code>)</td>
            <td><code>rwg_surface</code> (<code>[CPU] RWG FP64</code>)<br/>
                или <code>gpu_dense</code> / <code>gpu_metal</code>
                (<code>E ≥ 400</code>)</td>
            <td>Настоящее треугольное поверхностное EFIE (<code>O(T²)</code> сборка
                + <code>O(E³)</code> LU по <code>E</code> рёбрам); Rust-ядра CPU
                (12×–23×) или GPU ускоряют крупные 3D-сетки.</td>
          </tr>
          <tr>
            <td><b>Многослойные / Dual-PCB патчи и 3D-диэлектрики</b><br/>
                (заземлённые подложки, обтекатели, керамические ДРА)</td>
            <td><code>multilayer_25d_mom</code> (печатные ПП)<br/>
                <code>pmchwt_rwg</code> (однородные 3D-диэлектрики / ДРА)</td>
            <td>Автовыбор для пресетов подложек и ДРА: точный 2.5D MPIE
                Зоммерфельда (22 ВЧ-материала) или связанный <code>(J_s, M_s)</code>
                PMCHWT-RWG с проверкой по Ми (1908).</td>
          </tr>
          <tr>
            <td><b>Крупнейшие 3D RWG решётки и большие модели</b><br/>
                (<code>E ≈ 8,500–40,000+</code> рёбер или <code>N &gt; 2500</code>)</td>
            <td><code>hmat</code> (Внутренний, <code>~O(M log M)</code>)<br/>
                или <code>matrix_free</code> (<code>O(N)</code> RAM, эксперим.)</td>
            <td>Многоуровневая симметричная H-матрица ACA на Rust решает АФАР
                из 469 элементов / 39 790 рёбер за 35.6 с (2.71 ГБ вместо
                25.33 ГБ); автопереход выше лимита плотных рёбер.</td>
          </tr>
          <tr>
            <td><b>Быстрые прикидочные развёртки / сверка</b></td>
            <td><code>galerkin_dense</code> (быстрый линейный базис)<br/>
                <code>nec2c</code> (независимая проверка NEC-2)</td>
            <td>Меньшая константа сборки для быстрых проходов или сверка с
                внешним классическим движком.</td>
          </tr>
        </table>

        <h2>Сгруппированный портфель решателей</h2>
        <h3>Внутренние решатели</h3>
        <table>
          <tr><th>Метод</th><th>Алгоритм</th><th>Сложность и память</th><th>Назначение</th></tr>
          <tr>
            <td><code>galerkin_pws</code> (по умолчанию)</td>
            <td>[CPU] PWS Exact-Kernel MoM (FP64)</td>
            <td>Сборка: <code>O(N²)</code><br/>СЛАУ: <code>O(N³)</code> LU<br/>
                Память: <code>O(N²)</code> (16 N² Б)</td>
            <td><b>Рекомендуется по умолчанию (<code>N ≤ 400</code>).</b> Основной
                высокоточный проволочный решатель (<code>AFB-EFIE-PWS-3.0</code>) с
                Rust-ускорением, точным цилиндрическим ядром, скин-эффектом,
                точным KCL и землёй Зоммерфельда.</td>
          </tr>
          <tr>
            <td><code>rwg_surface</code></td>
            <td>[CPU] Full-Wave 3D Surface MoM — RWG (FP64)</td>
            <td>Сборка: <code>O(T²)</code><br/>СЛАУ: <code>O(E³)</code> LU<br/>
                Память: <code>O(E²)</code> (16 E² Б)</td>
            <td><b>Для сплошных 3D-поверхностей на CPU.</b>
                Поверхностное EFIE (<code>AFB-EFIE-RWG-3D-1.0</code>) с
                выделением сингулярности Уилтона и многоядерными Rust-ядрами
                (12×–23× к 1T Python).</td>
          </tr>
          <tr>
            <td><code>hmat</code></td>
            <td>[CPU] Hierarchical MoM — H-Matrix ACA (PWS &amp; 3D RWG)</td>
            <td>Сборка/СЛАУ: <code>~O(k·M log M)</code><br/>
                Память: <code>~O(M log M)</code></td>
            <td><b>Крупные 3D RWG решётки (20k–40k+ рёбер) и большие провода.</b>
                Многоуровневая симметричная H-матрица ACA на Rust ABI v3 +
                ближний ILU GMRES (39 790 рёбер за 35.6 с, сжатие RAM 9.35×;
                автопереход выше настраиваемого лимита плотных рёбер).</td>
          </tr>
          <tr>
            <td><code>multilayer_25d_mom</code></td>
            <td>[CPU] 2.5D многослойный / Dual-PCB MoM подложек</td>
            <td>Сборка: <code>O(T²)</code> + Зоммерфельд<br/>СЛАУ: <code>O(E³)</code> LU<br/>
                Память: <code>O(E²)</code></td>
            <td><b>Заземлённые одно-/многослойные патчи ПП, обтекатели и
                Dual-PCB решётки</b> (<code>AFB-MPIE-25D-SUBSTRATE-1.0</code>,
                автовыбор). Михальский–Чжэн C + каталог из 22 ВЧ-материалов.</td>
          </tr>
          <tr>
            <td><code>pmchwt_rwg</code></td>
            <td>[CPU] 3D однородный диэлектрический MoM — PMCHWT</td>
            <td>Сборка: <code>O(T²)</code><br/>СЛАУ: <code>O((2E)³)</code> LU<br/>
                Память: <code>O((2E)²)</code></td>
            <td><b>Однородные 3D диэлектрики и керамические ДРА</b>
                (<code>AFB-PMCHWT-RWG-3D-1.0</code>, автовыбор). Связанные токи
                <code>(J_s, M_s)</code> и аналитический эталон рассеяния Ми (1908).</td>
          </tr>
          <tr>
            <td><code>galerkin_dense</code></td>
            <td>[CPU] Galerkin MoM — Linear Rooftop (FP64)</td>
            <td>Сборка: <code>O(N²)</code> (быстрее)<br/>СЛАУ: <code>O(N³)</code> LU<br/>
                Память: <code>O(N²)</code></td>
            <td><b>Быстрые проволочные развёртки (<code>N ≤ 1000</code>).</b>
                Линейный базис Галёркина (<code>AFB-EFIE-GALERKIN-2.0</code>):
                меньшая стоимость сборки, точный KCL, скин-эффект и Зоммерфельд.</td>
          </tr>
          <tr>
            <td><code>gpu_metal</code></td>
            <td>[GPU] Dense MoM — Metal (MPS / Accelerate)</td>
            <td>Сборка: <code>O(N²)</code> GPU<br/>СЛАУ: <code>O(N³)</code> Accel.<br/>
                Память: <code>O(N²)</code></td>
            <td><b>Рекомендуется на macOS Apple Silicon при <code>N ≥ 300</code>
                и для 3D-поверхностей.</b> Полная сборка 3D RWG на Metal GPU
                (<code>rel |ΔZin| ≤ 5e-5</code>), коалесцированный PWS, LU/IR на
                Accelerate и GPU 3D ДН (ускорение 26×–48× к 1T CPU на M5).</td>
          </tr>
          <tr>
            <td><code>gpu_dense</code></td>
            <td>[GPU] Dense MoM — CUDA (FP64 / Mixed-IR)</td>
            <td>Сборка: <code>O(N²)</code> CUDA<br/>СЛАУ: <code>O(N³)</code> cuSOLVER<br/>
                VRAM: <code>O(N²)</code> (в VRAM)</td>
            <td><b>Рекомендуется на Windows / Linux с NVIDIA GPU при
                <code>N ≥ 200</code> и для 3D-поверхностей.</b> Нативные FP64
                CUDA <code>RawKernel</code> для PWS-3.0 и 3D RWG в VRAM без
                копирования + cuSOLVER / Mixed-IR (ускорение 67×–88× на RTX 4090,
                точность <code>~1e-14</code>).</td>
          </tr>
        </table>
        <h3>Экспериментальные решатели (тумблер в Настройках)</h3>
        <table>
          <tr><th>Метод</th><th>Алгоритм</th><th>Сложность и память</th><th>Назначение</th></tr>
          <tr>
            <td><code>matrix_free</code> <i>(экспериментальный)</i></td>
            <td>[CPU] PWS Matrix-Free MoM — GMRES (Experimental)</td>
            <td>СЛАУ: <code>O(k·N²)</code><br/>Память: <code>O(N)</code></td>
            <td><b>Для задач с нехваткой RAM:</b> итерационный
                <code>AFB-EFIE-PWS-3.0</code> GMRES + RCM предобуславливатель без
                хранения плотной <code>Z</code> (ускорен в 19×–23× на Rust).</td>
          </tr>
        </table>
        <div class="callout"><b>Rust-ядра CPU, многоядерность, лимит рёбер RWG и CUDA:</b>
        Встроенная Rust-библиотека (<code>emfieldbench_native</code>) ускоряет
        RWG (12×–23×), PWS (4.4×–5.6×), Зоммерфельда <code>Q</code> (70×–162×),
        <code>hmat</code> и 3D ДН с паритетом FP64 <code>&lt; 1e-12</code>
        (чистый Python: <code>EMFB_NATIVE_RUST=0</code>). Настраивайте потоки в
        <b>Настройки ▸ Потоки CPU</b> (<code>EMFB_CPU_THREADS</code>) и лимит
        плотных рёбер RWG (<code>6,000–32,000</code>, по умолч. <code>8,500</code>,
        <code>EMFIELDBENCH_MAX_RWG_EDGES</code>; более крупные сетки переходят
        в <code>hmat</code>). Для портативной Windows-сборки используйте
        <code>packaging/build_windows_portable.ps1 -BundleCuda</code> или
        <code>-HostCuda</code>; без CUDA <code>gpu_dense</code> честно
        отклоняет запуск.</div>
        <h3>Внешние решатели</h3>
        <table>
          <tr><th>Метод</th><th>Алгоритм</th><th>Сложность и память</th><th>Назначение</th></tr>
          <tr>
            <td><code>nec2c</code> <i>(внешний)</i></td>
            <td>[CPU] NEC-2 / <code>nec2c</code> (External)</td>
            <td>Сборка: <code>O(N²)</code><br/>СЛАУ: <code>O(N³)</code> LU<br/>
                Память: <code>O(N²)</code></td>
            <td><b>Независимая проверка проволочных антенн</b> (в группе
                <b>Внешние решатели</b>). Установка в один клик в Настройках
                (на Windows через MSYS2 MinGW-w64) или ручной путь к
                <code>nec2c</code>.</td>
          </tr>
        </table>

        <h2>Достоверность, сходимость сетки в 1 клик и аппаратные эталоны</h2>
        <p>Рекомендуемый <b>чек-лист проверки из 3 шагов</b> перед выпуском
        проекта:</p>
        <ol>
          <li><b>Проверьте индикатор Trust в баннере:</b> зелёный
              <b>Trusted</b>, жёлтый <b>Caution</b> или красный <b>Warning</b>
              отражает живой аудит области применимости (тонкие провода, длина
              ребра RWG, баланс мощности, взаимность, лимит частоты подложки).
              Клик открывает подробный <b>Аудит применимости</b>.</li>
          <li><b>Запустите сходимость сетки (<code>~1.4×</code>):</b> нажмите
              <b>Проверить сетку</b> на вкладке Расчёт (или <i>Сервис ▸
              Проверить сетку и достоверность…</i>) для сравнения
              <code>Zin</code>, <code>|S11|</code>, усиления, <code>AR</code> и
              баланса мощности; при пограничном статусе нажмите <b>Применить
              сгущённую сетку</b>.</li>
          <li><b>Сверьте решатели и аппаратные эталоны:</b> используйте
              <b>Сравнить решатели</b> с литературными ориентирами или вкладку
              <b>Аппаратные эталоны</b> для запуска всех <b>9 SHA-256 карточек
              измерений IEEE/NBS</b> (<code>hw-001</code>..<code>hw-009</code>:
              8 PASS с <code>nec2c</code> и Ми + 1 честный отказ
              <code>hw-009</code>), затем сформируйте PDF через
              <code>emfieldbench report --verify-mesh</code>.</li>
        </ol>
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
          <li><b>Оптимизатор 3D-поверхностей (Глобальный→Локальный)</b>:
              подбирает размеры 3D-патчей и решёток с проверкой краёв полосы,
              реализуемого усиления и осевой доли AR.</li>
          <li><b>Плоскость отсчёта (фидер и балун)</b>: учитывает потери в
              коаксиале и идеальные балуны <code>1:1 / 4:1 / 9:1 / 1:4</code>
              без повторного запуска решателя.</li>
          <li><b>Маски допусков и Монте-Карло</b>: задайте правила
              <code>setup.limits</code>, оцените чувствительность (Торнадо) и
              выход годных в <i>Сервис ▸ Допуски и Монте-Карло…</i>.</li>
        </ul>
        """,
        "cli": """
        <h2>Команды CLI и форматы экспорта</h2>
<pre># Создание и проверка проекта
emfieldbench new model.emfb.json --name dipole_20m --freq 14.05e6 --unit m
emfieldbench check model.emfb.json --json
emfieldbench info model.emfb.json --json
emfieldbench gui model.emfb.json --lang ru

# Параметрические билдеры — 34 шаблона (32 проводов/решёток + 25 3D-поверхностей + aesa-custom)
emfieldbench build phased_array arr.emfb.json --architecture dbf_dual \\
    --nx 4 --ny 2 --dx-lambda 0.55 --steer-az 30
emfieldbench build reflectarray ra.emfb.json --nx 8 --ny 8 --focal-lambda 0.6
emfieldbench build surface patch.emfb.json --surface-kind patch_ground
emfieldbench build dipole dipole.emfb.json --freq 14.05e6 --zref 50 --radius-mm 1 --force

# Расчёт любым решателем (galerkin_pws | rwg_surface | gpu_metal | nec2c | ...)
emfieldbench solve model.emfb.json --freq 14.05e6 --backend galerkin_pws --json
emfieldbench solve model.emfb.json --backend rwg_surface
emfieldbench solve model.emfb.json --backend gpu_metal
emfieldbench solve model.emfb.json --backend nec2c

# Библиотека пресетов (встроенные группы + пользовательские)
emfieldbench presets list
emfieldbench presets build yagi_3el_20m --out yagi.emfb.json --force

# Частотная развёртка, дальнее поле и экспорты
emfieldbench sweep model.emfb.json --range 13.8e6 14.3e6 11 --out sweep.csv \\
    --zenith-step 10 --azimuth-step 30
emfieldbench export model.emfb.json sweep --range 13.8e6 14.3e6 11 \\
    --zenith-step 10 --azimuth-step 30 --out out/sweep
emfieldbench farfield model.emfb.json --freq 14.05e6 \\
    --zenith-step 10 --azimuth-step 30 --out out/ant

# Проверенное решателем согласование (L/C, лестница, делитель)
emfieldbench match model.emfb.json --freq 14.05e6 --backend galerkin_pws \\
    --pad --apply matched.emfb.json --force

# Оптимизатор КСВ по ограниченным концам проводов
emfieldbench optimize model.emfb.json --param 1:p2:y:0.3:6.0 --max-evals 300

# Ближнее поле, конвертация, отчёты, bakeoff, тесты и NEC-экспорт
emfieldbench nearfield model.emfb.json --box=0,0,0,2,0,2 --samples 9,9,9
emfieldbench convert model.maa model.emfb.json
emfieldbench report model.emfb.json --out report.pdf --lang ru --fig-format png
emfieldbench bakeoff model.emfb.json --repeat 3 --out dashboard.json
emfieldbench bench benchmarks/cards/*-v2.json --json
emfieldbench nec-export model.emfb.json -o model.nec

# Ревизии внутри проекта (AFB-01) и маски допусков (AFB-02)
emfieldbench rev commit model.emfb.json -m "baseline"
emfieldbench rev log model.emfb.json --json
emfieldbench rev branch model.emfb.json tuning
emfieldbench rev checkout model.emfb.json main
emfieldbench rev diff model.emfb.json main tuning --json
emfieldbench check-limits model.emfb.json --range 13.8e6 14.3e6 11 --json

# Постобработка фидера и балуна (AFB-03, без повторного расчёта)
emfieldbench feedline model.emfb.json --cable rg58 --length 20 --balun 4:1 --json

# Многопортовые S-параметры, MIMO ECC / DG и Touchstone .sNp (AFB-05)
emfieldbench s-params array.emfb.json --mimo --weights "1,1j" --out array.s2p --json

# Профиль импеданса во временной области TDR Z(x) / rho(x) (AFB-07)
emfieldbench tdr model.emfb.json --range 10e6 200e6 32 --vf 0.66 --window hann --out tdr.csv --json

# Ограниченная 1D параметрическая развёртка / Скраб параметров (AFB-04)
emfieldbench param-sweep model.emfb.json --target wire:1:length --min 9.5 --max 10.8 --steps 11

# Анализ чувствительности (Торнадо) и Монте-Карло выход годных (AFB-06)
emfieldbench tolerance model.emfb.json --spec wire:1:length:±1% --trials 100 --seed 42 --json

# Водопад ДН Усиление(Угол, Частота) (AFB-08)
emfieldbench pattern-waterfall model.emfb.json --range 13.8e6 14.5e6 7 --cut az --step 10 --json

# Импорт измерений VNA .s1p и векторное фазирование (AFB-09)
emfieldbench vna-import bench.s1p --zref 50 --json
emfieldbench align m.emfb.json --weights "1@0deg,1@90deg" --freq 144.2e6 --step 5 --json
emfieldbench align m.emfb.json --weights "1@0,1@45" --backend galerkin_pws --apply o.json --force

# Локальный MCP-сервер и установка в 1 клик для внешних агентов (8 клиентов)
emfieldbench mcp
emfieldbench mcp --core-only
emfieldbench mcp --status
emfieldbench mcp --install deepseek_harness
emfieldbench mcp --transport streamable-http --host 127.0.0.1 --port 8765

# Импорт внешней 3D CAD-сетки и произвольной АФАР (AFB-11)
emfieldbench import-mesh bus.stl out.emfb.json --unit mm --feed-xyz 0 0 0.01 --freq 11.7e9 --force
emfieldbench build aesa-custom aesa61.emfb.json --freq 14.25e9 --lattice hex --rings 4 \
  --pitch-mm 12.5 --taper taylor --sll -28 --nbar 4 --scan-theta 30 --pol rhcp --force

# Аудит достоверности, сходимость сетки и эталоны измерений (AFB-14)
emfieldbench verify-mesh ant.emfb.json --factor 1.4 --backend auto --json
emfieldbench trust-audit ant.emfb.json --backend auto --json
emfieldbench hw-bench --plot hardware_overlay.png --markdown
emfieldbench report ant.emfb.json --verify-mesh --out dossier.pdf --lang ru

# Нативный диэлектрический MoM PMCHWT и 2.5D многослойные подложки (AFB-15)
emfieldbench materials --json
emfieldbench mie-rcs --freq-mhz 3000 --radius-mm 23.873 --eps-r 4.0 --subdiv 2 --json
emfieldbench build surface patch5880.emfb.json --freq 2.45e9 --surface-kind patch_inset_substrate \
  --substrate-model multilayer_25d --substrate-material rogers_rt5880 --force
emfieldbench build surface dual_pcb.emfb.json --freq 5.8e9 --surface-kind patch_stacked_substrate \
  --substrate-layer 0.508:3.66:0.0037:rogers_ro4350b --substrate-layer 2.4:1.0:0.0:air \
  --substrate-layer 0.508:2.2:0.0009:rogers_rt5880 --force
</pre>
        <p><b>Вейвлет-спектрограмма (AFB-08):</b> В режиме TDR вкладка
        <i>Вейвлет-спектрограмма</i> строит непрерывное вейвлет-преобразование
        Морле (<code>ω₀ = 6</code>) импульсной характеристики; добротный звон
        проявляется как стойкий горизонтальный частотный гребень во времени.</p>
        <p><b>Примечание по TDR:</b> Дистанция <code>x = c·vf·t / 2</code>
        отсчитывается от плоскости питания (<code>t = 0</code>); если развёртка
        начинается с <code>f_0 &gt; Δf</code>, нижние бины до DC экстраполируются
        с явным предупреждением (без искусственного детрендинга), а разрешение
        определяется полосой <code>Δx = c·vf / (2·BW)</code>.</p>
        <p><b>ИИ-помощник и MCP-сервер:</b> встроенная панель ИИ-помощника
        поддерживает <b>18 команд <code>/</code></b> (вкл.
        <code>/substrate</code>, <code>/verify</code>, <code>/tune-match</code>,
        <code>/make-cp</code>), а <code>emfieldbench mcp</code> предоставляет
        <b>26 ЭМ-инструментов</b>, <b>5 ВЧ-руководств</b> и <b>9 промптов</b>
        с установкой в 1 клик в Настройках или CLI для <b>8 клиентов</b>
        (<code>opencode</code>, <code>claude_code</code>,
        <code>claude_desktop</code>, <code>codex</code>,
        <code>antigravity</code>, <code>cursor</code>,
        <code>deepseek_harness</code>, <code>zcode</code>).</p>
        <p>Все вычисления работают без <code>PySide6</code> и
        <code>pyvista</code>. Подробности: <code>docs/USER_GUIDE.md</code>,
        <code>docs/CLI_REFERENCE.md</code>, <code>docs/AI_MCP.md</code>,
        <code>docs/HARDWARE_BENCHMARKS.md</code>,
        <code>docs/SOLVER_SELECTION.md</code> и
        <code>docs/FILE_FORMATS.md</code>.</p>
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

        by_group: dict[str, list[dict[str, Any]]] = {
            g: [] for g in PRESET_GROUPS
        }
        for entry in BUILTIN_PRESETS:
            by_group.setdefault(entry["group"], []).append(entry)
        for group, items in by_group.items():
            if not items:
                continue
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
