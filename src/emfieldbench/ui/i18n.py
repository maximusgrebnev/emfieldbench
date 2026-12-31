"""M9c GUI localization (EN/RU) — chrome strings only.

Decision (documented, not incidental): the action LOG stays English —
it is a technical transcript mirroring CLI output (GUI/CLI parity
means the logged commands must match what the CLI prints, in every
language). User-facing chrome (tabs, menus, labels, headers, buttons,
banners, dialogs, status bar) is fully translated.

The leak-scan gate (docs/VERIFICATION.md layer 5) enforces: key sets
equal; every RU string contains Cyrillic unless it is a whitelisted
technical token; EN strings never contain Cyrillic; and the live
offscreen workbench shows no EN leaks under RU (and no Cyrillic under
EN).
"""
from __future__ import annotations

__all__ = ["CATALOG", "LANGUAGE_NAMES", "TECHNICAL_TOKENS", "has_cyrillic"]

#: strings that are legitimately Latin in both languages (unit
#: notation, schema ids) — the leak scan's only exemption
TECHNICAL_TOKENS = frozenset({
    "id", "x1", "y1", "z1", "x2", "y2", "z2", "Zin [Ω]", "jX [Ω]",
    "|Z| [Ω]", "R [Ω]", "EMFieldBench", "—", "−", "λ ↔ f", "k (0.3–0.5)",
    "εr", "tan δ", "σ", "dx", "dy", "dz", "h", "λ", "Q", "Z(f)", "⟲ −90°", "⟳ +90°",
    "[CPU] PWS Exact-Kernel MoM (FP64)",
    "[CPU] Full-Wave 3D Surface MoM — RWG (FP64)",
    "[CPU] Auto — Pulse v1 Policy (Experimental)",
    "[CPU] Galerkin MoM — Linear Rooftop (FP64)",
    "[CPU] Dense MoM — Direct LU (Experimental)",
    "[CPU] Mixed-Precision MoM — FP32+FP64 (Experimental)",
    "[CPU] PWS Matrix-Free MoM — GMRES (Experimental)",
    "[CPU] Hierarchical MoM — H-Matrix ACA (PWS & 3D RWG)",
    "[GPU] Dense MoM — Metal (MPS / Accelerate)",
    "[GPU] Dense MoM — CUDA (FP64)",
    "[CPU] NEC-2 / nec2c (External)",
})

#: by convention the language picker shows native names in BOTH
#: languages — the only chrome exemption from the live scans
LANGUAGE_NAMES = frozenset({"English", "Русский"})

CATALOG: dict[str, dict[str, str]] = {
    "en": {
        "menu_file": "&File",
        "menu_edit": "&Edit",
        "menu_view": "&View",
        "menu_tools": "&Tools",
        "menu_settings": "&Settings",
        "menu_help": "&Help",
        "m_new": "New project",
        "m_open": "Open project…",
        "m_import_maa": "Import .maa…",
        "m_import_wires": "Import Wires (Excel / CSV)…",
        "m_import_cad_mesh": "Import 3D Surface Mesh (.stl / .obj)…",
        "m_save": "Save",
        "m_save_as": "Save as…",
        "m_save_preset": "Save current as custom preset…",
        "m_export": "Export",
        "m_export_pdf": "PDF report…",
        "m_export_s1p": "Touchstone .s1p…",
        "m_export_currents": "Currents CSV…",
        "m_export_farfield": "Far-field CSV…",
        "m_export_sweep": "Sweep CSV…",
        "m_export_maa": "Export .maa…",
        "m_export_wires": "Export Wires (Excel / CSV)…",
        "m_undo": "&Undo",
        "m_redo": "&Redo",
        "m_lay_split": "Split (Model | Results)",
        "m_lay_stack": "Stacked (Model / Results)",
        "m_lay_model": "Model Only",
        "m_lay_chart": "Chart Only",
        "m_chart_detach": "Detach Chart Window",
        "m_chart_fullscreen": "Full Screen Chart",
        "btn_chart_detach": "Detach",
        "btn_chart_dock": "Dock",
        "btn_chart_detach_tip": "Detach chart into a separate window (multi-monitor)",
        "btn_chart_dock_tip": "Re-attach chart back into the main window",
        "btn_chart_fullscreen": "Full Screen",
        "btn_chart_exit_fullscreen": "Exit Full Screen",
        "btn_chart_fullscreen_tip": "Maximize chart to full screen (F11 / Esc)",
        "btn_chart_exit_fullscreen_tip": "Exit full-screen chart mode (Esc / F11)",
        "chart_win_title": "EMFieldBench — Results",
        "m_theme": "Theme",
        "m_theme_dark": "Dark",
        "m_theme_dark_gray": "Dark Gray",
        "m_theme_sodium_amber": "Sodium Vapor",
        "m_theme_light": "Light",
        "m_theme_light_gray": "Light Gray",
        "m_toggle_transcript": "Show Logs tab",
        "m_hf": "HF calculators…",
        "m_build": "Build antenna…",
        "m_match": "Match advisor…",
        "m_ladder": "Series ladder (reactances)…",
        "m_pad": "Lossy pad (match to zref)…",
        "m_optimizer": "Optimize SWR…",
        "m_compare": "Compare Solvers…",
        "m_verify_mesh": "Verify Mesh && Trust…",
        "btn_compare": "Compare…",
        "btn_compare_tip": (
            "Compare PWS Exact-Kernel, GPU (Metal / CUDA), 3D Surface RWG, "
            "Galerkin v2, and External NEC-2 side by side "
            "(with optional 2× mesh check)"
        ),
        "btn_verify_mesh": "Verify Mesh",
        "btn_verify_mesh_tip": (
            "Re-solve on a ~1.4× denser mesh to verify Δ|S11|, ΔZin, ΔGain, ΔAR, "
            "power balance, validity envelope, and measured-hardware benchmarks"
        ),
        "lbl_trust_mesh": "Trust / Mesh:",
        "trust_pill_trusted": "Trusted",
        "trust_pill_caution": "Caution ({n})",
        "trust_pill_warning": "Warning ({n})",
        "trust_mesh_unverified": "{status} · click Verify Mesh (~1.4×)",
        "vm_title": "Engineering Trust, Mesh Convergence & Hardware Benchmarks",
        "vm_subtitle": (
            "Verify discretization convergence (~1.4× refinement), inspect "
            "physics-regime validity findings, and run IEEE/NBS measured-hardware benchmarks."
        ),
        "vm_tab_conv": "Mesh Convergence (~1.4×)",
        "vm_tab_audit": "Validity Audit",
        "vm_tab_hw": "Hardware Benchmarks",
        "vm_factor_lbl": "Refinement factor:",
        "vm_run_conv": "Run Verification",
        "vm_running_conv": "Running baseline & refined mesh solves…",
        "vm_conv_idle": (
            "Click Run Verification to re-solve on a ~1.4× denser mesh and "
            "compute Δ|S11|, ΔZin, ΔGain, ΔAR, and power balance."
        ),
        "vm_col_metric": "Metric",
        "vm_col_base": "Baseline (1×)",
        "vm_col_ref": "Refined (~1.4×)",
        "vm_col_coarse": "Coarse (step−1)",
        "vm_col_current": "Current (finest)",
        "vm_apply_refined": "Apply Refined Mesh",
        "vm_col_delta": "Delta",
        "vm_col_gate": "Gate",
        "vm_col_sev": "Severity",
        "vm_col_cat": "Category",
        "vm_col_finding": "Finding",
        "vm_col_detail": "Details",
        "vm_audit_clean": (
            "All thin-wire / 3D RWG discretization, geometry, and power-balance checks passed."
        ),
        "vm_run_hw": "Run Hardware Benchmarks",
        "vm_running_hw": "Running IEEE / NBS hardware benchmarks…",
        "vm_save_plot": "Save Overlay Plot…",
        "vm_hw_idle": (
            "Run 8 published IEEE/NBS/Kraus/Balanis/Mie/Rogers benchmarks (+ 1 inhomogeneous "
            "volumetric card awaiting AFB-16) with ± error bars and live cross-solver checks."
        ),
        "vm_hw_card": "Benchmark Card",
        "vm_hw_status": "Status",
        "vm_hw_obs": "Observable",
        "vm_hw_meas": "Measured (± tol)",
        "vm_hw_sim": "EMFieldBench",
        "vm_hw_cross": "Cross-Solver",
        "vm_done_in": "Verified in",
        "vm_btn_close": "Close",
        "cmp_title": "Solver Accuracy Comparison",
        "cmp_subtitle": (
            "Compare built-in PWS Exact-Kernel (AFB-EFIE-PWS-3.0), Metal GPU "
            "(Apple Silicon), Full-Wave 3D Surface RWG (AFB-EFIE-RWG-3D-1.0), "
            "2.5D Substrate & 3D PMCHWT Dielectric MoM, Galerkin v2, and "
            "External NEC-2 (nec2c) on the active antenna."
        ),
        "cmp_subtitle_exp": (
            "Compare built-in PWS Exact-Kernel (AFB-EFIE-PWS-3.0), Metal GPU "
            "(Apple Silicon), Full-Wave 3D Surface RWG (AFB-EFIE-RWG-3D-1.0), "
            "2.5D Substrate & 3D PMCHWT Dielectric MoM, H-Matrix ACA "
            "(PWS & 3D RWG), Galerkin v2, External NEC-2 (nec2c), "
            "and experimental Matrix-Free GMRES."
        ),
        "cmp_ref_card_title": "Textbook / Datasheet Target",
        "cmp_ref_card_modified": "(modified from preset)",
        "cmp_ref_metrics_fmt": (
            "Zin: {zin} Ω   ·   SWR: {swr}   ·   Max Gain: {gain} dBi   ·   "
            "F/B: {fb} dB"
        ),
        "cmp_chk_refine": "Also run 2× mesh refinement (convergence check)",
        "cmp_btn_run": "Run Comparison",
        "cmp_btn_running": "Comparing…",
        "cmp_btn_use_selected": "Use Selected Method",
        "cmp_btn_close": "Close",
        "cmp_hdr_solver": "Solver",
        "cmp_hdr_mesh": "Mesh",
        "cmp_hdr_zin": "Zin [Ω]",
        "cmp_hdr_swr": "SWR",
        "cmp_hdr_gain": "Max Gain [dBi]",
        "cmp_hdr_fb": "F/B [dB]",
        "cmp_hdr_dz": "ΔZ vs Ref [Ω]",
        "cmp_hdr_dg": "ΔGain [dB]",
        "cmp_hdr_time": "Solve [ms]",
        "cmp_mesh_base": "1× ({n} seg)",
        "cmp_mesh_2x": "2× ({n} seg)",
        "cmp_ref_tag": "Reference",
        "cmp_status_ready": "Ready — click Run Comparison to evaluate all solvers.",
        "cmp_status_running": "Running solvers on active model…",
        "cmp_status_progress": "Running {step}/{total}: {solver} ({mesh})…",
        "cmp_status_done": "Done — reference: {ref} · {count} solver run(s).",
        "cmp_not_installed": "Not installed (install in Settings)",
        "cmp_error_prefix": "Error: {err}",
        "m_open_settings": "Preferences…",
        "m_language": "Language",
        "m_docs": "Documentation…",
        "m_about": "About EMFieldBench",
        "hdr_solve": "▶ Solve",
        "hdr_new": "New",
        "hdr_open": "Open",
        "hdr_save": "Save",
        "hdr_split": "Split",
        "hdr_stack": "Stack",
        "hdr_model": "Model",
        "hdr_chart": "Chart",
        "hdr_docs": "Docs",
        "hdr_settings": "Settings",
        "hdr_preset_tip": "Select a preset (always resets to preset defaults)",
        "hdr_preset_save_tip": "Save current antenna as a new custom preset",
        "hdr_preset_del_tip": (
            "Select a custom user preset to remove (built-in presets are protected)"
        ),
        "hdr_preset_del_tip_user": "Remove custom preset '{title}'",
        "hdr_preset_del_tip_builtin": "Built-in presets are protected and cannot be removed",
        "banner_badge_ready": "READY",
        "banner_badge_synced": "SYNCED",
        "banner_badge_pending": "PENDING",
        "banner_badge_solving": "SOLVING",
        "banner_badge_error": "ERROR",
        "banner_ready": "Ready — open a project or load a preset to begin",
        "banner_synced": "Synced — results match the current model",
        "banner_synced_all": ("Synced — solve, 2D/3D patterns, Smith + sweep "
                              "up to date"),
        "banner_pending": ("Not synced — model changed, press Solve "
                           "(Ctrl+Return) to recalculate"),
        "banner_solving": "Computing — running gated MoM solver…",
        "banner_stopping": "Stopping calculation…",
        "banner_stopped": ("Calculation stopped — press Solve (Ctrl+Return) "
                           "to run again"),
        "btn_stop_calc": "Stop",
        "btn_stopping_calc": "Stopping…",
        "btn_stop_calc_tip": "Stop the running calculation",
        "prog_solving": "Solving MoM currents…",
        "prog_pattern_2d": "Computing 2D pattern cut…",
        "prog_pattern_3d": "Computing 3D pattern ({step:g}°)…",
        "prog_currents": "Computing wire currents…",
        "prog_sweep": "Running frequency sweep…",
        "banner_error": "Refusal or error — check the Logs tab",
        "status_solving": "solving…",
        "pill_empty": "No project loaded",
        "tab_geometry": "Geometry",
        "tab_elements": "Elements",
        "tab_ground": "Ground",
        "tab_solve": "Solve / Sweep",
        "tab_pattern": "Pattern",
        "tab_view3d": "3D View",
        "tab_smith": "Smith",
        "tab_sweep_chart": "Sweep",
        "tab_log": "Logs",
        "tab_presets": "Presets",
        "tab_history": "History",
        "m_limits": "Limit Masks…",
        "btn_limits": "Limits…",
        "btn_limits_tip": "Edit pass/fail specification limit masks (SWR, gain, F/B, R, X)",
        "hist_branch_lbl": "Branch:",
        "hist_detached": "DETACHED",
        "hist_msg_placeholder": "Commit message (e.g. shorten director 2 cm)…",
        "hist_btn_commit": "Commit",
        "hist_btn_branch": "+ Branch",
        "hist_btn_preset_branch": "+ Preset Branch…",
        "hist_btn_preset_branch_tip": (
            "Create a new branch in this project initialized from a preset"
        ),
        "hist_preset_dlg_title": "New Branch from Preset",
        "hist_preset_dlg_preset": "Preset:",
        "hist_preset_dlg_branch": "Branch name:",
        "hist_preset_btn_apply": "Apply on New Branch",
        "hist_preset_btn_replace": "Replace Project",
        "hist_btn_unpin": "Unpin Overlay",
        "hist_dirty_vs": "● Unsaved changes vs {rev}",
        "hist_clean_at": "✓ Clean at {rev}",
        "hist_no_commits": "No commits yet",
        "hist_no_solve": "no solve",
        "hist_col_rev": "Rev / Branch",
        "hist_col_msg": "Message",
        "hist_col_metrics": "Metrics",
        "hist_col_time": "Time",
        "hist_act_checkout": "Checkout",
        "hist_act_branch_here": "Create Branch Here…",
        "hist_act_pin": "Pin as Compare Overlay",
        "hist_act_unpin": "Unpin Compare Overlay",
        "hist_diff_empty": "Select a revision to see what changed.",
        "hist_diff_vs_active": "Diff: {sel} → Active model",
        "hist_diff_vs_head": "Diff: {sel} → HEAD ({head})",
        "hist_diff_none": "No structural or metric differences.",
        "hist_dlg_branch_title": "Create New Branch",
        "hist_dlg_branch_prompt": "New branch name (from {base}):",
        "hist_pinned_badge": "Pinned overlay: {rev}",
        "hist_solve_to_preview": "Solve to preview overlay",
        "lim_title": "Specification Limit Masks (setup.limits)",
        "lim_note": (
            "Pass/fail threshold lines evaluated on Sweep (SWR, Gain, F/B, R, X). "
            "Smith chart does not draw limit shading (R/X masks appear on the Sweep chart)."
        ),
        "lim_col_id": "Rule ID",
        "lim_col_metric": "Metric",
        "lim_col_op": "Op",
        "lim_col_thresh": "Threshold",
        "lim_col_fmin": "Min [MHz]",
        "lim_col_fmax": "Max [MHz]",
        "lim_btn_add": "+ Add Rule",
        "lim_btn_remove": "Remove",
        "lim_btn_apply": "Apply Limits",
        "lim_btn_cancel": "Cancel",
        "lim_pill_none": "Limits: —",
        "lim_pill_pass": "PASS ({margin})",
        "lim_pill_fail": "FAIL ({n} violated)",
        "lim_metric_swr": "SWR",
        "lim_metric_gain_dbi": "Gain [dBi]",
        "lim_metric_fb_db": "F/B [dB]",
        "lim_metric_r_ohm": "R [Ω]",
        "lim_metric_x_ohm": "X [Ω]",
        # AFB-03: Feedline / Balun Reference Plane bar + 3D Phase Animation + Hotspots
        "fl_plane_lbl": "Plane:",
        "fl_plane_antenna": "Antenna Terminals",
        "fl_plane_shack": "Transceiver End",
        "fl_balun": "Balun:",
        "fl_cable": "Cable:",
        "fl_length": "L:",
        "fl_badge_antenna": "Plane: Antenna Terminals",
        "fl_badge_shack_idle": "Plane: Transceiver End",
        "fl_badge_shack": (
            "Transceiver End · Line Loss: {loss:.2f} dB · Power to Antenna: {pwr:.1f}%"
        ),
        "v3d_scalar_lbl": "Scalar",
        "v3d_scalar_current": "Current |I|",
        "v3d_scalar_charge": "Charge |Q|",
        "v3d_hotspots": "Hotspots",
        "v3d_hotspots_tip": (
            "Show callout pins on top inductive (|I|) and capacitive (|q|) wire hotspots"
        ),
        "v3d_anim_play": "▶ Animate",
        "v3d_anim_stop": "■ Stop",
        "v3d_anim_tip": (
            "Animate instantaneous wire current Re(I·e^{jφ}) from the cached solve (zero re-solves)"
        ),
        "v3d_anim_surface_tip": (
            "Phase animation and wire continuity hotspots apply to wire models only"
        ),
        "v3d_chk_sources_surface_tip": (
            "Wire feed and load markers apply to wire models only"
        ),
        "v3d_phase_lbl": "φ:",
        # AFB-05: Multi-Port / MIMO output tab
        "tab_multiport": "Multi-Port / MIMO",
        "mp_compute": "Compute S-Params / MIMO",
        "mp_export_snp": "Export .sNp…",
        "mp_include_sweep": "Include Sweep",
        "mp_btn_from_sources": "From Sources",
        "mp_btn_uniform": "Uniform",
        "mp_btn_port1": "P1 Only",
        "mp_btn_fit": "Fit",
        "mp_btn_clear_pins": "Clear Pins",
        "mp_s_matrix": "S-Parameter Matrix",
        "mp_mimo_matrix": "MIMO ECC / Diversity Gain",
        "mp_weights": "Excitation Weights (Zero-Solve Active Metrics)",
        "mp_active_title": "Active Port Impedance & SWR",
        "mp_sweep_title": "S-Parameter Frequency Sweep",
        "mp_col_port": "Port",
        "mp_col_weight": "Weight",
        "mp_col_active_z": "Active Z [Ω]",
        "mp_col_active_swr": "Active SWR",
        "mp_no_sweep": "Run a Sweep or multi-frequency solve to plot S11 / S21 vs frequency",
        "mp_refusal_default": "Multi-port analysis needs at least two sources.",
        "mp_refusal_surface": (
            "Multi-port analysis needs at least two integral 3D RWG feed ports "
            "(this 3D surface has 1 port)."
        ),
        "cap_elements_surface_tip": (
            "Wire sources and lumped loads apply to wire models only — "
            "this 3D surface uses integral RWG mesh ports shown below"
        ),
        "cap_wire_only_tip": (
            "Applies to wire models only (not available for 3D solid surfaces)"
        ),
        "cap_sweep_required_tip": (
            "Run a frequency sweep first to enable this export"
        ),
        "smith_surface_hint": (
            "3D surface model — hover/pin impedance points or shift reference "
            "plane via feedline bar (wire lumped matching disabled)"
        ),
        "panel_left": "MODEL & SOLVE",
        "panel_right": "RESULTS",
        "panel_help": "CONTEXT HELP",
        "panel_copilot": "AI COPILOT",
        "hdr_left_sidebar_tip": "Show / Hide Left Sidebar Panel",
        "left_btn_hide_tip": "Hide Left Sidebar Panel",
        "panel_history": "REVISIONS",
        "m_view_context_help": "Context Help Pane",
        "m_view_history_panel": "Revisions Tree Pane",
        "hdr_context_help_tip": "Show / Hide Right Context Help Pane (Shift+F1)",
        "hdr_history_tip": "Show / Hide Left Revisions Tree Pane (Ctrl+Shift+H)",
        "ctx_btn_hide_tip": "Hide Context Help Pane (Shift+F1)",
        "hist_btn_hide_tip": "Hide Revisions Tree Pane (Ctrl+Shift+H)",
        "ctx_btn_open_docs": "Open in Documentation →",
        "ctx_quick_topics": "QUICK TOPICS",
        "log_cli_lbl": "CLI:",
        "log_cli_placeholder": "Equivalent emfieldbench CLI command",
        "log_btn_copy_cli": "Copy CLI",
        "log_btn_copy": "Copy Log",
        "log_btn_save": "Save Log…",
        "log_btn_clear": "Clear",
        "log_entries": "{n} entries",
        "log_save_title": "Save Logs",
        "pre_note": ("Select any built-in or custom preset from the top toolbar "
                     "to reset to its defaults, or use + / − to save and remove "
                     "your own custom presets. Edits to a loaded preset track as "
                     "an unsaved project until saved (File ▸ Save)."),
        "pre_copy_desc": "Copy description",
        "pre_btn_new_branch": "Apply on New Branch…",
        "pre_btn_new_branch_tip": (
            "Keep the current project, file path, and branches; apply this preset on a new branch"
        ),
        "pre_new_branch_title": "Apply Preset on New Branch",
        "pre_new_branch_label": (
            "Create a new branch inside the current project and load «{preset}» on it:\n"
            "Branch name:"
        ),
        "preset_btn_new_branch": "New Branch (Keep Project)",
        "toast_preset_branched": "Applied «{preset}» on new branch «{branch}»",
        "pre_empty_desc": ("No preset selected — pick a preset from the top bar "
                           "to load its defaults, or press + to save the current "
                           "antenna as a custom preset."),
        "pre_save_title": "Save Custom Preset",
        "pre_save_label": "Preset name:",
        "pre_del_title": "Remove Custom Preset",
        "pre_del_confirm": "Remove custom preset “{title}”?",
        "pre_del_info": ("Built-in EMFieldBench presets are always kept. This "
                         "only removes your saved custom preset."),
        "pre_del_protected": ("Select a custom user-saved preset first. "
                              "Built-in presets are protected and cannot be "
                              "removed."),
        "btn_remove_preset": "Remove",
        "proj_untitled": "Untitled Project",
        "proj_unsaved": "unsaved",
        "close_unsaved_title": "Unsaved Project Changes",
        "close_unsaved_text": "Do you want to save changes to “{name}” before closing?",
        "close_unsaved_info": ("Your workspace has unsaved modifications. If you "
                               "don't save, your changes will be lost."),
        "preset_unsaved_title": "Unsaved Project Changes",
        "preset_unsaved_text": (
            "Do you want to save changes to “{name}” before loading “{preset}”?"
        ),
        "preset_unsaved_info": (
            "Loading a new preset will overwrite your current project and "
            "results. If you don't save, your unsaved changes will be lost."
        ),
        "pre_custom": "Custom / Manual",
        "geometry_note": (
            "geometry (project units) — click a cell to edit (auto-applies) "
            "or double-click a row for the modal Editor; document guards "
            "decide (invalid -> refusal, table reverts)"),
        "btn_add_wire": "Add wire",
        "btn_add_element": "Add element…",
        "btn_del_wire": "Delete wire",
        "btn_tbl_apply": "Apply",
        "btn_tbl_import": "Import…",
        "btn_tbl_export": "Export…",
        "chk_tbl_prop": "Proportional",
        "tip_tbl_prop": (
            "Scale entire selected wires proportionally (X, Y, Z, and Ø if "
            "selected) instead of only selected cells"),
        "lbl_tbl_sel_none": "Select cells",
        "lbl_tbl_sel_count": "{cells} cells · {rows} wires",
        "lbl_tbl_cell_one": "cell",
        "lbl_tbl_cell_few": "cells",
        "lbl_tbl_cell_many": "cells",
        "lbl_tbl_wire_one": "wire",
        "lbl_tbl_wire_few": "wires",
        "lbl_tbl_wire_many": "wires",
        "tip_tbl_sel": (
            "Selected editable cells and wires. Click or drag cells/columns "
            "in the table to batch-edit."),
        "tip_tbl_op": (
            "Batch operation: % (scale percent), × (multiply), + (add offset), "
            "= (set value)"),
        "tip_tbl_op_pct": (
            "Scale by percent (e.g. 90 shrinks by 10%, 110 grows by 10%)"),
        "tip_tbl_op_mul": (
            "Multiply selected values (e.g. 0.5 halves, 2.0 doubles)"),
        "tip_tbl_op_add": (
            "Add offset to selected values (e.g. 0.5 or -0.2)"),
        "tip_tbl_op_set": "Set all selected cells to an exact value",
        "ph_tbl_val_set": "value",
        "tip_tbl_apply": "Apply operation to selected cells (Enter)",
        "tip_tbl_import": "Import wires from CSV or Excel (.xlsx)",
        "tip_tbl_export": "Export wire table to CSV or Excel (.xlsx)",
        "lbl_curve_res": "Curve ({kind}):",
        "lbl_curve_elems": "Elements",
        "lbl_curve_rings": "Rings",
        "lbl_curve_steps": "Steps",
        "lbl_curve_ribs": "Ribs",
        "lbl_curve_meridians": "Meridians",
        "lbl_curve_sides": "Sides",
        "lbl_curve_wires": "Wires",
        "lbl_curve_wing": "Wing",
        "lbl_curve_arc": "Arc",
        "lbl_curve_radials": "Radials",
        "lbl_curve_pairs": "Pairs",
        "lbl_curve_bays": "Bays",
        "lbl_curve_cross": "Cross",
        "lbl_curve_lobes": "Lobes",
        "lbl_curve_net": "Reflector net:",
        "lbl_curve_seg": "Seg/wire",
        "lbl_curve_total": "{w} wires · {s} seg",
        "tip_curve_res": (
            "Dynamically re-tessellate parametric curved antenna geometry"),
        "btn_undo": "Undo",
        "btn_redo": "Redo",
        "geom_summary_empty": "No antenna loaded — pick a preset or build one",
        "lbl_dx": "dx", "lbl_dy": "dy", "lbl_dz": "dz",
        "lbl_rx": "rx [°]", "lbl_ry": "ry [°]", "lbl_rz": "rz [°]",
        "lbl_ground": "Ground",
        "lbl_ground_tip": "Ground model (Free space / Perfect PEC / Real Fresnel)",
        "gnd_free": "Free space",
        "gnd_perfect": "Perfect (PEC)",
        "gnd_real": "Real (Fresnel)",
        "gnd_tip_free": (
            "Reference mode without ground reflections. Shows the antenna's "
            "true intrinsic pattern, gain, and resonance (recommended for "
            "VHF/UHF/SHF, satellite antennas, and initial tuning)."
        ),
        "gnd_tip_real": (
            "Models reflections and soil losses at mounting height h over "
            "flat earth (recommended for HF wire antennas, elevated-radial "
            "verticals, and takeoff-angle analysis)."
        ),
        "gnd_tip_perfect": (
            "Lossless infinite metallic ground plane. Ideal for unbalanced "
            "monopoles mounted at h = 0 without radial wires or theoretical "
            "upper-bound gain checks."
        ),
        "gnd_hint_free": (
            "Intrinsic antenna performance with zero ground reflections — "
            "best for VHF/UHF/SHF & tuning."
        ),
        "gnd_hint_real": (
            "Includes earth reflections & soil loss at height h — "
            "best for HF & elevation takeoff angles."
        ),
        "gnd_hint_perfect": (
            "Lossless infinite metal plane — best for z = 0 monopoles & "
            "ideal image-plane checks."
        ),
        "gnd_short_free": "Free",
        "gnd_short_perfect": "PEC",
        "gnd_short_real": "Real",
        "lbl_gnd_z": "h",
        "unit_m": "m",
        "unit_lambda": "λ",
        "lbl_gnd_eps": "εr",
        "lbl_gnd_eps_tip": "Relative permittivity εr",
        "lbl_gnd_sigma": "σ",
        "lbl_gnd_sigma_tip": "Ground conductivity σ [mS/m]",
        "lbl_gnd_soil": "Terrain",
        "lbl_gnd_sigma_unit": "mS/m",
        "gnd_soil_average": "Average Soil (εr 13, σ 5)",
        "gnd_soil_sea": "Sea Water / Ocean (εr 80, σ 5000)",
        "gnd_soil_fresh_water": "Fresh Water / Lake (εr 80, σ 10)",
        "gnd_soil_farmland": "Farmland / Very Good (εr 20, σ 30.3)",
        "gnd_soil_forest": "Forest / Woodland (εr 12, σ 2)",
        "gnd_soil_suburban": "Town / Suburban (εr 5, σ 2)",
        "gnd_soil_city": "City / Urban Concrete (εr 5, σ 1)",
        "gnd_soil_rocky": "Rocky / Mountain (εr 13, σ 1)",
        "gnd_soil_desert": "Desert / Dry Sand (εr 3, σ 0.1)",
        "gnd_soil_ice": "Polar Ice / Snow (εr 3, σ 0.03)",
        "gnd_soil_custom": "Custom (εr, σ)",
        "gnd_soil_hint_average": (
            "ITU-R P.527 standard average earth — balanced HF reflection and soil loss."
        ),
        "gnd_soil_hint_sea": (
            "ITU-R P.527 sea water — near-ideal vertical reflection & lowest DX takeoff angle."
        ),
        "gnd_soil_hint_fresh_water": (
            "Fresh lake/river water — high permittivity with moderate conductivity."
        ),
        "gnd_soil_hint_farmland": (
            "Rich moist agricultural soil — very good conductivity and low reflection loss."
        ),
        "gnd_soil_hint_forest": (
            "Woodland / forest earth — moderate soil loss (flat-earth model, no tree clutter)."
        ),
        "gnd_soil_hint_suburban": (
            "Town / suburban terrain — dry compacted soil & foundations "
            "(flat-earth electrical model)."
        ),
        "gnd_soil_hint_city": (
            "Urban concrete/asphalt — high reflection loss "
            "(flat-earth model without 3D buildings)."
        ),
        "gnd_soil_hint_rocky": (
            "Rocky / mountainous terrain — poor conductivity with moderate permittivity."
        ),
        "gnd_soil_hint_desert": (
            "Desert / dry sand — very low conductivity causing strong low-angle ground loss."
        ),
        "gnd_soil_hint_ice": (
            "Polar ice / dry snow — very low permittivity and conductivity, high ground loss."
        ),
        "gnd_soil_hint_custom": (
            "Custom real-ground parameters (εr, σ [mS/m]) via Fresnel / Sommerfeld reflection."
        ),
        "gnd_sec_env": "Ground & Terrain (ITU-R P.527)",
        "gnd_sec_transform": "3D Position & Rotation",
        "tr_sec_move": "Move",
        "tr_sec_rotate": "Rotate",
        "tr_lbl_step": "Step",
        "tr_axis_x": "X [m]",
        "tr_axis_y": "Y [m]",
        "tr_axis_z": "Z [m]",
        "tr_axis_rx": "Roll (X) [°]",
        "tr_axis_ry": "Pitch (Y) [°]",
        "tr_axis_rz": "Yaw (Z) [°]",
        "tr_axis_rx_tip": "Tilt / roll around the X axis",
        "tr_axis_ry_tip": "Pitch / tilt around the Y axis",
        "tr_axis_rz_tip": "Rotate azimuth heading around vertical Z axis",
        "tr_btn_center_xy": "Center XY",
        "tr_btn_center_xy_tip": (
            "Center the antenna bounding box at X = 0, Y = 0 (keeps height Z)"
        ),
        "tr_btn_center_xy_surface_tip": (
            "3D solid surfaces are centered by their parametric geometry"
        ),
        "tr_btn_center_z": "Center Z",
        "tr_btn_center_z_tip": (
            "Center antenna vertically at Z = 0 (Free Space only)"
        ),
        "tr_btn_center_z_ground_tip": (
            "Above ground, height is controlled by h in Ground & Terrain above"
        ),
        "tr_btn_center_z_surface_tip": (
            "3D solid surface altitude is controlled by Ground height h above"
        ),
        "tr_btn_yaw_m90": "⟲ −90°",
        "tr_btn_yaw_p90": "⟳ +90°",
        "tr_btn_flip_180": "Flip 180°",
        "tr_btn_yaw_m90_tip": "Rotate −90° around Z (azimuth)",
        "tr_btn_yaw_p90_tip": "Rotate +90° around Z (azimuth)",
        "tr_btn_flip_180_tip": "Reverse antenna heading (+180° around Z)",
        "tr_center_readout": "Center: ({x:+.2f}, {y:+.2f}, {z:+.2f}) m",
        "gnd_transform_note": (
            "Click − / + to step, or type an exact delta and press Enter "
            "(Undo reverts)."
        ),
        "gnd_transform_surface_note": (
            "3D solid surfaces are positioned via Ground height h and Orient above."
        ),
        "lbl_wire_mat": "Wire",
        "lbl_conductor_mat": "Conductor",
        "lbl_wire_mat_tip": (
            "Conductor material for RF skin-effect loss (Bessel internal "
            "impedance in PWS/Galerkin/NEC-2 and sheet Zs in 3D RWG)"
        ),
        "mat_pec": "Lossless (PEC)",
        "mat_copper": "Copper (5.8×10⁷ S/m)",
        "mat_aluminum": "Aluminum (3.5×10⁷ S/m)",
        "mat_brass": "Brass (1.5×10⁷ S/m)",
        "mat_steel": "Stainless Steel (1.4×10⁶ S/m)",
        "mat_custom": "Custom ({sigma:.2e} S/m)",
        "s3d_lbl_template": "3D Surface",
        "s3d_tpl_patch_ground": "Air-Dielectric Microstrip Patch (Finite 3D Ground)",
        "s3d_tpl_bowtie": "Solid Planar Bowtie Plate",
        "s3d_tpl_strip_dipole": "Solid Metal Strip / Blade Dipole",
        "s3d_tpl_corner_reflector": "Solid 90° Corner Reflector Sheet",
        "s3d_tpl_parabolic_dish": "Solid 3D Parabolic Reflector Dish",
        "s3d_tpl_hex_patch_aesa": "Hexagonal Patch AESA / Multi-Beam DRA",
        "s3d_tpl_imported_mesh": "Imported 3D CAD Mesh",
        "s3d_tpl_stacked_patch_array": "Stacked Dual-Layer Satcom Patch Array",
        "s3d_tpl_sotm_phased_array": "Ka-Band SOTM Phased Array (Taylor Taper)",
        "s3d_tpl_isoflux_ttc": "Spacecraft Isoflux TT&C Choke Antenna",
        "s3d_tpl_cubesat_turnstile": "3U/6U CubeSat Chassis + Tape Turnstile",
        "s3d_tpl_offset_reflector_horn": "Offset Parabolic Reflector + 3D Horn",
        "s3d_tpl_gnss_choke_patch": "GNSS POD Choke-Ring Cavity Patch",
        "s3d_tpl_vivaldi_tsa": "Vivaldi Tapered Slot Array (TSA)",
        "s3d_tpl_patch_eshaped": "E-Shaped Wideband Slotted Patch",
        "s3d_tpl_patch_truncated_cp": "Truncated-Corner CP Microstrip Patch",
        "s3d_tpl_patch_seq_rot_array": "2×2 Sequential-Rotation CP Patch Array",
        "s3d_tpl_radar_series_patch": "Series-Fed Tapered Microstrip Patch Array",
        "s3d_tpl_conformal_cyl_patch": "Conformal Cylindrical Patch Array",
        "s3d_tpl_vivaldi_eggcrate": "Dual-Pol Egg-Crate Vivaldi Notch Array",
        "s3d_tpl_adaptive_null_array": "Adaptive LCMV Null-Steering Patch Array",
        "s3d_tpl_patch_corp_array": "Corporate-Fed Microstrip Patch Array (H-Tree)",
        "s3d_tpl_corporate_power_divider": "Microstrip Corporate Power Divider (1-to-2 / 1-to-4)",
        "s3d_tpl_patch_inset_substrate": "Inset-Fed Microstrip Patch on Substrate (2.5D MoM)",
        "s3d_tpl_patch_stacked_substrate": (
            "Dual-PCB Stacked Parasitic Patch (Multi-Layer 2.5D MoM)"
        ),
        "s3d_tpl_dielectric_dra": "Cylindrical Dielectric Resonator Antenna (PMCHWT 3D)",
        "s3d_sub_lbl": "Substrate",
        "s3d_sub_eps": "εr",
        "s3d_sub_tand": "tan δ",
        "s3d_sub_std_h": "Std h [mm]",
        "s3d_sub_max_f": "≤ {f:g} GHz",
        "s3d_sub_layers": "Stackup",
        "s3d_sub_layer_h": "h [mm]",
        "s3d_sub_add_layer": "+ Layer",
        "s3d_sub_del_layer": "−",
        "s3d_sub_add_tip": (
            "Add an upper dielectric layer (radome superstrate, foam spacer, or second PCB)"
        ),
        "s3d_sub_del_tip": "Remove the selected upper dielectric layer",
        "s3d_sub_custom": "Custom Dielectric…",
        "s3d_sub_tip": (
            "Select free-space PEC (Air) or a finite-εr dielectric laminate / "
            "ceramic solved natively by AFB-15 full-wave MoM."
        ),
        "s3d_btn_defaults": "Reset λ Defaults",
        "s3d_grp_params": "3D Surface Parameters",
        "s3d_note_surface": (
            "Solid 3D metallic surface mesh solved natively via Full-Wave 3D "
            "Surface RWG MoM. Edit any dimension, then press Solve to refresh "
            "results."
        ),
        "el_note_surface": (
            "Solid 3D metallic surfaces use an integral RWG feed port built "
            "into the mesh. Wire sources and lumped loads apply to wire models."
        ),
        "s3d_p_patch_l": "Patch length L [mm]",
        "s3d_p_patch_w": "Patch width W [mm]",
        "s3d_p_height": "Air height h [mm]",
        "s3d_p_sub_h": "Substrate h [mm]",
        "s3d_p_ground_l": "Ground L [mm]",
        "s3d_p_ground_w": "Ground W [mm]",
        "s3d_p_feed_off": "Feed offset [×L]",
        "s3d_p_arm_len": "Arm length [mm]",
        "s3d_p_flare": "Flare angle [°]",
        "s3d_p_neck_w": "Feed neck [mm]",
        "s3d_p_length": "Strip length [mm]",
        "s3d_p_width": "Strip width [mm]",
        "s3d_p_spacing": "Feed spacing [mm]",
        "s3d_p_wall_len": "Wall depth [mm]",
        "s3d_p_wall_h": "Wall height [mm]",
        "s3d_p_angle": "Corner angle [°]",
        "s3d_p_diameter": "Dish diameter [mm]",
        "s3d_p_focal": "Focal length f [mm]",
        "s3d_p_nx_patch": "Mesh sections X",
        "s3d_p_ny_patch": "Mesh sections Y",
        "s3d_p_n_radial": "Arm sections",
        "s3d_p_n_across": "Width stripes",
        "s3d_p_n_along": "Length sections",
        "s3d_p_n_wall_r": "Wall depth sections",
        "s3d_p_n_wall_z": "Wall height stripes",
        "s3d_p_n_rings": "Radial rings",
        "s3d_p_n_az": "Azimuth sectors",
        "s3d_p_hex_rings": "Rings (1..12)",
        "s3d_p_lattice_mode": "Array lattice",
        "s3d_lat_hex": "Hexagonal (triangular)",
        "s3d_lat_rect": "Rectangular",
        "s3d_lat_circ": "Circular rings",
        "s3d_p_element_mode": "Element topology",
        "s3d_el_dual": "Dual-feed CP patch",
        "s3d_el_trunc": "Corner-truncated CP patch",
        "s3d_el_stacked": "Stacked parasitic patch",
        "s3d_p_taper_mode": "Aperture taper",
        "s3d_tap_uniform": "Uniform",
        "s3d_tap_taylor": "Circular Taylor",
        "s3d_tap_cheb": "Dolph–Chebyshev",
        "s3d_tap_cosine": "Cosine-on-pedestal",
        "s3d_p_port_mode": "Port excitation mode",
        "s3d_pm_single": "Superposed single",
        "s3d_pm_multi": "Multi-port per element",
        "s3d_aesa_multiport_btn": "Export Elements to Multi-Port",
        "s3d_aesa_footprint": "{n_el} el · ~{edges:,} RWG edges · ~{ram:.1f} MB FP64",
        "s3d_aesa_grating_warn": (
            "⚠ Grating-lobe limit exceeded "
            "(pitch {pitch:.2f} mm > {limit:.2f} mm at θ={scan:g}°)"
        ),
        "s3d_imp_format": "Source CAD format",
        "s3d_imp_unit": "Import unit scale",
        "s3d_imp_mesh": "RWG mesh",
        "s3d_imp_feeds": "Excitation feed(s)",
        "s3d_imp_reimport": "Re-Import / Change Feed…",
        "s3d_p_pitch": "Element pitch [mm]",
        "s3d_p_patch_size": "Patch size [mm]",
        "s3d_p_steer_th": "Scan θ [°]",
        "s3d_p_steer_ph": "Scan φ [°]",
        "s3d_p_beam_sep": "Dual-beam sep [°]",
        "s3d_p_pol_sense": "Pol (+1 RHCP / -1 LHCP)",
        "s3d_p_taper_db": "Edge taper [dB]",
        "s3d_p_chassis_d": "Bus skirt depth [mm]",
        "s3d_p_mesh_sub": "Patch mesh subdiv",
        "s3d_p_nx_el": "Elements X",
        "s3d_p_ny_el": "Elements Y",
        "s3d_p_lower_l": "Lower patch L1 [mm]",
        "s3d_p_upper_l": "Upper patch L2 [mm]",
        "s3d_p_h_lower": "Lower height h1 [mm]",
        "s3d_p_h_upper": "Upper height h2 [mm]",
        "s3d_p_taylor_sll": "Taylor SLL [dB]",
        "s3d_p_gnd_diam": "Ground Ø [mm]",
        "s3d_p_rim_h": "Choke rim height [mm]",
        "s3d_p_ring_r": "Ring radius [mm]",
        "s3d_p_nadir_w": "Nadir fill weight",
        "s3d_p_bus_w": "Chassis width [mm]",
        "s3d_p_bus_d": "Chassis depth [mm]",
        "s3d_p_bus_h": "Chassis length [mm]",
        "s3d_p_rod_len": "Tape length [mm]",
        "s3d_p_rod_w": "Tape width [mm]",
        "s3d_p_cant_deg": "Deploy cant [°]",
        "s3d_p_n_rod": "Tape sections",
        "s3d_p_n_body": "Chassis Z sections",
        "s3d_p_offset_z": "Dish offset Z [mm]",
        "s3d_p_horn_ap": "Horn aperture [mm]",
        "s3d_p_horn_len": "Horn length [mm]",
        "s3d_p_n_chokes": "Choke rings",
        "s3d_p_choke_h": "Choke height [mm]",
        "s3d_p_n_patch": "Patch mesh subdiv",
        "s3d_p_n_elements": "Elements N",
        "s3d_p_flare_len": "Flare length [mm]",
        "s3d_p_mouth_w": "Mouth width [mm]",
        "s3d_p_throat_w": "Throat slot [mm]",
        "s3d_p_back_len": "Back cavity [mm]",
        "s3d_p_exp_rate": "Flare rate R",
        "s3d_p_steer_az": "Scan az [°]",
        "s3d_p_n_axial": "Axial sections",
        "s3d_p_n_fin": "Fin stripes",
        "s3d_p_slot_len": "Slot length [mm]",
        "s3d_p_slot_w": "Slot width [mm]",
        "s3d_p_slot_sp": "Slot spacing [mm]",
        "s3d_p_chamfer": "Corner chamfer [mm]",
        "s3d_p_gnd_size": "Ground size [mm]",
        "s3d_p_line_w": "Feed line width [mm]",
        "s3d_p_taylor_nbar": "Taylor n̄ rings",
        "s3d_p_monopulse": "Monopulse (0 Σ / 1 Δaz / 2 Δel)",
        "s3d_p_cyl_r": "Cylinder radius R [mm]",
        "s3d_p_ang_pitch": "Angular pitch Δφ [°]",
        "s3d_p_patch_arc": "Patch arc length [mm]",
        "s3d_p_phase_comp": "Curvature comp (1/0)",
        "s3d_p_pol_mode": "Pol (0 V / 1 H / 2 Slant / ±3 CP)",
        "s3d_p_null_th": "Null angle θ [°]",
        "s3d_p_null_en": "Adaptive null (1/0)",
        "s3d_p_corp_layout": "Layout (0 1×2 / 1 1×4 / 2 2×2)",
        "s3d_p_n_ways": "Outputs N (2 / 4)",
        "s3d_p_pitch_x": "X pitch [mm]",
        "s3d_p_pitch_y": "Y pitch [mm]",
        "s3d_p_qwt_len": "λ/4 section L [mm]",
        "s3d_p_qwt_w": "λ/4 strip W [mm]",
        "s3d_p_gnd_pad": "Ground margin [mm]",
        "s3d_p_branch_pitch": "Port spacing [mm]",
        "s3d_p_inset_d": "Inset depth [mm]",
        "s3d_p_inset_g": "Inset gap [mm]",
        "s3d_p_feed_l": "Feed stub L [mm]",
        "s3d_p_par_l": "Parasitic L [mm]",
        "s3d_p_par_w": "Parasitic W [mm]",
        "s3d_p_spacer_h": "PCB spacer Δh [mm]",
        "s3d_p_dra_r": "DRA radius [mm]",
        "s3d_p_dra_h": "DRA height [mm]",
        "s3d_p_probe_h": "Probe height [mm]",
        "s3d_p_probe_g": "Probe gap [mm]",
        "s3d_p_probe_w": "Probe width [mm]",
        "s3d_p_n_z": "Axial Z layers",
        "hdr_id": "id", "hdr_x1": "x1", "hdr_y1": "y1", "hdr_z1": "z1",
        "hdr_x2": "x2", "hdr_y2": "y2", "hdr_z2": "z2",
        "hdr_r": "r [mm]", "hdr_seg": "seg",
        "hdr_len_m": "L [m]", "hdr_diam_mm": "Ø [mm]",
        "lbl_freq": "Freq [MHz]", "lbl_zref": "Zref [Ω]",
        "lbl_backend": "Method",
        "backend_grp_internal": "Internal Solvers",
        "backend_grp_experimental": "Experimental Solvers",
        "backend_grp_external": "External Solvers",
        "backend_galerkin_pws": "[CPU] PWS Exact-Kernel MoM (FP64)",
        "backend_rwg_surface": "[CPU] Full-Wave 3D Surface MoM — RWG (FP64)",
        "backend_multilayer_25d_mom": "[CPU] 2.5D Multilayer Substrate MoM — MPIE-RWG (FP64)",
        "backend_pmchwt_rwg": "[CPU] 3D Dielectric Surface MoM — PMCHWT-RWG (FP64)",
        "backend_auto": "[CPU] Auto — Pulse v1 Policy (Experimental)",
        "backend_galerkin_dense": "[CPU] Galerkin MoM — Linear Rooftop (FP64)",
        "backend_reference_dense": "[CPU] Dense MoM — Direct LU (Experimental)",
        "backend_mixed_dense": "[CPU] Mixed-Precision MoM — FP32+FP64 (Experimental)",
        "backend_matrix_free": "[CPU] PWS Matrix-Free MoM — GMRES (Experimental)",
        "backend_hmat": "[CPU] Hierarchical MoM — H-Matrix ACA (PWS & 3D RWG)",
        "backend_gpu_metal": "[GPU] Dense MoM — Metal (MPS / Accelerate)",
        "backend_gpu_dense": "[GPU] Dense MoM — CUDA (FP64)",
        "backend_nec2c": "[CPU] NEC-2 / nec2c (External)",
        "backend_not_installed": " — Not installed",
        "backend_not_installed_tip": (
            "Install nec2c or set its executable path in Settings to enable "
            "this external solver"
        ),
        "backend_metal_unavailable": " — Metal unavailable",
        "backend_metal_unavailable_tip": (
            "Requires macOS with Apple Silicon Metal / Accelerate"
        ),
        "backend_cuda_unavailable": " — CUDA unavailable",
        "backend_cuda_unavailable_tip": (
            "Requires an NVIDIA GPU with CUDA + CuPy (unavailable on macOS "
            "or systems without NVIDIA CUDA)"
        ),
        "backend_wire_only": " — Wire-only",
        "backend_wire_only_tip": (
            "Solid 3D metallic surfaces require Full-Wave 3D Surface MoM — RWG"
        ),
        "grp_results": "Solve Results",
        "lbl_zin": "Zin [Ω]", "lbl_swr": "SWR",
        "lbl_gain_fb": "Max gain / F/B", "lbl_eff": "Efficiency η",
        "lbl_auto": "Auto policy",
        "lbl_sw_start": "Start [MHz]", "lbl_sw_stop": "Stop [MHz]",
        "lbl_sw_points": "Points", "btn_sweep": "Sweep",
        "hdr_f": "f [MHz]", "hdr_r_ohm": "R [Ω]", "hdr_jx": "jX [Ω]",
        "hdr_absz": "|Z| [Ω]", "hdr_swr": "SWR",
        "cut_az": "azimuth cut (el = 0°)",
        "cut_el": "elevation cut (az = 0°)",
        "lbl_pol": "Pol",
        "pol_total": "Total",
        "pol_v": "V (Eθ)",
        "pol_h": "H (Eφ)",
        "pol_rhcp": "RHCP",
        "pol_lhcp": "LHCP",
        "pol_ar": "AR [dB]",
        "pat_chk_overlay": "Compare V/H · R/L",
        "btn_pat3d": "Pattern 3D",
        "btn_currents": "Currents",
        "v3d_btn_wires": "Wires",
        "v3d_btn_mesh": "Mesh",
        "v3d_lbl_style": "Mesh",
        "v3d_style_solid": "Solid",
        "v3d_style_net": "Net (Grid)",
        "v3d_style_tri": "Triangulated",
        "v3d_style_wire": "Wireframe",
        "v3d_lbl_cmap": "Palette",
        "v3d_cmap_grp_uniform": "Perceptually Uniform",
        "v3d_cmap_grp_em": "Classic EM / Rainbow",
        "v3d_cmap_grp_div": "Diverging / Thermal",
        "v3d_cmap_grp_bipolar": "Bipolar Signed (− 0 +)",
        "v3d_cmap_grp_bipolar_alt": "High-Contrast Diverging",
        "v3d_lbl_floor": "Floor",
        "v3d_lbl_step": "Step",
        "v3d_chk_axes": "Axes + Net",
        "v3d_chk_peaks": "Peaks",
        "v3d_chk_antenna": "Antenna",
        "v3d_chk_ground": "Ground",
        "v3d_chk_focus": "Focus",
        "v3d_chk_focus_tip": (
            "Zoom tightly onto antenna wires & current details "
            "(ignores distant ground plane)"
        ),
        "v3d_chk_sources": "Feed & Loads",
        "v3d_chk_sources_tip": (
            "Show or hide feed source and load badges on wires"
        ),
        "v3d_chk_trans": "Translucent",
        "v3d_chk_ortho": "Ortho",
        "v3d_chk_ortho_tip": (
            "Orthographic (parallel) projection without perspective distortion"
        ),
        "v3d_surf_by_layer": "Color Layers",
        "v3d_surf_by_layer_tip": (
            "Color-code structural layers (radiating patches, probes, walls, "
            "ground plane) for easier inspection"
        ),
        "v3d_surf_edges": "Edges",
        "v3d_surf_ports": "Ports",
        "v3d_surf_explode": "Explode",
        "v3d_surf_explode_tip": (
            "Separate stacked 3D layers vertically to inspect internal feed "
            "probes and radiating patches"
        ),
        "v3d_lyr_radiating": "Radiating",
        "v3d_lyr_parasitic": "Upper",
        "v3d_lyr_ground_plane": "Ground",
        "v3d_lyr_feed_probes": "Probes",
        "v3d_lyr_walls": "Walls",
        "v3d_lyr_cross_fins": "Cross-Fins",
        "v3d_lyr_curved_shell": "Shell",
        "v3d_lyr_feed_assembly": "Feed",
        "v3d_lyr_surface": "Surface",
        "v3d_nav_orbit": "Orbit",
        "v3d_nav_pan": "Pan",
        "v3d_nav_orbit_tip": (
            "Orbit camera around pivot (Right-drag or Shift+drag pans freely; "
            "Space toggles)"
        ),
        "v3d_nav_pan_tip": (
            "Pan / shift scene freely with Left-drag (Right-drag orbits; "
            "Arrow keys nudge; Space toggles)"
        ),
        "v3d_btn_peak": "Peak",
        "v3d_btn_peak_tip": (
            "Focus closely on main lobe peak and move orbit pivot onto the "
            "main beam (P)"
        ),
        "v3d_lbl_orient": "Orient",
        "orient_parallel": "Parallel (∥)",
        "orient_perpendicular": "Perpendicular (⊥)",
        "orient_slant45": "Slant 45° (∠)",
        "orient_tilt90": "Tilt +90° (Y)",
        "orient_roll90": "Roll +90° (X)",
        "orient_turn90": "Turn +90° (Z)",
        "viewport_unavailable": (
            "3D viewport unavailable (pyvista/pyvistaqt not installed)"
            " — 2D Pattern tab still works"),
        "status_none": "no project",
        "hf_title": "HF calculators (closed-form, public formulas)",
        "hf_wl": "λ ↔ f",
        "hf_el": "electrical length",
        "hf_dp": "λ/2 dipole",
        "hf_lc": "LC resonance",
        "hf_qwt": "λ/4 transformer",
        "hf_coax": "coax Z0",
        "hf_len": "len [m]",
        "hf_velocity": "velocity",
        "hf_k": "k (0.3–0.5)",
        "hf_zin_ohm": "Zin [Ω]",
        "hf_zload": "Z_load [Ω]",
        "hf_l_uh": "L [µH]",
        "hf_c_pf": "C [pF]",
        "hf_d_in": "d inner [mm]",
        "hf_D_out": "D outer [mm]",
        "hf_eps_r": "εr",
        "hf_compute": "Compute",
        "hf_result": "result",
        "opt_title": "SWR optimizer (every evaluation = full gated solve)",
        "opt_note_params": (
            "params: wire | endpoint | axis | lo | hi (project units); "
            "budget exhausted -> refusal, never a truncated answer"),
        "opt_btn_add_param": "Add parameter",
        "opt_btn_del_param": "Remove parameter",
        "opt_lbl_evals": "max evaluations",
        "opt_btn_run": "Optimize",
        "opt_btn_apply": "Apply best",
        "opt_status_none": "no result yet (nothing is applied implicitly)",
        "opt_running": "optimizing… each evaluation is a full gated solve",
        "opt_status_best": "best (fresh verification solve): SWR {swr:.4f} "
                           "after {evals} evals; params: {params}",
        "opt_status_failed": "refused: {err}",
        "opt_hdr_wire": "wire", "opt_hdr_endpoint": "endpoint",
        "opt_hdr_axis": "axis", "opt_hdr_lo": "lo", "opt_hdr_hi": "hi",
        "opt_hdr_eval": "eval", "opt_hdr_params": "params",
        "opt_hdr_zin": "Zin [Ω]",
        "btn_edit_wire": "Editor",
        "we_title": "Editor",
        "we_p1x": "x1", "we_p1y": "y1", "we_p1z": "z1",
        "we_p2x": "x2", "we_p2y": "y2", "we_p2z": "z2",
        "we_grid_step": "grid step (0 = off)",
        "we_snap": "snap to grid",
        "we_connect": "Connect to nearest",
        "we_split": "Split into N…",
        "we_split_n": "Number of sub-wires:",
        "we_apply": "Apply",
        "we_cancel": "Cancel",
        "we_committed": "committed — undoable (Edit ▸ Undo)",
        "we_err_fields": "refused: numeric fields incomplete/invalid",
        "we_err_refused": "refused: {reason} — nothing committed",
        "we_err_noother": "refused: no other wire to connect to",
        "we_err_split": "refused: split needs N >= 2",
        "we_already": "already connected (exact-XYZ junction)",
        "el_note": (
            "Feed sources excite wires (amplitude & phase for multi-feed / "
            "phased arrays); lumped loads attach coils, capacitors, LC traps, "
            "or R+jX matching/termination directly to wire segments. "
            "Click a cell to edit inline or double-click / Edit… for typed fields "
            "(auto-applies)."),
        "el_sec_schematic": "Circuit Schematic",
        "el_sec_sources": "Feed Sources (Excitation & Phase)",
        "el_sec_loads": "Lumped Loads (RLC · Traps · R+jX)",
        "el_sec_surface_ports": "Integral 3D RWG Feed Ports",
        "el_note_surface_single_port": (
            "Solid 3D metallic surface — 1 integral RWG feed port built into "
            "the mesh. Adjust dimensions and feed parameters in Geometry."
        ),
        "el_note_surface_ports": (
            "Solid 3D metallic surface — {n} integral RWG feed ports built "
            "into the mesh. Adjust steering, polarization, and taper in Geometry, "
            "or inspect S-parameters and tune port weights in Multi-Port / MIMO."
        ),
        "el_hdr_port": "Port",
        "el_hdr_edge": "RWG Edge",
        "el_hdr_pos": "Position (x, y, z)",
        "el_hdr_active_zin": "Active Z [Ω]",
        "el_hdr_swr": "SWR",
        "el_hdr_wire": "Wire", "el_hdr_pulse": "Pulse",
        "el_hdr_v": "V", "el_hdr_phase": "Phase [°]",
        "el_hdr_kind": "Type", "el_hdr_params": "Parameters",
        "el_hdr_r": "R [Ω]",
        "el_hdr_x": "X [Ω]",
        "el_hdr_l": "L [µH]",
        "el_hdr_c": "C [pF]",
        "el_hdr_q": "Q",
        "el_hdr_zf": "Z(f)",
        "el_btn_add_src": "Add source…", "el_btn_edit_src": "Edit…",
        "el_btn_del_src": "Remove source",
        "el_btn_add_load": "Add load…", "el_btn_edit_load": "Edit…",
        "el_btn_del_load": "Remove load",
        "el_q_feed": "+ Feed",
        "el_q_coil": "+ Coil",
        "el_q_cap": "+ Cap",
        "el_q_trap": "+ Trap",
        "el_q_rjx": "+ R+jX",
        "el_btn_fit": "Fit",
        "el_btn_fit_width": "Fit Width",
        "el_btn_fit_tip": "Fit entire schematic in view",
        "el_btn_fit_width_tip": "Fit schematic to panel width and scroll vertically",
        "el_wire_filter_all": "All wires",
        "el_wire_filter_active": "Active wires",
        "el_tip_circuit": (
            "Interactive antenna schematic: click a symbol to edit, click × to "
            "remove, or click any + tap on a wire rail to attach a feed or load."),
        "el_sec_tables": "Sources & Loads Table",
        "smith_interactive_btn": "Interactive target Smith…",
        "smith_act_resonate": "Resonate (jX)",
        "smith_act_pad": "Pad → Zref",
        "smith_act_ladder": "Ladder…",
        "smith_act_apply": "Apply Match",
        "smith_act_clear": "Clear",
        "smith_ready_hint": ("Drag to pan · click trace to pin point · "
                             "click disc (or Shift+drag) to target Zin · "
                             "scroll to zoom · double-click to reset"),
        "smith_title": "Smith chart — Zin / Zref = {zref:g} Ω",
        "smith_none": "no sweep data — run a sweep first",
        "smith_foot": ("{n} points, {f0:.3f}–{f1:.3f} MHz, grid "
                       "clipped at |Γ| = 1"),
        "smith_foot_match": ("  |  match candidate X = {x:+.4g} Ω "
                             "(dashed, gold = design f)"),
        "smith_hint": ("click inside the disc to pick a target Zin "
                       "(one series r + jX element, solver-verified)"),
        "smith_btn_apply_target": "Apply target element",
        "smith_applied_target": "target element applied (undoable)",
        "smith_lbl_target": "target:",
        "smith_lbl_verified": "verified:",
        "smith_lbl_proposed": "proposed:",
        "smith_unverified": ("(live proposal — NOT verified yet; "
                             "release to verify)"),
        "build_title": "Build antenna (parametric, guard-valid)",
        "build_lbl_template": "Template",
        "build_lbl_freq": "Frequency",
        "build_lbl_params": "Parameters",
        "build_btn": "Build into project",
        "build_note": (
            "Choose any parametric antenna template and adjust its typed "
            "dimensions; defaults use measured resonance 0.4745λ and "
            "guard refusals leave the current project untouched."),
        "build_done": "built {tpl} into the project (unsaved)",
        "match_title": "Match advisor (series reactance)",
        "match_note": (
            "one series reactive element on the source pulse; every "
            "number is a fresh solver pass. Shunt (L/pi) networks "
            "need a path to ground the wire model does not have — "
            "deferred with reason, not approximated"),
        "match_btn_run": "Analyze", "match_btn_apply": "Apply matched load",
        "lad_title": "Series ladder: lossless reactances at pulses",
        "lad_note": ("several series jX at DISTINCT pulses — position "
                     "coupling moves Re(Zin) too; every result is "
                     "verified by a fresh solve before Apply"),
        "lad_lbl_target": "Target Zin [Ω] (e.g. 50+0j):",
        "lad_lbl_positions": "positions wire:pulse (e.g. 1:B4,1:B12):",
        "lad_lbl_evals": "solve budget (full match measures ~80):",
        "lad_btn_apply": "Apply ladder loads",
        "lad_applied": "ladder loads applied (undoable)",
        "pad_title": "Lossy pad: series r+jX to zref",
        "pad_note": ("one series r+jX lands Zin exactly on zref; a "
                     "series pad can only RAISE Re — the dissipation "
                     "is reported, never hidden"),
        "pad_lbl_zref": "Zref [Ω]:",
        "pad_lbl_pad": "pad:",
        "pad_lbl_eff": "efficiency:",
        "pad_lbl_loss": "pad dissipates",
        "pad_btn_apply": "Apply pad load",
        "pad_applied": "pad load applied (undoable)",
        "match_lbl_before": "before:", "match_lbl_after": "after:",
        "match_lbl_element": "element:", "match_lbl_evals": "solver passes:",
        "match_noop": "already resonant — no element",
        "match_applied": "matched load applied (undoable)",
        "pat_none": "no data",
        "pat_foot": "normalized to {gmax:.2f} dBi, floor {floor:.0f} dB",
        "pat_title": "gain dBi — {cut} @ {freq:g} MHz, max {gmax:.3f} dBi",
        "dlg_open_title": "Open project",
        "dlg_save_title": "Save project as",
        "dlg_import_maa": "Import .maa",
        "dlg_export_maa": "Export .maa",
        "dlg_export_pdf": "Export PDF report",
        "dlg_export_s1p": "Export Touchstone .s1p",
        "dlg_export_csv": "Export CSV",
        "dlg_import_wires": "Import Wires — Excel / CSV",
        "dlg_export_wires": "Export Wires — Excel / CSV",
        "toast_copied": "Logs copied to clipboard",
        "toast_copied_cli": "CLI command copied to clipboard",
        "toast_copied_desc": "Preset description copied to clipboard",
        "toast_saved_log": "Logs saved successfully",
        "toast_saved_project": "Project saved · {name}",
        "toast_opened_project": "Opened project · {name}",
        "toast_preset_saved": "Preset saved · {title}",
        "toast_preset_removed": "Preset removed · {title}",
        "toast_exported": "Export written successfully",
        "toast_imported_wires": "Imported {n} wire(s) from {name}",
        "ctx_copy": "Copy (Excel TSV)",
        "ctx_paste": "Paste (Excel / CSV)",
        "ctx_scale_pct": "Scale Selected (%)…",
        "ctx_scale_mul": "Multiply Selected (×)…",
        "ctx_scale_prop": "Proportional Scale Wires (%)…",
        "ctx_add_val": "Add Offset (+)…",
        "ctx_set_val": "Set Value (=)…",
        "ctx_edit_wire": "Open Modal Editor",
        "ctx_del_wires": "Delete Selected Wire(s)",
        "ctx_scrub_param": "Scrub this parameter…",
        "sweep_mode_imp": "Impedance / SWR",
        "sweep_mode_tdr": "TDR Profile",
        "sweep_mode_wf": "Pattern Waterfall",
        "tdr_mode_profile": "Z(x) / ρ(x)",
        "tdr_mode_spec": "Wavelet",
        "tdr_spec_note": (
            "Morlet CWT (ω₀=6) — high-Q ringing appears as a persistent horizontal ridge."
        ),
        "rew_leg_unmatched": "Unmatched / Active",
        "rew_leg_mask": "Target Mask",
        "rew_leg_matched": "Matched / Feedline",
        "rew_leg_ref": "Reference Overlay",
        "rew_leg_bands": "Band Strip",
        "rew_leg_design": "Design",
        "rew_leg_no_data": "No trace data",
        "el_sec_load_cards": "Load Tuning Cards",
        "lc_bypass": "Bypass",
        "lc_bypassed": "Bypassed",
        "lc_laplace_ro": (
            "Laplace formula load (read-only — edit coefficients in modal editor)"
        ),
        "lc_empty": (
            "No lumped loads — add a coil, capacitor, trap, or R+jX load above."
        ),
        "wf_cut_lbl": "Cut",
        "wf_cut_az": "Azimuth",
        "wf_cut_e": "E (φ=0°)",
        "wf_cut_h": "H (φ=90°)",
        "wf_metric_lbl": "Metric",
        "wf_metric_gain": "Gain dBi",
        "wf_metric_fb": "F/B dB",
        "wf_step_lbl": "Step",
        "wf_pts_lbl": "Freqs",
        "wf_btn_run": "Compute Waterfall",
        "wf_btn_cancel": "Stop",
        "wf_btn_export": "Export",
        "wf_btn_export_csv": "Export CSV…",
        "wf_btn_export_png": "Export PNG…",
        "res_btn_export": "Export",
        "res_exp_png": "Export PNG…",
        "res_exp_pat_cut_csv": "Export Pattern Cut CSV…",
        "res_exp_farfield_csv": "Export 3D Far-Field CSV…",
        "res_exp_currents_csv": "Export Currents CSV…",
        "res_exp_surf_currents_csv": "Export Surface Currents CSV…",
        "res_exp_wires_table": "Export Wires Table…",
        "res_exp_mesh_stl": "Export 3D Mesh (.stl)…",
        "res_exp_sweep_csv": "Export Sweep CSV…",
        "res_exp_s1p": "Export Touchstone (.s1p)…",
        "res_exp_tdr_csv": "Export TDR Profile CSV…",
        "res_exp_wavelet_csv": "Export Wavelet CSV…",
        "res_exp_snp": "Export Touchstone (.sNp)…",
        "res_exp_mimo_csv": "Export S-Matrix / MIMO CSV…",
        "res_exp_sparam_png": "Export S-Param Chart PNG…",
        "res_exp_tip_ready": "Export active chart image or numerical data",
        "res_exp_tip_nodata": "Run calculation first to export this chart",
        "wf_empty": (
            "Open Pattern Waterfall or adjust parameters to compute Gain(Angle, Frequency)."
        ),
        "wf_running": "Computing pattern waterfall…",
        "wf_angle": "Angle [°]",
        "wf_freq": "Freq [MHz]",
        "wf_chk_body": "3D Body",
        "wf_chk_body_tip": (
            "Fill a closed 3D solid body down to the floor plane "
            "(unchecked: thin surface)"
        ),
        "tdr_vf_lbl": "Vf",
        "tdr_win_lbl": "Window",
        "tdr_log_z": "Log Z",
        "tdr_distance": "Distance [m]",
        "tdr_z": "Z(x) [Ω]",
        "tdr_rho": "ρ(x)",
        "tdr_vf_free": "Free space (1.00)",
        "tdr_vf_foam": "Foam coax (0.85)",
        "tdr_vf_pe": "Solid PE coax (0.66)",
        "tdr_vf_custom": "Custom",
        "tdr_win_hann": "Hann",
        "tdr_win_kaiser": "Kaiser",
        "tdr_win_rect": "Rectangular",
        "m_param_scrub": "Dynamic Parameter Scrub…",
        "m_tolerance": "Tolerance && Monte Carlo…",
        "m_vna_import": "Import VNA .s1p…",
        "m_alignment": "Vector Phasing / Beam Alignment…",
        "cap_alignment_wire_multi_tip": (
            "Vector phasing applies to multi-source wire arrays (≥ 2 wire sources)"
        ),
        "btn_vna_math": "VNA / Math",
        "btn_vna_math_tip": "Toggle VNA .s1p live overlay and Trace Math bar",
        "dlg_import_s1p": "Import VNA Touchstone (.s1p)",
        "tol_title": "Tolerance Sensitivity & Monte Carlo Yield",
        "tol_subtitle": (
            "One-at-a-time tornado sensitivity and seeded Monte Carlo yield "
            "analysis. Read-only — the current antenna document is never modified."
        ),
        "tol_btn_add": "+ Add",
        "tol_btn_remove": "Remove",
        "tol_btn_run": "Run Analysis",
        "tol_btn_cancel": "Cancel",
        "tol_btn_close": "Close",
        "tol_btn_refusals": "Refusals…",
        "tol_lbl_trials": "Trials",
        "tol_lbl_seed": "Seed",
        "tol_lbl_target_swr": "Target SWR",
        "tol_chk_band": "5-pt ±2% Band Envelope",
        "tol_lbl_backend": "Backend",
        "tol_col_target": "Target",
        "tol_col_item": "Element / Param",
        "tol_col_tol": "Tolerance",
        "tol_col_unit": "Mode",
        "tol_col_dist": "Distribution",
        "tol_col_on": "Enabled",
        "tol_yield_badge": "Production Yield: {yield:.1f}%",
        "tol_yield_empty": "Production Yield: —",
        "tol_tornado_title": "Sensitivity Tornado (ΔSWR)",
        "tol_mc_hist_title": "Monte Carlo SWR Distribution",
        "tol_mc_env_title": "Monte Carlo SWR Envelope (P05–P95)",
        "tol_no_params": "Enable at least one tolerance parameter and press Run.",
        "scrub_param": "Parameter",
        "scrub_min": "Min",
        "scrub_max": "Max",
        "scrub_steps": "Steps",
        "scrub_precompute": "Precompute Grid",
        "scrub_cancel": "Cancel",
        "scrub_apply": "Apply Value",
        "scrub_best": "Best SWR",
        "scrub_close_tip": "Close scrub mode",
        "scrub_refused": "Refused by model guards",
        "scrub_surface_err": "Dynamic Parameter Scrub is not supported for 3D surface documents.",
        "scrub_applied": "Applied {spec} = {val:g}",
        "scrub_cancelled": "Parametric grid computation cancelled (partial cache discarded)",
        "err_tbl_no_sel": "Select one or more editable cells or columns first.",
        "err_tbl_bad_val": "Enter a valid numeric value.",
        "about_title": "About EMFieldBench",
        "about_body": (
            "EMFieldBench {ver}\n\n"
            "Open-source antenna modeling and verification workbench.\n\n"
            "• Wire and 3D surface MoM modeling\n"
            "• Impedance, SWR, gain and 2D/3D patterns\n"
            "• Near-field analysis, currents and frequency sweeps\n"
            "• Hybrid editor, presets, matching and optimization\n"
            "• GUI + CLI / headless core · EN/RU\n"
            "License: Apache-2.0"),
    },
    "ru": {
        "menu_file": "&Файл",
        "menu_edit": "&Правка",
        "menu_view": "&Вид",
        "menu_tools": "&Сервис",
        "menu_settings": "&Настройки",
        "menu_help": "&Справка",
        "m_new": "Новый проект",
        "m_open": "Открыть проект…",
        "m_import_maa": "Импорт .maa…",
        "m_import_wires": "Импорт проводов (Excel / CSV)…",
        "m_import_cad_mesh": "Импорт 3D-сетки поверхности (.stl / .obj)…",
        "m_save": "Сохранить",
        "m_save_as": "Сохранить как…",
        "m_save_preset": "Сохранить как свой пресет…",
        "m_export": "Экспорт",
        "m_export_pdf": "PDF-отчёт…",
        "m_export_s1p": "Файл Touchstone .s1p…",
        "m_export_currents": "Токи (CSV)…",
        "m_export_farfield": "Дальнее поле (CSV)…",
        "m_export_sweep": "Развёртка (CSV)…",
        "m_export_maa": "Экспорт .maa…",
        "m_export_wires": "Экспорт проводов (Excel / CSV)…",
        "m_undo": "&Отменить",
        "m_redo": "&Повторить",
        "m_lay_split": "Разделить (Модель | Результаты)",
        "m_lay_stack": "Стопка (Модель / Результаты)",
        "m_lay_model": "Только модель",
        "m_lay_chart": "Только графики",
        "m_chart_detach": "Открепить окно графиков",
        "m_chart_fullscreen": "Графики на весь экран",
        "btn_chart_detach": "Открепить",
        "btn_chart_dock": "Закрепить",
        "btn_chart_detach_tip": "Открепить графики в отдельное окно (для второго монитора)",
        "btn_chart_dock_tip": "Вернуть графики обратно в главное окно",
        "btn_chart_fullscreen": "Весь экран",
        "btn_chart_exit_fullscreen": "Выйти",
        "btn_chart_fullscreen_tip": "Развернуть графики на весь экран (F11 / Esc)",
        "btn_chart_exit_fullscreen_tip": "Выйти из полноэкранного режима (Esc / F11)",
        "chart_win_title": "EMFieldBench — Результаты",
        "m_theme": "Тема",
        "m_theme_dark": "Тёмная",
        "m_theme_dark_gray": "Тёмно-серая",
        "m_theme_sodium_amber": "Натриевый янтарь",
        "m_theme_light": "Светлая",
        "m_theme_light_gray": "Светло-серая",
        "m_toggle_transcript": "Показывать вкладку журнала",
        "m_hf": "ВЧ-калькуляторы…",
        "m_build": "Построить антенну…",
        "m_match": "Согласующий адаптер…",
        "m_ladder": "Лестница последовательных реактивностей…",
        "m_pad": "Резистивный делитель (согласование к zref)…",
        "m_optimizer": "Оптимизировать КСВ…",
        "m_compare": "Сравнить решатели…",
        "m_verify_mesh": "Проверить сетку и достоверность…",
        "btn_compare": "Сравнить…",
        "btn_compare_tip": (
            "Сравнить PWS Exact-Kernel, GPU (Metal / CUDA), 3D Surface RWG, "
            "Galerkin v2 и внешний NEC-2 (с проверкой сетки 2×)"
        ),
        "btn_verify_mesh": "Проверить сетку",
        "btn_verify_mesh_tip": (
            "Повторный расчёт на сетке ~1.4× для проверки Δ|S11|, ΔZin, ΔGain, ΔAR, "
            "баланса мощности, области применимости и эталонов измерений"
        ),
        "lbl_trust_mesh": "Сетка / Доверие:",
        "trust_pill_trusted": "Надёжно",
        "trust_pill_caution": "Внимание ({n})",
        "trust_pill_warning": "Риск ({n})",
        "trust_mesh_unverified": "{status} · нажмите «Проверить сетку» (~1.4×)",
        "vm_title": "Достоверность расчёта, сходимость сетки и эталоны измерений",
        "vm_subtitle": (
            "Проверка сходимости дискретизации (~1.4×), аудит области применимости "
            "и запуск эталонов IEEE/NBS с доверительными интервалами."
        ),
        "vm_tab_conv": "Сходимость сетки (~1.4×)",
        "vm_tab_audit": "Аудит модели",
        "vm_tab_hw": "Эталоны измерений",
        "vm_factor_lbl": "Коэффициент сгущения:",
        "vm_run_conv": "Проверить сходимость",
        "vm_running_conv": "Выполняется расчёт базовой и сгущённой сеток…",
        "vm_conv_idle": (
            "Нажмите «Проверить сходимость» для пересчёта на ~1.4× более плотной сетке "
            "и оценки Δ|S11|, ΔZin, ΔGain, ΔAR и баланса мощности."
        ),
        "vm_col_metric": "Параметр",
        "vm_col_base": "Базовая (1×)",
        "vm_col_ref": "Сгущённая (~1.4×)",
        "vm_col_coarse": "Грубее (шаг−1)",
        "vm_col_current": "Текущая (макс.)",
        "vm_apply_refined": "Применить сетку",
        "vm_col_delta": "Разница",
        "vm_col_gate": "Статус",
        "vm_col_sev": "Уровень",
        "vm_col_cat": "Категория",
        "vm_col_finding": "Замечание",
        "vm_col_detail": "Подробности",
        "vm_audit_clean": (
            "Все проверки дискретизации, геометрии и баланса мощности пройдены."
        ),
        "vm_run_hw": "Запустить эталоны",
        "vm_running_hw": "Выполняются эталонные тесты IEEE / NBS…",
        "vm_save_plot": "Сохранить график…",
        "vm_hw_idle": (
            "Запуск 8 опубликованных эталонов IEEE/NBS/Kraus/Balanis/Mie/Rogers (+ 1 неоднородная "
            "объёмная карта для AFB-16) с допусками измерений и кросс-сверкой."
        ),
        "vm_hw_card": "Эталонная карта",
        "vm_hw_status": "Статус",
        "vm_hw_obs": "Величина",
        "vm_hw_meas": "Измерение (± допуск)",
        "vm_hw_sim": "EMFieldBench",
        "vm_hw_cross": "Кросс-решатель",
        "vm_done_in": "Проверено за",
        "vm_btn_close": "Закрыть",
        "cmp_title": "Сравнение точности решателей",
        "cmp_subtitle": (
            "Сравнение встроенных PWS (AFB-EFIE-PWS-3.0), Metal GPU "
            "(Apple Silicon), 3D поверхностного RWG (AFB-EFIE-RWG-3D-1.0), "
            "2.5D подложек и 3D PMCHWT диэлектриков, Галёркина v2 и "
            "внешнего NEC-2 (nec2c) на текущей антенне."
        ),
        "cmp_subtitle_exp": (
            "Сравнение встроенных PWS (AFB-EFIE-PWS-3.0), Metal GPU "
            "(Apple Silicon), 3D поверхностного RWG (AFB-EFIE-RWG-3D-1.0), "
            "2.5D подложек и 3D PMCHWT диэлектриков, H-матрицы ACA (PWS и 3D RWG), "
            "Галёркина v2, внешнего NEC-2 (nec2c) и экспериментального GMRES."
        ),
        "cmp_ref_card_title": "Справочный ориентир (учебник / даташит)",
        "cmp_ref_card_modified": "(изменена от пресета)",
        "cmp_ref_metrics_fmt": (
            "Zin: {zin} Ом   ·   КСВ: {swr}   ·   Усиление: {gain} дБи   ·   "
            "F/B: {fb} дБ"
        ),
        "cmp_chk_refine": "Также проверить сходимость (сетка 2×)",
        "cmp_btn_run": "Сравнить",
        "cmp_btn_running": "Расчёт…",
        "cmp_btn_use_selected": "Выбрать этот метод",
        "cmp_btn_close": "Закрыть",
        "cmp_hdr_solver": "Решатель",
        "cmp_hdr_mesh": "Сетка",
        "cmp_hdr_zin": "Zin [Ом]",
        "cmp_hdr_swr": "КСВ",
        "cmp_hdr_gain": "Усиление [дБи]",
        "cmp_hdr_fb": "F/B [дБ]",
        "cmp_hdr_dz": "ΔZ к эталону [Ом]",
        "cmp_hdr_dg": "ΔУсил. [дБ]",
        "cmp_hdr_time": "Расчёт [мс]",
        "cmp_mesh_base": "1× ({n} сег.)",
        "cmp_mesh_2x": "2× ({n} сег.)",
        "cmp_ref_tag": "Эталон",
        "cmp_status_ready": "Готово — нажмите «Сравнить» для запуска всех решателей.",
        "cmp_status_running": "Выполняется расчёт решателями…",
        "cmp_status_progress": "Расчёт {step}/{total}: {solver} ({mesh})…",
        "cmp_status_done": "Готово — эталон: {ref} · выполнено расчётов: {count}.",
        "cmp_not_installed": "Не установлен (установите в Настройках)",
        "cmp_error_prefix": "Ошибка: {err}",
        "m_open_settings": "Параметры…",
        "m_language": "Язык",
        "m_docs": "Документация…",
        "m_about": "О программе EMFieldBench",
        "hdr_solve": "▶ Расчёт",
        "hdr_new": "Новый",
        "hdr_open": "Открыть",
        "hdr_save": "Сохранить",
        "hdr_split": "Рядом",
        "hdr_stack": "Стопка",
        "hdr_model": "Модель",
        "hdr_chart": "График",
        "hdr_docs": "Справка",
        "hdr_settings": "Настройки",
        "hdr_preset_tip": "Выбрать пресет антенны (сбрасывает к параметрам пресета)",
        "hdr_preset_save_tip": "Сохранить текущую антенну как свой пресет",
        "hdr_preset_del_tip": "Выберите свой пресет для удаления (встроенные защищены)",
        "hdr_preset_del_tip_user": "Удалить пользовательский пресет «{title}»",
        "hdr_preset_del_tip_builtin": "Встроенные пресеты защищены и не могут быть удалены",
        "banner_badge_ready": "ГОТОВО",
        "banner_badge_synced": "АКТУАЛЬНО",
        "banner_badge_pending": "ИЗМЕНЕНО",
        "banner_badge_solving": "РАСЧЁТ",
        "banner_badge_error": "ОШИБКА",
        "banner_ready": "Готово — откройте проект или загрузите пресет",
        "banner_synced": "Синхронизировано — результаты соответствуют модели",
        "banner_synced_all": ("Синхронизировано — расчёт, 2D/3D ДН, Смит и "
                              "развёртка актуальны"),
        "banner_pending": ("Не синхронизировано — модель изменена, нажмите "
                           "«Расчёт» (Ctrl+Return) для перерасчёта"),
        "banner_solving": "Вычисление — выполняется контрольный расчёт MoM…",
        "banner_stopping": "Остановка расчёта…",
        "banner_stopped": ("Расчёт остановлен — нажмите «Расчёт» "
                           "(Ctrl+Return) для повтора"),
        "btn_stop_calc": "Стоп",
        "btn_stopping_calc": "Остановка…",
        "btn_stop_calc_tip": "Остановить текущий расчёт",
        "prog_solving": "Расчёт токов MoM…",
        "prog_pattern_2d": "Расчёт 2D-среза ДН…",
        "prog_pattern_3d": "Расчёт 3D ДН ({step:g}°)…",
        "prog_currents": "Расчёт токов в проводах…",
        "prog_sweep": "Частотная развёртка…",
        "banner_error": "Отказ или ошибка — подробности во вкладке «Журнал»",
        "status_solving": "расчёт…",
        "pill_empty": "Проект не открыт",
        "tab_geometry": "Геометрия",
        "tab_elements": "Элементы",
        "tab_ground": "Земля",
        "tab_solve": "Расчёт",
        "tab_pattern": "ДН",
        "tab_view3d": "3D-вид",
        "tab_smith": "Смит",
        "tab_sweep_chart": "График КСВ",
        "tab_log": "Журнал",
        "tab_presets": "Пресеты",
        "tab_history": "История",
        "m_limits": "Маски допусков…",
        "btn_limits": "Допуски…",
        "btn_limits_tip": "Редактор масок допусков Годен/Брак (КСВ, усиление, F/B, R, X)",
        "hist_branch_lbl": "Ветка:",
        "hist_detached": "ОТСОЕДИНЕНА",
        "hist_msg_placeholder": "Комментарий к ревизии (напр. укоротить директор на 2 см)…",
        "hist_btn_commit": "Коммит",
        "hist_btn_branch": "+ Ветка",
        "hist_btn_preset_branch": "+ Пресет в ветку…",
        "hist_btn_preset_branch_tip": (
            "Создать новую ветку в проекте на основе выбранного пресета"
        ),
        "hist_preset_dlg_title": "Новая ветка из пресета",
        "hist_preset_dlg_preset": "Пресет:",
        "hist_preset_dlg_branch": "Имя ветки:",
        "hist_preset_btn_apply": "Применить в новую ветку",
        "hist_preset_btn_replace": "Заменить проект",
        "hist_btn_unpin": "Снять сравнение",
        "hist_dirty_vs": "● Есть несохранённые изменения отн. {rev}",
        "hist_clean_at": "✓ Совпадает с {rev}",
        "hist_no_commits": "Коммитов пока нет",
        "hist_no_solve": "нет расчёта",
        "hist_col_rev": "Ревизия / Ветка",
        "hist_col_msg": "Сообщение",
        "hist_col_metrics": "Метрики",
        "hist_col_time": "Время",
        "hist_act_checkout": "Переключиться (Checkout)",
        "hist_act_branch_here": "Создать ветку отсюда…",
        "hist_act_pin": "Закрепить для сравнения",
        "hist_act_unpin": "Снять наложение сравнения",
        "hist_diff_empty": "Выберите ревизию, чтобы увидеть отличия.",
        "hist_diff_vs_active": "Отличия: {sel} → Текущая модель",
        "hist_diff_vs_head": "Отличия: {sel} → HEAD ({head})",
        "hist_diff_none": "Структурных и метрических отличий нет.",
        "hist_dlg_branch_title": "Создать новую ветку",
        "hist_dlg_branch_prompt": "Имя новой ветки (от {base}):",
        "hist_pinned_badge": "Наложение сравнения: {rev}",
        "hist_solve_to_preview": "Выполните расчёт для предпросмотра",
        "lim_title": "Маски допусков спецификации (setup.limits)",
        "lim_note": (
            "Пороговые линии Годен/Брак на графике развёртки (КСВ, усиление, F/B, R, X). "
            "На диаграмме Смита маски не заштриховываются (допуски R/X отображаются на развёртке)."
        ),
        "lim_col_id": "ID правила",
        "lim_col_metric": "Метрика",
        "lim_col_op": "Условие",
        "lim_col_thresh": "Порог",
        "lim_col_fmin": "Мин [МГц]",
        "lim_col_fmax": "Макс [МГц]",
        "lim_btn_add": "+ Добавить правило",
        "lim_btn_remove": "Удалить",
        "lim_btn_apply": "Применить допуски",
        "lim_btn_cancel": "Отмена",
        "lim_pill_none": "Допуски: —",
        "lim_pill_pass": "ГОДЕН ({margin})",
        "lim_pill_fail": "БРАК (нарушено: {n})",
        "lim_metric_swr": "КСВ",
        "lim_metric_gain_dbi": "Усиление [дБи]",
        "lim_metric_fb_db": "F/B [дБ]",
        "lim_metric_r_ohm": "R [Ом]",
        "lim_metric_x_ohm": "X [Ом]",
        # AFB-03: Фидер / балун + 3D анимация фазы + горячие точки
        "fl_plane_lbl": "Сечение:",
        "fl_plane_antenna": "Зажимы антенны",
        "fl_plane_shack": "Вход трансивера",
        "fl_balun": "Балун:",
        "fl_cable": "Кабель:",
        "fl_length": "Длина:",
        "fl_badge_antenna": "Сечение: зажимы антенны",
        "fl_badge_shack_idle": "Сечение: вход трансивера",
        "fl_badge_shack": (
            "Вход трансивера · Потери: {loss:.2f} дБ · К антенне: {pwr:.1f}%"
        ),
        "v3d_scalar_lbl": "Величина",
        "v3d_scalar_current": "Ток |I|",
        "v3d_scalar_charge": "Заряд |Q|",
        "v3d_hotspots": "Горячие точки",
        "v3d_hotspots_tip": (
            "Показать выноски максимумов тока (|I|) и заряда (|q|) на проводах"
        ),
        "v3d_anim_play": "▶ Анимация",
        "v3d_anim_stop": "■ Стоп",
        "v3d_anim_tip": (
            "Анимация мгновенного тока Re(I·e^{jφ}) из кеша расчёта (без пересчёта)"
        ),
        "v3d_anim_surface_tip": (
            "Анимация фазы и горячие точки заряда доступны только для проволочных моделей"
        ),
        "v3d_chk_sources_surface_tip": (
            "Маркеры проволочных источников и нагрузок применимы только к проволочным моделям"
        ),
        "v3d_phase_lbl": "Фаза φ:",
        # AFB-05: Многопортовая матрица S и MIMO
        "tab_multiport": "Порты / MIMO",
        "mp_compute": "Рассчитать S-параметры / MIMO",
        "mp_export_snp": "Экспорт .sNp…",
        "mp_include_sweep": "С развёрткой",
        "mp_btn_from_sources": "Из модели",
        "mp_btn_uniform": "Равномерно",
        "mp_btn_port1": "Только P1",
        "mp_btn_fit": "Вписать",
        "mp_btn_clear_pins": "Сбросить метки",
        "mp_s_matrix": "Матрица S-параметров",
        "mp_mimo_matrix": "MIMO ECC / выигрыш разнесения",
        "mp_weights": "Веса возбуждения (без пересчёта)",
        "mp_active_title": "Активный импеданс и КСВ портов",
        "mp_sweep_title": "Частотная развёртка S-параметров",
        "mp_col_port": "Порт",
        "mp_col_weight": "Вес",
        "mp_col_active_z": "Активный Z [Ом]",
        "mp_col_active_swr": "Активный КСВ",
        "mp_no_sweep": "Выполните развёртку для построения S11 / S21 по частоте",
        "mp_refusal_default": "Многопортовый анализ требует не менее двух источников.",
        "mp_refusal_surface": (
            "Многопортовый анализ требует не менее двух встроенных RWG-портов "
            "(у этой 3D-поверхности 1 порт)."
        ),
        "cap_elements_surface_tip": (
            "Проволочные источники и нагрузки относятся только к проволочным "
            "моделям — эта 3D-поверхность использует встроенные RWG-порты"
        ),
        "cap_wire_only_tip": (
            "Доступно только для проволочных моделей (неприменимо к сплошным 3D-поверхностям)"
        ),
        "cap_sweep_required_tip": (
            "Сначала выполните частотную развёртку для активации экспорта"
        ),
        "smith_surface_hint": (
            "3D-поверхность — наводите/закрепляйте точки или сдвигайте плоскость "
            "кабелем (проволочное согласование отключено)"
        ),
        "panel_left": "МОДЕЛЬ И РАСЧЁТ",
        "panel_right": "РЕЗУЛЬТАТЫ",
        "panel_help": "КОНТЕКСТНАЯ СПРАВКА",
        "panel_copilot": "ИИ-ПОМОЩНИК",
        "hdr_left_sidebar_tip": "Показать / скрыть левую боковую панель",
        "left_btn_hide_tip": "Скрыть левую боковую панель",
        "panel_history": "ИСТОРИЯ",
        "m_view_context_help": "Панель контекстной справки",
        "m_view_history_panel": "Панель дерева ревизий",
        "hdr_context_help_tip": "Показать / скрыть панель контекстной справки (Shift+F1)",
        "hdr_history_tip": "Показать / скрыть левую панель дерева ревизий (Ctrl+Shift+H)",
        "ctx_btn_hide_tip": "Скрыть контекстную справку (Shift+F1)",
        "hist_btn_hide_tip": "Скрыть панель дерева ревизий (Ctrl+Shift+H)",
        "ctx_btn_open_docs": "Открыть в документации →",
        "ctx_quick_topics": "БЫСТРЫЕ ТЕМЫ",
        "log_cli_lbl": "Команда CLI:",
        "log_cli_placeholder": "Эквивалентная команда CLI emfieldbench",
        "log_btn_copy_cli": "Копировать CLI",
        "log_btn_copy": "Копировать журнал",
        "log_btn_save": "Сохранить журнал…",
        "log_btn_clear": "Очистить",
        "log_entries": "{n} записей",
        "log_save_title": "Сохранить журнал",
        "pre_note": ("Выберите встроенный или свой пресет на верхней панели "
                     "для сброса к его параметрам, либо используйте + / − для "
                     "добавления и удаления пользовательских пресетов. Правки "
                     "отслеживаются как новый несохранённый проект (Файл ▸ Сохранить)."),
        "pre_copy_desc": "Копировать описание",
        "pre_btn_new_branch": "В новую ветку…",
        "pre_btn_new_branch_tip": (
            "Сохранить текущий проект, путь к файлу и ветки; применить пресет на новой ветке"
        ),
        "pre_new_branch_title": "Пресет в новую ветку",
        "pre_new_branch_label": (
            "Создать новую ветку в текущем проекте и загрузить пресет «{preset}»:\n"
            "Имя ветки:"
        ),
        "preset_btn_new_branch": "В новую ветку (сохранить проект)",
        "toast_preset_branched": "Пресет «{preset}» применён в ветке «{branch}»",
        "pre_empty_desc": ("Пресет не выбран — выберите пресет на верхней панели "
                           "или нажмите +, чтобы сохранить текущую антенну как "
                           "пользовательский пресет."),
        "pre_save_title": "Сохранить свой пресет",
        "pre_save_label": "Имя пресета:",
        "pre_del_title": "Удалить свой пресет",
        "pre_del_confirm": "Удалить пользовательский пресет «{title}»?",
        "pre_del_info": ("Встроенные пресеты EMFieldBench всегда сохраняются. "
                         "Будет удалён только ваш пользовательский пресет."),
        "pre_del_protected": ("Сначала выберите пользовательский пресет. "
                              "Встроенные пресеты защищены и не могут быть "
                              "удалены."),
        "btn_remove_preset": "Удалить",
        "proj_untitled": "Безымянный проект",
        "proj_unsaved": "не сохранён",
        "close_unsaved_title": "Несохранённые изменения проекта",
        "close_unsaved_text": "Сохранить изменения в проекте «{name}» перед закрытием?",
        "close_unsaved_info": ("В рабочем проекте есть несохранённые изменения. "
                               "Без сохранения они будут потеряны."),
        "preset_unsaved_title": "Несохранённые изменения проекта",
        "preset_unsaved_text": (
            "Сохранить изменения в проекте «{name}» перед загрузкой "
            "пресета «{preset}»?"
        ),
        "preset_unsaved_info": (
            "Загрузка нового пресета перезапишет текущий проект и результаты "
            "расчёта. Без сохранения несохранённые изменения будут потеряны."
        ),
        "pre_custom": "Свой / Вручную",
        "geometry_note": (
            "геометрия (единицы проекта) — кликните ячейку для правки "
            "(автоприменение) или дважды кликните строку для модального "
            "редактора; валидаторы проверяют модель (ошибка -> отказ и откат)"),
        "btn_add_wire": "Добавить провод",
        "btn_add_element": "Добавить элемент…",
        "btn_del_wire": "Удалить провод",
        "btn_tbl_apply": "Применить",
        "btn_tbl_import": "Импорт…",
        "btn_tbl_export": "Экспорт…",
        "chk_tbl_prop": "Пропорц.",
        "tip_tbl_prop": (
            "Масштабировать выбранные провода целиком пропорционально "
            "(X, Y, Z и Ø при выборе) вместо отдельных ячеек"),
        "lbl_tbl_sel_none": "Выберите ячейки",
        "lbl_tbl_sel_count": "{cells} ячеек · {rows} проводов",
        "lbl_tbl_cell_one": "ячейка",
        "lbl_tbl_cell_few": "ячейки",
        "lbl_tbl_cell_many": "ячеек",
        "lbl_tbl_wire_one": "провод",
        "lbl_tbl_wire_few": "провода",
        "lbl_tbl_wire_many": "проводов",
        "tip_tbl_sel": (
            "Выбранные редактируемые ячейки и провода. Выделите ячейки или "
            "столбцы в таблице для пакетной правки."),
        "tip_tbl_op": (
            "Пакетная операция: % (масштаб в %), × (умножить), + (прибавить), "
            "= (задать значение)"),
        "tip_tbl_op_pct": (
            "Масштаб в процентах (напр. 90 уменьшит на 10%, 110 увеличит на 10%)"),
        "tip_tbl_op_mul": (
            "Умножить выбранные значения (напр. 0.5 вдвое меньше, 2.0 вдвое больше)"),
        "tip_tbl_op_add": (
            "Прибавить смещение к выбранным значениям (напр. 0.5 или -0.2)"),
        "tip_tbl_op_set": "Присвоить всем выбранным ячейкам точное значение",
        "ph_tbl_val_set": "знач.",
        "tip_tbl_apply": "Применить операцию к выбранным ячейкам (Enter)",
        "tip_tbl_import": "Импортировать провода из CSV или Excel (.xlsx)",
        "tip_tbl_export": "Экспортировать таблицу проводов в CSV или Excel (.xlsx)",
        "lbl_curve_res": "Кривая ({kind}):",
        "lbl_curve_elems": "Элем.",
        "lbl_curve_rings": "Кольца",
        "lbl_curve_steps": "Шагов",
        "lbl_curve_ribs": "Рёбер",
        "lbl_curve_meridians": "Мерид.",
        "lbl_curve_sides": "Сторон",
        "lbl_curve_wires": "Пров.",
        "lbl_curve_wing": "Крыло",
        "lbl_curve_arc": "Дуга",
        "lbl_curve_radials": "Противовесы",
        "lbl_curve_pairs": "Пар",
        "lbl_curve_bays": "Секций",
        "lbl_curve_cross": "Попереч.",
        "lbl_curve_lobes": "Лепест.",
        "lbl_curve_net": "Сетка рефл.:",
        "lbl_curve_seg": "Сег/пр.",
        "lbl_curve_total": "{w} пр. · {s} сег.",
        "tip_curve_res": (
            "Динамически перестроить разбиение параметрической кривой антенны"),
        "btn_undo": "Отменить",
        "btn_redo": "Повторить",
        "geom_summary_empty": "Антенна не загружена — выберите пресет",
        "lbl_dx": "dx", "lbl_dy": "dy", "lbl_dz": "dz",
        "lbl_rx": "rx [град]", "lbl_ry": "ry [град]", "lbl_rz": "rz [град]",
        "lbl_ground": "Земля",
        "lbl_ground_tip": (
            "Модель земли (свободное пространство / идеальная PEC / "
            "реальная Френель)"
        ),
        "gnd_free": "Свободное пространство",
        "gnd_perfect": "Идеальная (PEC)",
        "gnd_real": "Реальная (Френель)",
        "gnd_tip_free": (
            "Эталонный режим без отражений от земли. Показывает собственную "
            "диаграмму направленности, усиление и резонанс антенны "
            "(рекомендуется для УКВ/СВЧ, спутниковых антенн и первичной настройки)."
        ),
        "gnd_tip_real": (
            "Учитывает отражения и потери в почве на высоте h над плоской "
            "землёй (рекомендуется для КВ проволочных антенн, вертикалов с "
            "поднятыми противовесами и оценки углов излучения)."
        ),
        "gnd_tip_perfect": (
            "Идеальная бесконечная металлическая плоскость без потерь. "
            "Подходит для несимметричных штырей при h = 0 без противовесов "
            "и теоретической оценки максимального усиления."
        ),
        "gnd_hint_free": (
            "Собственные параметры антенны без отражений от земли — "
            "оптимально для УКВ/СВЧ и настройки."
        ),
        "gnd_hint_real": (
            "Отражения и потери в почве на высоте h — "
            "оптимально для КВ и анализа углов излучения."
        ),
        "gnd_hint_perfect": (
            "Идеальная металлическая плоскость без потерь — "
            "для штырей на z = 0 и идеальных зеркальных расчётов."
        ),
        "gnd_short_free": "Своб.",
        "gnd_short_perfect": "Идеал.",
        "gnd_short_real": "Реал.",
        "lbl_gnd_z": "h",
        "unit_m": "м",
        "unit_lambda": "λ",
        "lbl_gnd_eps": "εr",
        "lbl_gnd_eps_tip": "Относительная диэлектрическая проницаемость εr",
        "lbl_gnd_sigma": "σ",
        "lbl_gnd_sigma_tip": "Проводимость земли σ [мСм/м]",
        "lbl_gnd_soil": "Почва",
        "lbl_gnd_sigma_unit": "мСм/м",
        "gnd_soil_average": "Средняя почва (εr 13, σ 5)",
        "gnd_soil_sea": "Морская вода / Океан (εr 80, σ 5000)",
        "gnd_soil_fresh_water": "Пресная вода / Озеро (εr 80, σ 10)",
        "gnd_soil_farmland": "Пашня / Очень хорошая (εr 20, σ 30.3)",
        "gnd_soil_forest": "Лес / Лесистая почва (εr 12, σ 2)",
        "gnd_soil_suburban": "Пригород / Посёлок (εr 5, σ 2)",
        "gnd_soil_city": "Город / Бетон (εr 5, σ 1)",
        "gnd_soil_rocky": "Скалы / Горы (εr 13, σ 1)",
        "gnd_soil_desert": "Пустыня / Сухой песок (εr 3, σ 0.1)",
        "gnd_soil_ice": "Лёд / Снег (εr 3, σ 0.03)",
        "gnd_soil_custom": "Своя (εr, σ)",
        "gnd_soil_hint_average": (
            "Средняя земля по ITU-R P.527 — типовое отражение и потери на КВ."
        ),
        "gnd_soil_hint_sea": (
            "Морская вода по ITU-R P.527 — почти идеальное отражение и низкий угол DX."
        ),
        "gnd_soil_hint_fresh_water": (
            "Пресная вода — высокая проницаемость εr при умеренной проводимости."
        ),
        "gnd_soil_hint_farmland": (
            "Влажная пашня — очень хорошая проводимость и малые потери отражения."
        ),
        "gnd_soil_hint_forest": (
            "Лесистая почва — умеренные потери земли "
            "(модель плоской почвы, без крон деревьев)."
        ),
        "gnd_soil_hint_suburban": (
            "Пригород / посёлок — плотный сухой грунт "
            "(электрическая модель плоской земли)."
        ),
        "gnd_soil_hint_city": (
            "Городской бетон/асфальт — высокие потери "
            "(плоская модель без 3D-застройки)."
        ),
        "gnd_soil_hint_rocky": (
            "Скалистая / горная порода — низкая проводимость при средней εr."
        ),
        "gnd_soil_hint_desert": (
            "Пустыня / сухой песок — очень низкая σ и сильные потери под малыми углами."
        ),
        "gnd_soil_hint_ice": (
            "Лёд / сухой снег — минимальные εr и σ, высокие потери в земле."
        ),
        "gnd_soil_hint_custom": (
            "Пользовательские параметры реальной земли (εr, σ [мСм/м]) "
            "по Френелю / Зоммерфельду."
        ),
        "gnd_sec_env": "Земля и тип почвы (ITU-R P.527)",
        "gnd_sec_transform": "3D-позиция и поворот",
        "tr_sec_move": "Сдвиг",
        "tr_sec_rotate": "Поворот",
        "tr_lbl_step": "Шаг",
        "tr_axis_x": "X [м]",
        "tr_axis_y": "Y [м]",
        "tr_axis_z": "Z [м]",
        "tr_axis_rx": "Крен (X) [°]",
        "tr_axis_ry": "Тангаж (Y) [°]",
        "tr_axis_rz": "Азимут (Z) [°]",
        "tr_axis_rx_tip": "Наклон / крен вокруг оси X",
        "tr_axis_ry_tip": "Тангаж / наклон вокруг оси Y",
        "tr_axis_rz_tip": "Поворот по азимуту вокруг вертикальной оси Z",
        "tr_btn_center_xy": "Центр XY",
        "tr_btn_center_xy_tip": (
            "Отцентрировать антенну по X = 0, Y = 0 (высота Z сохраняется)"
        ),
        "tr_btn_center_xy_surface_tip": (
            "Сплошные 3D-поверхности центрируются параметрической геометрией"
        ),
        "tr_btn_center_z": "Центр Z",
        "tr_btn_center_z_tip": (
            "Отцентрировать по вертикали Z = 0 (только в свободном пространстве)"
        ),
        "tr_btn_center_z_ground_tip": (
            "Над землёй высота задаётся полем h выше"
        ),
        "tr_btn_center_z_surface_tip": (
            "Высота 3D-поверхности задаётся параметром h над землёй выше"
        ),
        "tr_btn_yaw_m90": "⟲ −90°",
        "tr_btn_yaw_p90": "⟳ +90°",
        "tr_btn_flip_180": "Разворот 180°",
        "tr_btn_yaw_m90_tip": "Повернуть на −90° вокруг оси Z (азимут)",
        "tr_btn_yaw_p90_tip": "Повернуть на +90° вокруг оси Z (азимут)",
        "tr_btn_flip_180_tip": "Развернуть антенну на 180° вокруг оси Z",
        "tr_center_readout": "Центр: ({x:+.2f}, {y:+.2f}, {z:+.2f}) м",
        "gnd_transform_note": (
            "Нажмите − / + для шага или введите точное значение и Enter "
            "(Отмена вернёт назад)."
        ),
        "gnd_transform_surface_note": (
            "Положение 3D-поверхности задаётся высотой h и ориентацией выше."
        ),
        "lbl_wire_mat": "Провод",
        "lbl_conductor_mat": "Проводник",
        "lbl_wire_mat_tip": (
            "Материал проводника для учёта ВЧ скин-эффекта (бесселев "
            "импеданс в PWS/Галёркине/NEC-2 и поверхностный Zs в 3D RWG)"
        ),
        "mat_pec": "Без потерь (PEC)",
        "mat_copper": "Медь (5.8×10⁷ См/м)",
        "mat_aluminum": "Алюминий (3.5×10⁷ См/м)",
        "mat_brass": "Латунь (1.5×10⁷ См/м)",
        "mat_steel": "Нерж. сталь (1.4×10⁶ См/м)",
        "mat_custom": "Своя ({sigma:.2e} См/м)",
        "s3d_lbl_template": "3D-поверхность",
        "s3d_tpl_patch_ground": "Воздушный микрополосковый патч (конечная 3D-земля)",
        "s3d_tpl_bowtie": "Сплошная плоская бабочка (Bowtie)",
        "s3d_tpl_strip_dipole": "Сплошной ленточный диполь",
        "s3d_tpl_corner_reflector": "Сплошной уголковый отражатель 90°",
        "s3d_tpl_parabolic_dish": "Сплошное 3D параболическое зеркало",
        "s3d_tpl_hex_patch_aesa": "Гексагональная патч-АФАР / многолучевая DRA",
        "s3d_tpl_imported_mesh": "Импортированная 3D-сетка CAD",
        "s3d_tpl_stacked_patch_array": "Двухслойная широкополосная патч-решётка",
        "s3d_tpl_sotm_phased_array": "Ka-диапазонная ФАР SOTM (спад Тейлора)",
        "s3d_tpl_isoflux_ttc": "Космическая изофлюксная антенна TT&C",
        "s3d_tpl_cubesat_turnstile": "Корпус CubeSat 3U/6U + турникетные ленты",
        "s3d_tpl_offset_reflector_horn": "Офсетное зеркало + 3D рупорный облучатель",
        "s3d_tpl_gnss_choke_patch": "Навигационный патч GNSS с дроссельными кольцами",
        "s3d_tpl_vivaldi_tsa": "Решётка щелевых антенн Вивальди (TSA)",
        "s3d_tpl_patch_eshaped": "Широкополосный E-образный патч со щелями",
        "s3d_tpl_patch_truncated_cp": "Патч круговой поляризации со срезанными углами",
        "s3d_tpl_patch_seq_rot_array": "Патч-решётка 2×2 с последовательным поворотом",
        "s3d_tpl_radar_series_patch": "Последовательно питаемая патч-решётка (радар)",
        "s3d_tpl_conformal_cyl_patch": "Конформная цилиндрическая патч-решётка",
        "s3d_tpl_vivaldi_eggcrate": "Двухполяризационная решётка Вивальди (Egg-Crate)",
        "s3d_tpl_adaptive_null_array": "Адаптивная патч-решётка с формированием нуля (LCMV)",
        "s3d_tpl_patch_corp_array": "Патч-решётка с корпоративным питанием (H-дерево)",
        "s3d_tpl_corporate_power_divider": "Микрополосковый корпоративный делитель (1×2 / 1×4)",
        "s3d_tpl_patch_inset_substrate": "Микрополосковый патч с врезкой на подложке (2.5D MoM)",
        "s3d_tpl_patch_stacked_substrate": "Двухплатный стековый паразитный патч (2.5D MoM)",
        "s3d_tpl_dielectric_dra": "Цилиндрическая диэлектрическая антенна DRA (PMCHWT 3D)",
        "s3d_sub_lbl": "Подложка",
        "s3d_sub_eps": "εr",
        "s3d_sub_tand": "tan δ",
        "s3d_sub_std_h": "Станд. h [мм]",
        "s3d_sub_max_f": "≤ {f:g} ГГц",
        "s3d_sub_layers": "Стек слоёв",
        "s3d_sub_layer_h": "h [мм]",
        "s3d_sub_add_layer": "+ Слой",
        "s3d_sub_del_layer": "−",
        "s3d_sub_add_tip": (
            "Добавить верхний слой диэлектрика (обтекатель, пенопластовый спейсер или вторую плату)"
        ),
        "s3d_sub_del_tip": "Удалить выбранный слой диэлектрика",
        "s3d_sub_custom": "Свой диэлектрик…",
        "s3d_sub_tip": (
            "Выберите воздух (только PEC) или диэлектрическую подложку / "
            "керамику для полноволнового расчёта MoM AFB-15."
        ),
        "s3d_btn_defaults": "Сбросить по λ",
        "s3d_grp_params": "Параметры 3D-поверхности",
        "s3d_note_surface": (
            "Сплошная металлическая 3D-поверхность решается напрямую методом "
            "3D RWG MoM. Измените размеры и нажмите «Расчёт» для обновления "
            "результатов."
        ),
        "el_note_surface": (
            "Сплошные металлические 3D-поверхности имеют встроенный RWG-порт "
            "питания в сетке. Источники и нагрузки применяются к проводам."
        ),
        "s3d_p_patch_l": "Длина патча L [мм]",
        "s3d_p_patch_w": "Ширина патча W [мм]",
        "s3d_p_height": "Высота над землёй h [мм]",
        "s3d_p_sub_h": "Толщина подложки h [мм]",
        "s3d_p_ground_l": "Земля L [мм]",
        "s3d_p_ground_w": "Земля W [мм]",
        "s3d_p_feed_off": "Смещение питания [×L]",
        "s3d_p_arm_len": "Длина плеча [мм]",
        "s3d_p_flare": "Угол раскрыва [°]",
        "s3d_p_neck_w": "Шейка питания [мм]",
        "s3d_p_length": "Длина ленты [мм]",
        "s3d_p_width": "Ширина ленты [мм]",
        "s3d_p_spacing": "Вынос диполя [мм]",
        "s3d_p_wall_len": "Глубина стенки [мм]",
        "s3d_p_wall_h": "Высота стенки [мм]",
        "s3d_p_angle": "Угол раскрыва [°]",
        "s3d_p_diameter": "Диаметр зеркала [мм]",
        "s3d_p_focal": "Фокусное расст. f [мм]",
        "s3d_p_nx_patch": "Секций сетки по X",
        "s3d_p_ny_patch": "Секций сетки по Y",
        "s3d_p_n_radial": "Секций вдоль плеча",
        "s3d_p_n_across": "Полос по ширине",
        "s3d_p_n_along": "Секций по длине",
        "s3d_p_n_wall_r": "Секций глубины стенки",
        "s3d_p_n_wall_z": "Полос высоты стенки",
        "s3d_p_n_rings": "Радиальных колец",
        "s3d_p_n_az": "Секторов по азимуту",
        "s3d_p_hex_rings": "Колец сетки (1..12)",
        "s3d_p_lattice_mode": "Решётка АФАР",
        "s3d_lat_hex": "Гексагональная (треугольная)",
        "s3d_lat_rect": "Прямоугольная",
        "s3d_lat_circ": "Концентрические кольца",
        "s3d_p_element_mode": "Тип излучателя",
        "s3d_el_dual": "Патч с двойным питанием CP",
        "s3d_el_trunc": "Патч со срезанными углами CP",
        "s3d_el_stacked": "Двухслойный (stacked) патч",
        "s3d_p_taper_mode": "Амплитудное распределение",
        "s3d_tap_uniform": "Равномерное",
        "s3d_tap_taylor": "Круговое Тейлора",
        "s3d_tap_cheb": "Дольфа–Чебышёва",
        "s3d_tap_cosine": "Косинус на пьедестале",
        "s3d_p_port_mode": "Режим портов",
        "s3d_pm_single": "Суперпозиция (1 порт)",
        "s3d_pm_multi": "Многопортовый (по элементам)",
        "s3d_aesa_multiport_btn": "Открыть элементы в Многопортовом / MIMO",
        "s3d_aesa_footprint": "{n_el} эл. · ~{edges:,} рёбер RWG · ~{ram:.1f} МБ FP64",
        "s3d_aesa_grating_warn": (
            "⚠ Превышен порог дифракционных лепестков "
            "(шаг {pitch:.2f} мм > {limit:.2f} мм при θ={scan:g}°)"
        ),
        "s3d_imp_format": "Исходный формат CAD",
        "s3d_imp_unit": "Масштаб единиц",
        "s3d_imp_mesh": "Сетка RWG",
        "s3d_imp_feeds": "Точки питания",
        "s3d_imp_reimport": "Переимпортировать / сменить питание…",
        "s3d_p_pitch": "Шаг элементов [мм]",
        "s3d_p_patch_size": "Размер патча [мм]",
        "s3d_p_steer_th": "Сканирование θ [°]",
        "s3d_p_steer_ph": "Азимут скана φ [°]",
        "s3d_p_beam_sep": "Разнос лучей [°]",
        "s3d_p_pol_sense": "Поляриз. (+1 RHCP / -1 LHCP)",
        "s3d_p_taper_db": "Спад к краю [дБ]",
        "s3d_p_chassis_d": "Юбка корпуса [мм]",
        "s3d_p_mesh_sub": "Сетка патча",
        "s3d_p_nx_el": "Элементов по X",
        "s3d_p_ny_el": "Элементов по Y",
        "s3d_p_lower_l": "Нижний патч L1 [мм]",
        "s3d_p_upper_l": "Верхний патч L2 [мм]",
        "s3d_p_h_lower": "Высота h1 [мм]",
        "s3d_p_h_upper": "Высота h2 [мм]",
        "s3d_p_taylor_sll": "УБЛ Тейлора [дБ]",
        "s3d_p_gnd_diam": "Диаметр экрана [мм]",
        "s3d_p_rim_h": "Высота бортика [мм]",
        "s3d_p_ring_r": "Радиус кольца [мм]",
        "s3d_p_nadir_w": "Вес надирного заполн.",
        "s3d_p_bus_w": "Ширина корпуса [мм]",
        "s3d_p_bus_d": "Глубина корпуса [мм]",
        "s3d_p_bus_h": "Длина корпуса [мм]",
        "s3d_p_rod_len": "Длина ленты [мм]",
        "s3d_p_rod_w": "Ширина ленты [мм]",
        "s3d_p_cant_deg": "Угол раскрытия [°]",
        "s3d_p_n_rod": "Секций на ленте",
        "s3d_p_n_body": "Секций корпуса по Z",
        "s3d_p_offset_z": "Вынос зеркала Z [мм]",
        "s3d_p_horn_ap": "Раскрыв рупора [мм]",
        "s3d_p_horn_len": "Длина рупора [мм]",
        "s3d_p_n_chokes": "Дроссельных колец",
        "s3d_p_choke_h": "Высота колец [мм]",
        "s3d_p_n_patch": "Сетка патча",
        "s3d_p_n_elements": "Число элементов N",
        "s3d_p_flare_len": "Длина раскрыва [мм]",
        "s3d_p_mouth_w": "Ширина устья [мм]",
        "s3d_p_throat_w": "Щель горловины [мм]",
        "s3d_p_back_len": "Задний выступ [мм]",
        "s3d_p_exp_rate": "Показатель раскрыва R",
        "s3d_p_steer_az": "Скан по азимуту [°]",
        "s3d_p_n_axial": "Осевых секций",
        "s3d_p_n_fin": "Полос лепестка",
        "s3d_p_slot_len": "Длина щели [мм]",
        "s3d_p_slot_w": "Ширина щели [мм]",
        "s3d_p_slot_sp": "Разнос щелей [мм]",
        "s3d_p_chamfer": "Срез углов [мм]",
        "s3d_p_gnd_size": "Размер земли [мм]",
        "s3d_p_line_w": "Ширина линии [мм]",
        "s3d_p_taylor_nbar": "Порядок Тейлора n̄",
        "s3d_p_monopulse": "Моноимпульс (0 Σ / 1 Δaz / 2 Δel)",
        "s3d_p_cyl_r": "Радиус цилиндра R [мм]",
        "s3d_p_ang_pitch": "Угловой шаг Δφ [°]",
        "s3d_p_patch_arc": "Дуга патча [мм]",
        "s3d_p_phase_comp": "Компенс. кривизны (1/0)",
        "s3d_p_pol_mode": "Поляр. (0 V / 1 H / 2 ±45° / ±3 CP)",
        "s3d_p_null_th": "Угол нуля θ [°]",
        "s3d_p_null_en": "Адаптивный нуль (1/0)",
        "s3d_p_corp_layout": "Схема (0 1×2 / 1 1×4 / 2 2×2)",
        "s3d_p_n_ways": "Число выходов N (2 / 4)",
        "s3d_p_pitch_x": "Шаг по X [мм]",
        "s3d_p_pitch_y": "Шаг по Y [мм]",
        "s3d_p_qwt_len": "Длина λ/4 секции [мм]",
        "s3d_p_qwt_w": "Ширина λ/4 линии [мм]",
        "s3d_p_gnd_pad": "Запас земли [мм]",
        "s3d_p_branch_pitch": "Шаг выходов [мм]",
        "s3d_p_inset_d": "Глубина врезки [мм]",
        "s3d_p_inset_g": "Зазор врезки [мм]",
        "s3d_p_feed_l": "Длина фидера [мм]",
        "s3d_p_par_l": "Длина паразит. патча [мм]",
        "s3d_p_par_w": "Ширина паразит. патча [мм]",
        "s3d_p_spacer_h": "Спейсер между платами [мм]",
        "s3d_p_dra_r": "Радиус DRA [мм]",
        "s3d_p_dra_h": "Высота DRA [мм]",
        "s3d_p_probe_h": "Высота штыря [мм]",
        "s3d_p_probe_g": "Зазор штыря [мм]",
        "s3d_p_probe_w": "Ширина штыря [мм]",
        "s3d_p_n_z": "Слоёв по Z",
        "hdr_id": "id", "hdr_x1": "x1", "hdr_y1": "y1", "hdr_z1": "z1",
        "hdr_x2": "x2", "hdr_y2": "y2", "hdr_z2": "z2",
        "hdr_r": "r [мм]", "hdr_seg": "сег.",
        "hdr_len_m": "L [м]", "hdr_diam_mm": "Ø [мм]",
        "lbl_freq": "Частота [МГц]", "lbl_zref": "Zref [Ом]",
        "lbl_backend": "Метод",
        "backend_grp_internal": "Внутренние решатели",
        "backend_grp_experimental": "Экспериментальные решатели",
        "backend_grp_external": "Внешние решатели",
        "backend_galerkin_pws": "[CPU] PWS Exact-Kernel MoM (FP64)",
        "backend_rwg_surface": "[CPU] Full-Wave 3D Surface MoM — RWG (FP64)",
        "backend_multilayer_25d_mom": "[CPU] 2.5D MoM для многослойных подложек — MPIE-RWG (FP64)",
        "backend_pmchwt_rwg": "[CPU] 3D диэлектрический MoM — PMCHWT-RWG (FP64)",
        "backend_auto": "[CPU] Auto — Pulse v1 Policy (Experimental)",
        "backend_galerkin_dense": "[CPU] Galerkin MoM — Linear Rooftop (FP64)",
        "backend_reference_dense": "[CPU] Dense MoM — Direct LU (Experimental)",
        "backend_mixed_dense": "[CPU] Mixed-Precision MoM — FP32+FP64 (Experimental)",
        "backend_matrix_free": "[CPU] PWS Matrix-Free MoM — GMRES (Experimental)",
        "backend_hmat": "[CPU] Hierarchical MoM — H-Matrix ACA (PWS & 3D RWG)",
        "backend_gpu_metal": "[GPU] Dense MoM — Metal (MPS / Accelerate)",
        "backend_gpu_dense": "[GPU] Dense MoM — CUDA (FP64)",
        "backend_nec2c": "[CPU] NEC-2 / nec2c (External)",
        "backend_not_installed": " — не установлен",
        "backend_not_installed_tip": (
            "Установите nec2c или укажите путь к файлу в Настройках, чтобы "
            "включить этот внешний решатель"
        ),
        "backend_metal_unavailable": " — Metal недоступен",
        "backend_metal_unavailable_tip": (
            "Требуется macOS с поддержкой Apple Silicon Metal / Accelerate"
        ),
        "backend_cuda_unavailable": " — CUDA недоступна",
        "backend_cuda_unavailable_tip": (
            "Требуется видеокарта NVIDIA с CUDA и CuPy (недоступно на macOS "
            "и системах без NVIDIA CUDA)"
        ),
        "backend_wire_only": " — только провода",
        "backend_wire_only_tip": (
            "Сплошные металлические 3D-поверхности требуют решатель "
            "Full-Wave 3D Surface MoM — RWG (FP64) или GPU (Metal / CUDA)"
        ),
        "grp_results": "Результаты расчёта",
        "lbl_zin": "Zin [Ω]", "lbl_swr": "КСВ",
        "lbl_gain_fb": "Макс. усиление / F/B", "lbl_eff": "КПД η",
        "lbl_auto": "Автовыбор",
        "lbl_sw_start": "Старт [МГц]", "lbl_sw_stop": "Стоп [МГц]",
        "lbl_sw_points": "Точек", "btn_sweep": "Развёртка",
        "hdr_f": "f [МГц]", "hdr_r_ohm": "R [Ω]", "hdr_jx": "jX [Ω]",
        "hdr_absz": "|Z| [Ω]", "hdr_swr": "КСВ",
        "cut_az": "срез азимут (el = 0°)",
        "cut_el": "срез место (az = 0°)",
        "lbl_pol": "Пол.",
        "pol_total": "Сумма",
        "pol_v": "Верт. (Eθ)",
        "pol_h": "Гориз. (Eφ)",
        "pol_rhcp": "Правая (RHCP)",
        "pol_lhcp": "Левая (LHCP)",
        "pol_ar": "AR [дБ]",
        "pat_chk_overlay": "Сравнить V/H · R/L",
        "btn_pat3d": "3D-ДН",
        "btn_currents": "Токи",
        "v3d_btn_wires": "Провода",
        "v3d_btn_mesh": "Сетка",
        "v3d_lbl_style": "Сетка",
        "v3d_style_solid": "Сплошная",
        "v3d_style_net": "Сетка (Grid)",
        "v3d_style_tri": "Триангуляция",
        "v3d_style_wire": "Каркас",
        "v3d_lbl_cmap": "Палитра",
        "v3d_cmap_grp_uniform": "Равномерные",
        "v3d_cmap_grp_em": "Классика ЭМ / Радуга",
        "v3d_cmap_grp_div": "Дивергентные / Тепловые",
        "v3d_cmap_grp_bipolar": "Биполярные (− 0 +)",
        "v3d_cmap_grp_bipolar_alt": "Контрастные дивергентные",
        "v3d_lbl_floor": "Порог",
        "v3d_lbl_step": "Шаг",
        "v3d_chk_axes": "Оси и сетка",
        "v3d_chk_peaks": "Пики",
        "v3d_chk_antenna": "Антенна",
        "v3d_chk_ground": "Земля",
        "v3d_chk_focus": "Фокус",
        "v3d_chk_focus_tip": (
            "Сфокусироваться на деталях антенны и токов "
            "(без учёта далёкой земли)"
        ),
        "v3d_chk_sources": "Питание и нагрузки",
        "v3d_chk_sources_tip": (
            "Показать или скрыть метки источников питания и нагрузок на проводах"
        ),
        "v3d_chk_trans": "Прозрачн.",
        "v3d_chk_ortho": "Орто",
        "v3d_chk_ortho_tip": (
            "Ортографическая (параллельная) проекция без искажений перспективы"
        ),
        "v3d_surf_by_layer": "Цвета слоёв",
        "v3d_surf_by_layer_tip": (
            "Подсветить конструктивные слои разными цветами (излучатели, "
            "штыри питания, стенки, экран)"
        ),
        "v3d_surf_edges": "Рёбра",
        "v3d_surf_ports": "Порты",
        "v3d_surf_explode": "Разнести",
        "v3d_surf_explode_tip": (
            "Разнести 3D-слои по вертикали для осмотра внутренних штырей "
            "питания и патчей"
        ),
        "v3d_lyr_radiating": "Излучатель",
        "v3d_lyr_parasitic": "Верхний",
        "v3d_lyr_ground_plane": "Экран",
        "v3d_lyr_feed_probes": "Штыри",
        "v3d_lyr_walls": "Стенки",
        "v3d_lyr_cross_fins": "Ортог. рёбра",
        "v3d_lyr_curved_shell": "Оболочка",
        "v3d_lyr_feed_assembly": "Облучатель",
        "v3d_lyr_surface": "Поверхность",
        "v3d_nav_orbit": "Вращ.",
        "v3d_nav_pan": "Сдвиг",
        "v3d_nav_orbit_tip": (
            "Вращение камеры (ПКМ или Shift+тянуть — свободный сдвиг; "
            "Пробел — переключить)"
        ),
        "v3d_nav_pan_tip": (
            "Свободный сдвиг сцены ЛКМ (ПКМ — вращение; стрелки — сдвиг; "
            "Пробел — переключить)"
        ),
        "v3d_btn_peak": "Пик",
        "v3d_btn_peak_tip": (
            "Навести камеру и центр вращения на главный лепесток (P)"
        ),
        "v3d_lbl_orient": "Ориент.",
        "orient_parallel": "Паралл. (∥)",
        "orient_perpendicular": "Перпенд. (⊥)",
        "orient_slant45": "Наклон 45° (∠)",
        "orient_tilt90": "Наклон +90° (Y)",
        "orient_roll90": "Крен +90° (X)",
        "orient_turn90": "Поворот +90° (Z)",
        "viewport_unavailable": (
            "3D-вид недоступен (pyvista/pyvistaqt не установлены) — "
            "вкладка «ДН» в 2D работает"),
        "status_none": "проект не открыт",
        "hf_title": "ВЧ-калькуляторы (замкнутые формы, публичные формулы)",
        "hf_wl": "λ ↔ f",
        "hf_el": "электрическая длина",
        "hf_dp": "λ/2 вибратор",
        "hf_lc": "резонанс LC",
        "hf_qwt": "λ/4 трансформатор",
        "hf_coax": "Z0 коаксиала",
        "hf_len": "длина [м]",
        "hf_velocity": "укорочение",
        "hf_k": "k (0.3–0.5)",
        "hf_zin_ohm": "Zin [Ω]",
        "hf_zload": "Z_нагр [Ω]",
        "hf_l_uh": "L [мкГн]",
        "hf_c_pf": "C [пФ]",
        "hf_d_in": "d внутр. [мм]",
        "hf_D_out": "D внешн. [мм]",
        "hf_eps_r": "εr",
        "hf_compute": "Расчёт",
        "hf_result": "результат",
        "opt_title": "Оптимизатор КСВ (каждая оценка = полное "
                     "контрольное решение)",
        "opt_note_params": (
            "параметры: провод | конец | ось | мин | макс (единицы "
            "проекта); бюджет исчерпан -> отказ, никогда «урезанный» "
            "ответ"),
        "opt_btn_add_param": "Добавить параметр",
        "opt_btn_del_param": "Удалить параметр",
        "opt_lbl_evals": "макс. оценок",
        "opt_btn_run": "Оптимизировать",
        "opt_btn_apply": "Применить лучший",
        "opt_status_none": "результата нет (ничего не применяется молча)",
        "opt_running": "оптимизация… каждая оценка — полное контрольное "
                       "решение",
        "opt_status_best": "лучший (свежее проверочное решение): КСВ "
                           "{swr:.4f} за {evals} оценок; параметры: {params}",
        "opt_status_failed": "отказ: {err}",
        "opt_hdr_wire": "провод", "opt_hdr_endpoint": "конец",
        "opt_hdr_axis": "ось", "opt_hdr_lo": "мин", "opt_hdr_hi": "макс",
        "opt_hdr_eval": "оценка", "opt_hdr_params": "параметры",
        "opt_hdr_zin": "Zin [Ω]",
        "btn_edit_wire": "Редактор",
        "we_title": "Редактор — Провод {wire}",
        "we_p1x": "x1", "we_p1y": "y1", "we_p1z": "z1",
        "we_p2x": "x2", "we_p2y": "y2", "we_p2z": "z2",
        "we_grid_step": "шаг сетки (0 = выкл)",
        "we_snap": "привязка к сетке",
        "we_connect": "Присоединить к ближайшему",
        "we_split": "Разделить на N…",
        "we_split_n": "Число подпроводов:",
        "we_apply": "Применить",
        "we_cancel": "Отмена",
        "we_committed": "применено — отменяемо (Правка ▸ Отменить)",
        "we_err_fields": "отказ: числовые поля не заполнены/некорректны",
        "we_err_refused": "отказ: {reason} — ничего не применено",
        "we_err_noother": "отказ: нет другого провода для соединения",
        "we_err_split": "отказ: нужно N >= 2",
        "we_already": "уже соединено (точное совпадение XYZ)",
        "el_note": (
            "Источники задают точки питания проводов (амплитуда и фаза для "
            "фазированных решёток); нагрузки подключают катушки, конденсаторы, "
            "LC-трапы и согласующие R+jX прямо к сегментам. Клик — правка в "
            "таблице, двойной клик или «Изм.…» — поля параметров "
            "(автоприменение)."),
        "el_sec_schematic": "Схема элементов",
        "el_sec_sources": "Источники питания (амплитуда и фаза)",
        "el_sec_loads": "Сосредоточенные нагрузки (RLC · Трапы · R+jX)",
        "el_sec_surface_ports": "Встроенные 3D RWG-порты питания",
        "el_note_surface_single_port": (
            "Сплошная металлическая 3D-поверхность — 1 встроенный RWG-порт "
            "в сетке. Управляйте размерами и параметрами питания во вкладке "
            "«Геометрия»."
        ),
        "el_note_surface_ports": (
            "Сплошная металлическая 3D-поверхность — {n} встроенных RWG-портов "
            "в сетке. Управляйте сканированием, поляризацией и амплитудой во "
            "вкладке «Геометрия», а S-параметрами и весами — в «Порты / MIMO»."
        ),
        "el_hdr_port": "Порт",
        "el_hdr_edge": "Ребро RWG",
        "el_hdr_pos": "Позиция (x, y, z)",
        "el_hdr_active_zin": "Актив. Z [Ом]",
        "el_hdr_swr": "КСВ",
        "el_hdr_wire": "провод", "el_hdr_pulse": "импульс",
        "el_hdr_v": "В", "el_hdr_phase": "фаза [°]",
        "el_hdr_kind": "тип", "el_hdr_params": "параметры",
        "el_hdr_r": "R [Ом]",
        "el_hdr_x": "X [Ом]",
        "el_hdr_l": "L [мкГн]",
        "el_hdr_c": "C [пФ]",
        "el_hdr_q": "Q",
        "el_hdr_zf": "Z(f)",
        "el_btn_add_src": "Добавить источник…", "el_btn_edit_src": "Изм.…",
        "el_btn_del_src": "Удалить источник",
        "el_btn_add_load": "Добавить нагрузку…", "el_btn_edit_load": "Изм.…",
        "el_btn_del_load": "Удалить нагрузку",
        "el_q_feed": "+ Источник",
        "el_q_coil": "+ Катушка",
        "el_q_cap": "+ Конд.",
        "el_q_trap": "+ Трап",
        "el_q_rjx": "+ R+jX (нагр.)",
        "el_btn_fit": "Вписать",
        "el_btn_fit_width": "По ширине",
        "el_btn_fit_tip": "Вписать всю схему целиком",
        "el_btn_fit_width_tip": "Вписать по ширине с прокруткой вниз",
        "el_wire_filter_all": "Все провода",
        "el_wire_filter_active": "Активные",
        "el_tip_circuit": (
            "Интерактивная схема антенны: клик по элементу — правка, × — "
            "удаление, + на проводе — добавить источник или нагрузку."),
        "el_sec_tables": "Таблица источников и нагрузок",
        "smith_interactive_btn": "Интерактивный подбор цели…",
        "smith_act_resonate": "Резонанс (jX)",
        "smith_act_pad": "Делитель → Zref",
        "smith_act_ladder": "Лестница…",
        "smith_act_apply": "Применить",
        "smith_act_clear": "Сброс",
        "smith_ready_hint": ("Тяните для сдвига · клик по кривой — точка · "
                             "клик по кругу (Shift+тянуть) — цель Zin · "
                             "колесо — зум · 2× клик — сброс"),
        "smith_title": "Диаграмма Смита — Zin / Zref = {zref:g} Ом",
        "smith_none": "нет данных развёртки — выполните развёртку",
        "smith_foot": ("{n} точек, {f0:.3f}–{f1:.3f} МГц, сетка "
                       "ограничена |Γ| = 1"),
        "smith_foot_match": ("  |  кандидат X = {x:+.4g} Ом "
                             "(пунктир, золото = расчётная f)"),
        "smith_hint": ("кликните в круге, чтобы задать целевой Zin "
                       "(один последовательный элемент r + jX, "
                       "проверено решателем)"),
        "smith_btn_apply_target": "Применить элемент цели",
        "smith_applied_target": "элемент цели применён (отменяемо)",
        "smith_lbl_target": "цель:",
        "smith_lbl_verified": "проверено:",
        "smith_lbl_proposed": "предлагается:",
        "smith_unverified": ("(живое предложение — ЕЩЁ не проверено; "
                             "отпустите для проверки)"),
        "build_title": "Построить антенну (параметрически, валидно)",
        "build_lbl_template": "Шаблон",
        "build_lbl_freq": "Частота",
        "build_lbl_params": "Параметры",
        "build_btn": "Построить в проект",
        "build_note": (
            "Выберите параметрический шаблон антенны и задайте размеры "
            "в полях; по умолчанию используется измеренный резонанс 0.4745λ, "
            "отказы валидатора не изменяют текущий проект."),
        "build_done": "{tpl} построен в проект (не сохранён)",
        "match_title": "Согласующий адаптер (последовательная "
                       "реактивность)",
        "match_note": (
            "один последовательный реактивный элемент на импульсе "
            "питания; каждое число — свежий проход решателя. "
            "Г- и П-образные схемы нуждаются в пути к земле, которого "
            "нет у проволочной модели — отложено с причиной, не "
            "аппроксимируется"),
        "match_btn_run": "Рассчитать",
        "match_btn_apply": "Применить согласованную нагрузку",
        "lad_title": "Лестница: реактивности без потерь в импульсах",
        "lad_note": ("несколько последовательных jX в РАЗНЫХ импульсах — "
                     "связь по положению меняет и Re(Zin); результат "
                     "проверяется свежим решением до применения"),
        "lad_lbl_target": "целевой Zin [Ом] (напр. 50+0j):",
        "lad_lbl_positions": "позиции провод:импульс (напр. 1:B4,1:B12):",
        "lad_lbl_evals": "бюджет решателя (полная ~80 проходов):",
        "lad_btn_apply": "Применить элементы лестницы",
        "lad_applied": "элементы лестницы применены (отменяемо)",
        "pad_title": "Резистивный делитель: последовательные r+jX к zref",
        "pad_note": ("одна последовательная r+jX приводит Zin точно к "
                     "zref; последовательный делитель только ПОВЫШАЕТ "
                     "Re — рассеяние сообщается, не скрывается"),
        "pad_lbl_zref": "zref [Ом]:",
        "pad_lbl_pad": "делитель:",
        "pad_lbl_eff": "КПД:",
        "pad_lbl_loss": "делитель рассеивает",
        "pad_btn_apply": "Применить делитель",
        "pad_applied": "делитель применён (отменяемо)",
        "match_lbl_before": "до:", "match_lbl_after": "после:",
        "match_lbl_element": "элемент:",
        "match_lbl_evals": "проходов решателя:",
        "match_noop": "уже в резонансе — элемент не нужен",
        "match_applied": "согласованная нагрузка применена (отменяемо)",
        "pat_none": "нет данных",
        "pat_foot": "нормировано к {gmax:.2f} дБи, пол {floor:.0f} дБ",
        "pat_title": "усиление дБи — {cut} @ {freq:g} МГц, max {gmax:.3f} дБи",
        "dlg_open_title": "Открыть проект",
        "dlg_save_title": "Сохранить проект как",
        "dlg_import_maa": "Импорт .maa",
        "dlg_export_maa": "Экспорт .maa",
        "dlg_export_pdf": "Экспорт PDF-отчёта",
        "dlg_export_s1p": "Экспорт Touchstone .s1p",
        "dlg_export_csv": "Экспорт CSV",
        "dlg_import_wires": "Импорт проводов — Excel / CSV",
        "dlg_export_wires": "Экспорт проводов — Excel / CSV",
        "toast_copied": "Журнал скопирован в буфер обмена",
        "toast_copied_cli": "Команда CLI скопирована в буфер обмена",
        "toast_copied_desc": "Описание пресета скопировано в буфер",
        "toast_saved_log": "Журнал успешно сохранён",
        "toast_saved_project": "Проект сохранён · {name}",
        "toast_opened_project": "Проект открыт · {name}",
        "toast_preset_saved": "Пресет сохранён · {title}",
        "toast_preset_removed": "Пресет удалён · {title}",
        "toast_exported": "Экспорт успешно завершён",
        "toast_imported_wires": "Импортировано проводов: {n} из {name}",
        "ctx_copy": "Копировать (Excel TSV)",
        "ctx_paste": "Вставить (Excel / CSV)",
        "ctx_scale_pct": "Масштаб выделенного (%)…",
        "ctx_scale_mul": "Умножить выделенное (×)…",
        "ctx_scale_prop": "Пропорц. масштаб проводов (%)…",
        "ctx_add_val": "Прибавить смещение (+)…",
        "ctx_set_val": "Задать значение (=)…",
        "ctx_edit_wire": "Открыть редактор",
        "ctx_del_wires": "Удалить выбранные провода",
        "ctx_scrub_param": "Скраб этого параметра…",
        "sweep_mode_imp": "Импеданс / КСВ",
        "sweep_mode_tdr": "Профиль TDR",
        "sweep_mode_wf": "Водопад ДН",
        "tdr_mode_profile": "Профиль Z(x)",
        "tdr_mode_spec": "Вейвлет",
        "tdr_spec_note": (
            "Вейвлет Морле (ω₀=6) — добротный звон проявляется как стойкий горизонтальный гребень."
        ),
        "rew_leg_unmatched": "Активная трасса",
        "rew_leg_mask": "Маска допусков",
        "rew_leg_matched": "Согласовано / Фидер",
        "rew_leg_ref": "Эталон (ревизия)",
        "rew_leg_bands": "Диапазоны",
        "rew_leg_design": "Расчётная",
        "rew_leg_no_data": "Нет данных",
        "el_sec_load_cards": "Карточки нагрузок",
        "lc_bypass": "Обход",
        "lc_bypassed": "В обходе",
        "lc_laplace_ro": (
            "Нагрузка Лапласа (только чтение — ред. коэффициенты в редакторе)"
        ),
        "lc_empty": (
            "Нет сосредоточенных нагрузок — добавьте катушку, конденсатор, трап или R+jX выше."
        ),
        "wf_cut_lbl": "Срез",
        "wf_cut_az": "Азимут",
        "wf_cut_e": "E-пл. (0°)",
        "wf_cut_h": "H-пл. (90°)",
        "wf_metric_lbl": "Метрика",
        "wf_metric_gain": "Усил. dBi",
        "wf_metric_fb": "F/B дБ",
        "wf_step_lbl": "Шаг",
        "wf_pts_lbl": "Точек",
        "wf_btn_run": "Рассчитать водопад",
        "wf_btn_cancel": "Стоп",
        "wf_btn_export": "Экспорт",
        "wf_btn_export_csv": "Экспорт CSV…",
        "wf_btn_export_png": "Экспорт PNG…",
        "res_btn_export": "Экспорт",
        "res_exp_png": "Экспорт PNG…",
        "res_exp_pat_cut_csv": "Экспорт сечения ДН (CSV)…",
        "res_exp_farfield_csv": "Экспорт 3D ДН (CSV)…",
        "res_exp_currents_csv": "Экспорт токов (CSV)…",
        "res_exp_surf_currents_csv": "Экспорт поверхностных токов (CSV)…",
        "res_exp_wires_table": "Экспорт таблицы проводов…",
        "res_exp_mesh_stl": "Экспорт 3D-сетки (.stl)…",
        "res_exp_sweep_csv": "Экспорт развёртки (CSV)…",
        "res_exp_s1p": "Экспорт Touchstone (.s1p)…",
        "res_exp_tdr_csv": "Экспорт TDR-профиля (CSV)…",
        "res_exp_wavelet_csv": "Экспорт вейвлет-спектра (CSV)…",
        "res_exp_snp": "Экспорт Touchstone (.sNp)…",
        "res_exp_mimo_csv": "Экспорт S-матрицы / MIMO (CSV)…",
        "res_exp_sparam_png": "Экспорт графика S-парам. (PNG)…",
        "res_exp_tip_ready": "Экспорт изображения или числовых данных текущего графика",
        "res_exp_tip_nodata": "Выполните расчёт, чтобы экспортировать этот график",
        "wf_empty": (
            "Откройте «Водопад ДН» или выберите параметры для расчёта Усиление(Угол, Частота)."
        ),
        "wf_running": "Расчёт водопада ДН…",
        "wf_angle": "Угол [°]",
        "wf_freq": "Частота [МГц]",
        "wf_chk_body": "3D-тело",
        "wf_chk_body_tip": (
            "Заполнить замкнутый 3D-объём под поверхностью до плоскости "
            "порога (снято: тонкая поверхность)"
        ),
        "tdr_vf_lbl": "Кукор (Vf)",
        "tdr_win_lbl": "Окно",
        "tdr_log_z": "Лог. Z",
        "tdr_distance": "Дистанция [м]",
        "tdr_z": "Z(x) [Ом]",
        "tdr_rho": "Отражение ρ(x)",
        "tdr_vf_free": "Свободное пр-во (1.00)",
        "tdr_vf_foam": "Вспененный коакс. (0.85)",
        "tdr_vf_pe": "Сплошной ПЭ коакс. (0.66)",
        "tdr_vf_custom": "Своё значение",
        "tdr_win_hann": "Окно Ханна",
        "tdr_win_kaiser": "Окно Кайзера",
        "tdr_win_rect": "Прямоугольное",
        "m_param_scrub": "Динамический скраб параметров…",
        "m_tolerance": "Допуски и Монте-Карло…",
        "m_vna_import": "Импорт VNA .s1p…",
        "m_alignment": "Векторное фазирование / ДН…",
        "cap_alignment_wire_multi_tip": (
            "Векторное фазирование доступно для многоисточниковых "
            "проводных решёток (≥ 2 источников)"
        ),
        "btn_vna_math": "VNA / Расчёт",
        "btn_vna_math_tip": "Показать панель наложения VNA .s1p и математики трасс",
        "dlg_import_s1p": "Импорт файла VNA Touchstone (.s1p)",
        "tol_title": "Анализ допусков и выход годных (Монте-Карло)",
        "tol_subtitle": (
            "Однофакторная чувствительность (торнадо) и статистический выход "
            "годных Монте-Карло. Только чтение — модель проекта не изменяется."
        ),
        "tol_btn_add": "+ Добавить",
        "tol_btn_remove": "Удалить",
        "tol_btn_run": "Запустить",
        "tol_btn_cancel": "Отмена",
        "tol_btn_close": "Закрыть",
        "tol_btn_refusals": "Отказы…",
        "tol_lbl_trials": "Прогонов",
        "tol_lbl_seed": "Зерно",
        "tol_lbl_target_swr": "Целевой КСВ",
        "tol_chk_band": "Полоса ±2% (5 точек)",
        "tol_lbl_backend": "Решатель",
        "tol_col_target": "Параметр",
        "tol_col_item": "Элемент / поле",
        "tol_col_tol": "Допуск",
        "tol_col_unit": "Ед.",
        "tol_col_dist": "Распределение",
        "tol_col_on": "Вкл.",
        "tol_yield_badge": "Выход годных: {yield:.1f}%",
        "tol_yield_empty": "Выход годных: —",
        "tol_tornado_title": "Чувствительность (торнадо ΔКСВ)",
        "tol_mc_hist_title": "Распределение КСВ (Монте-Карло)",
        "tol_mc_env_title": "Огибающая КСВ (P05–P95)",
        "tol_no_params": "Включите хотя бы один допуск и нажмите «Запустить».",
        "scrub_param": "Параметр",
        "scrub_min": "Мин",
        "scrub_max": "Макс",
        "scrub_steps": "Шаги",
        "scrub_precompute": "Предрасчёт сетки",
        "scrub_cancel": "Отмена",
        "scrub_apply": "Применить значение",
        "scrub_best": "Лучший КСВ",
        "scrub_close_tip": "Закрыть режим скраба",
        "scrub_refused": "Отклонено проверками модели",
        "scrub_surface_err": "Динамический скраб параметров не поддерживается для 3D-поверхностей.",
        "scrub_applied": "Применено {spec} = {val:g}",
        "scrub_cancelled": "Предрасчёт сетки отменён (частичный кэш отброшен)",
        "err_tbl_no_sel": "Сначала выберите редактируемые ячейки или столбцы.",
        "err_tbl_bad_val": "Введите корректное числовое значение.",
        "about_title": "О программе EMFieldBench",
        "about_body": (
            "EMFieldBench {ver}\n\n"
            "Открытая среда моделирования и верификации антенн.\n\n"
            "• Моделирование проводов и 3D-поверхностей "
            "методом моментов\n"
            "• Импеданс, КСВ, усиление и 2D/3D-диаграммы\n"
            "• Ближнее поле, токи и частотные развёртки\n"
            "• Гибридный редактор, пресеты, согласование "
            "и оптимизация\n"
            "• GUI + CLI / автономное ядро · EN/RU\n"
            "Лицензия: Apache-2.0"),
    },
}


def has_cyrillic(s: str) -> bool:
    return any("Ѐ" <= ch <= "ӿ" for ch in s)
