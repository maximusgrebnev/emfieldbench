"""Extended 9 editor, CAD import, fine-tuning & full-workbench AI/MCP tools (headless).

Shared by both Mode 1 (internal GUI AI Copilot) and Mode 2 (external MCP
server) so external harnesses like OpenCode have full access to antenna
catalog discovery, CAD .stl/.obj import, CAD editing, limits encoding,
multi-port S-params/MIMO, tolerance Monte Carlo, TDR, NanoVNA .s1p import,
and vector alignment.
"""
from __future__ import annotations

import cmath
import contextlib
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..analysis.alignment import (
    apply_phases_to_document,
    build_alignment_basis,
    phases_from_weights,
)
from ..analysis.corporate_feed import synthesize_corporate_feed
from ..analysis.derived import reflection_coefficient
from ..analysis.limits import parse_limits
from ..analysis.multiport import (
    compute_mimo_from_doc,
    compute_s_params,
    parse_weights_string,
)
from ..analysis.sweep import sweep_frequencies
from ..analysis.tdr import compute_tdr_profile
from ..analysis.tolerance import parse_tolerance_spec, run_monte_carlo, run_sensitivity
from ..analysis.trace_math import compute_vna_delta
from ..formulation.rwg import (
    DEFAULT_MAX_SURFACE_RWG_EDGES,
    HARD_MAX_SURFACE_RWG_EDGES,
    estimate_rwg_dense_ram_gb,
    get_max_surface_rwg_edges,
    recommended_max_surface_rwg_edges,
)
from ..formulation.rwg_meshes import SURFACE_PARAM_SPECS
from ..io.cad_mesh import (
    find_bridge_feed_edges,
    find_feed_edge_nearest_xyz,
    load_cad_mesh,
    scale_imported_mesh_surface,
    suggest_mesh_freq_hz,
    validate_rwg_mesh,
)
from ..io.project import load_project, save_project
from ..io.touchstone import read_s1p
from ..model.builders import build_imported_mesh_document
from ..model.document import SURFACE_TEMPLATES, AntennaDocument
from ..model.elements import (
    apply_ground_and_altitude,
    delete_wires_by_ids,
    rotate_antenna_3d,
    scale_antenna_geometry,
    scale_surface_params,
)
from ..model.errors import MeshValidationError, ModelGuardError
from ..model.ground_presets import GROUND_PRESETS
from ..model.hashing import document_model_hash
from ..presets import all_presets
from .guides import (
    ANTENNA_METHODOLOGY_INSTRUCTIONS,
    render_dielectrics_and_trust_guide,
    render_methodology_guide,
    render_optimization_guide,
    render_templates_guide,
    render_workflows_guide,
)
from .tools_core import (
    TEMPLATE_BUILDERS,
    _err,
    _is_native_surface,
    _jfloat,
    _resolve_backend,
    _resolve_substrate_dict,
    _solve_single_point,
    _validate_doc_guards,
)

__all__ = [
    "em_align",
    "em_corporate_feed",
    "em_edit_antenna",
    "em_hardware_benchmarks",
    "em_import_cad_mesh",
    "em_list_catalog",
    "em_list_materials",
    "em_mie_rcs",
    "em_s_params",
    "em_set_limits",
    "em_tdr",
    "em_tolerance",
    "em_validity_audit",
    "em_verify_mesh",
    "em_vna_import",
]


def _live_solver_limits_dict() -> dict[str, Any]:
    active = int(get_max_surface_rwg_edges())
    mat_gb, peak_gb = estimate_rwg_dense_ram_gb(active)
    return {
        "max_surface_rwg_edges": active,
        "default_max_surface_rwg_edges": int(DEFAULT_MAX_SURFACE_RWG_EDGES),
        "machine_recommended_max_edges": int(recommended_max_surface_rwg_edges()),
        "hard_max_surface_rwg_edges": int(HARD_MAX_SURFACE_RWG_EDGES),
        "est_matrix_ram_gb": round(mat_gb, 2),
        "est_peak_ram_gb": round(peak_gb, 2),
    }


def _surface_param_specs_dict(query: str = "") -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for tpl in sorted(SURFACE_TEMPLATES):
        if query and query not in tpl.lower():
            continue
        rows: list[dict[str, Any]] = []
        for spec in SURFACE_PARAM_SPECS.get(tpl, []):
            pname, _lbl, unit, lo, hi = spec[0], spec[1], spec[2], spec[3], spec[4]
            min_v = float(lo) * 1e-3 if unit == "mm" else (int(lo) if unit == "int" else float(lo))
            max_v = float(hi) * 1e-3 if unit == "mm" else (int(hi) if unit == "int" else float(hi))
            rows.append(
                {
                    "name": pname,
                    "unit": "m" if unit == "mm" else unit,
                    "min": min_v,
                    "max": max_v,
                    "display_range": (
                        f"{lo:g}..{hi:g} mm" if unit == "mm" else f"{lo:g}..{hi:g} {unit}".strip()
                    ),
                }
            )
        out[tpl] = rows
    return out


def em_list_catalog(
    kind: str = "all",
    query: str | None = None,
) -> dict[str, Any]:
    """List antenna templates (with guard bounds), presets, grounds, materials, or RF design guides.

    Allowed ``kind`` values: ``all``, ``templates``, ``presets``, ``grounds``,
    ``materials``, ``guides``, ``methodology``, ``optimization``, ``workflows``,
    ``template_specs``, ``dielectrics_and_trust``.
    """
    try:
        k = str(kind or "all").strip().lower()
        q = str(query or "").strip().lower()
        out: dict[str, Any] = {"ok": True, "kind": k}

        if k in ("all", "templates"):
            wire_tpls = sorted(t for t in TEMPLATE_BUILDERS if t != "surface")
            surf_tpls = sorted(SURFACE_TEMPLATES)
            if q:
                q_tokens = [
                    tok for tok in q.replace("-", " ").replace("_", " ").split()
                    if len(tok) >= 2 and tok not in ("and", "the", "for", "with")
                ]

                def _match_tpl(name: str) -> bool:
                    hay = name.lower().replace("_", " ")
                    if q in name.lower() or q in hay:
                        return True
                    return bool(q_tokens) and any(t in hay for t in q_tokens)

                wire_tpls = [t for t in wire_tpls if _match_tpl(t)]
                surf_tpls = [t for t in surf_tpls if _match_tpl(t)]
            out["wire_templates"] = wire_tpls
            out["surface_templates"] = surf_tpls
            if k == "templates":
                out["surface_param_specs"] = _surface_param_specs_dict(q)

        if k in ("all", "presets"):
            q_tokens = [
                tok for tok in q.replace("-", " ").replace("_", " ").split()
                if len(tok) >= 2 and tok not in ("and", "the", "for", "with")
            ] if q else []
            exact_hits: list[dict[str, Any]] = []
            token_all_hits: list[dict[str, Any]] = []
            token_any_hits: list[dict[str, Any]] = []
            for p in all_presets():
                key = str(p.get("key", ""))
                title = str(p.get("title", ""))
                group = str(p.get("group", ""))
                summary = str(p.get("summary", ""))
                badge = str(p.get("badge", ""))
                design = p.get("design") or {}
                tpl_kind = str(
                    (design.get("kwargs") or {}).get("kind") or design.get("template") or ""
                )
                entry = {
                    "key": key,
                    "title": title,
                    "group": group,
                    "freq_mhz": _jfloat(p.get("freq_mhz")),
                }
                if not q:
                    exact_hits.append(entry)
                    continue
                hay = f"{key} {title} {group} {summary} {badge} {tpl_kind}".lower()
                hay_norm = hay.replace("_", " ").replace("-", " ")
                if q in hay or q in hay_norm:
                    exact_hits.append(entry)
                elif q_tokens and all(t in hay_norm for t in q_tokens):
                    token_all_hits.append(entry)
                elif q_tokens and any(t in hay_norm for t in q_tokens):
                    token_any_hits.append(entry)
            presets_out = (
                exact_hits + token_all_hits
                if (exact_hits or token_all_hits)
                else token_any_hits
            )
            out["presets"] = presets_out
            out["preset_count"] = len(presets_out)

        if q and any(
            kw in q
            for kw in (
                "corp",
                "divider",
                "wilkinson",
                "splitter",
                "feed",
                "network",
                "transmission",
                "t-junction",
                "quarter",
                "qwt",
            )
        ):
            out["feed_network_tools"] = [
                (
                    "em_corporate_feed (exact Wilkinson / T-junction / lambda/4 transformer "
                    "S-param cascade for ANY multi-port wire, surface, or imported CAD array)"
                ),
                (
                    "em_build_template(template='patch_corp_array') "
                    "(full-wave 3D RWG 1x2 / 1x4 / 2x2 corporate-fed microstrip patch array)"
                ),
                (
                    "em_build_template(template='corporate_power_divider') "
                    "(full-wave 3D RWG 1-to-2 / 1-to-4 microstrip power divider)"
                ),
                "em_align / em_s_params / em_match",
            ]

        if q and any(
            kw in q
            for kw in (
                "sub",
                "rogers",
                "fr4",
                "fr-4",
                "dielectric",
                "dra",
                "alumina",
                "laminate",
                "pcb",
                "2.5d",
                "pmchwt",
                "mie",
            )
        ):
            out["dielectric_tools"] = [
                "em_list_materials (curated Rogers / FR-4 / Isola / Megtron / Alumina library)",
                (
                    "em_build_template(template='patch_inset_substrate', options="
                    "{'substrate_material': 'rogers_rt5880', 'substrate_h_mm': 1.575})"
                ),
                (
                    "em_edit_antenna(action='set_substrate', "
                    "params={'material': 'fr4', 'thickness_mm': 0.8})"
                ),
                "em_load_preset('rogers5880_patch_2450' | 'fr4_patch_5800' | 'alumina_dra_3500')",
                "em_mie_rcs (exact analytical Mie vs 3D PMCHWT sphere scattering cross-check)",
            ]

        if q and any(
            kw in q
            for kw in (
                "trust",
                "valid",
                "audit",
                "converg",
                "verify",
                "bench",
                "gate",
                "ieee",
                "nbs",
            )
        ):
            out["validation_gate_tools"] = [
                "em_validity_audit (fast physics-regime envelope checks & trust status)",
                "em_verify_mesh (~1.4x discretization convergence gate + optional apply_out_path)",
                (
                    "em_hardware_benchmarks "
                    "(IEEE/NBS/Balanis/Kraus/Mie/Rogers measured-hardware suite)"
                ),
                "em_check_limits (quantitative SWR/Gain/F-B/Zin limit pass/fail report)",
            ]

        if k in ("all", "materials"):
            from ..formulation.materials import list_materials

            mats_raw = list_materials()
            if q:
                mats_raw = [
                    m
                    for m in mats_raw
                    if q in m.key.lower()
                    or q in m.name_en.lower()
                    or q in m.category.lower()
                    or q in m.citation.lower()
                ]
            out["materials"] = [
                {
                    "key": m.key,
                    "name": m.name_en,
                    "category": m.category,
                    "eps_r": float(m.eps_r),
                    "tan_delta": float(m.tan_delta),
                    "default_thickness_mm": float(m.default_thickness_mm),
                    "standard_thicknesses_mm": [float(t) for t in m.standard_thicknesses_mm],
                    "max_freq_ghz": float(m.max_freq_ghz),
                    "applications": m.applications,
                }
                for m in mats_raw
            ]

        if k in ("all", "grounds"):
            g_out = []
            for gp in GROUND_PRESETS:
                if q and q not in gp.key.lower():
                    continue
                g_out.append(
                    {
                        "key": gp.key,
                        "eps_r": float(gp.eps_r),
                        "sigma_ms_per_m": float(gp.sigma_ms_per_m),
                    }
                )
            out["grounds"] = g_out
            out["valid_ground_modes"] = ["free", "perfect", "real"]
            out["set_ground_params"] = [
                "mode ('free'|'perfect'|'real')",
                "altitude_m (height above z=0 ground plane)",
                "terrain (soil preset key for mode='real')",
                "eps (relative permittivity for mode='real')",
                "sigma_ms_per_m (conductivity mS/m for mode='real')",
            ]

        if k in ("all", "templates", "guides", "methodology", "optimization", "template_specs"):
            out["solver_limits"] = _live_solver_limits_dict()

        if k == "all":
            out["guides_available"] = [
                "methodology",
                "optimization",
                "workflows",
                "template_specs",
                "dielectrics_and_trust",
            ]
            out["methodology_summary"] = ANTENNA_METHODOLOGY_INSTRUCTIONS

        if k == "methodology":
            out["methodology_guide_md"] = render_methodology_guide()
        elif k == "optimization":
            out["optimization_guide_md"] = render_optimization_guide()
        elif k == "workflows":
            out["workflows_guide_md"] = render_workflows_guide()
        elif k == "dielectrics_and_trust":
            out["dielectrics_and_trust_guide_md"] = render_dielectrics_and_trust_guide()
        elif k == "template_specs":
            out["surface_param_specs"] = _surface_param_specs_dict(q)
            out["templates_guide_md"] = render_templates_guide()
        elif k == "guides":
            guides_map: dict[str, str] = {}
            if not q or "method" in q:
                guides_map["methodology"] = render_methodology_guide()
            if not q or "optim" in q or "tune" in q or "ridge" in q or "secant" in q:
                guides_map["optimization"] = render_optimization_guide()
            if not q or "template" in q or "guard" in q:
                guides_map["templates"] = render_templates_guide()
            if not q or "workflow" in q:
                guides_map["workflows"] = render_workflows_guide()
            if not q or any(
                kw in q for kw in ("dielectric", "sub", "2.5d", "pmchwt", "trust", "valid", "gate")
            ):
                guides_map["dielectrics_and_trust"] = render_dielectrics_and_trust_guide()
            if not guides_map:
                guides_map = {
                    "methodology": render_methodology_guide(),
                    "optimization": render_optimization_guide(),
                    "templates": render_templates_guide(),
                    "workflows": render_workflows_guide(),
                    "dielectrics_and_trust": render_dielectrics_and_trust_guide(),
                }
            out["guides"] = guides_map
            if not q or "template" in q or "guard" in q:
                out["surface_param_specs"] = _surface_param_specs_dict("")

        return out
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def em_edit_antenna(
    project_path: str,
    action: str,
    params: dict[str, Any] | None = None,
    out_path: str | None = None,
) -> dict[str, Any]:
    """Perform CAD editor operations on wire or 3D surface antennas with full guard
    validation. Allowed actions: scale, translate, rotate, set_ground, set_substrate,
    set_zref, load_file, add_wire, delete_wires, add_load, clear_loads,
    update_surface_params."""
    try:
        doc = load_project(project_path)
        dd = doc.to_dict()
        act = str(action or "").strip().lower()
        if act == "update_surface":
            act = "update_surface_params"
        p = dict(params or {})
        ant = dd["antennas"][0]
        is_surf = _is_native_surface(doc)

        if act == "scale":
            if "target_freq_hz" in p and p["target_freq_hz"] is not None:
                tf = float(p["target_freq_hz"])
                if not (math.isfinite(tf) and tf > 0.0):
                    raise ValueError(f"invalid target_freq_hz: {tf!r}")
                factor = float(doc.meta.freq_hz) / tf
                dd["meta"]["freq_hz"] = tf
            else:
                factor = float(p.get("factor", 1.0))
            if not (math.isfinite(factor) and factor > 0.0):
                raise ValueError(f"scale factor must be finite > 0, got {factor!r}")

            def _axis_scale(long_k: str, short_k: str) -> float:
                raw_v = p.get(long_k) if p.get(long_k) is not None else p.get(short_k)
                val = factor if raw_v is None else float(raw_v)
                if not (math.isfinite(val) and val > 0.0):
                    raise ValueError(f"{long_k} must be finite > 0, got {raw_v!r}")
                return val

            sx = _axis_scale("scale_x", "sx")
            sy = _axis_scale("scale_y", "sy")
            sz = _axis_scale("scale_z", "sz")
            if is_surf:
                s0 = ant["surface"]
                if str(s0.get("template") or "") == "imported_mesh":
                    ant["surface"] = scale_imported_mesh_surface(
                        s0, factor, scale_x=sx, scale_y=sy, scale_z=sz
                    )
                else:
                    s0["params"] = scale_surface_params(
                        str(s0["template"]), dict(s0.get("params") or {}), factor
                    )
            else:
                keep_r = bool(p.get("keep_radius", True))
                wire_ids = p.get("wire_ids")
                dd = scale_antenna_geometry(
                    dd,
                    scale_x=sx,
                    scale_y=sy,
                    scale_z=sz,
                    scale_diameter=1.0 if keep_r else factor,
                    wire_ids=wire_ids,
                )
        elif act == "translate":
            dx = float(p.get("dx", 0.0))
            dy = float(p.get("dy", 0.0))
            dz = float(p.get("dz", 0.0))
            if is_surf:
                s0 = ant["surface"]
                off = list(s0.get("offset_m", [0.0, 0.0, 0.0]))
                s0["offset_m"] = [
                    float(off[0]) + dx,
                    float(off[1]) + dy,
                    float(off[2]) + dz,
                ]
            else:
                sel = set(p["wire_ids"]) if p.get("wire_ids") else None
                for w in ant["wires"]:
                    if sel is not None and int(w["id"]) not in sel:
                        continue
                    for ep in ("p1", "p2"):
                        w[ep] = {
                            "x": float(w[ep]["x"]) + dx,
                            "y": float(w[ep]["y"]) + dy,
                            "z": float(w[ep]["z"]) + dz,
                        }
        elif act == "rotate":
            axis = str(p.get("axis", "z")).strip().lower()
            ang = float(p.get("angle_deg", 0.0))
            rx = ang if axis == "x" else float(p.get("rx_deg", 0.0))
            ry = ang if axis == "y" else float(p.get("ry_deg", 0.0))
            rz = ang if axis == "z" else float(p.get("rz_deg", 0.0))
            if is_surf:
                s0 = ant["surface"]
                rot = list(s0.get("rotation_deg", [0.0, 0.0, 0.0]))
                s0["rotation_deg"] = [
                    float(rot[0]) + rx,
                    float(rot[1]) + ry,
                    float(rot[2]) + rz,
                ]
            else:
                dd = rotate_antenna_3d(dd, rx_deg=rx, ry_deg=ry, rz_deg=rz)
        elif act == "set_ground":
            raw_mode = str(p.get("mode", "free")).strip().lower()
            mode_aliases = {"pec": "perfect", "ideal": "perfect", "free_space": "free"}
            gmode = mode_aliases.get(raw_mode, raw_mode)
            if gmode not in ("free", "perfect", "real"):
                raise ValueError(
                    f"unknown ground mode {raw_mode!r}; valid modes are "
                    "'free', 'perfect' (infinite PEC ground plane), or 'real' (lossy earth). "
                    "For a finite metallic reflector/ground plate, use a 3D surface template "
                    "such as 'patch_ground' or 'corner_reflector'."
                )
            bad_g_keys = sorted(
                k for k in p if k in ("ground_l_m", "ground_w_m", "finite_ground")
            )
            if bad_g_keys:
                raise ValueError(
                    f"set_ground configures an infinite half-space ground ('free', 'perfect', "
                    f"'real') at altitude_m, not a finite plate ({', '.join(bad_g_keys)})."
                )
            eps = float(p.get("eps", 13.0))
            sig = float(p.get("sigma_ms_per_m", 5.0))
            terrain = str(p.get("terrain", "")).strip().lower()
            if terrain:
                hit = next((g for g in GROUND_PRESETS if g.key == terrain), None)
                if hit is None:
                    raise ValueError(f"unknown ground terrain {terrain!r}")
                eps = float(hit.eps_r)
                sig = float(hit.sigma_ms_per_m)
                if gmode == "free":
                    gmode = "real"
            raw_alt = (
                p.get("altitude_m")
                if p.get("altitude_m") is not None
                else p.get("height_m")
            )
            alt = float(raw_alt) if raw_alt is not None else None
            dd, _lift = apply_ground_and_altitude(
                dd, gmode, altitude_m=alt, eps=eps, sigma_ms_per_m=sig
            )
        elif act == "add_wire":
            p1 = p["p1"]
            p2 = p["p2"]
            next_id = max((int(w["id"]) for w in ant["wires"]), default=0) + 1
            ant["wires"].append(
                {
                    "id": next_id,
                    "p1": {"x": float(p1[0]), "y": float(p1[1]), "z": float(p1[2])},
                    "p2": {"x": float(p2[0]), "y": float(p2[1]), "z": float(p2[2])},
                    "radius_mm": float(p.get("radius_mm", 1.0)),
                    "seg": int(p.get("seg", 11)),
                }
            )
        elif act == "delete_wires":
            wids = [int(i) for i in p.get("wire_ids", [])]
            dd = delete_wires_by_ids(dd, wids)
        elif act == "add_load":
            ld: dict[str, Any] = {
                "wire": int(p["wire"]),
                "pulse": str(p.get("pulse", "c0")),
                "kind": str(p.get("kind", "rlc")),
            }
            for field in ("r_ohm", "l_uh", "c_pf", "x_ohm", "q"):
                if field in p and p[field] is not None:
                    ld[field] = float(p[field])
            ant.setdefault("loads", []).append(ld)
        elif act == "clear_loads":
            ant["loads"] = []
        elif act == "set_zref":
            z_raw = p.get("zref_ohm", p.get("zref"))
            z = float(z_raw)
            if not (math.isfinite(z) and 1.0 <= z <= 1e5):
                raise ValueError(f"zref_ohm must be in [1, 1e5] Ohm, got {z_raw!r}")
            dd.setdefault("setup", {})["zref_ohm"] = z
        elif act == "load_file":
            src_raw = str(p.get("source_path") or p.get("path") or "").strip()
            if not src_raw:
                raise ValueError("load_file requires params={'source_path': '<file>'}")
            src_doc = load_project(src_raw)
            dd = src_doc.to_dict()
        elif act == "update_surface_params":
            if not is_surf:
                raise ValueError("update_surface_params requires a 3D surface project")
            s0 = ant["surface"]
            if "freq_hz" in p and p["freq_hz"] is not None:
                tf = float(p["freq_hz"])
                if not (math.isfinite(tf) and tf > 0.0):
                    raise ValueError(f"invalid freq_hz: {tf!r}")
                dd["meta"]["freq_hz"] = tf
            surf_payload = p.get("surface") if isinstance(p.get("surface"), dict) else p
            if str(s0.get("template") or "") == "imported_mesh":
                allowed_imp = {
                    "template",
                    "freq_hz",
                    "feeds",
                    "offset_m",
                    "rotation_deg",
                    "surface",
                }
                if "offset_m" in surf_payload and surf_payload["offset_m"] is not None:
                    s0["offset_m"] = [float(x) for x in surf_payload["offset_m"]]
                if "rotation_deg" in surf_payload and surf_payload["rotation_deg"] is not None:
                    s0["rotation_deg"] = [float(x) for x in surf_payload["rotation_deg"]]
                if "feeds" in surf_payload and surf_payload["feeds"] is not None:
                    s0["feeds"] = list(surf_payload["feeds"])
                bad_keys = sorted(
                    k
                    for k in surf_payload
                    if str(k) not in allowed_imp
                    and not (k == "params" and not surf_payload[k])
                )
                if bad_keys:
                    raise ValueError(
                        "imported_mesh is a fixed external CAD triangle mesh and does not have "
                        f"parametric template dimensions ({', '.join(bad_keys)}). "
                        "Use em_edit_antenna('scale', {'factor': ...} or {'target_freq_hz': ...}), "
                        "'translate', 'rotate', 'set_ground', 'set_zref', or update "
                        "'freq_hz'/'feeds'."
                    )
            else:
                raw_updates = (
                    surf_payload.get("params")
                    if isinstance(surf_payload.get("params"), dict)
                    else surf_payload
                )
                cur_p = dict(s0.get("params") or {})
                for k_p, v_p in dict(raw_updates).items():
                    sk = str(k_p)
                    if sk in ("template", "freq_hz", "offset_m", "rotation_deg"):
                        continue
                    if isinstance(v_p, str):
                        try:
                            cur_p[sk] = float(v_p)
                        except ValueError:
                            cur_p[sk] = v_p
                    else:
                        cur_p[sk] = float(v_p)
                s0["params"] = cur_p
                sub_cur = s0.get("substrate")
                if isinstance(sub_cur, dict):
                    lyrs = sub_cur.get("layers")
                    if isinstance(lyrs, list) and lyrs and isinstance(lyrs[0], dict):
                        if "dra_height_m" in raw_updates:
                            lyrs[0]["thickness_m"] = round(float(cur_p["dra_height_m"]), 9)
                        elif "height_m" in raw_updates:
                            lyrs[0]["thickness_m"] = round(float(cur_p["height_m"]), 9)
        elif act == "set_substrate":
            if not is_surf:
                raise ValueError("set_substrate requires a 3D surface project")
            s0 = ant["surface"]
            tpl_s = str(s0.get("template") or "")
            mat_raw = str(p.get("material") or "").strip().lower()
            if mat_raw in ("air", "none", "free", "vacuum") or p.get("clear") is True:
                s0.pop("substrate", None)
            else:
                sh_map: dict[str, Any] = {}
                if p.get("material") is not None:
                    sh_map["substrate_material"] = p["material"]
                if p.get("eps_r") is not None:
                    sh_map["substrate_eps_r"] = p["eps_r"]
                if p.get("tan_delta") is not None:
                    sh_map["substrate_tan_delta"] = p["tan_delta"]
                if p.get("mu_r") is not None:
                    sh_map["substrate_mu_r"] = p["mu_r"]
                if p.get("thickness_m") is not None:
                    sh_map["substrate_thickness_m"] = p["thickness_m"]
                elif p.get("thickness_mm") is not None:
                    sh_map["substrate_h_mm"] = p["thickness_mm"]
                elif p.get("h_mm") is not None:
                    sh_map["substrate_h_mm"] = p["h_mm"]
                if p.get("model") is not None:
                    sh_map["substrate_model"] = p["model"]
                raw_sub_in = p if isinstance(p.get("layers"), list) and p["layers"] else None
                # Auto-fill material default thickness when switching planar substrate
                # without an explicit thickness override.
                explicit_h = any(
                    k in sh_map for k in ("substrate_thickness_m", "substrate_h_mm")
                )
                keep_existing_h = (
                    explicit_h
                    or tpl_s == "dielectric_dra"
                    or not sh_map.get("substrate_material")
                )
                sub_new = _resolve_substrate_dict(
                    kind=tpl_s,
                    raw_sub=raw_sub_in,
                    shorthand=sh_map,
                    surf_params=dict(s0.get("params") or {}) if keep_existing_h else {},
                )
                if sub_new is None:
                    s0.pop("substrate", None)
                else:
                    s0["substrate"] = sub_new
                    lyrs = sub_new.get("layers") or []
                    if lyrs and isinstance(lyrs[0], dict) and lyrs[0].get("thickness_m"):
                        th_m = float(lyrs[0]["thickness_m"])
                        p_s = dict(s0.get("params") or {})
                        if tpl_s == "dielectric_dra":
                            p_s["dra_height_m"] = th_m
                        elif tpl_s in (
                            "patch_inset_substrate",
                            "patch_stacked_substrate",
                            "patch_ground",
                            "patch_eshaped",
                            "patch_truncated_cp",
                            "patch_seq_rot_array",
                            "sotm_phased_array",
                            "hex_patch_aesa",
                        ):
                            p_s["height_m"] = th_m
                            if (
                                tpl_s == "patch_stacked_substrate"
                                and len(lyrs) >= 2
                                and isinstance(lyrs[1], dict)
                                and lyrs[1].get("thickness_m")
                            ):
                                p_s["spacer_h_m"] = float(lyrs[1]["thickness_m"])
                        elif tpl_s == "stacked_patch_array":
                            p_s["h_lower_m"] = th_m
                            if (
                                len(lyrs) >= 2
                                and isinstance(lyrs[1], dict)
                                and lyrs[1].get("thickness_m")
                            ):
                                p_s["h_upper_m"] = round(th_m + float(lyrs[1]["thickness_m"]), 9)
                        s0["params"] = p_s
                    if sub_new.get("model") == "multilayer_25d":
                        dd.setdefault("ground", {})["mode"] = "perfect"
        else:
            raise ValueError(
                f"unknown action {action!r}; expected one of scale, translate, "
                "rotate, set_ground, set_substrate, set_zref, load_file, add_wire, "
                "delete_wires, add_load, clear_loads, update_surface_params"
            )

        new_doc = AntennaDocument.from_dict(dd)
        clamp_warnings = _validate_doc_guards(new_doc)
        target = out_path or project_path
        saved = save_project(new_doc, target)
        out_edit: dict[str, Any] = {
            "ok": True,
            "path": str(saved),
            "action": act,
            "freq_hz": float(new_doc.meta.freq_hz),
            "zref_ohm": float(new_doc.setup.zref_ohm),
            "model_hash": document_model_hash(new_doc),
            "summary": new_doc.stats(),
        }
        if clamp_warnings:
            out_edit["warnings"] = clamp_warnings
        return out_edit
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def em_set_limits(
    project_path: str,
    rules: list[dict[str, Any]],
) -> dict[str, Any]:
    """Encode target pass/fail requirements into setup.limits.

    Each rule dict uses canonical keys: ``metric`` (``swr``, ``gain_dbi``,
    ``fb_db``, ``r_ohm``, ``x_ohm``), ``op`` (``<=`` or ``>=``), ``threshold``
    (number), and optional ``id``, ``f_min_hz``, ``f_max_hz``. Shorthand aliases
    ``type``, ``max``, ``min``, ``value``, ``max_gain_dbi``, and ``freq_hz`` are
    normalized automatically.
    """
    try:
        doc = load_project(project_path)
        metric_aliases = {
            "max_gain_dbi": "gain_dbi",
            "gain": "gain_dbi",
            "fb": "fb_db",
            "front_to_back": "fb_db",
            "r": "r_ohm",
            "x": "x_ohm",
        }
        norm_rules: list[dict[str, Any]] = []
        for idx, raw in enumerate(rules):
            item = dict(raw)
            if "metric" not in item and "type" in item:
                item["metric"] = item.pop("type")
            if isinstance(item.get("metric"), str):
                m_low = item["metric"].strip().lower()
                item["metric"] = metric_aliases.get(m_low, m_low)
            if "threshold" not in item:
                if "max" in item:
                    item["threshold"] = item.pop("max")
                    item.setdefault("op", "<=")
                elif "min" in item:
                    item["threshold"] = item.pop("min")
                    item.setdefault("op", ">=")
                elif "value" in item:
                    item["threshold"] = item.pop("value")
            if item.get("op") == "<":
                item["op"] = "<="
            elif item.get("op") == ">":
                item["op"] = ">="
            if "freq_hz" in item:
                f_hz = float(item.pop("freq_hz"))
                item.setdefault("f_min_hz", f_hz)
                item.setdefault("f_max_hz", f_hz)
            if "id" not in item:
                item["id"] = f"r{idx + 1}"
            norm_rules.append(item)
        parsed = parse_limits(norm_rules)
        dd = doc.to_dict()
        dd["setup"]["limits"] = [r.to_dict() for r in parsed]
        new_doc = AntennaDocument.from_dict(dd)
        saved = save_project(new_doc, project_path)
        return {
            "ok": True,
            "path": str(saved),
            "n_rules": len(parsed),
            "rules": [r.to_dict() for r in parsed],
        }
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def em_s_params(
    project_path: str,
    freq_hz: float | None = None,
    backend: str = "galerkin_pws",
    include_mimo: bool = True,
    weights: str | None = None,
) -> dict[str, Any]:
    """Compute N-port S-parameters, per-port active SWR, and optional MIMO ECC/TARC.

    Pass ``weights`` (e.g. ``'1@0deg,1@-90deg,...'``) to evaluate active SWR and
    TARC under a specific complex excitation vector; when omitted, uses the
    project's active port voltages/phases (all ports simultaneously excited).
    """
    try:
        doc = load_project(project_path)
        freq = float(doc.meta.freq_hz if freq_hz is None else freq_hz)
        eff_backend = _resolve_backend(doc, backend)
        if include_mimo:
            s_res, mimo = compute_mimo_from_doc(doc, freq, backend_name=eff_backend)
        else:
            s_res = compute_s_params(doc, freq, backend_name=eff_backend)
            mimo = None

        n_ports = int(s_res.n_ports)
        if weights and str(weights).strip():
            w_eval = parse_weights_string(_normalize_weights_string(weights), n_ports)
        else:
            w_doc: list[complex] = []
            if doc.has_surface and doc.primary_surface is not None:
                for f_item in doc.primary_surface.feeds or ():
                    if isinstance(f_item, dict):
                        amp = float(f_item.get("voltage_v", 1.0))
                        ph = float(f_item.get("phase_deg", 0.0))
                    else:
                        amp = float(f_item.voltage_v)
                        ph = float(f_item.phase_deg)
                    w_doc.append(cmath.rect(amp, math.radians(ph)))
            else:
                for ant in doc.antennas:
                    for src in ant.sources:
                        w_doc.append(
                            cmath.rect(float(src.voltage_v), math.radians(float(src.phase_deg)))
                        )
            w_eval = (
                w_doc
                if len(w_doc) == n_ports and any(abs(v) > 0.0 for v in w_doc)
                else [1.0 + 0.0j] * n_ports
            )

        act_z, act_swr, act_tarc = s_res.active_for_weights(w_eval)
        s_db = [[_jfloat(v) for v in row] for row in s_res.s_db()]
        off_diag = [
            s_db[i][j]
            for i in range(n_ports)
            for j in range(n_ports)
            if i != j and s_db[i][j] is not None
        ]
        tarc_f = _jfloat(act_tarc)
        tarc_db: float | None = None
        tarc_ml_db: float | None = None
        if tarc_f is not None and tarc_f >= 0.0:
            tarc_db = _jfloat(20.0 * math.log10(max(tarc_f, 1e-12)))
            if tarc_f < 1.0:
                tarc_ml_db = _jfloat(10.0 * math.log10(max(1e-12, 1.0 - tarc_f * tarc_f)))
        out: dict[str, Any] = {
            "ok": True,
            "freq_hz": freq,
            "n_ports": n_ports,
            "zref_ohm": float(s_res.zref_ohm),
            "s_db": s_db,
            "max_mutual_coupling_db": max(off_diag) if off_diag else None,
            "active_swr": [_jfloat(v) for v in act_swr],
            "active_zin_ohm": [
                {"re": _jfloat(z.real), "im": _jfloat(z.imag)} for z in act_z
            ],
            "tarc": tarc_f,
            "tarc_db": tarc_db,
            "tarc_mismatch_loss_db": tarc_ml_db,
        }
        neg_ports = [
            i + 1 for i, z in enumerate(act_z) if math.isfinite(z.real) and z.real <= 0.0
        ]
        if neg_ports:
            out["active_impedance_note"] = (
                f"Port(s) {neg_ports} have negative active input resistance "
                "(Re(Z_active) <= 0, so active_swr is null). This is physically normal "
                "under strongly asymmetric or mutually coupled excitation where weaker "
                "ports absorb coupled power rather than radiating positive net power; "
                "check tarc_mismatch_loss_db for total multi-port mismatch penalty "
                "and use em_corporate_feed to evaluate a realistic feed network."
            )
        if mimo is not None:
            out["ecc"] = [[_jfloat(v) for v in row] for row in np.asarray(mimo.ecc)]
            out["per_port_gains_dbi"] = [_jfloat(g) for g in mimo.per_port_gains_dbi]
        return out
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def em_tolerance(
    project_path: str,
    specs: list[str],
    trials: int = 20,
    seed: int = 42,
    backend: str = "galerkin_pws",
) -> dict[str, Any]:
    """Run OAT tolerance sensitivity and seeded Monte Carlo yield analysis."""
    try:
        doc = load_project(project_path)
        eff_backend = _resolve_backend(doc, backend)
        t_params = [parse_tolerance_spec(s) for s in specs]
        sens = run_sensitivity(doc, t_params, backend_name=eff_backend)
        mc = run_monte_carlo(
            doc,
            t_params,
            n_trials=max(2, min(200, int(trials))),
            seed=int(seed),
            backend_name=eff_backend,
        )
        return {
            "ok": True,
            "n_trials": int(mc.n_trials),
            "n_ok": int(mc.n_ok),
            "n_pass": int(mc.n_pass),
            "n_refused": int(mc.n_refused),
            "yield_percent": _jfloat(mc.yield_percent),
            "swr_percentiles": {
                k: _jfloat(v) for k, v in (mc.swr_percentiles or {}).items()
            },
            "sensitivity": [
                {
                    "label": row.param.label or row.param.target,
                    "status": row.status,
                    "span_swr": _jfloat(row.span_swr),
                    "span_gain_dbi": _jfloat(row.span_gain_dbi),
                }
                for row in sens
            ],
        }
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def em_tdr(
    project_path: str,
    f_start_hz: float,
    f_stop_hz: float,
    n_points: int = 31,
    vf: float = 0.66,
    backend: str = "galerkin_pws",
) -> dict[str, Any]:
    """Run wideband sweep and compute TDR impedance profile & peak discontinuities."""
    try:
        doc = load_project(project_path)
        _validate_doc_guards(doc)
        eff_backend = _resolve_backend(doc, backend)
        freqs = np.linspace(float(f_start_hz), float(f_stop_hz), max(8, int(n_points)))
        ds = sweep_frequencies(doc, freqs, backend_name=eff_backend)
        zref = float(ds.zref_ohm)
        gammas = [reflection_coefficient(p.zin_ohm, zref) for p in ds.points]
        prof = compute_tdr_profile(
            [p.freq_hz for p in ds.points], gammas, z0_ohm=zref, vf=float(vf)
        )
        return {
            "ok": True,
            "resolution_m": _jfloat(prof.resolution_m),
            "bandwidth_hz": _jfloat(prof.bandwidth_hz),
            "peaks": prof.peaks[:8],
            "warnings": list(prof.warnings),
        }
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def em_vna_import(
    s1p_path: str,
    zref_ohm: float = 50.0,
    project_path: str | None = None,
) -> dict[str, Any]:
    """Import a NanoVNA .s1p measurement and optionally compute simulated-vs-measured deltas."""
    try:
        ts = read_s1p(s1p_path, zref_ohm=float(zref_ohm))
        f_min, swr_min = ts.min_swr_point()
        out: dict[str, Any] = {
            "ok": True,
            "source": ts.source,
            "n_points": int(len(ts.freqs_hz)),
            "freq_min_hz": float(ts.freqs_hz[0]),
            "freq_max_hz": float(ts.freqs_hz[-1]),
            "z0_file_ohm": float(ts.z0_file_ohm),
            "zref_ohm": float(ts.zref_ohm),
            "min_swr_freq_hz": float(f_min),
            "min_swr": _jfloat(swr_min),
        }
        if project_path:
            doc = load_project(project_path)
            eff_b = _resolve_backend(doc, "galerkin_pws")
            f_sim = np.linspace(float(ts.freqs_hz[0]), float(ts.freqs_hz[-1]), 11)
            ds = sweep_frequencies(doc, f_sim, backend_name=eff_b)
            delta = compute_vna_delta(
                np.array([p.freq_hz for p in ds.points]),
                np.array([p.zin_ohm for p in ds.points]),
                ts.freqs_hz,
                ts.gamma,
                zref_ohm=float(zref_ohm),
                design_freq_hz=float(doc.meta.freq_hz),
            )
            out["delta"] = {
                "df0_mhz": _jfloat(delta.df0_mhz),
                "dswr_min": _jfloat(delta.dswr_min),
                "dzin_ohm": (
                    {"re": _jfloat(delta.dzin_ohm.real), "im": _jfloat(delta.dzin_ohm.imag)}
                    if delta.dzin_ohm is not None
                    else None
                ),
            }
        return out
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def _normalize_weights_string(weights: str) -> str:
    parts = []
    for tok in str(weights).split(","):
        t = tok.strip()
        if "@" in t:
            mag_s, ang_s = t.split("@", 1)
            ang_s = ang_s.strip().rstrip("°")
            if ang_s.lower().endswith("deg"):
                ang_s = ang_s[:-3].strip()
            parts.append(f"{mag_s.strip()}@{ang_s}")
        else:
            parts.append(t)
    return ",".join(parts)


def em_align(
    project_path: str,
    weights: str,
    freq_hz: float | None = None,
    apply_out_path: str | None = None,
    backend: str = "galerkin_pws",
) -> dict[str, Any]:
    """Apply complex port weights (e.g. '1@0deg,1@90deg') to multi-source wire arrays
    or multi-feed imported 3D CAD surface arrays."""
    try:
        doc = load_project(project_path)
        freq = float(doc.meta.freq_hz if freq_hz is None else freq_hz)
        eff_backend = _resolve_backend(doc, backend)
        norm_w = _normalize_weights_string(weights)

        if _is_native_surface(doc):
            spec = doc.primary_surface
            if spec is not None and str(spec.template or "").strip().lower() == "imported_mesh":
                feeds = list(spec.feeds or ())
                if len(feeds) < 2:
                    raise ModelGuardError(
                        "vector phasing alignment needs at least two feeds on imported_mesh"
                    )
                w_vals = parse_weights_string(norm_w, len(feeds))
                dd = doc.to_dict()
                new_feeds: list[dict[str, Any]] = []
                disabled_edges: list[int] = []
                for f_item, w_c in zip(feeds, w_vals, strict=True):
                    mag = float(abs(w_c))
                    if not math.isfinite(mag):
                        raise ValueError("each feed weight magnitude must be finite")
                    ei = int(f_item["edge_idx"] if isinstance(f_item, dict) else f_item.edge_idx)
                    if mag <= 1e-12:
                        # Zero gap voltage in EFIE-RWG is physically a shorted passive bridge
                        disabled_edges.append(ei)
                        continue
                    new_feeds.append(
                        {
                            "edge_idx": ei,
                            "voltage_v": round(mag, 6),
                            "phase_deg": round(float(math.degrees(cmath.phase(w_c))), 4),
                        }
                    )
                if not new_feeds:
                    raise ValueError("at least one feed weight magnitude must be > 0")
                dd["antennas"][0]["surface"]["feeds"] = new_feeds
                new_doc = AntennaDocument.from_dict(dd)
                _validate_doc_guards(new_doc)
                sol = _solve_single_point(
                    new_doc, freq_hz=freq, backend=eff_backend, include_farfield=True
                )
                applied_path: str | None = None
                if apply_out_path:
                    applied_path = str(save_project(new_doc, apply_out_path))
                mdir = sol.get("max_gain_dir_deg") or {}
                out_al: dict[str, Any] = {
                    "ok": True,
                    "freq_hz": freq,
                    "n_ports": len(new_feeds),
                    "zin_ohm": sol.get("zin_ohm"),
                    "swr": sol.get("swr"),
                    "max_gain_dbi": sol.get("max_gain_dbi"),
                    "max_zenith_deg": mdir.get("zenith"),
                    "max_azimuth_deg": mdir.get("azimuth"),
                    "fb_db": sol.get("fb_db"),
                    "polarization": sol.get("polarization"),
                    "applied_feeds": new_feeds,
                    "applied_path": applied_path,
                }
                if disabled_edges:
                    out_al["disabled_feed_edges"] = disabled_edges
                z_p1 = sol.get("zin_ohm") or {}
                if isinstance(z_p1, dict) and z_p1.get("re") is not None and float(z_p1["re"]) <= 0:
                    out_al["active_impedance_note"] = (
                        "Re(Z_in) <= 0 on Port 1 indicates net mutual-coupling power flowing "
                        "into a weakly-tapered edge port (hence Port-1 SWR is undefined); use "
                        "em_s_params or em_corporate_feed for full multi-port / common-port SWR."
                    )
                return out_al

        basis = build_alignment_basis(doc, freq, backend_name=eff_backend, step_deg=5.0)
        w_vals = parse_weights_string(norm_w, basis.n_ports)
        phases = phases_from_weights(w_vals, base_weights=basis.base_weights)
        sup = basis.evaluate(phases)
        applied_path_w: str | None = None
        if apply_out_path:
            new_doc = apply_phases_to_document(doc, phases, freq)
            applied_path_w = str(save_project(new_doc, apply_out_path))
        return {
            "ok": True,
            "freq_hz": freq,
            "n_ports": int(basis.n_ports),
            "max_gain_dbi": _jfloat(sup.max_gain_dbi),
            "max_zenith_deg": _jfloat(sup.max_zenith_deg),
            "max_azimuth_deg": _jfloat(sup.max_azimuth_deg),
            "p_acc_w": _jfloat(sup.p_acc_w),
            "applied_path": applied_path_w,
        }
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def em_import_cad_mesh(
    mesh_path: str,
    out_path: str,
    unit: str = "mm",
    freq_hz: float | None = None,
    feed_xyz: list[float] | None = None,
    bridge_groups: list[str] | None = None,
    feed_edge_idx: int | None = None,
    voltage_v: float = 1.0,
    phase_deg: float = 0.0,
    zref_ohm: float = 50.0,
    name: str | None = None,
) -> dict[str, Any]:
    """Import a 3D CAD surface mesh (.stl / .obj), validate RWG gates, and save a project."""
    try:
        src = Path(str(mesh_path or "").strip()).expanduser()
        if not str(mesh_path or "").strip():
            raise ValueError("mesh_path must be non-empty")
        mesh = load_cad_mesh(src, unit=str(unit or "mm").strip().lower())
        if freq_hz is None:
            suggested = suggest_mesh_freq_hz(src, mesh.vertices_m, mesh.triangles)
            if suggested is None:
                raise MeshValidationError(
                    "could not auto-estimate a valid RWG frequency for this mesh; "
                    "pass freq_hz explicitly"
                )
            eff_freq = float(suggested)
        else:
            eff_freq = float(freq_hz)
            if not (math.isfinite(eff_freq) and eff_freq > 0.0):
                raise ValueError(f"freq_hz must be finite and > 0, got {freq_hz!r}")

        edges, rep = validate_rwg_mesh(
            mesh.vertices_m, mesh.triangles, freq_hz=eff_freq
        )

        # Resolve excitation feed edge(s)
        feed_indices: list[int] = []
        feed_method = "auto"
        if feed_edge_idx is not None:
            idx = int(feed_edge_idx)
            if not (0 <= idx < len(edges)):
                raise MeshValidationError(
                    f"feed_edge_idx={idx} out of range (0..{len(edges) - 1})"
                )
            feed_indices = [idx]
            feed_method = "edge"
        elif bridge_groups is not None:
            if not isinstance(bridge_groups, (list, tuple)) or len(bridge_groups) != 2:
                raise ValueError("bridge_groups must be a 2-element list [group_a, group_b]")
            feed_indices = list(
                find_bridge_feed_edges(
                    mesh.triangles,
                    edges,
                    mesh.groups,
                    str(bridge_groups[0]),
                    str(bridge_groups[1]),
                )
            )
            feed_method = "bridge"
        elif feed_xyz is not None:
            if not isinstance(feed_xyz, (list, tuple)) or len(feed_xyz) != 3:
                raise ValueError("feed_xyz must be a 3-element list [x_m, y_m, z_m]")
            idx, _dist = find_feed_edge_nearest_xyz(
                mesh.vertices_m,
                edges,
                (float(feed_xyz[0]), float(feed_xyz[1]), float(feed_xyz[2])),
            )
            feed_indices = [int(idx)]
            feed_method = "xyz"
        else:
            groups_sorted = sorted((mesh.groups or {}).keys())
            if len(groups_sorted) >= 2:
                with contextlib.suppress(MeshValidationError):
                    b_edges = find_bridge_feed_edges(
                        mesh.triangles,
                        edges,
                        mesh.groups,
                        groups_sorted[0],
                        groups_sorted[1],
                    )
                    if b_edges:
                        feed_indices = list(b_edges)
                        feed_method = f"auto_bridge({groups_sorted[0]},{groups_sorted[1]})"
            if not feed_indices:
                centroid = np.asarray(mesh.vertices_m, dtype=np.float64).mean(axis=0)
                mids = np.array(
                    [
                        0.5 * (mesh.vertices_m[int(e.u)] + mesh.vertices_m[int(e.v)])
                        for e in edges
                    ],
                    dtype=np.float64,
                )
                best = int(np.argmin(np.linalg.norm(mids - centroid[None, :], axis=1)))
                feed_indices = [best]
                feed_method = "auto_centroid_edge"

        feeds = [
            {
                "edge_idx": int(ei),
                "voltage_v": float(voltage_v),
                "phase_deg": float(phase_deg),
            }
            for ei in feed_indices
        ]
        proj_name = str(name or src.stem or "imported-mesh").strip()
        doc = build_imported_mesh_document(
            mesh,
            freq_hz=eff_freq,
            feeds=feeds,
            name=proj_name,
            zref_ohm=float(zref_ohm),
        )
        _validate_doc_guards(doc)
        saved = save_project(doc, out_path)
        return {
            "ok": True,
            "path": str(saved),
            "source_mesh": str(src),
            "source_format": mesh.source_format,
            "unit": str(unit or "mm").strip().lower(),
            "freq_hz": eff_freq,
            "zref_ohm": float(zref_ohm),
            "n_vertices": int(rep.n_vertices),
            "n_triangles": int(rep.n_triangles),
            "n_rwg_edges": int(rep.n_rwg_edges),
            "feed_method": feed_method,
            "feeds": feeds,
            "bbox_min_mm": [round(float(x * 1000.0), 3) for x in rep.bbox_min_m],
            "bbox_max_mm": [round(float(x * 1000.0), 3) for x in rep.bbox_max_m],
            "matrix_mb": round(float(rep.matrix_mb), 3),
            "warnings": list(rep.warnings),
            "model_hash": document_model_hash(doc),
            "summary": doc.stats(),
        }
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def em_corporate_feed(
    project_path: str,
    topology: str = "wilkinson",
    freq_hz: float | None = None,
    zref_ohm: float | None = None,
    weights: str | None = None,
    taper: str = "uniform",
    sll_db: float = 25.0,
    phase_step_deg: float = 0.0,
    branch_qwt_z_ohm: str | float | None = None,
    qwt_design_freq_hz: float | None = None,
    feedline_loss_db: float = 0.0,
    eps_r: float = 3.55,
    substrate_h_mm: float = 0.508,
    apply_out_path: str | None = None,
    backend: str = "auto",
) -> dict[str, Any]:
    """Synthesize and cascade a corporate feed network / power divider with any
    multi-port antenna (wire array, 3D surface array, or imported CAD mesh).

    Topologies: ``wilkinson`` (isolated binary/N-way Wilkinson divider tree),
    ``t_junction`` (lossless reactive corporate T-junction), ``reactive_qwt``
    (reactive T-junction + automatic per-port quarter-wave impedance transformer).
    Set ``branch_qwt_z_ohm='auto'`` or a value in ohms (e.g. ``86.6``) to match
    high-Z array ports (such as 150 Ω Vivaldi slots) to a 50 Ω common feed.
    Returns exact common-port ``Zin``, ``S11``, ``SWR``, combiner/isolation power
    budget, Hammerstad–Jensen microstrip widths/lengths [mm], and (when
    ``apply_out_path`` is set) saves & solves the coupled-excitation project.
    """
    try:
        doc = load_project(project_path)
        freq = float(doc.meta.freq_hz if freq_hz is None else freq_hz)
        norm_w = _normalize_weights_string(weights) if weights else None
        report, applied_doc = synthesize_corporate_feed(
            doc,
            freq,
            topology=topology,
            zref_ohm=zref_ohm,
            weights=norm_w,
            taper=taper,
            sll_db=sll_db,
            phase_step_deg=phase_step_deg,
            branch_qwt_z_ohm=branch_qwt_z_ohm,
            qwt_design_freq_hz=qwt_design_freq_hz,
            feedline_loss_db=feedline_loss_db,
            eps_r=eps_r,
            substrate_h_mm=substrate_h_mm,
            backend=backend,
        )
        cp = report["common_port"]
        report["swr"] = cp["swr"]
        report["s11_db"] = cp["s11_db"]
        report["zin_ohm"] = cp["zin_ohm"]
        report["applied_path"] = None

        if apply_out_path:
            if applied_doc is None:
                raise ModelGuardError(
                    "apply_out_path is supported on wire arrays and imported_mesh CAD "
                    "projects; parametric 3D surface templates compute port excitations "
                    "from their template parameters"
                )
            _validate_doc_guards(applied_doc)
            saved = save_project(applied_doc, apply_out_path)
            report["applied_path"] = str(saved)
            sol = _solve_single_point(
                applied_doc,
                freq_hz=freq,
                backend=str(report["backend"]),
                include_farfield=True,
            )
            report["coupled_farfield"] = {
                "max_gain_dbi": sol.get("max_gain_dbi"),
                "max_gain_dir_deg": sol.get("max_gain_dir_deg"),
                "fb_db": sol.get("fb_db"),
                "polarization": sol.get("polarization"),
            }
            report["max_gain_dbi"] = sol.get("max_gain_dbi")
            report["fb_db"] = sol.get("fb_db")
        return report
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def em_verify_mesh(
    project_path: str,
    freq_hz: float | None = None,
    backend: str = "auto",
    factor: float = 1.4,
    apply_out_path: str | None = None,
) -> dict[str, Any]:
    """Run 1-click mesh convergence verification (~1.4× denser discretization)
    and explicit physics-regime validity audit (AFB-14) on a project file.

    Refines thin-wire segments, 3D parametric RWG templates, or imported CAD
    meshes (conformal 1-to-4 midpoint subdivision preserving feed slits),
    re-solves baseline vs refined meshes, and returns ``Δ|S11|``, ``|ΔΓ|``,
    ``ΔZin``, ``ΔGain``, ``ΔAR``, power-balance residual, convergence verdict
    (``converged`` / ``marginal`` / ``not_converged``), and validity findings.
    Pass ``apply_out_path`` to save the refined mesh document atomically.
    """
    try:
        from ..analysis.convergence import verify_mesh_convergence
        from ..io.exports import json_safe

        doc = load_project(project_path)
        rep = verify_mesh_convergence(
            doc,
            freq_hz=freq_hz,
            backend=backend,
            factor=float(factor),
        )
        out = json_safe(rep.to_dict())
        out["ok"] = True
        if apply_out_path and rep.refined_document is not None:
            saved = save_project(rep.refined_document, apply_out_path)
            out["applied_path"] = str(saved)
            out["refined_model_hash"] = document_model_hash(rep.refined_document)
        return out
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def em_validity_audit(
    project_path: str,
    freq_hz: float | None = None,
    backend: str = "auto",
    run_solve: bool = True,
) -> dict[str, Any]:
    """Run EMFieldBench's physics-regime validity envelope audit (AFB-14 validation gate).

    Checks thin-wire Δ/a, h/a, segment/λ, 3D RWG edge length vs λ/10, substrate
    h/λ_d and tan δ, and (when ``run_solve=true``) live power-balance and solver
    residual invariants — returning trust status (``trusted`` / ``caution`` /
    ``refused``) and full structured findings without the cost of a 1.4× re-solve.
    """
    try:
        from ..analysis.trust import audit_validity_envelope
        from ..io.exports import json_safe

        doc = load_project(project_path)
        f_hz = float(doc.meta.freq_hz if freq_hz is None else freq_hz)
        if not (math.isfinite(f_hz) and f_hz > 0.0):
            raise ValueError(f"freq_hz must be finite and > 0, got {freq_hz!r}")
        sol_obj = None
        ff_extras: dict[str, Any] | None = None
        solve_meta: dict[str, Any] | None = None
        if run_solve:
            eff_be = _resolve_backend(doc, backend)
            from ..fields.farfield import compute_far_field, compute_surface_far_field
            from ..solver import get_backend
            from ..solver.protocol import SolveProblem, SolverOptions

            sol_obj = get_backend(eff_be).solve(
                SolveProblem(document=doc, freq_hz=f_hz),
                SolverOptions(backend=eff_be, precision="fp64"),
            )
            upper = doc.ground.mode in ("perfect", "real")
            zen = np.repeat(np.arange(0.0, (90.0 if upper else 180.0) + 1e-9, 10.0), 36)
            az = np.tile(np.arange(0.0, 360.0, 10.0), len(zen) // 36)
            if _is_native_surface(doc):
                ds = compute_surface_far_field(
                    doc,
                    sol_obj.effective_currents(),
                    sol_obj.provenance,
                    freq_hz=f_hz,
                    p_acc_w=float(sol_obj.diagnostics.get("p_acc_w", 0.0)),
                    zenith_deg=zen,
                    azimuth_deg=az,
                )
            else:
                from ..discretization.segment import discretize_document

                mod = discretize_document(doc, f_hz)
                ds = compute_far_field(
                    mod,
                    sol_obj.effective_currents(),
                    sol_obj.provenance,
                    zin=sol_obj.zin,
                    feed_segment=int(mod.feeds[0].segment),
                    zenith_deg=zen,
                    azimuth_deg=az,
                )
            ff_extras = dict(ds.extras or {})
            solve_meta = {
                "backend": getattr(sol_obj.provenance, "backend", eff_be),
                "formulation": getattr(sol_obj.provenance, "formulation", ""),
                "zin_ohm": {
                    "re": _jfloat(complex(sol_obj.zin).real),
                    "im": _jfloat(complex(sol_obj.zin).imag),
                },
                "power_balance_rel": _jfloat(ff_extras.get("power_balance_rel")),
                "solve_residual_rel": _jfloat(
                    (sol_obj.diagnostics or {}).get("solve_residual_rel")
                ),
            }

        va = audit_validity_envelope(
            doc, f_hz, solution=sol_obj, farfield_extras=ff_extras
        )
        out: dict[str, Any] = json_safe(va.to_dict())
        out["ok"] = True
        out["path"] = str(project_path)
        out["model_hash"] = document_model_hash(doc)
        if solve_meta is not None:
            out["solve"] = solve_meta
        return out
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def em_hardware_benchmarks(
    card_ids: list[str] | None = None,
    include_cross_solver: bool = True,
) -> dict[str, Any]:
    """Run EMFieldBench's published IEEE/NBS/Balanis/Kraus/Mie/Rogers measured-hardware
    validation benchmark suite (AFB-14/15).

    Pass ``card_ids`` (exact card IDs or substring tokens like ``["hw-007", "hw-008"]``)
    to run a subset, or omit to execute all discovered hardware benchmark cards.
    Returns structured PASS/FAIL/REFUSED counts, per-card observables with error bars,
    and a Markdown summary table.
    """
    try:
        from ..benchmarks.hardware import (
            discover_hardware_cards,
            format_hardware_benchmark_markdown,
            run_hardware_benchmarks,
        )
        from ..io.exports import json_safe

        all_paths = discover_hardware_cards()
        selected_paths = all_paths
        if card_ids:
            tokens = [str(t).strip().lower() for t in card_ids if str(t).strip()]
            selected_paths = [
                p for p in all_paths if any(tok in p.stem.lower() for tok in tokens)
            ]
            if not selected_paths:
                raise ValueError(
                    f"no hardware benchmark cards matched {card_ids!r}; "
                    f"available: {[p.stem for p in all_paths]}"
                )
        results = run_hardware_benchmarks(
            selected_paths, run_cross_solver=bool(include_cross_solver)
        )
        n_pass = sum(1 for r in results if r.status == "passed")
        n_fail = sum(1 for r in results if r.status == "failed")
        n_refused = sum(1 for r in results if r.status == "refused")
        n_error = sum(1 for r in results if r.status == "error")
        return json_safe(
            {
                "ok": True,
                "n_cards": len(results),
                "n_pass": n_pass,
                "n_fail": n_fail,
                "n_refused": n_refused,
                "n_error": n_error,
                "all_passed": (n_fail == 0 and n_error == 0),
                "results": [r.to_dict() for r in results],
                "markdown_table": format_hardware_benchmark_markdown(results),
            }
        )
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def em_mie_rcs(
    radius_m: float,
    freq_hz: float,
    eps_r: float = 4.0,
    tan_delta: float = 0.0,
    mu_r: float = 1.0,
    compare_pmchwt: bool = False,
    subdiv: int = 1,
) -> dict[str, Any]:
    """Compute exact analytical Mie scattering RCS for a homogeneous dielectric sphere
    and optionally cross-check against EMFieldBench's 3D PMCHWT MoM solver (AFB-15)."""
    try:
        from ..formulation.pmchwt import (
            build_icosphere_mesh,
            mie_sphere_rcs,
            solve_pmchwt_scattering,
        )
        from ..io.exports import json_safe

        rad = float(radius_m)
        f_hz = float(freq_hz)
        er = float(eps_r)
        td = float(tan_delta)
        mr = float(mu_r)
        if not (math.isfinite(rad) and rad > 0.0):
            raise ValueError(f"radius_m must be finite and > 0, got {radius_m!r}")
        if not (math.isfinite(f_hz) and f_hz > 0.0):
            raise ValueError(f"freq_hz must be finite and > 0, got {freq_hz!r}")
        if not (math.isfinite(er) and er >= 1.0):
            raise ValueError(f"eps_r must be finite and >= 1.0, got {eps_r!r}")
        if not (math.isfinite(td) and td >= 0.0):
            raise ValueError(f"tan_delta must be finite and >= 0.0, got {tan_delta!r}")

        mie = mie_sphere_rcs(f_hz, rad, er, td, mr)
        out: dict[str, Any] = {
            "ok": True,
            "freq_hz": f_hz,
            "radius_m": rad,
            "ka": float(mie.ka),
            "eps_r": er,
            "tan_delta": td,
            "mu_r": mr,
            "mie_monostatic_rcs_m2": float(mie.monostatic_rcs_m2),
            "mie_monostatic_rcs_dbsm": float(mie.monostatic_rcs_dbsm),
            "mie_forward_rcs_m2": float(mie.forward_rcs_m2),
            "mie_forward_rcs_dbsm": float(mie.forward_rcs_dbsm),
            "mie_scattering_cs_m2": float(mie.scattering_cs_m2),
            "mie_absorption_cs_m2": float(mie.absorption_cs_m2),
            "mie_extinction_cs_m2": float(mie.extinction_cs_m2),
        }
        if compare_pmchwt:
            sd = max(0, min(2, int(subdiv)))
            verts, tris = build_icosphere_mesh(rad, subdiv=sd)
            pm = solve_pmchwt_scattering(
                verts, tris, f_hz, eps_r=er, tan_delta=td, mu_r=mr
            )
            out.update(
                {
                    "subdiv": sd,
                    "n_triangles": int(pm.n_triangles),
                    "n_edges": int(pm.n_edges),
                    "n_unknowns": int(pm.n_unknowns),
                    "pmchwt_monostatic_rcs_dbsm": float(pm.monostatic_rcs_dbsm),
                    "delta_monostatic_db": float(
                        pm.monostatic_rcs_dbsm - mie.monostatic_rcs_dbsm
                    ),
                    "pmchwt_forward_rcs_dbsm": float(pm.forward_rcs_dbsm),
                    "delta_forward_db": float(
                        pm.forward_rcs_dbsm - mie.forward_rcs_dbsm
                    ),
                    "pmchwt_scattering_cs_m2": float(pm.scattering_cs_m2),
                    "pmchwt_absorption_cs_m2": float(pm.absorption_cs_m2),
                    "optical_theorem_rel_err": float(pm.optical_theorem_rel_err),
                    "solve_residual_rel": float(pm.solve_residual_rel),
                }
            )
        return json_safe(out)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def em_list_materials(
    query: str | None = None,
    category: str | None = None,
) -> dict[str, Any]:
    """Return EMFieldBench's curated RF dielectric & planar substrate material library (AFB-15).

    Lists citation-backed PCB laminates (Rogers RT/duroid 5880, RO4003C, RO4350B,
    Isola I-Tera MT40, Panasonic Megtron 6, PTFE, FR-4), ceramics (Alumina 99.5%,
    Quartz, High-K DRA), and radome polymers with ``eps_r``, ``tan_delta``,
    ``mu_r``, and nominal thickness for ``multilayer_25d_mom`` and ``pmchwt_rwg``.
    Optional ``query`` / ``category`` filters narrow the returned list.
    """
    try:
        from ..formulation.materials import list_materials

        q = str(query or "").strip().lower()
        cat = str(category or "").strip().lower()
        mats = []
        for m in list_materials():
            if cat and cat not in m.category.lower():
                continue
            if q and not (
                q in m.key.lower()
                or q in m.name_en.lower()
                or q in m.name_ru.lower()
                or q in m.category.lower()
                or q in m.citation.lower()
            ):
                continue
            mats.append(m.to_dict())
        return {
            "ok": True,
            "count": len(mats),
            "materials": mats,
        }
    except Exception as exc:  # noqa: BLE001
        return _err(exc)
