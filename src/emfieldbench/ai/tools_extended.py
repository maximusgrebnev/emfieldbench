"""Extended 9 editor, CAD import, fine-tuning & full-workbench AI/MCP tools (headless).

Shared by both Mode 1 (internal GUI AI Copilot) and Mode 2 (external MCP
server) so external harnesses like OpenCode have full access to antenna
catalog discovery, CAD .stl/.obj import, CAD editing, limits encoding,
multi-port S-params/MIMO, tolerance Monte Carlo, TDR, NanoVNA .s1p import,
and vector alignment.
"""
from __future__ import annotations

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
from ..model.errors import MeshValidationError
from ..model.ground_presets import GROUND_PRESETS
from ..model.hashing import document_model_hash
from ..presets import all_presets
from .guides import (
    ANTENNA_METHODOLOGY_INSTRUCTIONS,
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
    _validate_doc_guards,
)

__all__ = [
    "em_align",
    "em_edit_antenna",
    "em_list_catalog",
    "em_s_params",
    "em_set_limits",
    "em_tdr",
    "em_tolerance",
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
    """List antenna templates (with guard bounds), presets, grounds, or RF design guides.

    Allowed ``kind`` values: ``all``, ``templates``, ``presets``, ``grounds``,
    ``guides``, ``methodology``, ``optimization``, ``workflows``,
    ``template_specs``.
    """
    try:
        k = str(kind or "all").strip().lower()
        q = str(query or "").strip().lower()
        out: dict[str, Any] = {"ok": True, "kind": k}

        if k in ("all", "templates"):
            wire_tpls = sorted(t for t in TEMPLATE_BUILDERS if t != "surface")
            surf_tpls = sorted(SURFACE_TEMPLATES)
            if q:
                wire_tpls = [t for t in wire_tpls if q in t.lower()]
                surf_tpls = [t for t in surf_tpls if q in t.lower()]
            out["wire_templates"] = wire_tpls
            out["surface_templates"] = surf_tpls
            if k == "templates":
                out["surface_param_specs"] = _surface_param_specs_dict(q)

        if k in ("all", "presets"):
            presets_out = []
            for p in all_presets():
                key = str(p.get("key", ""))
                title = str(p.get("title", ""))
                group = str(p.get("group", ""))
                if q and q not in f"{key} {title} {group}".lower():
                    continue
                presets_out.append(
                    {
                        "key": key,
                        "title": title,
                        "group": group,
                        "freq_mhz": _jfloat(p.get("freq_mhz")),
                    }
                )
            out["presets"] = presets_out
            out["preset_count"] = len(presets_out)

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
            ]
            out["methodology_summary"] = ANTENNA_METHODOLOGY_INSTRUCTIONS

        if k == "methodology":
            out["methodology_guide_md"] = render_methodology_guide()
        elif k == "optimization":
            out["optimization_guide_md"] = render_optimization_guide()
        elif k == "workflows":
            out["workflows_guide_md"] = render_workflows_guide()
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
            if not guides_map:
                guides_map = {
                    "methodology": render_methodology_guide(),
                    "optimization": render_optimization_guide(),
                    "templates": render_templates_guide(),
                    "workflows": render_workflows_guide(),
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
    validation. Allowed actions: scale, translate, rotate, set_ground, set_zref,
    load_file, add_wire, delete_wires, add_load, clear_loads, update_surface_params."""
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
        else:
            raise ValueError(
                f"unknown action {action!r}; expected one of scale, translate, "
                "rotate, set_ground, set_zref, load_file, add_wire, delete_wires, "
                "add_load, clear_loads, update_surface_params"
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
) -> dict[str, Any]:
    """Compute N-port S-parameters, active SWR, and optional MIMO ECC/TARC."""
    try:
        doc = load_project(project_path)
        freq = float(doc.meta.freq_hz if freq_hz is None else freq_hz)
        eff_backend = _resolve_backend(doc, backend)
        if include_mimo:
            s_res, mimo = compute_mimo_from_doc(doc, freq, backend_name=eff_backend)
        else:
            s_res = compute_s_params(doc, freq, backend_name=eff_backend)
            mimo = None
        s_db = [[_jfloat(v) for v in row] for row in s_res.s_db()]
        out: dict[str, Any] = {
            "ok": True,
            "freq_hz": freq,
            "n_ports": int(s_res.n_ports),
            "zref_ohm": float(s_res.zref_ohm),
            "s_db": s_db,
            "active_swr": [_jfloat(v) for v in s_res.active_swr],
        }
        if mimo is not None:
            out["tarc"] = _jfloat(mimo.tarc)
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


def em_align(
    project_path: str,
    weights: str,
    freq_hz: float | None = None,
    apply_out_path: str | None = None,
    backend: str = "galerkin_pws",
) -> dict[str, Any]:
    """Superpose cached per-port fields for complex weights (e.g. '1@0deg,1@90deg')."""
    try:
        doc = load_project(project_path)
        freq = float(doc.meta.freq_hz if freq_hz is None else freq_hz)
        eff_backend = _resolve_backend(doc, backend)
        basis = build_alignment_basis(doc, freq, backend_name=eff_backend, step_deg=5.0)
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
        w_vals = parse_weights_string(",".join(parts), basis.n_ports)
        phases = phases_from_weights(w_vals, base_weights=basis.base_weights)
        sup = basis.evaluate(phases)
        applied_path: str | None = None
        if apply_out_path:
            new_doc = apply_phases_to_document(doc, phases, freq)
            applied_path = str(save_project(new_doc, apply_out_path))
        return {
            "ok": True,
            "freq_hz": freq,
            "n_ports": int(basis.n_ports),
            "max_gain_dbi": _jfloat(sup.max_gain_dbi),
            "max_zenith_deg": _jfloat(sup.max_zenith_deg),
            "max_azimuth_deg": _jfloat(sup.max_azimuth_deg),
            "p_acc_w": _jfloat(sup.p_acc_w),
            "applied_path": applied_path,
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
