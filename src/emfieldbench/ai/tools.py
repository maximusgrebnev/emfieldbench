"""Unified headless tool registry & OpenAI schemas for EMFieldBench AI/MCP."""
from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any, get_type_hints

from .tools_core import (
    em_build_template,
    em_check_limits,
    em_inspect_project,
    em_load_preset,
    em_match,
    em_optimize,
    em_rev_branch,
    em_rev_commit,
    em_solve,
    em_sweep,
    em_update_geometry,
)
from .tools_extended import (
    em_align,
    em_corporate_feed,
    em_edit_antenna,
    em_hardware_benchmarks,
    em_import_cad_mesh,
    em_list_catalog,
    em_list_materials,
    em_mie_rcs,
    em_s_params,
    em_set_limits,
    em_tdr,
    em_tolerance,
    em_validity_audit,
    em_verify_mesh,
    em_vna_import,
)

REQUIRED_TOOL_NAMES: tuple[str, ...] = (
    "em_build_template",
    "em_load_preset",
    "em_inspect_project",
    "em_update_geometry",
    "em_solve",
    "em_sweep",
    "em_match",
    "em_optimize",
    "em_check_limits",
    "em_rev_branch",
    "em_rev_commit",
)

EXTENDED_TOOL_NAMES: tuple[str, ...] = (
    "em_list_catalog",
    "em_edit_antenna",
    "em_import_cad_mesh",
    "em_set_limits",
    "em_s_params",
    "em_tolerance",
    "em_tdr",
    "em_vna_import",
    "em_align",
    "em_corporate_feed",
    "em_verify_mesh",
    "em_validity_audit",
    "em_hardware_benchmarks",
    "em_list_materials",
    "em_mie_rcs",
)

ALL_TOOL_FUNCTIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "em_build_template": em_build_template,
    "em_load_preset": em_load_preset,
    "em_inspect_project": em_inspect_project,
    "em_update_geometry": em_update_geometry,
    "em_solve": em_solve,
    "em_sweep": em_sweep,
    "em_match": em_match,
    "em_optimize": em_optimize,
    "em_check_limits": em_check_limits,
    "em_rev_branch": em_rev_branch,
    "em_rev_commit": em_rev_commit,
    "em_list_catalog": em_list_catalog,
    "em_edit_antenna": em_edit_antenna,
    "em_import_cad_mesh": em_import_cad_mesh,
    "em_set_limits": em_set_limits,
    "em_s_params": em_s_params,
    "em_tolerance": em_tolerance,
    "em_tdr": em_tdr,
    "em_vna_import": em_vna_import,
    "em_align": em_align,
    "em_corporate_feed": em_corporate_feed,
    "em_verify_mesh": em_verify_mesh,
    "em_validity_audit": em_validity_audit,
    "em_hardware_benchmarks": em_hardware_benchmarks,
    "em_list_materials": em_list_materials,
    "em_mie_rcs": em_mie_rcs,
}

MUTATING_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "em_build_template",
        "em_load_preset",
        "em_import_cad_mesh",
        "em_update_geometry",
        "em_edit_antenna",
        "em_match",
        "em_optimize",
        "em_set_limits",
        "em_rev_branch",
        "em_rev_commit",
        "em_align",
        "em_corporate_feed",
    }
)


def _py_type_to_json_schema(ann: Any) -> dict[str, Any]:
    text = str(ann or "")
    low = text.lower()
    if "bool" in low:
        return {"type": "boolean"}
    if "int" in low and "float" not in low:
        return {"type": "integer"}
    if "float" in low:
        return {"type": "number"}
    if "list" in low:
        return {"type": "array", "items": {}}
    if "dict" in low:
        return {"type": "object"}
    return {"type": "string"}


def _build_openai_schema(name: str, fn: Callable[..., Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn)
    except Exception:  # noqa: BLE001
        hints = {}
    props: dict[str, Any] = {}
    required: list[str] = []
    for pname, param in sig.parameters.items():
        ann = hints.get(pname, param.annotation)
        schema = _py_type_to_json_schema(ann)
        if name == "em_list_catalog" and pname == "kind":
            schema = {
                "type": "string",
                "enum": [
                    "all",
                    "templates",
                    "presets",
                    "grounds",
                    "materials",
                    "guides",
                    "methodology",
                    "optimization",
                    "workflows",
                    "template_specs",
                    "dielectrics_and_trust",
                ],
            }
        elif name == "em_edit_antenna" and pname == "action":
            schema = {
                "type": "string",
                "enum": [
                    "scale",
                    "translate",
                    "rotate",
                    "set_ground",
                    "set_substrate",
                    "set_zref",
                    "load_file",
                    "add_wire",
                    "delete_wires",
                    "add_load",
                    "clear_loads",
                    "update_surface_params",
                ],
            }
        elif name == "em_hardware_benchmarks" and pname == "card_ids":
            schema = {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Optional card ID substrings (e.g. ['hw-007', 'hw-008']); "
                    "omit to run all hardware benchmark cards."
                ),
            }
        elif name == "em_set_limits" and pname == "rules":
            schema = {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "metric": {
                            "type": "string",
                            "enum": ["swr", "gain_dbi", "fb_db", "r_ohm", "x_ohm"],
                        },
                        "op": {"type": "string", "enum": ["<=", ">="]},
                        "threshold": {"type": "number"},
                        "f_min_hz": {"type": "number"},
                        "f_max_hz": {"type": "number"},
                    },
                    "required": ["metric", "op", "threshold"],
                },
            }
        elif name == "em_optimize" and pname == "objective":
            schema = {
                "type": "string",
                "enum": ["swr", "swr_gain", "gain", "cp", "limits"],
            }
        elif name == "em_optimize" and pname == "params":
            schema = {
                "type": "array",
                "description": (
                    "Bounded parameters to optimize. For 3D surfaces / imported CAD meshes: "
                    "{name, lo, hi} (imported_mesh: scale_x, scale_y, scale_z, scale_xy, "
                    "scale_uniform, altitude_m; parametric templates: patch_l_m, "
                    "feed_offset_frac, chamfer_m, height_m, etc.). For wires: "
                    "{wire_id, endpoint, axis, lo, hi}."
                ),
                "items": {"type": "object"},
            }
        if param.default is inspect.Parameter.empty:
            required.append(pname)
        props[pname] = schema
    doc = " ".join((inspect.getdoc(fn) or name).split())
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": doc,
            "parameters": {
                "type": "object",
                "properties": props,
                "required": required,
            },
        },
    }


OPENAI_TOOL_SCHEMAS: list[dict[str, Any]] = [
    _build_openai_schema(name, fn) for name, fn in ALL_TOOL_FUNCTIONS.items()
]


def dispatch_tool(
    name: str, arguments: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Invoke any registered AI/MCP tool by name with safe error enveloping."""
    key = str(name or "").strip()
    fn = ALL_TOOL_FUNCTIONS.get(key)
    if fn is None and key.startswith("af_"):
        fn = ALL_TOOL_FUNCTIONS.get("em_" + key[3:])
    if fn is None:
        return {
            "ok": False,
            "error": f"unknown tool {name!r}",
            "error_type": "KeyError",
            "available_tools": list(ALL_TOOL_FUNCTIONS),
        }
    kwargs = dict(arguments or {})
    try:
        return fn(**kwargs)
    except TypeError as exc:
        return {
            "ok": False,
            "error": f"invalid arguments for {name}: {exc}",
            "error_type": "TypeError",
        }


__all__ = [
    "ALL_TOOL_FUNCTIONS",
    "EXTENDED_TOOL_NAMES",
    "MUTATING_TOOL_NAMES",
    "OPENAI_TOOL_SCHEMAS",
    "REQUIRED_TOOL_NAMES",
    "em_align",
    "em_build_template",
    "em_check_limits",
    "em_corporate_feed",
    "em_edit_antenna",
    "em_hardware_benchmarks",
    "em_import_cad_mesh",
    "em_inspect_project",
    "em_list_catalog",
    "em_list_materials",
    "em_load_preset",
    "em_match",
    "em_mie_rcs",
    "em_optimize",
    "em_rev_branch",
    "em_rev_commit",
    "em_s_params",
    "em_set_limits",
    "em_solve",
    "em_sweep",
    "em_tdr",
    "em_tolerance",
    "em_update_geometry",
    "em_validity_audit",
    "em_verify_mesh",
    "em_vna_import",
    "dispatch_tool",
]
