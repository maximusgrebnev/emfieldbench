"""Unified headless tool registry & OpenAI schemas for AntFieldBench AI/MCP."""
from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any, get_type_hints

from .tools_core import (
    af_build_template,
    af_check_limits,
    af_inspect_project,
    af_load_preset,
    af_match,
    af_optimize,
    af_rev_branch,
    af_rev_commit,
    af_solve,
    af_sweep,
    af_update_geometry,
)
from .tools_extended import (
    af_align,
    af_edit_antenna,
    af_list_catalog,
    af_s_params,
    af_set_limits,
    af_tdr,
    af_tolerance,
    af_vna_import,
)

REQUIRED_TOOL_NAMES: tuple[str, ...] = (
    "af_build_template",
    "af_load_preset",
    "af_inspect_project",
    "af_update_geometry",
    "af_solve",
    "af_sweep",
    "af_match",
    "af_optimize",
    "af_check_limits",
    "af_rev_branch",
    "af_rev_commit",
)

EXTENDED_TOOL_NAMES: tuple[str, ...] = (
    "af_list_catalog",
    "af_edit_antenna",
    "af_set_limits",
    "af_s_params",
    "af_tolerance",
    "af_tdr",
    "af_vna_import",
    "af_align",
)

ALL_TOOL_FUNCTIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "af_build_template": af_build_template,
    "af_load_preset": af_load_preset,
    "af_inspect_project": af_inspect_project,
    "af_update_geometry": af_update_geometry,
    "af_solve": af_solve,
    "af_sweep": af_sweep,
    "af_match": af_match,
    "af_optimize": af_optimize,
    "af_check_limits": af_check_limits,
    "af_rev_branch": af_rev_branch,
    "af_rev_commit": af_rev_commit,
    "af_list_catalog": af_list_catalog,
    "af_edit_antenna": af_edit_antenna,
    "af_set_limits": af_set_limits,
    "af_s_params": af_s_params,
    "af_tolerance": af_tolerance,
    "af_tdr": af_tdr,
    "af_vna_import": af_vna_import,
    "af_align": af_align,
}

MUTATING_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "af_build_template",
        "af_load_preset",
        "af_update_geometry",
        "af_edit_antenna",
        "af_match",
        "af_optimize",
        "af_set_limits",
        "af_rev_branch",
        "af_rev_commit",
        "af_align",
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
        if name == "af_list_catalog" and pname == "kind":
            schema = {
                "type": "string",
                "enum": [
                    "all",
                    "templates",
                    "presets",
                    "grounds",
                    "guides",
                    "methodology",
                    "workflows",
                    "template_specs",
                ],
            }
        elif name == "af_set_limits" and pname == "rules":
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
    fn = ALL_TOOL_FUNCTIONS.get(str(name or "").strip())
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
    "af_align",
    "af_build_template",
    "af_check_limits",
    "af_edit_antenna",
    "af_inspect_project",
    "af_list_catalog",
    "af_load_preset",
    "af_match",
    "af_optimize",
    "af_rev_branch",
    "af_rev_commit",
    "af_s_params",
    "af_set_limits",
    "af_solve",
    "af_sweep",
    "af_tdr",
    "af_tolerance",
    "af_update_geometry",
    "af_vna_import",
    "dispatch_tool",
]
