"""Headless MCP server for AntFieldBench (AFB-10).

Pure headless: no PySide6 / PyVista / VTK / matplotlib imports.
The ``mcp`` package is optional (``ai`` extra); when it is missing,
:func:`main` prints the install hint to stderr and returns exit code 2.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from antfieldbench.ai.guides import (
    MCP_GUIDE_RESOURCES,
    MCP_WORKFLOW_PROMPTS,
    design_optimal_antenna,
    design_subarray,
    make_cp,
    scale_band,
    sweep_bw,
    tune_match,
    wideband_patch,
)

__all__ = [
    "MCP_INSTALL_HINT",
    "_import_mcp_server_cls",
    "create_mcp_server",
    "design_optimal_antenna",
    "design_subarray",
    "main",
    "make_cp",
    "scale_band",
    "sweep_bw",
    "tune_match",
    "wideband_patch",
]

MCP_INSTALL_HINT = "MCP support requires the 'ai' extra: uv sync --extra ai"


def _import_mcp_server_cls() -> Any:
    """Return the MCP server class, supporting mcp 2.x and 1.x.

    Tries ``mcp.server.mcpserver.MCPServer`` first, then
    ``mcp.server.fastmcp.FastMCP``. Raises ``ImportError`` with
    :data:`MCP_INSTALL_HINT` when neither is available.
    """
    try:
        from mcp.server.mcpserver import MCPServer

        return MCPServer
    except ImportError:
        pass
    try:
        from mcp.server.fastmcp import FastMCP

        return FastMCP
    except ImportError as exc:
        raise ImportError(MCP_INSTALL_HINT) from exc


def _register_tool(srv: Any, fn: Any) -> None:
    add_tool = getattr(srv, "add_tool", None)
    if callable(add_tool):
        add_tool(fn)
        return
    tool_decorator = getattr(srv, "tool", None)
    if callable(tool_decorator):
        tool_decorator()(fn)
        return
    raise TypeError(f"{type(srv).__name__} supports neither add_tool nor tool()")


def _register_prompt(srv: Any, fn: Any) -> None:
    prompt_decorator = getattr(srv, "prompt", None)
    if callable(prompt_decorator):
        prompt_decorator()(fn)
        return
    add_prompt = getattr(srv, "add_prompt", None)
    if callable(add_prompt):
        add_prompt(fn)


def _register_resource(
    srv: Any,
    uri: str,
    *,
    name: str,
    title: str,
    description: str,
    fn: Any,
) -> None:
    res_decorator = getattr(srv, "resource", None)
    if not callable(res_decorator):
        return
    try:
        res_decorator(
            uri,
            name=name,
            title=title,
            description=description,
            mime_type="text/markdown",
        )(fn)
    except TypeError:
        try:
            res_decorator(
                uri,
                name=name,
                description=description,
                mime_type="text/markdown",
            )(fn)
        except TypeError:
            res_decorator(uri)(fn)


def create_mcp_server(*, include_extended: bool = True) -> Any:
    """Create an MCP server exposing AntFieldBench tools, guide resources, and workflow prompts.

    Registers the 11 required tools from ``antfieldbench.ai.tools`` and,
    when ``include_extended`` is true (default), all 8 extended tools, plus
    the universal RF engineering guide resources (``antfieldbench://guides/*``)
    and parameterized workflow prompts.
    """
    from antfieldbench.ai.client import ANTENNA_COPILOT_SYSTEM_PROMPT
    from antfieldbench.ai.tools import EXTENDED_TOOL_NAMES, REQUIRED_TOOL_NAMES

    server_cls = _import_mcp_server_cls()
    try:
        srv = server_cls("AntFieldBench", instructions=ANTENNA_COPILOT_SYSTEM_PROMPT)
    except TypeError:
        srv = server_cls("AntFieldBench")

    import antfieldbench.ai.tools as tools_module

    for name in REQUIRED_TOOL_NAMES:
        _register_tool(srv, getattr(tools_module, name))
    if include_extended:
        for name in EXTENDED_TOOL_NAMES:
            _register_tool(srv, getattr(tools_module, name))

    for uri, r_name, r_title, r_desc, r_fn in MCP_GUIDE_RESOURCES:
        _register_resource(
            srv,
            uri,
            name=r_name,
            title=r_title,
            description=r_desc,
            fn=r_fn,
        )

    for prompt_fn in MCP_WORKFLOW_PROMPTS:
        _register_prompt(srv, prompt_fn)

    return srv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="antfieldbench-mcp")
    parser.add_argument(
        "--core-only",
        action="store_true",
        help="expose only the 11 core AFB-10 tools (default: all 19)",
    )
    args = parser.parse_args(argv)
    try:
        _import_mcp_server_cls()
    except ImportError:
        print(MCP_INSTALL_HINT, file=sys.stderr)
        return 2
    create_mcp_server(include_extended=not args.core_only).run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
