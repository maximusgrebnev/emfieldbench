"""PyInstaller standalone desktop entry point for EMFieldBench.

Default launch (double-click executable or pass a ``.emfb.json`` project path):
opens the PySide6 + PyVista desktop workbench with portable settings, custom
presets, and Matplotlib cache stored next to the executable inside
``EMFieldBench_Data/`` when portable mode is active.

CLI dispatch: when invoked with an EMFieldBench CLI subcommand or ``--cli``,
forwards cleanly to :func:`emfieldbench.cli.main`.

"""
from __future__ import annotations

import multiprocessing
import os
import sys

_CLI_SUBCOMMANDS = frozenset({
    "align",
    "bakeoff",
    "bench",
    "build",
    "check",
    "check-limits",
    "convert",
    "export",
    "farfield",
    "feedline",
    "gui",
    "hw-bench",
    "import-mesh",
    "info",
    "match",
    "materials",
    "mcp",
    "mie-rcs",
    "nearfield",
    "nec-export",
    "new",
    "optimize",
    "param-sweep",
    "pattern-waterfall",
    "presets",
    "radpattern",
    "report",
    "rev",
    "s-params",
    "solve",
    "sweep",
    "tdr",
    "tolerance",
    "trust-audit",
    "verify-mesh",
    "vna-import",
    "-h",
    "--help",
    "--version",
})


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    from emfieldbench.runtime import configure_portable_environment

    configure_portable_environment()
    args = list(sys.argv[1:] if argv is None else argv)

    if args and (args[0] == "--cli" or args[0] in _CLI_SUBCOMMANDS):
        os.environ.setdefault("MPLBACKEND", "Agg")
        cli_args = args[1:] if args[0] == "--cli" else args
        from emfieldbench.cli import main as cli_main

        return int(cli_main(cli_args) or 0)

    from emfieldbench.ui.main_window import run_gui

    project_path = args[0] if args else None
    return int(run_gui(project_path) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
