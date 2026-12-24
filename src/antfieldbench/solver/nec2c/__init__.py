"""Strategy H (M2e spike): external NEC-2 engine adapter — nec2c CLI.

An *independent comparison source within its documented model class*
(PLAN.md §4 Strategy H): this package never links or redistributes NEC
code — it translates an :class:`AntennaDocument` into NEC input cards in
the **nec2c free-format dialect** (see :mod:`.cardgen`), runs a
user-installed ``nec2c`` binary as a subprocess, parses the punch output
(:mod:`.punch`) and maps it onto the canonical :class:`Solution`.
Provenance always records the external engine — nothing from nec2c is
presented as an AFB result.

Spike envelope (all gaps are honest refusals naming their milestone):
straight wires with explicit uniform ``seg > 0``, single source (C/B/E
pulse bookkeeping on uniform odd-N grids), single antenna, no loads,
``free`` / ``perfect`` / single-layer ``real`` ground (GN 0 / GN 2 by
``setup.ground_impedance_mode``), ``add_height_m == 0``,
``virtual_ground == False``.
"""
from .backend import Nec2cBackend
from .cardgen import nec_card
from .engine import (
    ENV_VAR,
    Nec2cNotFound,
    Nec2cPunchRunError,
    configure_tool_paths,
    engine_status,
    engine_version,
    find_engine,
    get_tool_paths,
    install_nec2c,
    is_engine_installed,
    managed_engine_path,
    remove_nec2c,
    resolve_tool_path,
    run_engine,
)
from .punch import Nec2cPunchError, parse_punch

__all__ = [
    "ENV_VAR",
    "Nec2cBackend",
    "Nec2cNotFound",
    "Nec2cPunchError",
    "Nec2cPunchRunError",
    "configure_tool_paths",
    "engine_status",
    "engine_version",
    "find_engine",
    "get_tool_paths",
    "install_nec2c",
    "is_engine_installed",
    "managed_engine_path",
    "nec_card",
    "parse_punch",
    "remove_nec2c",
    "resolve_tool_path",
    "run_engine",
]
