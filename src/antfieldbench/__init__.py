"""AntFieldBench — open-source wire-antenna MoM modeling & analysis bench.

Headless core rule: only ``numpy``/``scipy``/``matplotlib`` in everything
except :mod:`antfieldbench.ui` (AGENTS.md §1).
"""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("antfieldbench")
except PackageNotFoundError:  # pragma: no cover - editable / uninstalled tree
    __version__ = "0.1.1"

__all__ = ["__version__"]
