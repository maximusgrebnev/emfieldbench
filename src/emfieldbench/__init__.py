"""EMFieldBench — open-source full-wave EM & antenna MoM workbench.

Headless core rule: only ``numpy``/``scipy``/``matplotlib`` in everything
except :mod:`emfieldbench.ui` (AGENTS.md §1).
"""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("emfieldbench")
except PackageNotFoundError:  # pragma: no cover - editable / uninstalled tree
    __version__ = "0.3.0"

__all__ = ["__version__"]
