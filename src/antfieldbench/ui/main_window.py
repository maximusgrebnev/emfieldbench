"""Minimal PySide6 application skeleton (M0).

The full workbench — geometry table, 3D viewport, Calculate/Plots/FarField/
NearField windows, wire/element editors, optimizer, compare, EN/RU i18n —
arrives at M8 (PLAN.md §7, docs/ARCHITECTURE.md §7).

PySide6 is imported lazily inside functions so the headless core and CLI
never depend on it (AGENTS.md §1).
"""
from __future__ import annotations

import sys

from .. import __version__
from ..model.document import SCHEMA_ID


def build_main_window(project_path: str | None = None):
    """Construct the skeleton main window (caller owns the QApplication)."""
    from PySide6.QtWidgets import QLabel, QMainWindow

    win = QMainWindow()
    win.setWindowTitle(f"AntFieldBench {__version__} — M0 skeleton")
    label = QLabel(
        "AntFieldBench M0 scaffold.\n\n"
        "The solver (M1), fields & sweeps (M2), and the full workbench (M8) "
        "are described in PLAN.md and docs/FEATURE_PARITY.md.\n"
        "Create and inspect projects with the CLI:  antfieldbench new / check / info",
    )
    label.setMargin(24)
    win.setCentralWidget(label)
    win.statusBar().showMessage(f"schema {SCHEMA_ID} · project: {project_path or '(none)'}")
    win.resize(900, 600)
    return win


def run_gui(project_path: str | None = None) -> int:
    """Launch the skeleton GUI. Returns a process exit code."""
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        print(
            'error: GUI requires the optional "gui" extra — install with: '
            'pip install "antfieldbench[gui]"',
            file=sys.stderr,
        )
        return 2
    app = QApplication.instance() or QApplication(sys.argv[:1])
    win = build_main_window(project_path)
    win.show()
    return int(app.exec())
