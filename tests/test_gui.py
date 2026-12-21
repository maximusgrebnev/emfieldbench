"""GUI smoke tests (offscreen). Skipped entirely when PySide6 absent —
CPU-only installs must never need the GUI extra (AGENTS.md §1.6).

M8d: the M0 skeleton grew into the workbench; the workbench itself is
gated in test_m8d_gui.py — this file keeps the two M0 invariants:
the window builds offscreen, and PySide6 never leaks into the
headless core."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PySide6")


def test_workbench_window_builds_offscreen():
    from PySide6.QtWidgets import QApplication

    from antfieldbench.ui.main_window import build_main_window

    _app = QApplication.instance() or QApplication([])  # keep singleton alive
    win = build_main_window("/tmp/example.afb.json")
    try:
        title = win.windowTitle()
        assert "AntFieldBench" in title
        assert "workbench" in title  # M0 skeleton replaced at M8d
        assert win.centralWidget() is not None
    finally:
        win.close()


def test_pyside6_not_imported_outside_ui():
    """Core import surface must not pull PySide6 (headless-core rule)."""
    import subprocess
    import sys

    code = (
        "import sys, antfieldbench, antfieldbench.cli, antfieldbench.io.project, "
        "antfieldbench.model.document, antfieldbench.solver.protocol, "
        "antfieldbench.io.report, antfieldbench.analysis.hfcalc; "
        "leaked = [m for m in ('PySide6', 'pyvista', 'pyvistaqt', 'vtk') "
        "if m in sys.modules]; sys.exit(1 if leaked else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True)
    assert result.returncode == 0, result.stderr.decode()
