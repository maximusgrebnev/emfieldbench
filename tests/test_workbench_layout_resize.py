"""Regression coverage for fitted-window workbench layout transitions."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402


def test_layout_sequence_keeps_fitted_window_height() -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from antfieldbench.ui.main_window import build_main_window

    app = QApplication.instance() or QApplication([])
    win = build_main_window(auto_compute=False)
    try:
        win.resize(1280, 720)
        win.show()
        app.processEvents()
        initial_height = win.height()

        for button in (
            win.btn_split,
            win.btn_stack,
            win.btn_model,
            win.btn_chart,
        ):
            button.click()
            QTest.qWait(40)
            app.processEvents()
            assert win.height() == initial_height, (
                button.objectName(), initial_height, win.height()
            )

        assert win.pane_right.isVisible()
        assert win.pane_right.height() > 0
        assert win.pane_right.y() >= 0
        assert (
            win.pane_right.y() + win.pane_right.height()
            <= win.panes.height()
        )
    finally:
        win.close()
        app.processEvents()
