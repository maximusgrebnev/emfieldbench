"""Regression coverage for Windows fullscreen/OpenGL chart windows."""
from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_windows_fullscreen_border_sets_ws_border(monkeypatch):
    """The native workaround must preserve existing styles and be idempotent."""
    pytest.importorskip("PySide6")
    from emfieldbench.ui import main_window

    get_style = Mock(return_value=0x00010000)
    set_style = Mock(return_value=0x00010000)
    user32 = SimpleNamespace(
        GetWindowLongPtrW=get_style,
        SetWindowLongPtrW=set_style,
    )
    monkeypatch.setattr(main_window.sys, "platform", "win32")
    monkeypatch.setattr(
        main_window.ctypes,
        "WinDLL",
        lambda *args, **kwargs: user32,
        raising=False,
    )
    handle = SimpleNamespace(winId=lambda: 0x1234)
    widget = SimpleNamespace(windowHandle=lambda: handle)

    assert main_window._ensure_windows_fullscreen_border(widget) is True
    get_style.assert_called_once_with(0x1234, main_window._WINDOWS_GWL_STYLE)
    set_style.assert_called_once_with(
        0x1234,
        main_window._WINDOWS_GWL_STYLE,
        0x00010000 | main_window._WINDOWS_WS_BORDER,
    )

    # A second WinIdChange notification must not rewrite the native style.
    get_style.return_value |= main_window._WINDOWS_WS_BORDER
    assert main_window._ensure_windows_fullscreen_border(widget) is True
    set_style.assert_called_once()


def test_detached_fullscreen_controls_and_win_id_workaround(monkeypatch):
    """Detached fullscreen keeps chart controls wired and reapplies the border."""
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from emfieldbench.ui import main_window

    app = QApplication.instance() or QApplication([])
    orig_ensure_border = main_window._ensure_windows_fullscreen_border
    border_calls = []

    def _spy_border(widget):
        border_calls.append(widget)
        return orig_ensure_border(widget)

    monkeypatch.setattr(
        main_window,
        "_ensure_windows_fullscreen_border",
        _spy_border,
    )
    win = main_window.build_main_window(auto_compute=False)

    def choose(combo, data):
        combo.showPopup()
        app.processEvents()
        view = combo.view()
        row = combo.findData(data)
        assert row >= 0
        index = combo.model().index(row, combo.modelColumn())
        view.scrollTo(index)
        app.processEvents()
        rect = view.visualRect(index)
        assert rect.isValid() and not rect.isEmpty()
        QTest.mouseClick(
            view.viewport(), Qt.MouseButton.LeftButton, pos=rect.center()
        )
        app.processEvents()
        assert combo.currentData() == data
        assert not view.isVisible()

    try:
        win.show()
        app.processEvents()
        win._set_3d_mode_ui("pattern")
        tab_index = next(
            i for i in range(win.tabs_out.count())
            if win.tabs_out.tabText(i) == "3D View"
        )
        win.tabs_out.setCurrentIndex(tab_index)
        win.set_chart_detached(True)
        win.set_chart_fullscreen(True)
        app.processEvents()

        chart_window = win._chart_window
        assert chart_window.isAncestorOf(win.pane_right)
        assert win.v3d_cmap_combo.isEnabled()
        assert win.v3d_step_combo.isEnabled()
        assert chart_window in border_calls

        # Native handle recreation during fullscreen must reapply the workaround.
        border_calls.clear()
        chart_window.event(QEvent(QEvent.Type.WinIdChange))
        assert border_calls == [chart_window]

        choose(win.v3d_cmap_combo, "plasma")
        assert win.viewport.display_options["cmap"] == "plasma"
        choose(win.v3d_step_combo, 1.0)
        assert win._preferred_3d_step_deg == 1.0

        tabbar = win.tabs_out.tabBar()
        QTest.mouseClick(
            tabbar,
            Qt.MouseButton.LeftButton,
            pos=tabbar.tabRect(2).center(),
        )
        app.processEvents()
        assert win.tabs_out.currentIndex() == 2
    finally:
        win.close()
        app.processEvents()
