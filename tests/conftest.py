"""Shared pytest configuration for headless and cross-platform Qt tests.

On Windows with ``QT_QPA_PLATFORM=offscreen``, PySide6 wheels do not ship a
``lib/fonts`` directory so Qt falls back to 12px square placeholder glyph
metrics unless ``QT_QPA_FONTDIR`` is set. Point it to the OS Fonts folder (or
Matplotlib's bundled TrueType fonts) before any ``QApplication`` starts.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _configure_windows_offscreen_fonts() -> None:
    if sys.platform != "win32":
        return
    if os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
        return
    if os.environ.get("QT_QPA_FONTDIR"):
        return
    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    if win_fonts.is_dir():
        os.environ["QT_QPA_FONTDIR"] = str(win_fonts)
        return
    try:
        import matplotlib

        mpl_ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        if mpl_ttf.is_dir():
            os.environ["QT_QPA_FONTDIR"] = str(mpl_ttf)
    except Exception:
        pass


_configure_windows_offscreen_fonts()
