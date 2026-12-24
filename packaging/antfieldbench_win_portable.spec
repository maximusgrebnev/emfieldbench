# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for AntFieldBench Portable (Windows x64 .exe & folder).

Usage (from repository root on Windows):
    pyinstaller --clean --noconfirm packaging/antfieldbench_win_portable.spec

Environment variables:
    ANTFIELDBENCH_BUNDLE_MODE  "onefile" (default) or "onedir"
    ANTFIELDBENCH_EXE_NAME     Override output executable name ("AntFieldBench")
    ANTFIELDBENCH_BUNDLE_CUDA  Set to "1" to include CuPy/CUDA (large bundle)

Pattern adapted from FilterBench (Apache-2.0).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
SRC = ROOT / "src"
ASSETS = SRC / "antfieldbench" / "ui" / "assets"
ICON_ICO = ASSETS / "antfieldbench_icon.ico"
VERSION_FILE = ROOT / "packaging" / "version_info.txt"

BUNDLE_MODE = os.environ.get("ANTFIELDBENCH_BUNDLE_MODE", "onefile").strip().lower()
EXE_NAME = os.environ.get("ANTFIELDBENCH_EXE_NAME", "AntFieldBench").strip() or "AntFieldBench"
BUNDLE_CUDA = os.environ.get("ANTFIELDBENCH_BUNDLE_CUDA", "").strip() == "1"

datas = [
    (str(ASSETS), "antfieldbench/ui/assets"),
    (str(ROOT / "LICENSE"), "."),
    (str(ROOT / "NOTICE"), "."),
    (str(ROOT / "README.md"), "."),
]
# Bundle Matplotlib fonts (DejaVuSans Unicode symbols for VTK 3D labels) & PyVista data
datas += collect_data_files("matplotlib", includes=["mpl-data/**/*"])
datas += collect_data_files("pyvista")

hiddenimports = [
    "antfieldbench",
    "antfieldbench.cli",
    "antfieldbench.runtime",
    "antfieldbench.ui.main_window",
    "antfieldbench.ui.viewport_qt",
    "antfieldbench.ui.view3d",
    "matplotlib.backends.backend_qtagg",
    "matplotlib.backends.backend_pdf",
    "matplotlib.backends.backend_svg",
    "matplotlib.backends.backend_agg",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtSvg",
    "PySide6.QtSvgWidgets",
    "pyvista",
    "pyvistaqt",
    "scipy.special._ufuncs_cxx",
    "scipy.linalg.cython_blas",
    "scipy.linalg.cython_lapack",
]
hiddenimports += collect_submodules("antfieldbench")
hiddenimports += collect_submodules("vtkmodules")

excludes = [
    "tkinter",
    "_tkinter",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
    "_pytest",
    "PySide6.QtWebEngine",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebChannel",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQuick3D",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DExtras",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtLocation",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtGraphs",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtDesigner",
    "PySide6.QtHelp",
]
if not BUNDLE_CUDA:
    excludes += ["cupy", "cupy_backends"]

a = Analysis(
    [str(ROOT / "packaging" / "antfieldbench_entry.py")],
    pathex=[str(SRC)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={
        "matplotlib": {"backends": ["QtAgg", "Agg", "pdf", "svg"]},
    },
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

if sys.platform == "win32" and not ICON_ICO.is_file():
    raise FileNotFoundError(f"Required Windows icon missing: {ICON_ICO}")
icon_arg = str(ICON_ICO) if (sys.platform == "win32" and ICON_ICO.is_file()) else None
version_arg = str(VERSION_FILE) if (sys.platform == "win32" and VERSION_FILE.is_file()) else None

if BUNDLE_MODE == "onedir":
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name=EXE_NAME,
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        disable_windowed_traceback=False,
        icon=icon_arg,
        version=version_arg,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name=EXE_NAME,
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.datas,
        [],
        name=EXE_NAME,
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        upx_exclude=[],
        runtime_tmpdir=None,
        console=False,
        disable_windowed_traceback=False,
        icon=icon_arg,
        version=version_arg,
    )
