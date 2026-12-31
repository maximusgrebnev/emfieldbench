# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for EMFieldBench Linux (portable folder / AppImage / ELF).

Usage (from repository root on Linux):
    pyinstaller --clean --noconfirm packaging/emfieldbench_linux.spec

Environment variables:
    EMFIELDBENCH_BUNDLE_MODE  "onedir" (default, for .tar.gz & AppImage) or "onefile"
    EMFIELDBENCH_EXE_NAME     Override output executable name ("EMFieldBench")
    EMFIELDBENCH_BUNDLE_CUDA  Set to "1" to include CuPy/CUDA (large bundle)

"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
SRC = ROOT / "src"
ASSETS = SRC / "emfieldbench" / "ui" / "assets"
LINUX_ASSETS = ROOT / "packaging" / "linux"

BUNDLE_MODE = os.environ.get("EMFIELDBENCH_BUNDLE_MODE", "onedir").strip().lower()
EXE_NAME = os.environ.get("EMFIELDBENCH_EXE_NAME", "EMFieldBench").strip() or "EMFieldBench"
BUNDLE_CUDA = os.environ.get("EMFIELDBENCH_BUNDLE_CUDA", "").strip() == "1"

datas = [
    (str(ASSETS), "emfieldbench/ui/assets"),
    (str(ROOT / "benchmarks" / "hardware"), "benchmarks/hardware"),
    (str(ROOT / "LICENSE"), "."),
    (str(ROOT / "NOTICE"), "."),
    (str(ROOT / "README.md"), "."),
]
if LINUX_ASSETS.is_dir():
    datas.append((str(LINUX_ASSETS), "linux"))

datas += collect_data_files("matplotlib", includes=["mpl-data/**/*"])
datas += collect_data_files("pyvista")

hiddenimports = [
    "emfieldbench",
    "emfieldbench.cli",
    "emfieldbench.runtime",
    "emfieldbench.ui.main_window",
    "emfieldbench.ui.viewport_qt",
    "emfieldbench.ui.view3d",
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
hiddenimports += collect_submodules("emfieldbench")
hiddenimports += collect_submodules("vtkmodules")

if importlib.util.find_spec("mcp") is not None:
    hiddenimports += [
        "anyio._backends._asyncio",
        "uvicorn.logging",
        "uvicorn.loops.auto",
        "uvicorn.protocols.http.auto",
        "uvicorn.lifespan.on",
    ]
    hiddenimports += collect_submodules(
        "mcp", filter=lambda name: not name.startswith("mcp.cli")
    )
    for _mcp_pkg in ("mcp_types", "anyio._backends", "starlette", "sse_starlette"):
        if importlib.util.find_spec(_mcp_pkg) is not None:
            hiddenimports += collect_submodules(_mcp_pkg)
    if importlib.util.find_spec("jsonschema_specifications") is not None:
        datas += collect_data_files("jsonschema_specifications")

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

NATIVE_DIR = SRC / "emfieldbench" / "_native"
binaries = []
if NATIVE_DIR.is_dir():
    for _lib in sorted(NATIVE_DIR.iterdir()):
        if _lib.is_file() and _lib.suffix.lower() in (".dylib", ".so", ".dll"):
            binaries.append((str(_lib), "emfieldbench/_native"))

a = Analysis(
    [str(ROOT / "packaging" / "emfieldbench_entry.py")],
    pathex=[str(SRC)],
    binaries=binaries,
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

if BUNDLE_MODE == "onefile":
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
    )
else:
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
