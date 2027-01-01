# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for EMFieldBench native macOS .app bundle (.dmg).

Usage (from repository root on macOS):
    pyinstaller --clean --noconfirm packaging/emfieldbench_macos.spec

Environment variables:
    EMFIELDBENCH_VERSION      Override Info.plist version string
    EMFIELDBENCH_TARGET_ARCH  "arm64" or "x86_64"
    EMFIELDBENCH_BUNDLE_CUDA  Unused on macOS (CUDA unavailable); kept for parity
"""
from __future__ import annotations

import importlib.util
import os
import re
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
SRC = ROOT / "src"
ASSETS = SRC / "emfieldbench" / "ui" / "assets"
ICON_ICNS = ASSETS / "emfieldbench_icon.icns"

_pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
_m = re.search(r'^version\s*=\s*"([^"]+)"', _pyproject, re.M)
APP_VERSION = os.environ.get("EMFIELDBENCH_VERSION", _m.group(1) if _m else "0.3.1").strip()
APP_NAME = "EMFieldBench"
TARGET_ARCH = os.environ.get("EMFIELDBENCH_TARGET_ARCH", "").strip() or None

datas = [
    (str(ASSETS), "emfieldbench/ui/assets"),
    (str(ROOT / "benchmarks" / "hardware"), "benchmarks/hardware"),
    (str(ROOT / "LICENSE"), "."),
    (str(ROOT / "NOTICE"), "."),
    (str(ROOT / "README.md"), "."),
]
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
    "cupy",
    "cupy_backends",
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

import subprocess

NATIVE_DIR = SRC / "emfieldbench" / "_native"
binaries = []
if NATIVE_DIR.is_dir():
    for _lib in sorted(NATIVE_DIR.iterdir()):
        if _lib.is_file() and _lib.suffix.lower() in (".dylib", ".so", ".dll"):
            if TARGET_ARCH and _lib.suffix.lower() == ".dylib":
                _r = subprocess.run(
                    ["lipo", "-archs", str(_lib)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if _r.returncode == 0 and TARGET_ARCH not in _r.stdout.split():
                    continue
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

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=TARGET_ARCH,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ICON_ICNS) if ICON_ICNS.is_file() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=APP_NAME,
)

app = BUNDLE(
    coll,
    name=f"{APP_NAME}.app",
    icon=str(ICON_ICNS) if ICON_ICNS.is_file() else None,
    bundle_identifier="org.emfieldbench.workbench",
    version=APP_VERSION,
    info_plist={
        "CFBundleName": APP_NAME,
        "CFBundleDisplayName": APP_NAME,
        "CFBundleShortVersionString": APP_VERSION,
        "CFBundleVersion": APP_VERSION,
        "NSHighResolutionCapable": True,
        "NSRequiresAquaSystemAppearance": False,
        "LSApplicationCategoryType": "public.app-category.developer-tools",
        "NSHumanReadableCopyright": "Copyright (c) 2026 Maxim Grebnev (Apache-2.0)",
        "CFBundleDocumentTypes": [
            {
                "CFBundleTypeName": "EMFieldBench Project",
                "CFBundleTypeRole": "Editor",
                "CFBundleTypeExtensions": ["emfb.json", "afb.json", "json"],
                "LSHandlerRank": "Alternate",
            },
            {
                "CFBundleTypeName": "Wire Antenna Geometry (.maa)",
                "CFBundleTypeRole": "Viewer",
                "CFBundleTypeExtensions": ["maa"],
                "LSHandlerRank": "Alternate",
            },
            {
                "CFBundleTypeName": "NEC-2 Antenna Deck",
                "CFBundleTypeRole": "Viewer",
                "CFBundleTypeExtensions": ["nec"],
                "LSHandlerRank": "Alternate",
            },
        ],
    },
)
