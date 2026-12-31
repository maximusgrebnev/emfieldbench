# -*- mode: python -*-
"""PyInstaller spec for EMFieldBench Portable (Windows x64 .exe & folder).

Usage (from repository root on Windows):
    pyinstaller --clean --noconfirm packaging/emfieldbench_win_portable.spec

Environment variables:
    EMFIELDBENCH_BUNDLE_MODE  "onefile" (default) or "onedir"
    EMFIELDBENCH_EXE_NAME     Override output executable name ("EMFieldBench")
    EMFIELDBENCH_HOST_CUDA    Set to "1" to bundle CuPy (~45 MB) & use host CUDA 12
    EMFIELDBENCH_BUNDLE_CUDA  Set to "1" to include CuPy + CUDA 12.9 DLLs (large)
    EMFIELDBENCH_CUDA12_ROOT  Isolated CUDA 12 wheel directory for -BundleCuda

"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
SRC = ROOT / "src"
ASSETS = SRC / "emfieldbench" / "ui" / "assets"
ICON_ICO = ASSETS / "emfieldbench_icon.ico"
VERSION_FILE = ROOT / "packaging" / "version_info.txt"

BUNDLE_MODE = os.environ.get("EMFIELDBENCH_BUNDLE_MODE", "onefile").strip().lower()
EXE_NAME = os.environ.get("EMFIELDBENCH_EXE_NAME", "EMFieldBench").strip() or "EMFieldBench"
BUNDLE_CUDA = os.environ.get("EMFIELDBENCH_BUNDLE_CUDA", "").strip() == "1"
HOST_CUDA = os.environ.get("EMFIELDBENCH_HOST_CUDA", "").strip() == "1"
INCLUDE_CUPY = BUNDLE_CUDA or HOST_CUDA

datas = [
    (str(ASSETS), "emfieldbench/ui/assets"),
    (str(ROOT / "benchmarks" / "hardware"), "benchmarks/hardware"),
    (str(ROOT / "LICENSE"), "."),
    (str(ROOT / "NOTICE"), "."),
    (str(ROOT / "README.md"), "."),
]
# Bundle Matplotlib fonts (DejaVuSans Unicode symbols for VTK 3D labels) & PyVista data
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
runtime_hooks = []


def _is_license_file(path: Path) -> bool:
    return path.parent.name.lower() == "licenses" or path.name.lower().startswith(
        ("license", "copying", "notice")
    )


def _add_license_files(root: Path, destination_root: Path) -> None:
    """Preserve the license and notice texts shipped by a wheel or wheel target."""
    for path in sorted(root.rglob("*")):
        if path.is_file() and _is_license_file(path):
            relative = path.relative_to(root)
            # PyInstaller treats a file source's destination as a directory.
            datas.append((str(path), str(destination_root / relative.parent)))


cuda12_root = None
if INCLUDE_CUPY:
    # CuPy discovers some of these lazily. graphlib is needed by cuda.core's
    # merged-wheel compatibility layer and is not pulled in by static analysis.
    hiddenimports += ["graphlib"]
    for package in ("cupy", "cupy_backends", "cupyx", "cuda", "nvmath"):
        hiddenimports += collect_submodules(package)
        datas += collect_data_files(package)

    if BUNDLE_CUDA:
        cuda12_root = Path(
            os.environ.get("EMFIELDBENCH_CUDA12_ROOT", str(ROOT / ".build" / "cuda12"))
        ).resolve()
        if not cuda12_root.is_dir():
            raise FileNotFoundError(f"CUDA 12 wheel directory not found: {cuda12_root}")

        # The toolkit wheels use a splayed nvidia/<component>/{bin,include} layout.
        # Keep that layout: the runtime hook loads these exact CUDA 12 DLLs and
        # headers instead of discovering a host toolkit at runtime.
        for path in sorted(cuda12_root.rglob("*")):
            if not path.is_file() or path.name.lower().endswith(".alt.dll"):
                continue
            relative = path.relative_to(cuda12_root)
            if path.suffix.lower() == ".dll" or "include" in relative.parts:
                datas.append((str(path), str(path.parent.relative_to(cuda12_root))))

        _add_license_files(cuda12_root, Path("third_party_licenses"))

    # delvewheel puts required support DLLs in sibling .libs directories.
    # PyInstaller does not preserve those directories by default.
    site_packages = Path(sys.prefix) / "Lib" / "site-packages"
    for libs_name in ("cupy_cuda12x.libs", "cuda_core.libs", "cuda_bindings.libs"):
        libs_dir = site_packages / libs_name
        if libs_dir.is_dir():
            datas.append((str(libs_dir), libs_name))

    # Keep redistribution notices with the frozen application.
    for dist_info in sorted(site_packages.glob("*.dist-info")):
        if dist_info.name.lower().startswith(("cupy", "cuda", "nvmath")):
            _add_license_files(dist_info, Path("third_party_licenses") / dist_info.name)

    runtime_hooks.append(str(ROOT / "packaging" / "cuda_runtime_hook.py"))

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
if not INCLUDE_CUPY:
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
    runtime_hooks=runtime_hooks,
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

if INCLUDE_CUPY:
    # Analysis may copy NVIDIA dependencies to the bundle root (and may find
    # the host toolkit through PATH). Remove root duplicates and host-toolkit
    # binaries: -BundleCuda loads them from nvidia/, and -HostCuda discovers the
    # host CUDA 12 Toolkit dynamically at runtime via cuda_runtime_hook.py.
    host_cuda_roots = [
        Path(value).resolve()
        for value in (os.environ.get("CUDA_PATH"), os.environ.get("CUDA_HOME"))
        if value
    ]

    def _is_cuda_binary(entry):
        destination, source = Path(entry[0]), Path(entry[1])
        if source.suffix.lower() != ".dll":
            return False
        if cuda12_root is not None and source.is_relative_to(cuda12_root):
            # Keep the reclassified nvidia/... entry; drop root duplicates.
            return not destination.parts or destination.parts[0].lower() != "nvidia"
        if any(source.is_relative_to(root) for root in host_cuda_roots):
            return True
        # Also exclude the standard host toolkit location when its environment
        # variables are unset. Do not match every path containing "cuda": the
        # CUDA Python wheels' own support DLLs must remain in the bundle.
        source_text = str(source).lower().replace("/", "\\")
        return "nvidia gpu computing toolkit\\cuda\\" in source_text

    a.binaries = [entry for entry in a.binaries if not _is_cuda_binary(entry)]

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
