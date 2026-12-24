"""Load the CUDA 12 DLLs and headers shipped in a frozen Windows bundle.

PyInstaller does not discover NVIDIA wheel DLLs through ``site-packages`` at
runtime. Add their directories and preload them before CuPy's lazy imports.
Handles are intentionally retained for the life of the process.
"""
from __future__ import annotations

import contextlib
import ctypes
import os
import sys
from pathlib import Path

_HANDLES = []
_COMPONENT_ORDER = (
    "cuda_runtime",
    "nvjitlink",
    "cuda_nvrtc",
    "cublas",
    "cufft",
    "curand",
    "cusolver",
    "cusparse",
)


def _add_dll_directory(path: Path) -> None:
    if path.is_dir():
        _HANDLES.append(os.add_dll_directory(str(path)))


def _configure_bundled_cuda(root: Path) -> None:
    """Configure one frozen bundle's CUDA runtime without using host headers."""
    for libs_dir in sorted(root.glob("*.libs")):
        _add_dll_directory(libs_dir)

    cuda_root = root / "nvidia"
    runtime_root = cuda_root / "cuda_runtime"
    # CuPy and cuda.pathfinder read these variables for runtime headers and
    # library discovery. Override both the path and any inherited host value.
    os.environ["CUDA_PATH"] = str(runtime_root)
    os.environ.pop("CUDA_HOME", None)

    for directory in sorted(cuda_root.glob("*/bin")):
        _add_dll_directory(directory)

    for component in _COMPONENT_ORDER:
        for dll in sorted((cuda_root / component / "bin").glob("*.dll")):
            if dll.name.lower().endswith(".alt.dll"):
                continue
            with contextlib.suppress(OSError):
                # CPU-only startup remains usable on hosts without a CUDA
                # driver. CuPy's normal lazy import will still refuse an
                # unusable GPU; this backend never falls back to CPU silently.
                _HANDLES.append(ctypes.CDLL(str(dll)))


if os.name == "nt" and hasattr(sys, "_MEIPASS"):
    _configure_bundled_cuda(Path(sys._MEIPASS))
