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


def _configure_host_cuda(root: Path) -> Path | None:
    """Configure a small host-CUDA bundle (CuPy bundled, host CUDA 12 DLLs)."""
    for libs_dir in sorted(root.glob("*.libs")):
        _add_dll_directory(libs_dir)

    candidates: list[Path] = []
    for env_key in ("CUDA_PATH", "CUDA_HOME"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            candidates.append(Path(raw))
    prog_files = Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
    cuda_base = prog_files / "NVIDIA GPU Computing Toolkit" / "CUDA"
    if cuda_base.is_dir():
        def _ver_key(p: Path) -> tuple[int, int, str]:
            parts = p.name.lower().lstrip("v").split(".")
            try:
                return (int(parts[0]), int(parts[1]) if len(parts) > 1 else 0, p.name)
            except ValueError:
                return (0, 0, p.name)

        candidates.extend(
            sorted((p for p in cuda_base.glob("v12.*") if p.is_dir()), key=_ver_key, reverse=True)
        )

    for cand in candidates:
        for bin_sub in ("bin", os.path.join("bin", "x64")):
            bin_dir = cand / bin_sub
            if not bin_dir.is_dir():
                continue
            if any(
                (bin_dir / dll).is_file()
                for dll in ("cudart64_12.dll", "nvrtc64_120_0.dll")
            ):
                os.environ["CUDA_PATH"] = str(cand)
                os.environ.pop("CUDA_HOME", None)
                os.environ["PATH"] = (
                    f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
                )
                _add_dll_directory(bin_dir)
                return cand
    return None


if os.name == "nt" and hasattr(sys, "_MEIPASS"):
    _meipass = Path(sys._MEIPASS)
    if (_meipass / "nvidia").is_dir():
        _configure_bundled_cuda(_meipass)
    else:
        _configure_host_cuda(_meipass)
