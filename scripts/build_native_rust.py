"""Build and install the optional zero-dependency Rust native solver crate.

Compiles ``native/antfieldbench_native`` in release mode (``opt-level = 3``,
LTO) and copies the platform shared library (``.dylib`` / ``.so`` / ``.dll``)
into ``src/antfieldbench/_native/`` where :mod:`antfieldbench.core.native_rust`
loads it automatically.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRATE_DIR = ROOT / "native" / "antfieldbench_native"
DEST_DIR = ROOT / "src" / "antfieldbench" / "_native"


def _lib_filename() -> str:
    if sys.platform == "darwin":
        return "libantfieldbench_native.dylib"
    if sys.platform == "win32":
        return "antfieldbench_native.dll"
    return "libantfieldbench_native.so"


def build_native(*, verbose: bool = True) -> Path:
    cargo = shutil.which("cargo")
    if cargo is None:
        raise RuntimeError(
            "Rust 'cargo' not found on PATH. Install Rust via https://rustup.rs "
            "or run without native acceleration (pure-Python NumPy fallback is automatic)."
        )
    cmd = [cargo, "build", "--release"]
    if verbose:
        print(f"[antfieldbench_native] running: {' '.join(cmd)} in {CRATE_DIR}")
    subprocess.run(cmd, cwd=str(CRATE_DIR), check=True)
    lib_name = _lib_filename()
    built = CRATE_DIR / "target" / "release" / lib_name
    if not built.is_file():
        raise FileNotFoundError(f"Expected built library not found: {built}")
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    dest = DEST_DIR / lib_name
    shutil.copy2(built, dest)
    if verbose:
        size_kb = dest.stat().st_size / 1024.0
        print(f"[antfieldbench_native] installed {dest} ({size_kb:.1f} KiB)")
    return dest


if __name__ == "__main__":
    build_native(verbose=True)
