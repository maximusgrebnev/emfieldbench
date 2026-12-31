"""Build and install the optional zero-dependency Rust native solver crate.

Compiles ``native/emfieldbench_native`` in release mode (``opt-level = 3``,
LTO) and copies the platform shared library (``.dylib`` / ``.so`` / ``.dll``)
into ``src/emfieldbench/_native/`` where :mod:`emfieldbench.core.native_rust`
loads it automatically.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRATE_DIR = ROOT / "native" / "emfieldbench_native"
DEST_DIR = ROOT / "src" / "emfieldbench" / "_native"


def _lib_filename() -> str:
    if sys.platform == "darwin":
        return "libemfieldbench_native.dylib"
    if sys.platform == "win32":
        return "emfieldbench_native.dll"
    return "libemfieldbench_native.so"


def _find_cargo() -> tuple[str | None, dict[str, str]]:
    """Locate ``cargo`` on PATH or standard rustup locations and return an updated env."""
    env = os.environ.copy()
    cargo = shutil.which("cargo", path=env.get("PATH"))
    if cargo is not None:
        return cargo, env

    exe = "cargo.exe" if sys.platform == "win32" else "cargo"
    candidates = [Path.home() / ".cargo" / "bin" / exe]
    if sys.platform == "darwin":
        candidates.extend(
            [
                Path("/opt/homebrew/opt/rustup/bin") / exe,
                Path("/usr/local/opt/rustup/bin") / exe,
            ]
        )
    for cand in candidates:
        if cand.is_file():
            bin_dir = str(cand.parent)
            cur_path = env.get("PATH", "")
            env["PATH"] = f"{bin_dir}{os.pathsep}{cur_path}" if cur_path else bin_dir
            return str(cand), env
    return None, env


def build_native(*, verbose: bool = True) -> Path:
    cargo, env = _find_cargo()
    if cargo is None:
        raise RuntimeError(
            "Rust 'cargo' not found on PATH or in ~/.cargo/bin. Install Rust via "
            "https://rustup.rs or run without native acceleration (pure-Python NumPy "
            "fallback is automatic)."
        )
    cmd = [cargo, "build", "--release"]
    if verbose:
        print(f"[emfieldbench_native] running: {' '.join(cmd)} in {CRATE_DIR}")
    subprocess.run(cmd, cwd=str(CRATE_DIR), env=env, check=True)
    lib_name = _lib_filename()
    built = CRATE_DIR / "target" / "release" / lib_name
    if not built.is_file():
        raise FileNotFoundError(f"Expected built library not found: {built}")
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    dest = DEST_DIR / lib_name
    # Atomic replace (new inode) so macOS arm64 code-signature cache never
    # SIGKILLs processes after rebuilding over a previously loaded .dylib.
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    shutil.copy2(built, tmp)
    os.replace(tmp, dest)
    if verbose:
        size_kb = dest.stat().st_size / 1024.0
        print(f"[emfieldbench_native] installed {dest} ({size_kb:.1f} KiB)")
    return dest


def verify_native(*, verbose: bool = True) -> dict[str, object]:
    """Import ``emfieldbench.core.native_rust`` and assert the built library loads cleanly."""
    from emfieldbench.core.native_rust import native_rust_status

    status = native_rust_status()
    if verbose:
        print(f"[emfieldbench_native] runtime status: {status}")
    if not status.get("available"):
        raise RuntimeError(f"emfieldbench_native failed to load after build: {status}")
    return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build EMFieldBench native Rust kernels.")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify that emfieldbench.core.native_rust loads the compiled library.",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress build progress output.",
    )
    args = parser.parse_args(argv)
    build_native(verbose=not args.quiet)
    if args.verify:
        verify_native(verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
