"""nec2c binary discovery + subprocess execution (never linked, never bundled).

Resolution order: ``EMFIELDBENCH_NEC2C`` (explicit path; a missing file
here is an honest error, not a silent fallback) then ``nec2c`` on
``PATH``. No engine -> :class:`Nec2cNotFound` (CLI rc 3) naming install
options — an external solver is the user's installation, exactly like a
graphics driver (docs/NEC_ADAPTER.md).
"""
from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

ENV_VAR = "EMFIELDBENCH_NEC2C"
LEGACY_ENV_VAR = "ANTFIELDBENCH_NEC2C"
UPSTREAM_TARBALL_URL = (
    "https://github.com/KJ7LNW/nec2c/archive/refs/heads/master.tar.gz"
)
UPSTREAM_GIT_URL = "https://github.com/KJ7LNW/nec2c.git"
_TOOL_PATHS: dict[str, str] = {
    "nec2c": "",
    "brew": "",
    "git": "",
}


def configure_tool_paths(
    *,
    nec2c_path: str | None = None,
    brew_path: str | None = None,
    git_path: str | None = None,
) -> dict[str, str]:
    """Update runtime-configured external tool paths (pure headless state)."""
    if nec2c_path is not None:
        _TOOL_PATHS["nec2c"] = str(nec2c_path).strip()
    if brew_path is not None:
        _TOOL_PATHS["brew"] = str(brew_path).strip()
    if git_path is not None:
        _TOOL_PATHS["git"] = str(git_path).strip()
    return dict(_TOOL_PATHS)


def get_tool_paths() -> dict[str, str]:
    """Return a copy of the currently configured external tool paths."""
    return dict(_TOOL_PATHS)


def _expand_path(raw: str) -> Path:
    return Path(os.path.expandvars(raw)).expanduser()


def resolve_tool_path(
    tool: str, configured: str | None = None
) -> str | None:
    """Resolve an external tool executable (``brew``, ``git``, ``nec2c``).

    If ``configured`` (or the runtime-configured path for ``tool``) is
    non-empty, returns it iff it points to an existing file (never silently
    falling back to another binary). Otherwise probes ``PATH`` and standard
    OS install locations.
    """
    cfg = (
        str(configured).strip()
        if configured is not None
        else _TOOL_PATHS.get(tool, "").strip()
    )
    if cfg:
        p = _expand_path(cfg)
        return str(p) if p.is_file() else None
    found = shutil.which(tool)
    if found:
        return found
    extra_cands: list[Path] = []
    if tool == "brew":
        extra_cands = [
            Path("/opt/homebrew/bin/brew"),
            Path("/usr/local/bin/brew"),
            Path("/home/linuxbrew/.linuxbrew/bin/brew"),
        ]
    elif tool == "git" and os.name == "nt":
        extra_cands = [
            Path(r"C:\Program Files\Git\cmd\git.exe"),
            Path(r"C:\Program Files (x86)\Git\cmd\git.exe"),
        ]
    elif tool == "nec2c" and os.name == "nt":
        extra_cands = [
            Path(r"C:\msys64\ucrt64\bin\nec2c.exe"),
            Path(r"C:\msys64\mingw64\bin\nec2c.exe"),
            Path(r"C:\msys64\clang64\bin\nec2c.exe"),
        ]
    for cand in extra_cands:
        if cand.is_file():
            return str(cand)
    return None
_NEC2C_C_SOURCES: tuple[str, ...] = (
    "calculations.c",
    "fields.c",
    "geometry.c",
    "ground.c",
    "input.c",
    "main.c",
    "matrix.c",
    "misc.c",
    "network.c",
    "radiation.c",
    "shared.c",
    "somnec.c",
)
_AC_INIT_RE = re.compile(r"AC_INIT\(\s*\[nec2c\]\s*,\s*\[([^\]]+)\]")


class Nec2cNotFound(NotImplementedError):
    """No nec2c engine available (honest refusal, CLI rc 3)."""


def managed_engine_path() -> Path:
    """Per-user path for an EMFieldBench-installed ``nec2c`` binary."""
    exe_name = "nec2c.exe" if os.name == "nt" else "nec2c"
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg) / "emfieldbench" / "bin" / exe_name
    home = Path.home()
    if sys.platform == "darwin":
        return (
            home / "Library" / "Application Support" / "emfieldbench"
            / "bin" / exe_name
        )
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA", home / "AppData" / "Roaming"))
        return base / "emfieldbench" / "bin" / exe_name
    return home / ".local" / "share" / "emfieldbench" / "bin" / exe_name


def _legacy_managed_engine_path() -> Path:
    """Legacy pre-rename per-user ``nec2c`` path (``antfieldbench/bin/nec2c``)."""
    managed = managed_engine_path()
    return managed.parent.parent.parent / "antfieldbench" / "bin" / managed.name


def _is_executable_file(path: Path) -> bool:
    if not path.is_file():
        return False
    if os.name == "nt":
        return True
    return os.access(path, os.X_OK)


def find_engine(*, nec2c_path: str | None = None) -> str | None:
    """Absolute path of the nec2c binary, or ``None``.

    Resolution order:
    1. ``EMFIELDBENCH_NEC2C`` (explicit env override; missing file -> ``None``)
    2. User-configured ``nec2c_path`` from Settings (if non-empty; missing -> ``None``)
    3. ``nec2c`` / ``nec2c.exe`` on ``PATH`` (plus standard Windows MSYS2 dirs)
    4. Per-user managed binary at :func:`managed_engine_path`
    """
    override = os.environ.get(ENV_VAR) or os.environ.get(LEGACY_ENV_VAR)
    if override:
        path = _expand_path(override)
        return str(path) if path.is_file() else None
    cfg = (
        str(nec2c_path).strip()
        if nec2c_path is not None
        else _TOOL_PATHS.get("nec2c", "").strip()
    )
    if cfg:
        path = _expand_path(cfg)
        return str(path) if path.is_file() else None
    on_path = resolve_tool_path("nec2c", "")
    if on_path:
        return on_path
    managed = managed_engine_path()
    if _is_executable_file(managed):
        return str(managed)
    legacy_managed = _legacy_managed_engine_path()
    if _is_executable_file(legacy_managed):
        return str(legacy_managed)
    return None


def is_engine_installed(*, nec2c_path: str | None = None) -> bool:
    """Return ``True`` iff an external ``nec2c`` executable is discoverable."""
    return find_engine(nec2c_path=nec2c_path) is not None


def engine_status(*, nec2c_path: str | None = None) -> dict[str, Any]:
    """Structured installation status for Settings UI & diagnostics."""
    managed = managed_engine_path()
    override = os.environ.get(ENV_VAR) or os.environ.get(LEGACY_ENV_VAR)
    if override:
        p = _expand_path(override)
        if p.is_file():
            exe = str(p)
            return {
                "installed": True,
                "path": exe,
                "version": engine_version(exe),
                "source": "env",
                "removable": False,
                "managed_path": str(managed),
            }
        return {
            "installed": False,
            "path": None,
            "version": None,
            "source": "none",
            "removable": False,
            "managed_path": str(managed),
        }
    cfg = (
        str(nec2c_path).strip()
        if nec2c_path is not None
        else _TOOL_PATHS.get("nec2c", "").strip()
    )
    if cfg:
        p = _expand_path(cfg)
        if p.is_file():
            exe = str(p)
            return {
                "installed": True,
                "path": exe,
                "version": engine_version(exe),
                "source": "custom",
                "removable": False,
                "managed_path": str(managed),
            }
        return {
            "installed": False,
            "path": None,
            "version": None,
            "source": "custom_missing",
            "removable": False,
            "managed_path": str(managed),
        }
    on_path = resolve_tool_path("nec2c", "")
    if on_path:
        is_managed_same = (
            managed.is_file()
            and os.path.realpath(on_path) == os.path.realpath(managed)
        )
        return {
            "installed": True,
            "path": on_path,
            "version": engine_version(on_path),
            "source": "managed" if is_managed_same else "path",
            "removable": bool(is_managed_same),
            "managed_path": str(managed),
        }
    if _is_executable_file(managed):
        exe = str(managed)
        return {
            "installed": True,
            "path": exe,
            "version": engine_version(exe),
            "source": "managed",
            "removable": True,
            "managed_path": str(managed),
        }
    legacy_managed = _legacy_managed_engine_path()
    if _is_executable_file(legacy_managed):
        exe = str(legacy_managed)
        return {
            "installed": True,
            "path": exe,
            "version": engine_version(exe),
            "source": "managed",
            "removable": True,
            "managed_path": str(managed),
        }
    return {
        "installed": False,
        "path": None,
        "version": None,
        "source": "none",
        "removable": False,
        "managed_path": str(managed),
    }


def _find_c_compiler() -> str | None:
    for cand in ("cc", "clang", "gcc"):
        found = shutil.which(cand)
        if found:
            return found
    if os.name == "nt":
        for win_cc in (
            Path(r"C:\msys64\ucrt64\bin\gcc.exe"),
            Path(r"C:\msys64\mingw64\bin\gcc.exe"),
            Path(r"C:\msys64\clang64\bin\clang.exe"),
        ):
            if win_cc.is_file():
                return str(win_cc)
    return None


def install_nec2c(
    *,
    dest: Path | None = None,
    tarball_url: str = UPSTREAM_TARBALL_URL,
    git_path: str | None = None,
    progress_cb: Callable[[str], None] | None = None,
    timeout_s: float = 120.0,
) -> Path:
    """Download and compile upstream public-domain ``nec2c`` (KJ7LNW fork)
    into the user's managed EMFieldBench bin directory (no sudo or autotools
    required). Falls back to ``git clone`` using the configured ``git`` path
    if direct tarball download fails. Returns the verified executable Path.
    """
    compiler = _find_c_compiler()
    if compiler is None:
        if sys.platform == "darwin":
            hint = "Install Xcode Command Line Tools (`xcode-select --install`)"
        elif os.name == "nt":
            hint = (
                "On Windows, install MSYS2 (`winget install MSYS2.MSYS2`) and "
                "either `pacman -S mingw-w64-ucrt-x86_64-gcc` (for 1-click "
                "install) or `pacman -S mingw-w64-ucrt-x86_64-nec2c` and point "
                "Settings -> Custom nec2c path to `nec2c.exe`"
            )
        else:
            hint = "Install gcc/clang or your system `nec2c` package"
        raise RuntimeError(f"C compiler (cc/clang/gcc) not found. {hint}.")

    target = Path(dest) if dest is not None else managed_engine_path()
    target.parent.mkdir(parents=True, exist_ok=True)

    def _emit(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    tmp = Path(tempfile.mkdtemp(prefix="emfb-nec-build-"))
    try:
        root: Path | None = None
        _emit("Downloading nec2c source…")
        tgz = tmp / "nec2c.tar.gz"
        try:
            req = urllib.request.Request(
                tarball_url,
                headers={"User-Agent": "EMFieldBench-nec2c-installer"},
            )
            with urllib.request.urlopen(req, timeout=min(timeout_s, 45.0)) as resp:
                tgz.write_bytes(resp.read())
            _emit("Extracting source…")
            with tarfile.open(tgz, "r:gz") as tf:
                tf.extractall(tmp, filter="data")
            roots = [p for p in tmp.iterdir() if p.is_dir()]
            if roots:
                root = roots[0]
        except Exception as dl_exc:  # noqa: BLE001
            git_bin = resolve_tool_path("git", git_path)
            if not git_bin:
                raise RuntimeError(
                    f"Download failed ({dl_exc}) and git not found."
                ) from dl_exc
            _emit("Cloning nec2c via git…")
            clone_dir = tmp / "nec2c-git"
            gres = subprocess.run(
                [git_bin, "clone", "--depth", "1", UPSTREAM_GIT_URL, str(clone_dir)],
                capture_output=True,
                text=True,
                timeout=min(timeout_s, 60.0),
                check=False,
            )
            if gres.returncode != 0 or not clone_dir.is_dir():
                raise RuntimeError(
                    f"Tarball download ({dl_exc}) and git clone both failed: "
                    f"{(gres.stderr or gres.stdout).strip()}"
                ) from dl_exc
            root = clone_dir

        if root is None:
            raise RuntimeError("Downloaded archive contained no source directory.")
        src_dir = (root / "src") if (root / "src" / "main.c").is_file() else root

        ver = "1.3"
        conf = root / "configure.ac"
        if conf.is_file():
            m = _AC_INIT_RE.search(conf.read_text(encoding="utf-8", errors="ignore"))
            if m:
                ver = m.group(1).strip()

        c_files = [src_dir / name for name in _NEC2C_C_SOURCES]
        missing = [p.name for p in c_files if not p.is_file()]
        if missing:
            raise RuntimeError(f"Expected nec2c source files missing: {missing}")

        _emit("Compiling nec2c…")
        built = tmp / target.name
        cmd = [
            compiler,
            "-O2",
            f'-DPACKAGE_STRING="nec2c {ver}"',
            "-I",
            str(src_dir),
            *(str(p) for p in c_files),
            "-lm",
            "-o",
            str(built),
        ]
        res = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_s, check=False
        )
        if res.returncode != 0 or not built.is_file():
            err_tail = (res.stderr or res.stdout or "compile failed").strip()
            raise RuntimeError(f"nec2c compilation failed:\n{err_tail[-600:]}")

        _emit("Verifying nec2c binary…")
        ver_check = subprocess.run(
            [str(built), "-v"], capture_output=True, text=True, timeout=15,
            check=False,
        )
        if ver_check.returncode != 0:
            raise RuntimeError(
                f"Compiled nec2c failed verification (rc={ver_check.returncode})."
            )

        staged = target.parent / f".{target.name}.tmp.{os.getpid()}"
        shutil.copy2(built, staged)
        staged.chmod(staged.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        os.replace(staged, target)
        _emit(f"Installed {engine_version(str(target))}")
        return target
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def remove_nec2c(*, dest: Path | None = None) -> bool:
    """Remove the user-managed ``nec2c`` binary. Returns ``True`` if deleted."""
    if dest is not None:
        target = Path(dest)
        if not target.is_file():
            return False
        target.unlink()
        return True
    removed = False
    for target in (managed_engine_path(), _legacy_managed_engine_path()):
        if target.is_file():
            target.unlink()
            removed = True
    return removed


def engine_version(exe: str) -> str:
    """Best-effort ``nec2c -v`` banner (provenance metadata)."""
    try:
        out = subprocess.run(
            [exe, "-v"], capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    line = (out.stdout or out.stderr).strip().splitlines()
    return line[0] if line else "unknown"


def run_engine(exe: str, card: str, *, timeout_s: float = 300.0) -> str:
    """Run ``nec2c -i card -o out`` in a scratch dir; return punch text.

    nec2c 1.3.x copies both file-name arguments into fixed ``char[81]``
    buffers ("Input file name too long" on macOS's deep default
    ``$TMPDIR`` — observed 2026-12-20), so the scratch dir is created in
    the shortest system temp location that keeps both paths under 80
    characters.

    nec2c's own exit status is only advisory (it aborts card errors with
    rc 255 while still writing output) — the caller must parse the punch
    (:func:`emfieldbench.solver.nec2c.punch.parse_punch`), which is the
    real verdict.
    """
    scratch_root = "/tmp" if len(tempfile.gettempdir()) >= 60 else tempfile.gettempdir()
    tmp = Path(tempfile.mkdtemp(prefix="emfb-nec-", dir=scratch_root))
    try:
        card_path = tmp / "m.nec"
        out_path = tmp / "m.out"
        card_path.write_text(card, encoding="utf-8")
        try:
            subprocess.run(
                [exe, "-i", str(card_path), "-o", str(out_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise Nec2cPunchRunError(f"nec2c invocation failed: {exc}") from exc
        if not out_path.is_file():
            raise Nec2cPunchRunError(
                "nec2c produced no output file (engine aborted before opening "
                "the punch — check the card, docs/NEC_ADAPTER.md §2)"
            )
        return out_path.read_text(encoding="utf-8", errors="replace")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class Nec2cPunchRunError(RuntimeError):
    """The engine process itself failed (distinct from card/punch errors)."""
