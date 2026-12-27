"""Runtime environment, frozen-bundle asset resolution, and portable data paths.

Handles both standard Python installations and frozen PyInstaller bundles:

- **Assets**: :func:`ui_assets_dir` resolves ``emfieldbench/ui/assets`` from
  ``sys._MEIPASS`` when frozen so SVG icons and branding assets always load
  cleanly on Windows, macOS, and Linux.
- **Portable data storage**: enabled automatically for standalone frozen
  executables (Windows portable ``.exe`` / ``onedir`` or Linux portable
  tarballs), or when ``EMFIELDBENCH_PORTABLE=1``. Disabled inside read-only
  macOS ``.app`` bundles and Linux ``.AppImage`` mounts, where
  ``MPLCONFIGDIR`` is routed to the user's native cache directory instead.
  Falls back gracefully to OS user-data directories when the executable
  directory is read-only.
- **UTF-8 console safety**: :func:`ensure_utf8_stdio` reconfigures
  ``stdout``/``stderr`` to UTF-8 on legacy Windows code pages (``cp1252`` /
  ``cp437``) so symbols (``Ω``, ``λ``, ``µ``, ``θ``, ``φ``) and Cyrillic text
  never raise ``UnicodeEncodeError``.

Pattern adapted from FilterBench ``runtime.py`` (Apache-2.0).
"""
from __future__ import annotations

import contextlib
import os
import sys
import tempfile
from pathlib import Path

PORTABLE_DIR_NAME = "EMFieldBench_Data"

__all__ = [
    "PORTABLE_DIR_NAME",
    "is_frozen",
    "is_macos_app_bundle",
    "is_linux_appimage",
    "is_portable_mode",
    "app_base_dir",
    "ui_assets_dir",
    "portable_data_dir",
    "ensure_utf8_stdio",
    "configure_portable_environment",
]


def is_frozen() -> bool:
    """Return ``True`` when running inside a PyInstaller/frozen binary."""
    return bool(getattr(sys, "frozen", False))


def app_base_dir() -> Path:
    """Directory holding the running executable (frozen) or package root."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def is_macos_app_bundle(base: Path | None = None) -> bool:
    """Return ``True`` inside a macOS ``.app/Contents/MacOS`` bundle."""
    if sys.platform != "darwin":
        return False
    root = Path(base) if base is not None else app_base_dir()
    return (
        root.name == "MacOS"
        and root.parent.name == "Contents"
        and root.parent.parent.suffix == ".app"
    )


def is_linux_appimage() -> bool:
    """Return ``True`` when running inside a Linux AppImage mount."""
    if not sys.platform.startswith("linux"):
        return False
    return bool(os.environ.get("APPIMAGE") or os.environ.get("APPDIR"))


def is_portable_mode(base: Path | None = None) -> bool:
    """Return ``True`` if user data should be stored beside the executable.

    Respects explicit ``EMFIELDBENCH_PORTABLE`` (``0/false/no/off`` disables,
    ``1/true/yes/on`` enables). Disabled automatically inside macOS ``.app``
    bundles and Linux ``.AppImage`` mounts (read-only). Enabled automatically
    for standalone frozen binaries (Windows ``onefile``/``onedir``, Linux
    portable tarballs).
    """
    env_flag = (
        os.environ.get("EMFIELDBENCH_PORTABLE", "").strip().lower()
        or os.environ.get("ANTFIELDBENCH_PORTABLE", "").strip().lower()
    )
    if env_flag in ("0", "false", "no", "off"):
        return False
    if is_macos_app_bundle(base) or is_linux_appimage():
        return False
    if env_flag in ("1", "true", "yes", "on"):
        return True
    return is_frozen()


def _dir_is_writable(directory: Path) -> bool:
    """Safely probe whether ``directory`` can be created and written to."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
        fd, probe = tempfile.mkstemp(prefix=".emfb_write_check_", dir=str(directory))
        os.close(fd)
        os.unlink(probe)
        return True
    except OSError:
        return False


def _os_fallback_data_dir() -> Path:
    """Standard per-user fallback when the portable folder is read-only."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        if base:
            return Path(base) / "EMFieldBench"
    elif sys.platform.startswith("linux"):
        xdg_cfg = os.environ.get("XDG_CONFIG_HOME", "").strip()
        if xdg_cfg:
            return Path(xdg_cfg).expanduser() / "emfieldbench"
    return Path.home() / ".emfieldbench"


def portable_data_dir(base: Path | None = None) -> Path | None:
    """Return the portable data directory when portable mode is active.

    Honors an explicit ``EMFIELDBENCH_DATA_DIR`` override first; otherwise
    uses ``<exe_dir>/EMFieldBench_Data`` (if writable) with an automatic
    fallback to ``%LOCALAPPDATA%\\EMFieldBench`` / ``~/.emfieldbench`` on
    read-only media.
    """
    explicit = (
        os.environ.get("EMFIELDBENCH_DATA_DIR", "").strip()
        or os.environ.get("ANTFIELDBENCH_DATA_DIR", "").strip()
    )
    if explicit:
        return Path(explicit).expanduser().resolve()
    if not is_portable_mode(base):
        return None
    root = Path(base) if base is not None else app_base_dir()
    cand = root / PORTABLE_DIR_NAME
    if _dir_is_writable(cand):
        return cand
    return _os_fallback_data_dir()


def ui_assets_dir() -> Path:
    """Resolve ``emfieldbench/ui/assets`` cleanly in source and frozen builds."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cand = Path(meipass) / "emfieldbench" / "ui" / "assets"
        if cand.is_dir():
            return cand
        cand_flat = Path(meipass) / "assets"
        if cand_flat.is_dir():
            return cand_flat
    return Path(__file__).resolve().parent / "ui" / "assets"


def ensure_utf8_stdio() -> None:
    """Reconfigure stdout/stderr for UTF-8 on legacy single-byte consoles.

    Prevents ``UnicodeEncodeError`` when printing symbols (``Ω``, ``λ``,
    ``µ``, ``θ``, ``φ``) or Cyrillic text on Windows ``cp1252``/``cp437``
    consoles or redirected pipes.
    """
    for stream in (sys.stdout, sys.stderr):
        if stream is None:
            continue
        enc = (getattr(stream, "encoding", "") or "").lower().replace("_", "-")
        if enc in ("utf-8", "utf8"):
            continue
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                with contextlib.suppress(OSError, ValueError):
                    reconf(errors="replace")


def configure_portable_environment(base: Path | None = None) -> Path | None:
    """Configure stdio encoding, config dir, and Matplotlib cache directory.

    * Portable mode: sets ``XDG_CONFIG_HOME`` (``<data_dir>/config``) and
      ``MPLCONFIGDIR`` (``<data_dir>/mplconfig``) via ``setdefault``.
    * macOS ``.app`` bundle: sets ``MPLCONFIGDIR`` to
      ``~/Library/Caches/EMFieldBench/mplconfig`` if unset.
    * Linux ``.AppImage``: sets ``MPLCONFIGDIR`` to
      ``$XDG_CACHE_HOME/emfieldbench/mplconfig`` (or ``~/.cache/...``).
    """
    ensure_utf8_stdio()
    data_dir = portable_data_dir(base=base)
    if data_dir is not None:
        cfg_dir = data_dir / "config"
        mpl_dir = data_dir / "mplconfig"
        with contextlib.suppress(OSError):
            cfg_dir.mkdir(parents=True, exist_ok=True)
            mpl_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("XDG_CONFIG_HOME", str(cfg_dir))
        os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
        return data_dir
    if is_macos_app_bundle(base) and "MPLCONFIGDIR" not in os.environ:
        mpl_dir = Path.home() / "Library" / "Caches" / "EMFieldBench" / "mplconfig"
        with contextlib.suppress(OSError):
            mpl_dir.mkdir(parents=True, exist_ok=True)
            os.environ["MPLCONFIGDIR"] = str(mpl_dir)
    elif is_linux_appimage() and "MPLCONFIGDIR" not in os.environ:
        xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
        cache_base = Path(xdg_cache).expanduser() if xdg_cache else (Path.home() / ".cache")
        mpl_dir = cache_base / "emfieldbench" / "mplconfig"
        with contextlib.suppress(OSError):
            mpl_dir.mkdir(parents=True, exist_ok=True)
            os.environ["MPLCONFIGDIR"] = str(mpl_dir)
    return None
