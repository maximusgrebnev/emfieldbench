"""Persistent user application settings for AntFieldBench.

Pure-Python, zero-Qt schema with atomic writes and safe defaults so
preferences persist across desktop launches and remain inspectable in
headless tests (headless-core rule).

Adapted from FilterBench ``settings.py`` (Apache-2.0).
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

VALID_THEMES = ("dark", "dark_gray", "light", "light_gray")
VALID_LANGUAGES = ("en", "ru")
VALID_LAYOUTS = ("side_by_side", "stacked")
VALID_BACKENDS = ("auto", "reference_dense", "mixed_dense", "matrix_free",
                  "hmat", "nec2c")
VALID_DEFAULT_ZREF = (50.0, 75.0, 100.0, 200.0, 300.0, 600.0)


@dataclass
class AppSettings:
    """User preferences persisted in the per-user AntFieldBench config file."""

    language: str = "en"
    theme: str = "dark"
    default_layout: str = "side_by_side"
    default_backend: str = "auto"
    default_zref_ohm: float = 50.0
    show_transcript: bool = True
    auto_compute_on_preset: bool = True
    last_export_dir: str = ""

    def normalized(self) -> AppSettings:
        """Return a sanitized copy with every field clamped to valid domains."""
        lang_raw = str(self.language or "en").strip().lower()
        language = lang_raw if lang_raw in VALID_LANGUAGES else "en"
        theme = self.theme if self.theme in VALID_THEMES else "dark"
        layout = (self.default_layout if self.default_layout in VALID_LAYOUTS
                  else "side_by_side")
        backend = (self.default_backend
                   if self.default_backend in VALID_BACKENDS else "auto")
        try:
            zref = float(self.default_zref_ohm)
            if not math.isfinite(zref) or not (1.0 <= zref <= 1e5):
                zref = 50.0
        except (TypeError, ValueError):
            zref = 50.0
        last_exp = str(self.last_export_dir or "").strip()
        return AppSettings(
            language=language,
            theme=theme,
            default_layout=layout,
            default_backend=backend,
            default_zref_ohm=zref,
            show_transcript=bool(self.show_transcript),
            auto_compute_on_preset=bool(self.auto_compute_on_preset),
            last_export_dir=last_exp,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self.normalized())

    @classmethod
    def from_dict(cls, raw: Any) -> AppSettings:
        if not isinstance(raw, dict):
            return cls()
        base = cls().to_dict()
        for key in base:
            if key in raw:
                base[key] = raw[key]
        return cls(**base).normalized()


def default_settings() -> AppSettings:
    """Return a fresh :class:`AppSettings` instance with factory defaults."""
    return AppSettings()


def default_settings_path() -> Path:
    """Per-user settings path respecting XDG_CONFIG_HOME / OS conventions."""
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg) / "antfieldbench" / "settings.json"
    home = Path.home()
    if sys.platform == "darwin":
        return (home / "Library" / "Application Support" / "antfieldbench"
                / "settings.json")
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA", home / "AppData" / "Roaming"))
        return base / "antfieldbench" / "settings.json"
    return home / ".config" / "antfieldbench" / "settings.json"


def load_settings(path: str | Path | None = None) -> AppSettings:
    """Load settings from disk, returning defaults if missing or corrupt."""
    src = Path(path) if path is not None else default_settings_path()
    if not src.exists():
        return default_settings()
    try:
        raw = json.loads(src.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return default_settings()
    return AppSettings.from_dict(raw)


def save_settings(settings: AppSettings,
                  path: str | Path | None = None) -> Path:
    """Atomically persist ``settings`` to JSON with fsync + rename."""
    dest = Path(path) if path is not None else default_settings_path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(settings.to_dict(), indent=2, ensure_ascii=False,
                         allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".afb_settings_", suffix=".tmp",
                                    dir=str(dest.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, dest)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise
    return dest
