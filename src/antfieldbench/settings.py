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
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

VALID_THEMES = ("dark", "dark_gray", "light", "light_gray")
VALID_LANGUAGES = ("en", "ru")
VALID_LAYOUTS = ("side_by_side", "stacked", "model", "chart")
PRIMARY_INTERNAL_BACKENDS = (
    "galerkin_pws",
    "rwg_surface",
    "galerkin_dense",
)
EXPERIMENTAL_BACKENDS = (
    "matrix_free",
    "hmat",
)
INTERNAL_BACKENDS = (
    "galerkin_pws",
    "rwg_surface",
    "galerkin_dense",
    "gpu_metal",
    "gpu_dense",
    "auto",
    "reference_dense",
    "mixed_dense",
    "matrix_free",
    "hmat",
)
EXTERNAL_BACKENDS = (
    "nec2c",
)
VALID_BACKENDS = INTERNAL_BACKENDS + EXTERNAL_BACKENDS
VALID_DEFAULT_ZREF = (50.0, 75.0, 100.0, 200.0, 300.0, 600.0)
BEST_DEFAULT_BACKEND = "galerkin_pws"


def is_primary_internal_backend(
    code: str,
    *,
    platform_name: str | None = None,
    cuda_available: bool = False,
) -> bool:
    """Return True for production internal solvers on the given platform."""
    if code in PRIMARY_INTERNAL_BACKENDS:
        return True
    plat = (platform_name or sys.platform).lower()
    if plat == "darwin" and code == "gpu_metal":
        return True
    return bool(plat != "darwin" and cuda_available and code == "gpu_dense")


def is_experimental_backend(
    code: str,
    *,
    platform_name: str | None = None,
    cuda_available: bool = False,
) -> bool:
    """Return True for internal backends hidden unless experimental is enabled."""
    return (
        code in VALID_BACKENDS
        and code not in EXTERNAL_BACKENDS
        and not is_primary_internal_backend(
            code,
            platform_name=platform_name,
            cuda_available=cuda_available,
        )
    )


def effective_default_backend(
    settings: AppSettings,
    *,
    platform_name: str | None = None,
    cuda_available: bool = False,
    metal_available: bool = False,
) -> str:
    """Return the safe default backend to select for ``settings``."""
    _ = platform_name
    cand = settings.default_backend
    if cand not in VALID_BACKENDS:
        return BEST_DEFAULT_BACKEND
    if cand == "gpu_metal" and not metal_available:
        return BEST_DEFAULT_BACKEND
    if cand == "gpu_dense" and not cuda_available:
        return BEST_DEFAULT_BACKEND
    if not settings.show_experimental_solvers and cand in EXPERIMENTAL_BACKENDS:
        return BEST_DEFAULT_BACKEND
    return cand


def visible_backend_groups(
    *,
    show_experimental: bool = False,
    platform_name: str | None = None,
    cuda_available: bool = False,
    metal_available: bool = False,  # noqa: ARG001 — kept for API parity
    pinned_backend: str | None = None,
) -> list[tuple[str, tuple[str, ...]]]:
    """Return ordered ``(group_i18n_key, backend_codes)`` sections for UI combos.

    * On macOS (``darwin``), ``gpu_metal`` appears in Internal Solvers and
      CUDA ``gpu_dense`` is hidden unless experimental solvers are shown.
    * On Linux/Windows, ``gpu_dense`` appears in Internal Solvers when CUDA is
      available; otherwise it stays hidden unless experimental solvers are shown.
    * When ``show_experimental`` is ``False`` and a loaded project explicitly
      references an experimental backend, ``pinned_backend`` keeps it visible
      under the Experimental Solvers section without mutating user settings.
    """
    plat = (platform_name or sys.platform).lower()
    internal: list[str] = list(PRIMARY_INTERNAL_BACKENDS)
    if plat == "darwin":
        internal.append("gpu_metal")
    elif cuda_available:
        internal.append("gpu_dense")

    experimental: list[str] = []
    if show_experimental:
        experimental.extend(EXPERIMENTAL_BACKENDS)
        if "gpu_dense" not in internal:
            experimental.append("gpu_dense")
        if (
            pinned_backend
            and pinned_backend in VALID_BACKENDS
            and pinned_backend not in internal
            and pinned_backend not in experimental
            and pinned_backend not in EXTERNAL_BACKENDS
        ):
            experimental.append(pinned_backend)
    elif (
        pinned_backend
        and pinned_backend in VALID_BACKENDS
        and pinned_backend not in internal
        and pinned_backend not in EXTERNAL_BACKENDS
    ):
        experimental.append(pinned_backend)

    groups: list[tuple[str, tuple[str, ...]]] = [
        ("backend_grp_internal", tuple(internal)),
    ]
    if experimental:
        groups.append(("backend_grp_experimental", tuple(experimental)))
    groups.append(("backend_grp_external", EXTERNAL_BACKENDS))
    return groups


@dataclass
class AppSettings:
    """User preferences persisted in the per-user AntFieldBench config file."""

    language: str = "en"
    theme: str = "dark"
    default_layout: str = "side_by_side"
    default_backend: str = "galerkin_pws"
    default_zref_ohm: float = 50.0
    show_transcript: bool = True
    show_context_help: bool = True
    auto_compute_on_preset: bool = True
    show_experimental_solvers: bool = False
    last_export_dir: str = ""
    collapsed_preset_groups: list[str] = field(default_factory=list)
    nec2c_path: str = ""
    brew_path: str = ""
    git_path: str = ""

    def normalized(self) -> AppSettings:
        """Return a sanitized copy with every field clamped to valid domains."""
        lang_raw = str(self.language or "en").strip().lower()
        language = lang_raw if lang_raw in VALID_LANGUAGES else "en"
        theme = self.theme if self.theme in VALID_THEMES else "dark"
        layout = (self.default_layout if self.default_layout in VALID_LAYOUTS
                  else "side_by_side")
        backend = (self.default_backend
                   if self.default_backend in VALID_BACKENDS
                   else "galerkin_pws")
        try:
            zref = float(self.default_zref_ohm)
            if not math.isfinite(zref) or not (1.0 <= zref <= 1e5):
                zref = 50.0
        except (TypeError, ValueError):
            zref = 50.0
        last_exp = str(self.last_export_dir or "").strip()
        raw_cg = self.collapsed_preset_groups
        collapsed_groups: list[str] = []
        if isinstance(raw_cg, (list, tuple, set)):
            seen_g: set[str] = set()
            for g in raw_cg:
                gs = str(g or "").strip()
                if gs and gs not in seen_g:
                    seen_g.add(gs)
                    collapsed_groups.append(gs)
        return AppSettings(
            language=language,
            theme=theme,
            default_layout=layout,
            default_backend=backend,
            default_zref_ohm=zref,
            show_transcript=bool(self.show_transcript),
            show_context_help=bool(self.show_context_help),
            auto_compute_on_preset=bool(self.auto_compute_on_preset),
            show_experimental_solvers=bool(self.show_experimental_solvers),
            last_export_dir=last_exp,
            collapsed_preset_groups=collapsed_groups,
            nec2c_path=str(self.nec2c_path or "").strip(),
            brew_path=str(self.brew_path or "").strip(),
            git_path=str(self.git_path or "").strip(),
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
