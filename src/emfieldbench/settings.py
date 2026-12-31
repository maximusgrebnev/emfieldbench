"""Persistent user application settings for EMFieldBench.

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

DEFAULT_AI_MAX_STEPS: int = 32
MAX_AI_MAX_STEPS: int = 99
AI_PERMISSION_SCOPES: tuple[str, ...] = (
    "workspace_write",
    "external_files",
    "local_network",
    "internet",
)
VALID_AI_PERMISSION_MODES: tuple[str, ...] = ("auto", "ask", "deny")
_DEFAULT_AI_PERMISSIONS: dict[str, str] = {
    "workspace_write": "auto",
    "external_files": "ask",
    "local_network": "auto",
    "internet": "ask",
}


def default_ai_permissions() -> dict[str, str]:
    """Return a fresh copy of the default AI permission policy."""
    return dict(_DEFAULT_AI_PERMISSIONS)


def normalize_ai_permissions(raw: Any) -> dict[str, str]:
    """Normalize any mapping into a complete, valid AI permission policy dict."""
    out = default_ai_permissions()
    if not isinstance(raw, dict):
        return out
    for scope in AI_PERMISSION_SCOPES:
        val = str(raw.get(scope, "")).strip().lower()
        if val == "allow":
            val = "auto"
        if val in VALID_AI_PERMISSION_MODES:
            out[scope] = val
    return out

VALID_AI_EFFORT_LEVELS: tuple[str, ...] = (
    "auto",
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)


def normalize_ai_effort(value: Any) -> str:
    """Normalize a reasoning-effort key to a canonical lowercase value."""
    cleaned = str(value or "auto").strip().lower()
    if cleaned in ("", "default"):
        return "auto"
    if cleaned == "off":
        return "none"
    if cleaned in VALID_AI_EFFORT_LEVELS:
        return cleaned
    # Allow custom variant keys from OpenCode model configs (alphanumeric/dash)
    if all(ch.isalnum() or ch in ("-", "_") for ch in cleaned) and len(cleaned) <= 24:
        return cleaned
    return "auto"


VALID_THEMES = ("dark", "dark_gray", "sodium_amber", "light", "light_gray")
VALID_COLOR_SCHEMES: tuple[str, ...] = (
    "default",
    "nordic_slate",
    "soft_cobalt",
    "graphite",
    "sage_teal",
    "forest_olive",
    "warm_amber",
    "soft_violet",
)
VALID_LANGUAGES = ("en", "ru")


def normalize_color_scheme(value: Any) -> str:
    """Normalize an appearance color scheme key to a valid curated preset."""
    cleaned = str(value or "default").strip().lower()
    return cleaned if cleaned in VALID_COLOR_SCHEMES else "default"


def normalize_hex_color(value: Any) -> str:
    """Normalize an optional ``#RRGGBB`` (or ``#RGB``) color string, or ``""``."""
    raw = str(value or "").strip()
    if not raw:
        return ""
    if not raw.startswith("#"):
        raw = "#" + raw
    hex_chars = "0123456789abcdefABCDEF"
    if len(raw) == 4 and all(ch in hex_chars for ch in raw[1:]):
        raw = "#" + "".join(ch * 2 for ch in raw[1:])
    if len(raw) == 7 and all(ch in hex_chars for ch in raw[1:]):
        return raw.upper()
    return ""
VALID_LAYOUTS = ("side_by_side", "stacked", "model", "chart")
VALID_SIDE_PANELS = ("none", "help", "copilot")
VALID_RIGHT_PANELS = VALID_SIDE_PANELS
PRIMARY_INTERNAL_BACKENDS = (
    "galerkin_pws",
    "rwg_surface",
    "hmat",
    "galerkin_dense",
)
EXPERIMENTAL_BACKENDS = (
    "matrix_free",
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

#: Safe floor, default, and hard ceiling for dense 3D surface RWG edge cap.
MIN_SURFACE_RWG_EDGES = 6000
DEFAULT_MAX_SURFACE_RWG_EDGES = 8500
HARD_MAX_SURFACE_RWG_EDGES = 32000

_MAX_RWG_EDGES_OVERRIDE: int | None = None
_SETTINGS_RWG_CACHE: tuple[str, float, int] | None = None


def detect_system_ram_gb() -> float | None:
    """Return total physical system RAM in GiB (pure stdlib), or None."""
    try:
        if os.name == "nt":
            import ctypes

            class _MemStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatusEx()
            stat.dwLength = ctypes.sizeof(_MemStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return float(stat.ullTotalPhys) / (1024.0 ** 3)
            return None
        if hasattr(os, "sysconf"):
            pages = int(os.sysconf("SC_PHYS_PAGES"))
            page_sz = int(os.sysconf("SC_PAGE_SIZE"))
            if pages > 0 and page_sz > 0:
                return float(pages * page_sz) / (1024.0 ** 3)
    except Exception:  # noqa: BLE001
        return None
    return None


def estimate_rwg_dense_ram_gb(n_edges: int) -> tuple[float, float]:
    """Return ``(matrix_gib, est_peak_gib)`` for an ``N x N`` FP64 complex128 RWG solve."""
    n = max(0, int(n_edges))
    matrix_gib = (float(n) * float(n) * 16.0) / (1024.0 ** 3)
    return matrix_gib, matrix_gib * 1.55


def recommended_max_surface_rwg_edges(ram_gb: float | None = None) -> int:
    """Return a hardware-aware safe upper bound for the dense RWG slider.

    With Rust ``O(T)`` scratch assembly (``AFB-12``) and GPU backends, peak
    dense solve memory is ~1.55x the ``complex128`` matrix ``Z``. Budgets ~23%
    of physical RAM for ``Z`` (~35% peak RAM), snapped to 500-edge steps and
    clamped to ``[10000, HARD_MAX_SURFACE_RWG_EDGES]`` (or ``8500`` on very
    low-RAM systems).
    """
    mem = detect_system_ram_gb() if ram_gb is None else ram_gb
    if mem is None or not math.isfinite(mem) or mem <= 0.0:
        return 16000
    budget_bytes = (0.23 * float(mem)) * (1024.0 ** 3)
    raw_edges = math.sqrt(max(budget_bytes / 16.0, 0.0))
    snapped = int(raw_edges // 500) * 500
    floor = DEFAULT_MAX_SURFACE_RWG_EDGES if mem < 7.5 else 10000
    return max(floor, min(HARD_MAX_SURFACE_RWG_EDGES, snapped))


def normalize_max_surface_rwg_edges(value: Any) -> int:
    """Clamp candidate dense RWG cap to ``[MIN_SURFACE_RWG_EDGES, HARD_MAX_SURFACE_RWG_EDGES]``."""
    try:
        n = int(round(float(value)))
    except (TypeError, ValueError):
        return DEFAULT_MAX_SURFACE_RWG_EDGES
    return max(MIN_SURFACE_RWG_EDGES, min(HARD_MAX_SURFACE_RWG_EDGES, n))


def set_max_surface_rwg_edges(limit: int | None) -> int:
    """Set (or clear with ``None``) the process-wide dense 3D surface RWG edge limit."""
    global _MAX_RWG_EDGES_OVERRIDE
    if limit is None:
        _MAX_RWG_EDGES_OVERRIDE = None
        return get_max_surface_rwg_edges()
    norm = normalize_max_surface_rwg_edges(limit)
    _MAX_RWG_EDGES_OVERRIDE = norm
    return norm


def get_max_surface_rwg_edges() -> int:
    """Return the active dense 3D surface RWG edge limit.

    Precedence:
    1. In-process override set via :func:`set_max_surface_rwg_edges` (GUI/tests).
    2. ``EMFIELDBENCH_MAX_RWG_EDGES`` environment variable.
    3. Persisted ``max_surface_rwg_edges`` in the user's ``settings.json``
       (mtime-cached so live MCP servers pick up GUI settings changes).
    4. :data:`DEFAULT_MAX_SURFACE_RWG_EDGES` (8500).
    """
    global _SETTINGS_RWG_CACHE
    if _MAX_RWG_EDGES_OVERRIDE is not None:
        return _MAX_RWG_EDGES_OVERRIDE
    env_raw = (
        os.environ.get("EMFIELDBENCH_MAX_RWG_EDGES", "").strip()
        or os.environ.get("ANTFIELDBENCH_MAX_RWG_EDGES", "").strip()
    )
    if env_raw:
        return normalize_max_surface_rwg_edges(env_raw)
    try:
        src = default_settings_path()
        if src.exists():
            mtime = src.stat().st_mtime
            key = str(src)
            if _SETTINGS_RWG_CACHE is not None and _SETTINGS_RWG_CACHE[:2] == (key, mtime):
                return _SETTINGS_RWG_CACHE[2]
            raw = json.loads(src.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "max_surface_rwg_edges" in raw:
                val = normalize_max_surface_rwg_edges(raw["max_surface_rwg_edges"])
            else:
                val = DEFAULT_MAX_SURFACE_RWG_EDGES
            _SETTINGS_RWG_CACHE = (key, mtime, val)
            return val
    except Exception:  # noqa: BLE001
        pass
    return DEFAULT_MAX_SURFACE_RWG_EDGES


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
    cand = settings.default_backend
    if cand not in VALID_BACKENDS:
        return BEST_DEFAULT_BACKEND
    if cand == "gpu_metal" and not metal_available:
        return BEST_DEFAULT_BACKEND
    if cand == "gpu_dense" and not cuda_available:
        return BEST_DEFAULT_BACKEND
    if not settings.show_experimental_solvers and is_experimental_backend(
        cand,
        platform_name=platform_name,
        cuda_available=cuda_available,
    ):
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

    * On macOS (``darwin``), ``gpu_metal`` appears in Internal Solvers;
      CUDA ``gpu_dense`` is hidden unless CUDA is available or explicitly
      pinned by an opened project (and never appears under Experimental Solvers).
    * On Linux/Windows, ``gpu_dense`` always appears in Internal Solvers
      (enabled when CUDA is available, grayed out with setup guidance otherwise)
      and never appears under Experimental Solvers.
    * When ``show_experimental`` is ``False`` and a loaded project explicitly
      references an experimental backend, ``pinned_backend`` keeps it visible
      under the Experimental Solvers section without mutating user settings.
    """
    plat = (platform_name or sys.platform).lower()
    internal: list[str] = list(PRIMARY_INTERNAL_BACKENDS)
    if plat == "darwin":
        internal.append("gpu_metal")
        if cuda_available or pinned_backend == "gpu_dense":
            internal.append("gpu_dense")
    else:
        internal.append("gpu_dense")

    experimental: list[str] = []
    if show_experimental:
        experimental.extend(EXPERIMENTAL_BACKENDS)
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
    """User preferences persisted in the per-user EMFieldBench config file."""

    language: str = "en"
    theme: str = "dark"
    color_scheme: str = "default"
    accent_color: str = ""
    text_color: str = ""
    muted_text_color: str = ""
    default_layout: str = "side_by_side"
    default_backend: str = "galerkin_pws"
    cpu_threads: int = 0
    max_surface_rwg_edges: int = DEFAULT_MAX_SURFACE_RWG_EDGES
    default_zref_ohm: float = 50.0
    show_transcript: bool = True
    show_context_help: bool = True
    show_left_sidebar: bool = False
    left_panel_mode: str = "help"
    right_panel_mode: str = "copilot"
    show_history_panel: bool = False
    auto_compute_on_preset: bool = True
    auto_save_project: bool = True
    timestamp_filenames: bool = True
    show_experimental_solvers: bool = False
    last_export_dir: str = ""
    collapsed_preset_groups: list[str] = field(default_factory=list)
    nec2c_path: str = ""
    brew_path: str = ""
    git_path: str = ""
    suppress_cuda_prompt: bool = False
    ai_opencode_config: str = ""
    ai_active_model: str = ""
    ai_reasoning_effort: str = "auto"
    ai_max_steps: int = DEFAULT_AI_MAX_STEPS
    ai_workspace_dir: str = ""
    ai_permissions: dict[str, str] = field(default_factory=default_ai_permissions)

    def normalized(self) -> AppSettings:
        """Return a sanitized copy with every field clamped to valid domains."""
        lang_raw = str(self.language or "en").strip().lower()
        language = lang_raw if lang_raw in VALID_LANGUAGES else "en"
        theme = self.theme if self.theme in VALID_THEMES else "dark"
        layout = (self.default_layout if self.default_layout in VALID_LAYOUTS
                  else "side_by_side")
        lp_raw = str(self.left_panel_mode or "help").strip().lower()
        left_panel = lp_raw if lp_raw in VALID_SIDE_PANELS else "help"
        rp_raw = str(self.right_panel_mode or "copilot").strip().lower()
        right_panel = rp_raw if rp_raw in VALID_SIDE_PANELS else "copilot"
        if left_panel != "none" and left_panel == right_panel:
            left_panel = "none"
        try:
            ai_steps = max(1, min(MAX_AI_MAX_STEPS, int(self.ai_max_steps)))
        except (TypeError, ValueError):
            ai_steps = DEFAULT_AI_MAX_STEPS
        backend = (self.default_backend
                   if self.default_backend in VALID_BACKENDS
                   else "galerkin_pws")
        try:
            cpu_th = max(0, min(128, int(self.cpu_threads)))
        except (TypeError, ValueError):
            cpu_th = 0
        max_rwg = normalize_max_surface_rwg_edges(self.max_surface_rwg_edges)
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
            color_scheme=normalize_color_scheme(self.color_scheme),
            accent_color=normalize_hex_color(self.accent_color),
            text_color=normalize_hex_color(self.text_color),
            muted_text_color=normalize_hex_color(self.muted_text_color),
            default_layout=layout,
            default_backend=backend,
            cpu_threads=cpu_th,
            max_surface_rwg_edges=max_rwg,
            default_zref_ohm=zref,
            show_transcript=bool(self.show_transcript),
            show_context_help=bool(self.show_context_help),
            show_left_sidebar=bool(self.show_left_sidebar),
            left_panel_mode=left_panel,
            right_panel_mode=right_panel,
            show_history_panel=bool(self.show_history_panel),
            auto_compute_on_preset=bool(self.auto_compute_on_preset),
            auto_save_project=bool(self.auto_save_project),
            timestamp_filenames=bool(self.timestamp_filenames),
            show_experimental_solvers=bool(self.show_experimental_solvers),
            last_export_dir=last_exp,
            collapsed_preset_groups=collapsed_groups,
            nec2c_path=str(self.nec2c_path or "").strip(),
            brew_path=str(self.brew_path or "").strip(),
            git_path=str(self.git_path or "").strip(),
            suppress_cuda_prompt=bool(self.suppress_cuda_prompt),
            ai_opencode_config=str(self.ai_opencode_config or ""),
            ai_active_model=str(self.ai_active_model or "").strip(),
            ai_reasoning_effort=normalize_ai_effort(self.ai_reasoning_effort),
            ai_max_steps=ai_steps,
            ai_workspace_dir=str(self.ai_workspace_dir or "").strip(),
            ai_permissions=normalize_ai_permissions(self.ai_permissions),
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
        return Path(xdg) / "emfieldbench" / "settings.json"
    home = Path.home()
    if sys.platform == "darwin":
        return (home / "Library" / "Application Support" / "emfieldbench"
                / "settings.json")
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA", home / "AppData" / "Roaming"))
        return base / "emfieldbench" / "settings.json"
    return home / ".config" / "emfieldbench" / "settings.json"


def default_ai_workspace_dir() -> Path:
    """Default persistent folder where AI Copilot stores per-thread artifacts."""
    home = Path.home()
    docs = home / "Documents"
    base = docs if docs.is_dir() else home
    return base / "EMFieldBench" / "AI_Projects"


def load_settings(path: str | Path | None = None) -> AppSettings:
    """Load settings from disk, returning defaults if missing or corrupt."""
    src = Path(path) if path is not None else default_settings_path()
    if not src.exists() and path is None:
        legacy = src.parent.parent / "antfieldbench" / "settings.json"
        if legacy.exists():
            src = legacy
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
    fd, tmp_name = tempfile.mkstemp(prefix=".emfb_settings_", suffix=".tmp",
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
