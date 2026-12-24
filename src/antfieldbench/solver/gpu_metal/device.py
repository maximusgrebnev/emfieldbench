"""Apple Silicon Metal / Accelerate device discovery (macOS only)."""
from __future__ import annotations

import os
import platform
import sys
from typing import Any

from .metal_bridge import last_metal_error, metal_device_info

_STATUS_CACHE: dict[str, Any] | None = None


def is_apple_silicon() -> bool:
    """Return ``True`` on arm64 macOS (M-series unified-memory hosts)."""
    return sys.platform == "darwin" and platform.machine().lower() in (
        "arm64",
        "aarch64",
    )


def _sysctl_mem_bytes() -> int | None:
    try:
        pages = os.sysconf("SC_PAGE_SIZE")
        count = os.sysconf("SC_PHYS_PAGES")
        if pages > 0 and count > 0:
            return int(pages * count)
    except (ValueError, OSError, AttributeError):
        pass
    return None


def _reset_metal_status_cache() -> None:
    global _STATUS_CACHE
    _STATUS_CACHE = None


def metal_status() -> dict[str, Any]:
    """Structured availability report for Apple Metal / Accelerate solver.

    Cached after the first probe on macOS; call
    :func:`_reset_metal_status_cache` in tests after monkeypatching.
    """
    global _STATUS_CACHE
    if sys.platform != "darwin":
        return {
            "available": False,
            "metal_gpu": False,
            "accelerate": False,
            "device": None,
            "unified_memory_bytes": None,
            "mode": "unavailable",
            "reason": "Metal / Apple Accelerate is only available on macOS",
        }
    if _STATUS_CACHE is not None:
        return dict(_STATUS_CACHE)

    info = metal_device_info()
    if info is not None:
        name, mem_bytes = info
        st = {
            "available": True,
            "metal_gpu": True,
            "accelerate": True,
            "device": name,
            "unified_memory_bytes": int(mem_bytes) or _sysctl_mem_bytes(),
            "mode": "metal_gpu",
            "reason": "",
        }
    else:
        st = {
            "available": True,
            "metal_gpu": False,
            "accelerate": True,
            "device": "Apple Accelerate (AMX/BLAS)",
            "unified_memory_bytes": _sysctl_mem_bytes(),
            "mode": "accelerate_fallback",
            "reason": last_metal_error() or "Metal compute pipeline unavailable",
        }
    _STATUS_CACHE = st
    return dict(st)


def is_metal_available() -> bool:
    """Return ``True`` when Metal GPU or Apple Accelerate fallback is usable."""
    return bool(metal_status()["available"])
