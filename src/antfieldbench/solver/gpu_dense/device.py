"""CuPy/device discovery (lazy import — CPU-only installs stay clean).

``cupy-cuda12x`` is an OPTIONAL ``[gpu]`` extra (docs/DEPENDENCIES.md);
importing it here happens only when a solve is actually requested, and
absence is an honest refusal, never a silent CPU fallback (a "GPU solve"
that secretly ran on the CPU would poison exactly the measurements this
backend exists to make).
"""
from __future__ import annotations

import importlib
import sys
from types import ModuleType
from typing import Any

_MODULE = "cupy"
_STATUS_CACHE: dict[tuple[str, int], dict[str, Any]] = {}


def _reset_cuda_status_cache() -> None:
    """Clear cached CUDA probe results (for tests after monkeypatching)."""
    _STATUS_CACHE.clear()


def _format_cuda_version(raw: Any) -> str | None:
    try:
        ver = int(raw)
    except (TypeError, ValueError):
        return None
    if ver <= 0:
        return None
    return f"{ver // 1000}.{(ver % 1000) // 10}"


def _format_capability(dev: Any, attrs: dict[str, Any]) -> str:
    cc = getattr(dev, "compute_capability", None)
    if cc is not None and str(cc).strip().isdigit():
        num = int(str(cc).strip())
        return f"{num // 10}.{num % 10}"
    major = attrs.get("ComputeCapabilityMajor")
    minor = attrs.get("ComputeCapabilityMinor")
    if major is None:
        major = attrs.get("Compute Capability Major")
    if minor is None:
        minor = attrs.get("Compute Capability Minor")
    if major is not None and minor is not None:
        return f"{major}.{minor}"
    return "?.?"


def _read_device_name(xp: ModuleType, dev: Any, attrs: dict[str, Any]) -> str:
    try:
        props = xp.cuda.runtime.getDeviceProperties(int(dev.id))
        raw_name = props.get("name") if isinstance(props, dict) else None
        if isinstance(raw_name, (bytes, bytearray)):
            decoded = raw_name.decode("utf-8", errors="replace").strip()
            if decoded:
                return decoded
        elif raw_name:
            return str(raw_name).strip()
    except Exception:
        pass
    legacy = attrs.get("Device Name")
    if legacy:
        return str(legacy)
    return "CUDA GPU"


def get_cupy() -> ModuleType | None:
    """The cupy module, or ``None`` when the CUDA stack is unavailable."""
    if sys.platform == "darwin":
        return None
    try:
        return importlib.import_module(_MODULE)
    except (ImportError, ModuleNotFoundError):
        return None
    except Exception:
        # a broken CUDA install (import explodes) is also an honest "no GPU"
        return None


def device_report(xp: ModuleType) -> dict:
    """Best-effort device metadata for provenance/diagnostics."""
    report: dict = {}
    try:
        dev = xp.cuda.Device()
        report["device_id"] = int(dev.id)
        free_b, total_b = dev.mem_info
        report["vram_total_bytes"] = int(total_b)
        report["vram_free_bytes_at_entry"] = int(free_b)
        raw_attrs = getattr(dev, "attributes", None)
        attrs = raw_attrs if isinstance(raw_attrs, dict) else {}
        report["name"] = _read_device_name(xp, dev, attrs)
        report["capability"] = _format_capability(dev, attrs)
        try:
            rt = getattr(getattr(xp, "cuda", None), "runtime", None)
            if rt is not None:
                rt_ver = _format_cuda_version(rt.runtimeGetVersion())
                if rt_ver is not None:
                    report["cuda_runtime_version"] = rt_ver
                drv_ver = _format_cuda_version(rt.driverGetVersion())
                if drv_ver is not None:
                    report["cuda_driver_version"] = drv_ver
        except Exception:
            pass
    except Exception as exc:  # pragma: no cover - depends on driver stack
        report["device_error"] = f"{type(exc).__name__}: {exc}"
    report["cupy_version"] = getattr(xp, "__version__", "unknown")
    return report


def cuda_status() -> dict[str, Any]:
    """Structured CUDA availability status for GUI gating and diagnostics.

    Always reports ``available=False`` on macOS (no NVIDIA CUDA support) and on
    Linux/Windows hosts lacking either CuPy or an operational NVIDIA CUDA GPU.

    Cached per ``(sys.platform, id(get_cupy))`` so repeated GUI refreshes do
    not re-query ``Device().mem_info``, while monkeypatching either attribute
    in tests automatically bypasses stale cache entries.
    """
    if sys.platform == "darwin":
        return {
            "available": False,
            "device": None,
            "reason": "macOS does not support NVIDIA CUDA",
        }
    key = (sys.platform, id(get_cupy))
    cached = _STATUS_CACHE.get(key)
    if cached is not None:
        return dict(cached)
    xp = get_cupy()
    if xp is None:
        st: dict[str, Any] = {
            "available": False,
            "device": None,
            "reason": "CuPy / NVIDIA CUDA runtime not installed",
        }
    else:
        rep = device_report(xp)
        if "device_error" in rep:
            st = {
                "available": False,
                "device": None,
                "reason": str(rep["device_error"]),
            }
        else:
            st = {
                "available": True,
                "device": str(rep.get("name") or "CUDA GPU"),
                "reason": "",
            }
    _STATUS_CACHE[key] = st
    return dict(st)


def is_cuda_available() -> bool:
    """Return ``True`` iff an operational NVIDIA CUDA GPU + CuPy stack exists."""
    return bool(cuda_status()["available"])
