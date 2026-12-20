"""CuPy/device discovery (lazy import — CPU-only installs stay clean).

``cupy-cuda12x`` is an OPTIONAL ``[gpu]`` extra (docs/DEPENDENCIES.md);
importing it here happens only when a solve is actually requested, and
absence is an honest refusal, never a silent CPU fallback (a "GPU solve"
that secretly ran on the CPU would poison exactly the measurements this
backend exists to make).
"""
from __future__ import annotations

import importlib
from types import ModuleType

_MODULE = "cupy"


def get_cupy() -> ModuleType | None:
    """The cupy module, or ``None`` when the CUDA stack is unavailable."""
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
        attrs = dev.attributes
        report["name"] = str(attrs.get("Device Name", "unknown"))
        report["capability"] = f"{attrs.get('Compute Capability Major', '?')}" \
            f".{attrs.get('Compute Capability Minor', '?')}"
    except Exception as exc:  # pragma: no cover - depends on driver stack
        report["device_error"] = f"{type(exc).__name__}: {exc}"
    report["cupy_version"] = getattr(xp, "__version__", "unknown")
    return report
