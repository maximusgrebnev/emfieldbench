"""CuPy/device discovery (lazy import — CPU-only installs stay clean).

``cupy-cuda12x`` is an OPTIONAL ``[gpu]`` extra (docs/DEPENDENCIES.md);
importing it here happens only when a solve is actually requested, and
absence is an honest refusal, never a silent CPU fallback (a "GPU solve"
that secretly ran on the CPU would poison exactly the measurements this
backend exists to make).
"""
from __future__ import annotations

import contextlib
import ctypes
import importlib
import importlib.util
import os
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path
from types import ModuleType
from typing import Any

CUDA_DOWNLOAD_URL = "https://developer.nvidia.com/cuda-downloads"
WINGET_CUDA_ID = "Nvidia.CUDA"
WINGET_CUDA_VERSION = "12.9"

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


def detect_nvidia_gpu() -> dict[str, Any]:
    """Best-effort detection of NVIDIA GPU hardware/driver without requiring CuPy.

    Always returns ``has_nvidia_gpu=False`` on macOS. Never raises.
    """
    if sys.platform == "darwin":
        return {"has_nvidia_gpu": False, "gpu_name": None}

    has_driver = False
    if sys.platform == "win32":
        with contextlib.suppress(OSError, AttributeError):
            ctypes.WinDLL("nvcuda.dll")
            has_driver = True

    gpu_name: str | None = None
    smi = shutil.which("nvidia-smi")
    if smi is None and sys.platform == "win32":
        sys_root = Path(os.environ.get("SYSTEMROOT", r"C:\Windows"))
        cand = sys_root / "System32" / "nvidia-smi.exe"
        if cand.is_file():
            smi = str(cand)
    if smi:
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": 2.5,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            proc = subprocess.run(
                [smi, "--query-gpu=name", "--format=csv,noheader"],
                **kwargs,
            )
            if proc.returncode == 0:
                lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
                if lines:
                    has_driver = True
                    gpu_name = lines[0]

    return {"has_nvidia_gpu": bool(has_driver), "gpu_name": gpu_name}


def _has_cuda_12_runtime(root: Path) -> bool:
    """Return True if ``root`` looks like an installed CUDA 12.x toolkit."""
    if not root.is_dir():
        return False
    if sys.platform == "win32":
        for bin_sub in ("bin", os.path.join("bin", "x64")):
            bin_dir = root / bin_sub
            if bin_dir.is_dir() and any(
                (bin_dir / dll).is_file()
                for dll in ("cudart64_12.dll", "nvrtc64_120_0.dll")
            ):
                return True
        return False
    for lib_sub in ("lib64", "lib"):
        lib_dir = root / lib_sub
        if lib_dir.is_dir() and any(lib_dir.glob("libcudart.so.12*")):
            return True
    return False


def _has_any_cuda_runtime(root: Path) -> bool:
    """Return True if ``root`` contains any installed CUDA toolkit (e.g. 13.x)."""
    if not root.is_dir():
        return False
    if sys.platform == "win32":
        for bin_sub in ("bin", os.path.join("bin", "x64")):
            bin_dir = root / bin_sub
            if bin_dir.is_dir() and (
                any(bin_dir.glob("cudart64_*.dll"))
                or any(bin_dir.glob("nvrtc64_*.dll"))
            ):
                return True
        return False
    for lib_sub in ("lib64", "lib"):
        lib_dir = root / lib_sub
        if lib_dir.is_dir() and any(lib_dir.glob("libcudart.so.*")):
            return True
    return False


def _cuda_version_sort_key(path: Path) -> tuple[int, int, str]:
    name = path.name.lower().lstrip("v")
    if name.startswith("cuda-"):
        name = name[5:]
    parts = name.split(".")
    try:
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
    except ValueError:
        return (0, 0, path.name)
    return (major, minor, path.name)


def find_host_cuda_12() -> str | None:
    """Locate an installed host NVIDIA CUDA 12.x toolkit directory, if any."""
    if sys.platform == "darwin":
        return None
    candidates: list[Path] = []
    for env_key in ("CUDA_PATH", "CUDA_HOME"):
        val = os.environ.get(env_key, "").strip()
        if val:
            candidates.append(Path(val))
    if sys.platform == "win32":
        prog_files = Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
        cuda_base = prog_files / "NVIDIA GPU Computing Toolkit" / "CUDA"
        if cuda_base.is_dir():
            v12 = sorted(
                (p for p in cuda_base.glob("v12.*") if p.is_dir()),
                key=_cuda_version_sort_key,
                reverse=True,
            )
            candidates.extend(v12)
    else:
        usr_local = Path("/usr/local")
        if usr_local.is_dir():
            v12 = sorted(
                (p for p in usr_local.glob("cuda-12*") if p.is_dir()),
                key=_cuda_version_sort_key,
                reverse=True,
            )
            candidates.extend(v12)
            candidates.append(usr_local / "cuda")

    seen: set[str] = set()
    for cand in candidates:
        key = str(cand).lower()
        if key in seen:
            continue
        seen.add(key)
        if _has_cuda_12_runtime(cand):
            return str(cand)
    return None


def find_other_host_cuda() -> str | None:
    """Locate a non-12.x host CUDA toolkit (e.g. CUDA 13.x) if installed."""
    if sys.platform == "darwin":
        return None
    candidates: list[Path] = []
    for env_key in ("CUDA_PATH", "CUDA_HOME"):
        val = os.environ.get(env_key, "").strip()
        if val:
            candidates.append(Path(val))
    if sys.platform == "win32":
        prog_files = Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
        cuda_base = prog_files / "NVIDIA GPU Computing Toolkit" / "CUDA"
        if cuda_base.is_dir():
            others = sorted(
                (
                    p
                    for p in cuda_base.glob("v*")
                    if p.is_dir() and not p.name.lower().startswith("v12.")
                ),
                key=_cuda_version_sort_key,
                reverse=True,
            )
            candidates.extend(others)
    else:
        usr_local = Path("/usr/local")
        if usr_local.is_dir():
            others = sorted(
                (
                    p
                    for p in usr_local.glob("cuda-*")
                    if p.is_dir() and not p.name.lower().startswith("cuda-12")
                ),
                key=_cuda_version_sort_key,
                reverse=True,
            )
            candidates.extend(others)
            candidates.append(usr_local / "cuda")

    seen: set[str] = set()
    for cand in candidates:
        key = str(cand).lower()
        if key in seen:
            continue
        seen.add(key)
        if _has_any_cuda_runtime(cand) and not _has_cuda_12_runtime(cand):
            return str(cand)
    return None


def cuda_setup_diagnosis() -> dict[str, Any]:
    """Return structured diagnosis for the startup CUDA prompt & Settings."""
    is_darwin = sys.platform == "darwin"
    if is_darwin:
        return {
            "is_darwin": True,
            "cuda_available": False,
            "has_nvidia_gpu": False,
            "gpu_name": None,
            "cupy_installed": False,
            "host_cuda_path": None,
            "other_cuda_path": None,
            "winget_available": False,
            "needs_cuda_toolkit": False,
            "should_prompt_startup": False,
        }

    st = cuda_status()
    cuda_ok = bool(st["available"])
    if cuda_ok:
        return {
            "is_darwin": False,
            "cuda_available": True,
            "has_nvidia_gpu": True,
            "gpu_name": st.get("device"),
            "cupy_installed": True,
            "host_cuda_path": find_host_cuda_12(),
            "other_cuda_path": None,
            "winget_available": bool(
                sys.platform == "win32" and shutil.which("winget")
            ),
            "needs_cuda_toolkit": False,
            "should_prompt_startup": False,
        }

    hw = detect_nvidia_gpu()
    has_gpu = bool(hw["has_nvidia_gpu"])
    gpu_name = hw["gpu_name"]
    cupy_ok = bool(importlib.util.find_spec(_MODULE) is not None)
    host_cuda = find_host_cuda_12()
    other_cuda = None if host_cuda else find_other_host_cuda()
    winget_ok = bool(sys.platform == "win32" and shutil.which("winget"))
    needs_toolkit = bool(has_gpu and not host_cuda)
    return {
        "is_darwin": False,
        "cuda_available": False,
        "has_nvidia_gpu": has_gpu,
        "gpu_name": gpu_name,
        "cupy_installed": cupy_ok,
        "host_cuda_path": host_cuda,
        "other_cuda_path": other_cuda,
        "winget_available": winget_ok,
        "needs_cuda_toolkit": needs_toolkit,
        "should_prompt_startup": bool(has_gpu and not cuda_ok),
    }


def trigger_cuda_install(
    *, launch_winget: bool = True, force: bool = False
) -> tuple[str, str]:
    """Launch CUDA 12.9 Toolkit installation (Windows ``winget``) or open
    NVIDIA's official CUDA Toolkit download page in the default web browser.

    Pins ``--version 12.9 --exact`` because ``cupy-cuda12x`` requires CUDA 12.x
    DLLs rather than CUDA 13.x. When another CUDA version (such as 13.x) is
    already installed under ``Nvidia.CUDA``, ``--force`` is added automatically
    so ``winget`` installs CUDA 12.9 side-by-side instead of exiting with
    "Found an existing package already installed".

    Returns ``(action, detail)`` where ``action`` is ``"winget"`` or ``"browser"``.
    """
    if launch_winget and sys.platform == "win32":
        winget = shutil.which("winget")
        if winget:
            use_force = bool(force or find_other_host_cuda())
            force_flag = " --force" if use_force else ""
            cmd = (
                f"winget install --id {WINGET_CUDA_ID} "
                f"--version {WINGET_CUDA_VERSION} --exact{force_flag} "
                "--accept-source-agreements"
            )
            ps = shutil.which("powershell") or "powershell"
            with contextlib.suppress(OSError):
                subprocess.Popen(
                    [ps, "-NoExit", "-Command", cmd],
                    creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
                )
                return ("winget", cmd)
    webbrowser.open(CUDA_DOWNLOAD_URL)
    return ("browser", CUDA_DOWNLOAD_URL)
