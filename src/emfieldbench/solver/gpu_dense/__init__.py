"""NVIDIA CUDA FP64 dense MoM backend — CuPy + cuSOLVER path for RTX-class GPUs.

Implements EMFieldBench's primary high-accuracy formulations in full FP64 on
NVIDIA CUDA:
* **Wire models (`AFB-EFIE-PWS-3.0`):** CUDA FP64 far-field PWS assembly
  (full or row-tiled) + exact cylindrical near-field + cuSOLVER FP64 LU solve.
* **Native 3D solid surfaces (`AFB-EFIE-RWG-3D-1.0`):** CUDA FP64 far-field
  RWG assembly (full or row-tiled) + cuSOLVER FP64 LU solve.

The legacy M3 ``assemble_impedance_device`` helper (``AFB-EFIE-PULSE-1.0``)
remains exported in :mod:`.assembly` for frozen-Z checksum regression tests.

Honesty envelope:
* no CUDA stack on the machine -> honest refusal naming the ``[gpu]``
  extra and the CPU fallback (``galerkin_pws``);
* fp32/tf32/mixed are M4 experiments — fp64 only here.
"""
from .assembly import assemble_pws_far_z2_device, assemble_rwg_far_s0_device
from .backend import GpuDenseBackend
from .device import (
    CUDA_DOWNLOAD_URL,
    WINGET_CUDA_ID,
    WINGET_CUDA_VERSION,
    _reset_cuda_status_cache,
    cuda_setup_diagnosis,
    cuda_status,
    detect_nvidia_gpu,
    device_report,
    find_host_cuda_12,
    find_other_host_cuda,
    get_cupy,
    is_cuda_available,
    trigger_cuda_install,
)

__all__ = [
    "CUDA_DOWNLOAD_URL",
    "GpuDenseBackend",
    "WINGET_CUDA_ID",
    "WINGET_CUDA_VERSION",
    "_reset_cuda_status_cache",
    "assemble_pws_far_z2_device",
    "assemble_rwg_far_s0_device",
    "cuda_setup_diagnosis",
    "cuda_status",
    "detect_nvidia_gpu",
    "device_report",
    "find_host_cuda_12",
    "find_other_host_cuda",
    "get_cupy",
    "is_cuda_available",
    "trigger_cuda_install",
]
