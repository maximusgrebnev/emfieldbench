"""Strategy B (M3): dense GPU FP64 backend — CuPy path for RTX-class devices.

Purpose (PLAN.md §4 Strategy B): measure what a real GPU is actually worth
for conventional double-precision MoM — GPU FP64 assembly (full and tiled),
cuSOLVER dense solve, explicit host/device transfer accounting, CPU/GPU
parity inside the frozen formulation **AFB-EFIE-PULSE-1.0** (the assembly
shares the frozen kernel composition with the CPU reference via the xp
parameter of :mod:`antfieldbench.formulation.efie` — one source of truth).

Honesty envelope (this repo's CUDA policy):
* no CUDA stack on the machine -> honest refusal naming the ``[gpu]``
  extra and the CPU fallback;
* ground_impedance_mode "sommerfeld" stays CPU-only (the surface-integral
  remainder is scipy quadrature — a GPU port is a separate milestone);
* fp32/tf32/mixed are M4 experiments — fp64 only at M3.
"""
from .backend import GpuDenseBackend
from .device import (
    _reset_cuda_status_cache,
    cuda_status,
    device_report,
    get_cupy,
    is_cuda_available,
)

__all__ = [
    "GpuDenseBackend",
    "_reset_cuda_status_cache",
    "cuda_status",
    "device_report",
    "get_cupy",
    "is_cuda_available",
]
