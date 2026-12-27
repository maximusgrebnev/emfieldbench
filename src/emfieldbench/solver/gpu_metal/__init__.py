"""Apple Silicon Metal GPU + Accelerate mixed-precision solver backend."""
from .backend import GpuMetalBackend
from .device import is_apple_silicon, is_metal_available, metal_status

__all__ = [
    "GpuMetalBackend",
    "is_apple_silicon",
    "is_metal_available",
    "metal_status",
]
