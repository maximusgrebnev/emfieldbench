"""Reduced-precision value representations (emulations that are exact).

TF32/BF16 have no numpy dtype; the emulation rounds the FP32 mantissa to
the hardware width with round-to-nearest-even — the quantization a
Tensor Core kernel applies on input, applied here on the host. This is a
faithful *numerical* emulation (storage/representation), not a claim
about accumulation order inside a GPU kernel (that is measured by the
4090 runbook, docs/MIXED_PRECISION.md §4).
"""
from __future__ import annotations

import numpy as np

#: factorization modes understood by :func:`antfieldbench.solver.mixed_precision.refine.mixed_solve`
MODES = ("fp32", "tf32", "fp16", "bf16", "split_fp32")

#: explicit mantissa bits: FP32 23, TF32 10, BF16 7
_DROP_BITS = {"fp32": 0, "tf32": 13, "bf16": 16}


def _round_f32_bits(a: np.ndarray, drop: int) -> np.ndarray:
    """Round float32 values to ``23 - drop`` explicit mantissa bits (IEEE-754 RNE).

    Bit-integer arithmetic on the IEEE-754 layout: adding
    ``(half - 1) + lsb`` (where ``lsb`` is bit ``drop``, the kept LSB)
    and masking off the low ``drop`` bits implements exact round-to-nearest,
    ties-to-even. Inputs must be finite and within the mode's representable
    range (no overflow to inf).
    """
    a = np.ascontiguousarray(a, dtype=np.float32)
    if not np.all(np.isfinite(a)):
        raise ValueError("mantissa rounding is defined for finite inputs only")
    if drop == 0:
        return a
    low = (np.uint32(1) << np.uint32(drop)) - np.uint32(1)
    half = np.uint32(1) << np.uint32(drop - 1)
    bias = half - np.uint32(1)
    u = a.view(np.uint32).copy()
    lsb = (u >> np.uint32(drop)) & np.uint32(1)
    mag = u & np.uint32(0x7FFFFFFF)
    if np.any(mag + bias + lsb >= np.uint32(0x7F800000)):
        # Rounding would carry into exponent 0xFF (inf / sign collision);
        # callers must keep values inside the mode's finite range.
        raise ValueError("value at/above float32 max — outside emulation range")
    even = (u + bias + lsb) & ~low
    return even.view(np.float32)


def round_tf32(a: np.ndarray) -> np.ndarray:
    """TF32 quantization: float32 storage, 10 explicit mantissa bits."""
    return _round_f32_bits(a, _DROP_BITS["tf32"])


def round_bf16(a: np.ndarray) -> np.ndarray:
    """BF16 quantization: float32 storage, 7 explicit mantissa bits."""
    return _round_f32_bits(a, _DROP_BITS["bf16"])


def round_fp16(a: np.ndarray) -> np.ndarray:
    """FP16 quantization via the real float16 dtype (values return to float32)."""
    a = np.asarray(a, dtype=np.float32)
    if not np.all(np.isfinite(a)):
        raise ValueError("fp16 rounding is defined for finite inputs only")
    if np.any(np.abs(a) > np.float32(np.finfo(np.float16).max)):
        raise ValueError("value beyond float16 range — choose another mode")
    return a.astype(np.float16).astype(np.float32)


def quantize(a: np.ndarray, mode: str) -> np.ndarray:
    """Quantize float32 values for ``mode`` ('fp32' is the identity)."""
    if mode == "fp32":
        return np.asarray(a, dtype=np.float32)
    if mode == "tf32":
        return round_tf32(a)
    if mode == "bf16":
        return round_bf16(a)
    if mode == "fp16":
        return round_fp16(a)
    raise ValueError(f"unknown quantization mode {mode!r}; known: {MODES}")


def split_real_block(z: np.ndarray) -> np.ndarray:
    """Complex Z -> real 2N x 2N block [[Re, -Im], [Im, Re]] (exact).

    Solving the block with real arithmetic is algebraically identical to
    the complex solve (real/imag separation of ``Z x = b``); it lets real
    FP32 kernels serve complex MoM matrices (PLAN.md §4 C, real-block
    representation).
    """
    re, im = np.real(z), np.imag(z)
    n = z.shape[0]
    block = np.zeros((2 * n, 2 * n), dtype=np.float64)
    block[:n, :n] = re
    block[:n, n:] = -im
    block[n:, :n] = im
    block[n:, n:] = re
    return block
