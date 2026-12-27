"""Strategy C (M4): mixed-precision dense solves with FP64 iterative refinement.

The load-bearing idea (PLAN.md §4 C): factorize cheaply in a reduced
representation, but compute RESIDUALS in FP64 and refine — the refined
solution reaches FP64 accuracy at the factorization cost of the reduced
mode, and the per-mode accuracy envelope is a measured quantity, never a
marketing claim ("only promote modes that pass all engineering checks").

Honest split on a CPU-only machine:

* the refinement math, the accuracy envelope vs conditioning and the
  fallback policy are REAL here (numpy/scipy, reduced modes emulated by
  bit-exact mantissa truncation of the FP32 storage — the same value
  quantization a TF32/BF16 kernel feeds to the accumulator);
* what is NOT claimed here: throughput (no Tensor Cores on this host)
  and cuBLAS-side accumulation quirks. The GPU runbook for TF32/BF16/
  FP16 matmul accumulation modes: docs/MIXED_PRECISION.md §4.

Modes: ``fp32``, ``tf32``, ``fp16``, ``bf16`` (complex, factorized in
FP32 accumulation), ``split_fp32`` (real 2N x 2N block representation).
"""
from .precision import (
    MODES,
    round_bf16,
    round_fp16,
    round_tf32,
    split_real_block,
)
from .refine import RefineResult, mixed_solve

__all__ = [
    "MODES",
    "RefineResult",
    "mixed_solve",
    "round_bf16",
    "round_fp16",
    "round_tf32",
    "split_real_block",
]
