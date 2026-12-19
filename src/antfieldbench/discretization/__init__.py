"""Discretization: segmentation, basis/testing definitions, topology (M1–M2).

M1 lands **uniform segmentation only** (``Wire.seg > 0`` = explicit uniform
segment count, the MMANA SEG positive-code semantics) plus the frozen
validity guards (docs/NUMERICAL_CONVENTIONS.md §7): thin-wire kernel
envelope Δ/a ≥ 8 (hard), fine/coarse segmentation warnings, C0-odd-N feed
rule, radius rules, PEC penetration guard. MMANA taper segmentation
(``seg = -1`` / ``seg_expr``) and insulated links are honest refusals
naming M2. Unit conversion (lambda mode -> metres) happens exactly once,
here. Basis/testing: pulse (piecewise-constant), no testing functions —
the validated MININEC/NEC2 pulse collocation class (formulation
AFB-EFIE-PULSE-1.0).
"""
from .segment import (
    COARSE_SEGMENT_LAMBDA,
    FINE_SEGMENT_LAMBDA,
    MIN_DELTA_OVER_A,
    DiscretizedModel,
    ResolvedFeed,
    WireSegments,
    discretize_document,
)

__all__ = [
    "COARSE_SEGMENT_LAMBDA",
    "FINE_SEGMENT_LAMBDA",
    "MIN_DELTA_OVER_A",
    "DiscretizedModel",
    "ResolvedFeed",
    "WireSegments",
    "discretize_document",
]
