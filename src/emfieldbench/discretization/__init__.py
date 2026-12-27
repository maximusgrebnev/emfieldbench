"""Discretization: segmentation, basis/testing definitions, topology (M1–M2).

M1 landed uniform segmentation (``Wire.seg > 0`` = explicit uniform segment
count, the MMANA SEG positive-code semantics) plus the frozen validity guards
(docs/NUMERICAL_CONVENTIONS.md §7): thin-wire kernel envelope Δ/a ≥ 8 (hard),
fine/coarse segmentation warnings, C-odd-N feed rule, radius rules, PEC
penetration guard. M2b adds MMANA signed pulse offsets (C/B/E + offset, §5)
and lumped-load resolution (§6). M2c completes the MMANA SEG code set:
``0`` automatic uniform division (≤ λ/DM2), ``-1/-2/-3`` tapering
segmentation (both ends / start / end) via the frozen OK1M recipe, and
per-wire ``seg_expr`` (DM1/DM2/SC/EC) over the project ``seg_defaults``;
negative ``radius_mm`` is the taper marker (absolute value used). Insulated
links (``radius_mm == 0``) remain an honest refusal (insulated-wire kernel,
M2+). Unit conversion (lambda mode -> metres) happens exactly once, here.
Basis/testing: pulse (piecewise-constant), no testing functions — the
validated MININEC/NEC2 pulse collocation class (formulation
AFB-EFIE-PULSE-1.0).
"""
from .segment import (
    COARSE_SEGMENT_LAMBDA,
    FINE_SEGMENT_LAMBDA,
    MIN_DELTA_OVER_A,
    TAPER_PARAM_DEFAULTS,
    DiscretizedModel,
    ResolvedFeed,
    ResolvedLoad,
    WireSegments,
    discretize_document,
)

__all__ = [
    "COARSE_SEGMENT_LAMBDA",
    "FINE_SEGMENT_LAMBDA",
    "MIN_DELTA_OVER_A",
    "TAPER_PARAM_DEFAULTS",
    "DiscretizedModel",
    "ResolvedFeed",
    "ResolvedLoad",
    "WireSegments",
    "discretize_document",
]
