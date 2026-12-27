"""Strategy A — dense CPU FP64 reference oracle (M1, PLAN.md §4).

Landed at M1: :class:`ReferenceDenseBackend` — the correctness reference every
faster mode is measured against. Strict preflight guards, inspectable dense
complex128 assembly (formulation AFB-EFIE-PULSE-1.0), Lapack direct solve,
mandatory provenance (canonical-JSON model hash + formulation id), and
post-solve residual verification. Features beyond the M1 envelope are honest
refusals naming their milestone. This is *not* called sparse MoM.
"""
from .backend import ReferenceDenseBackend

__all__ = ["ReferenceDenseBackend"]
