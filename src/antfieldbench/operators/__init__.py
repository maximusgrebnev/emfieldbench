"""Interaction operators: dense, matrix-free, near/far split (M1+).

No solver-specific representation may leak upward (PLAN.md §3.3).

M1 lands the dense reference operators: the impedance assembly lives in
:mod:`antfieldbench.formulation.efie`; this package carries the junction
(charge-conservation) constraint operators — KCL rows for multi-wire endpoint
clusters and their structured elimination basis (C @ T = 0).
"""
from .junction import JUNCTION_TOL_DIGITS, constraint_t, junction_constraints

__all__ = ["JUNCTION_TOL_DIGITS", "constraint_t", "junction_constraints"]
