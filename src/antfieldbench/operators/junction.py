"""Junction (charge-conservation) operators — M1 envelope: endpoint clusters.

Port of the frozen prototype ``m1_frozen_v3.py`` (MININEC Report 516 §2.2
semantics; verified: corner continuity exact when ON, |ratio-1| <= 5e-21;
natural 0.18% pulse discontinuity when OFF — docs/M1_VALIDATION.md §4).

An endpoint cluster where >= 2 distinct wires meet (exactly-equal endpoint
coordinates, clustered at 1e-9 m rounding per schema wire-connection
semantics) carries one KCL row: sum of incoming segment currents = sum of
outgoing (hi endpoint: +I, lo endpoint: -I). Collinear interior nodes of a
single wire stay pulse-discontinuous, as in the validated pulse basis class.

Reduced solve: structured elimination T with C @ T = 0 (runtime-asserted in
the backend), feed-clean — the feed segment is never a constraint pivot when
it is an independent dof; pivoting follows the first-nonzero-column rule of
the validated prototype.

M1 envelope limit (documented, not silent): wires touching at midpoints or
crossing wires are NOT detected — the M2 connectivity graph covers those.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

#: endpoint clustering precision (decimal digits) — 1e-9 m at schema scale
JUNCTION_TOL_DIGITS = 9
#: pivot tolerance for the elimination (dimensionless, after row normalization)
_PIVOT_TOL = 1e-12


def junction_constraints(
    los: np.ndarray, his: np.ndarray, wire_of: np.ndarray, tol_digits: int = JUNCTION_TOL_DIGITS
) -> np.ndarray:
    """One charge-conservation row per endpoint cluster spanning >= 2 wires.

    KCL at a node where wire A's hi end meets wire B's lo end:
    ``+I(A-hi segment) - I(B-lo segment) = 0``.

    Returns
    -------
    C : (n_rows, N) float64 — compact constraint matrix over segment dofs
        (empty (0, N) when no multi-wire cluster exists).
    """
    n = los.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=float)
    pts = np.vstack([los, his])
    tol = 10.0 ** (-tol_digits)
    n_pts = pts.shape[0]
    # Metric clustering (cKDTree + union-find) instead of grid-bin rounding so
    # endpoints sitting on a 0.5*tol rounding boundary never split across bins.
    parent = list(range(n_pts))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree = cKDTree(pts)
    for i, j in tree.query_pairs(r=tol):
        ri, rj = _find(i), _find(j)
        if ri != rj:
            if ri < rj:
                parent[rj] = ri
            else:
                parent[ri] = rj

    order: dict[int, list[int]] = {}
    for i in range(n_pts):
        order.setdefault(_find(i), []).append(i)

    rows: list[tuple[list[int], list[float]]] = []
    for members in order.values():
        if len(members) < 2:
            continue
        segs = [m if m < n else m - n for m in members]
        sgn = [1.0 if m >= n else -1.0 for m in members]  # hi: +1, lo: -1
        wires_here = {int(wire_of[s]) for s in segs}
        if len(wires_here) < 2:
            continue  # single-wire node: pulse-discontinuous (validated class)
        rows.append((segs, sgn))

    c = np.zeros((len(rows), n))
    for r, (segs, sgn) in enumerate(rows):
        for s, g in zip(segs, sgn, strict=True):
            c[r, s] += g
    return c


def constraint_t(c: np.ndarray) -> np.ndarray:
    """Structured elimination basis: returns T (N, Nk) with C @ T = 0.

    Gauss-Jordan on C (first-nonzero-column pivots, tol 1e-12); pivot dofs
    are expressed through the independent dofs. Callers MUST assert
    ``C @ T == 0`` (atol 1e-12) before use — the backend does.
    """
    n_con, n = c.shape
    a = c.astype(float).copy()
    pivots: list[int] = []
    row = 0
    for col in range(n):
        if row >= n_con:
            break
        pr = None
        for r in range(row, n_con):
            if abs(a[r, col]) > _PIVOT_TOL:
                pr = r
                break
        if pr is None:
            continue
        if pr != row:
            a[[row, pr]] = a[[pr, row]]
        a[row] /= a[row, col]
        for r in range(n_con):
            if r != row and abs(a[r, col]) > _PIVOT_TOL:
                a[r] -= a[r, col] * a[row]
        pivots.append(col)
        row += 1

    pivot_set = set(pivots)
    indep = [col for col in range(n) if col not in pivot_set]
    n_k = len(indep)
    t = np.zeros((n, n_k))
    for ki, col in enumerate(indep):
        t[col, ki] = 1.0
    for r, pc in enumerate(pivots):
        for ki, col in enumerate(indep):
            t[pc, ki] = -a[r, col]
    return t


__all__ = ["JUNCTION_TOL_DIGITS", "constraint_t", "junction_constraints"]
