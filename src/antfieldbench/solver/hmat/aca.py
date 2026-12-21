"""Weak adaptive cross approximation (ACA) of an impedance block (M6).

Classical weak ACA (Bebendorf): greedy rank-k factorization
A ~= sum_k u_k (x) w_k of an off-diagonal (far) block, pivoting on a
RESIDUAL row restricted to a small candidate row subset (cheap, hence
"weak"), stopping at |pivot| <= tol * |first pivot| (first pivot ~ max
|entry| as the scale proxy — the achieved estimate is reported per
block, never assumed). Entry access goes through row/column callbacks;
the hmat operator supplies the byte-exact frozen-kernel evaluator
(``efie.z_pair``), so the approximation is made against the FROZEN
matrix entries, not a re-derived formula.

Complex-valued version: pivots are complex; the two factors absorb the
pivot as sqrt(rho) (any consistent split works). NOTE the factorization
is a bilinear sum u (x) w — matvec applies W with a PLAIN transpose, no
conjugation (a conjugation bug here would show up instantly in the
dense-overlap accuracy gates).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

__all__ = ["AcaFactors", "aca_lowrank"]


@dataclass
class AcaFactors:
    u: np.ndarray       # (n_p, r) columns
    w: np.ndarray       # (r, n_q) rows (PLAIN transpose in the matvec)
    pivots: list[complex]
    stop_reason: str    # "tol" | "max_rank" | "zero"
    stop_ratio: float | None  # |rejected pivot| / |first pivot| (stop evidence)
    entry_evals: int    # entries touched (build cost accounting)
    rank: int

    @property
    def memory_bytes(self) -> int:
        return 16 * self.rank * (self.u.shape[0] + self.w.shape[1])


def aca_lowrank(
    entry_row: Callable[[int], np.ndarray],
    entry_col: Callable[[int], np.ndarray],
    n_p: int,
    n_q: int,
    *,
    tol: float = 1e-6,
    max_rank: int = 64,
    n_candidates: int = 16,
    seed: int = 7,
) -> AcaFactors:
    """Factor a (hidden) block; ``entry_row(i)`` -> row i (n_q,),
    ``entry_col(j)`` -> column j (n_p,).

    Candidate rows for pivoting are a fixed random subset (weak ACA);
    the residual ROW used for the column pivot is fully evaluated and
    the residual COLUMN is fully evaluated, so each rank step
    contributes exact cross terms — only the ROW pivot choice is
    heuristic (measured effect: docs/HIERARCHICAL.md accuracy ladder).
    """
    rng = np.random.default_rng(seed)
    s = min(int(n_candidates), n_p)
    cand = [int(i) for i in rng.choice(n_p, size=s, replace=False)]
    used_rows: set[int] = set()
    all_rows = list(range(n_p))

    us: list[np.ndarray] = []
    ws: list[np.ndarray] = []
    pivots: list[complex] = []
    evals = 0

    def res_row(i: int) -> np.ndarray:
        nonlocal evals
        row = np.asarray(entry_row(i), dtype=np.complex128)
        evals += n_q
        if us:
            row = row - np.stack(us, axis=1)[i, :] @ np.stack(ws, axis=0)
        return row

    def res_col(j: int) -> np.ndarray:
        nonlocal evals
        col = np.asarray(entry_col(j), dtype=np.complex128)
        evals += n_p
        if us:
            col = col - np.stack(us, axis=1) @ np.stack(ws, axis=0)[:, j]
        return col

    def best_candidate_row() -> tuple[int, np.ndarray] | None:
        nonlocal cand
        active = [i for i in cand if i not in used_rows]
        if not active:
            remaining = [i for i in all_rows if i not in used_rows]
            if not remaining:
                return None
            take = min(s, len(remaining))
            cand = [int(i) for i in rng.choice(remaining, size=take, replace=False)]
            active = cand
        best_i = -1
        best: np.ndarray | None = None
        best_norm = -1.0
        for i in active:
            row = res_row(i)
            norm = float(np.max(np.abs(row))) if row.size else 0.0
            if best is None or norm > best_norm:
                best_i = i
                best = row
                best_norm = norm
        if best is None:
            return None
        return best_i, best

    stop_reason = "zero"
    stop_ratio: float | None = None
    while True:
        picked = best_candidate_row()
        if picked is None:
            break
        best_i, best_row = picked
        j = int(np.argmax(np.abs(best_row)))
        rho = complex(best_row[j])
        if rho == 0.0:
            stop_reason = "zero"
            break
        if pivots and abs(rho) <= tol * abs(pivots[0]):
            stop_reason = "tol"
            stop_ratio = abs(rho) / abs(pivots[0])
            break
        if len(us) >= max_rank:
            stop_reason = "max_rank"
            stop_ratio = abs(rho) / abs(pivots[0]) if pivots else None
            break
        used_rows.add(best_i)
        col = res_col(j)
        root = np.sqrt(rho)
        us.append(col / root)
        ws.append(best_row / root)
        pivots.append(rho)

    if not pivots:
        # block numerically zero at this tol (or a rank-0 degenerate case)
        return AcaFactors(
            np.zeros((n_p, 0), dtype=np.complex128),
            np.zeros((0, n_q), dtype=np.complex128),
            [], stop_reason, stop_ratio, evals, 0,
        )
    U = np.stack(us, axis=1)
    W = np.stack(ws, axis=0)
    return AcaFactors(U, W, pivots, stop_reason, stop_ratio, evals, len(pivots))
