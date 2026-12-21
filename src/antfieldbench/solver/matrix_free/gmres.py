"""Restarted GMRES(m) — the M5 Krylov core (Strategy D).

Right preconditioning exactly per Saad, Numerical Linear Algebra, Alg.
10.5: the Arnoldi process runs on ``A M^-1`` STARTING FROM THE RAW
RESIDUAL ``r0 = b - A x0`` (NOT ``M^-1 r0``), and updates ``x += M^-1 V y``.
Mixing a left-preconditioned starting vector into the right-preconditioned
recursion yields a valid-looking run whose minimized residual converges
(2e-10 measured) while the TRUE error stays at 1.0 — a silent wrong
answer, pinned out by ``test_right_precond_seeding_pitfall`` and
registered (docs/NUMERICAL_CONVENTIONS.md §11 #33).

Arnoldi uses modified Gram-Schmidt WITH A SECOND REORTHOGONALIZATION
pass — kept as standard numerical-analysis insurance (Saad §4.2), but
MEASURED HONESTLY on these decks (2026-12-21): single-pass MGS with the
CORRECT seeding also converges (restart 1 on u201/u401, band12). An
earlier suspected "false breakdown from lost orthogonality" turned out
to be entirely the seeding bug above — the negative result is pinned by
``test_reorthogonalization_is_iteration_neutral`` and registered
(docs/NUMERICAL_CONVENTIONS.md §11 #34). The second pass costs one MGS
sweep per step; it stays because the decks that would punish its absence
(fine discretization, N >> 1000) are exactly the M5+ territory.

Convergence is measured on the TRUE relative residual — never on the
Givens estimate — and stall returns ``converged=False`` (the backend
refuses; nothing silent). Genuinely matrix-friendly: the operator and
preconditioner are plain callables, device-portable when callables are
device callables (M6 GPU path).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla

__all__ = ["GmresResult", "gmres"]


@dataclass
class GmresResult:
    x: np.ndarray
    iterations: int          # Arnoldi steps (== matvecs) total
    restarts: int            # restarts actually used
    residual_rel: float      # TRUE ||b - A x|| / ||b|| at return
    converged: bool
    history: list[float] = field(default_factory=list)  # per-restart residual


def _givens(a: complex, b: complex) -> tuple[float, complex]:
    """c, s with [[c, s], [-conj(s), c]] annihilating b against a."""
    if b == 0:
        return 1.0, 0.0
    r = float(np.hypot(abs(a), abs(b)))
    c = abs(a) / r
    s = (a / abs(a)) * (np.conj(b) / r) if a != 0 else np.conj(b) / r
    return c, s


def gmres(
    apply_op: Callable[[np.ndarray], np.ndarray],
    b: np.ndarray,
    *,
    m: int = 30,
    max_restarts: int = 50,
    rtol: float = 1e-9,
    apply_precond: Callable[[np.ndarray], np.ndarray] | None = None,
    x0: np.ndarray | None = None,
) -> GmresResult:
    """Solve A x = b by restarted GMRES(m), right-preconditioned.

    ``apply_op(v) -> A @ v``, ``apply_precond(v) -> M^-1 v``. Convergence:
    true relative residual below ``rtol`` (checked with a real matvec at
    every restart — the Givens estimate only decides inner stops). On
    exhaustion: ``converged=False`` with the best iterate, never a raise.
    """
    b = np.asarray(b, dtype=np.complex128)
    n = b.shape[0]
    nb = float(np.linalg.norm(b))
    if nb == 0.0:
        return GmresResult(np.zeros(n, dtype=np.complex128), 0, 0, 0.0, True)

    apply = apply_op if apply_precond is None else (
        lambda v: apply_op(apply_precond(v))
    )
    x = np.zeros(n, dtype=np.complex128) if x0 is None else np.array(x0, dtype=np.complex128)
    total = 0
    history: list[float] = []
    res = 1.0

    for restart in range(max_restarts + 1):
        r = b - apply_op(x)
        res = float(np.linalg.norm(r)) / nb
        history.append(res)
        if res < rtol:
            return GmresResult(x, total, restart, res, True, history)
        beta = float(np.linalg.norm(r))  # Saad 10.5: r, NOT M^-1 r (see docstring)

        V = np.zeros((n, m + 1), dtype=np.complex128)
        V[:, 0] = r / beta
        H = np.zeros((m + 1, m), dtype=np.complex128)
        g = np.zeros(m + 1, dtype=np.complex128)
        g[0] = beta
        cs = np.zeros(m, dtype=float)
        sn = np.zeros(m, dtype=np.complex128)
        jmax = m
        for j in range(m):
            total += 1
            w = apply(V[:, j])
            col0 = float(np.linalg.norm(w))
            for i in range(j + 1):                      # MGS pass 1
                H[i, j] = np.vdot(V[:, i], w)
                w = w - H[i, j] * V[:, i]
            for i in range(j + 1):                      # reorthogonalize pass 2
                corr = np.vdot(V[:, i], w)
                H[i, j] = H[i, j] + corr
                w = w - corr * V[:, i]
            H[j + 1, j] = float(np.linalg.norm(w))
            happy = abs(H[j + 1, j]) > 1e-11 * col0
            if not happy:
                jmax = j + 1                            # Krylov space exhausted
            else:
                V[:, j + 1] = w / H[j + 1, j]
            for i in range(j):                          # past Givens rotations
                H[i, j], H[i + 1, j] = (
                    cs[i] * H[i, j] + sn[i] * H[i + 1, j],
                    -np.conj(sn[i]) * H[i, j] + cs[i] * H[i + 1, j],
                )
            c, s = _givens(H[j, j], H[j + 1, j])
            cs[j], sn[j] = c, s
            H[j, j], H[j + 1, j] = c * H[j, j] + s * H[j + 1, j], 0.0
            g[j + 1] = -np.conj(s) * g[j]
            g[j] = c * g[j]
            jmax = j + 1
            if not happy or abs(g[j + 1]) / nb < rtol:
                break
        try:
            y = sla.solve_triangular(H[:jmax, :jmax], g[:jmax], lower=False)
        except sla.LinAlgError:
            return GmresResult(x, total, restart, res, False, history)
        d = V[:, :jmax] @ y
        x = x + (d if apply_precond is None else apply_precond(d))

    # Final true residual verification after the last restart cycle
    r = b - apply_op(x)
    res = float(np.linalg.norm(r)) / nb
    history.append(res)
    converged = res < rtol
    restarts_used = max_restarts + 1 if converged else max_restarts
    return GmresResult(x, total, restarts_used, res, converged, history)
