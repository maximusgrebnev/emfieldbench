"""Mixed-precision solve + FP64 iterative refinement (Strategy C core).

Contract (PLAN.md §4 C confirmation tests):
- the factorization happens in the reduced mode (FP32 accumulation for
  fp16/bf16 storage — matching "reduced inputs, FP32 accumulation");
- residuals are ALWAYS computed in FP64 against the original Z;
- refinement iterates to a relative residual target; if it cannot reach
  it within the budget the solve FALLS BACK to a direct FP64 solve and
  reports ``used_fallback=True`` — a mode that needs fallback on a
  problem class is not promoted for it (docs/MIXED_PRECISION.md §3).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla

from .precision import MODES, quantize, split_real_block


@dataclass
class RefineResult:
    x: np.ndarray  # complex128 solution
    mode: str
    history: list[float] = field(default_factory=list)  # rel residual per iteration
    refined_iterations: int = 0
    used_fallback: bool = False
    raw_rel_residual: float = float("nan")  # unrefined reduced-mode residual


def _low_factor(z: np.ndarray, mode: str):
    """Return solve(b): reduced-mode factorization reused for b and residuals.

    Storage is the mode's quantized representation; the factorization and
    triangular solves run in FP32 accumulation (complex64 for the complex
    modes, float32 for the real split block) — "reduced inputs, FP32
    accumulation" per PLAN.md §4 C.
    """
    n = z.shape[0]
    if mode == "split_fp32":
        a = split_real_block(z).astype(np.float32)
        lu = sla.lu_factor(a)

        def solve(bvec):
            b2 = np.concatenate(
                [np.real(bvec).astype(np.float32), np.imag(bvec).astype(np.float32)]
            )
            out = sla.lu_solve(lu, b2)
            return (out[:n] + 1j * out[n:]).astype(np.complex128, copy=False)
    else:
        a = (quantize(np.real(z), mode) + 1j * quantize(np.imag(z), mode)).astype(
            np.complex64
        )
        lu = sla.lu_factor(a)

        def solve(bvec):
            return sla.lu_solve(lu, bvec.astype(np.complex64)).astype(
                np.complex128, copy=False
            )

    return solve


def mixed_solve(
    z: np.ndarray,
    rhs: np.ndarray,
    *,
    mode: str = "fp32",
    max_refine: int = 60,
    residual_tol: float = 1e-12,
) -> RefineResult:
    """Solve Z x = b with a reduced-mode factorization + FP64 refinement.

    ``z``/``rhs`` are FP64 (the frozen assembly); only the FACTORIZATION
    storage is reduced. Refinement contraction per iteration is
    ~κ(Z)·ε_mode: modes and decks needing more than ``max_refine``
    iterations (or stalling — no 10% improvement over 4 iterations)
    trigger the honest FP64 fallback (measured envelope:
    docs/MIXED_PRECISION.md §3). Returns the FP64 solution plus the
    refinement audit trail — the promotion decision consumes it.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; known: {MODES}")
    z = np.asarray(z, dtype=np.complex128)
    b = np.asarray(rhs, dtype=np.complex128)

    with warnings.catch_warnings():
        # a singular reduced LU only WARNS (zgetrf info>0) before the
        # triangular solve trips — the FALLBACK FLAG below is the contract,
        # not a warning banner
        warnings.simplefilter("ignore", sla.LinAlgWarning)
        try:
            low_solve = _low_factor(z, mode)
            x = low_solve(b)
        except (sla.LinAlgError, ValueError, FloatingPointError):
            # the reduced-mode factorization/solve failed — e.g. an exactly
            # singular factor, which FP32 LU only WARNS about and the
            # triangular solve then trips on (inf/NaN). Honest FP64 fallback;
            # a truly singular system raises LinAlgError from the FP64
            # solve, exactly like the reference backend's contract.
            x = np.linalg.solve(z, b)
            return RefineResult(x=x, mode=mode, used_fallback=True,
                                history=[float("nan")])
    scale = float(np.max(np.abs(b)))
    if scale == 0.0:
        return RefineResult(x=np.zeros_like(b), mode=mode)

    def rel_res(xc):
        return float(np.max(np.abs(z @ xc - b)) / scale)

    res = rel_res(x)
    result = RefineResult(x=x, mode=mode, raw_rel_residual=res, history=[res])
    if res <= residual_tol:
        return result
    stall = 0
    best = res
    for _ in range(max_refine):
        r = b - z @ x  # FP64 residual — the refinement's whole point
        try:
            dx = low_solve(r)
        except (ValueError, FloatingPointError):
            break  # reduced correction solve blew up: fall back below
        x = x + dx
        result.x = x
        res = rel_res(x)
        result.history.append(res)
        result.refined_iterations += 1
        if res <= residual_tol:
            return result
        if not np.isfinite(res):
            break
        # stall guard: a mode that is not contracting decisively will not
        # reach the target at this conditioning — stop early, fall back
        if res > 0.9 * best:
            stall += 1
            if stall >= 4:
                break
        else:
            stall = 0
            best = res
    # budget exhausted or divergence: honest FP64 fallback, flagged
    x = np.linalg.solve(z, b)
    result.x = x
    result.used_fallback = True
    result.history.append(rel_res(x))
    return result
