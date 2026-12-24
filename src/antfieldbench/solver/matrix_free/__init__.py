"""M5 matrix-free iterative strategy (PLAN.md §4 D): Krylov without Z in memory.

Pieces: :func:`gmres` (restarted GMRES(m), right-preconditioned per Saad
Alg. 10.5 — the preconditioning seeding pitfall is pinned by a gate and
registered in docs/NUMERICAL_CONVENTIONS.md §11, together with the
refutation of a suspected second trap), :class:`ImpedanceOperator`
(tiled matvec over the frozen formulation blocks — Z is never
materialized), :class:`BandPreconditioner` (banded incomplete
factorization built from :func:`antfieldbench.formulation.efie.z_band`
diagonals at O(N·bw)), and :class:`MatrixFreeBackend` (canonical
pipeline owner, CLI ``solve --backend matrix_free``).
"""
from .backend import MatrixFreeBackend
from .gmres import GmresResult, gmres
from .operator import BandPreconditioner, ImpedanceOperator
from .pws_operator import PwsBandPreconditioner, PwsImpedanceOperator

__all__ = [
    "BandPreconditioner",
    "GmresResult",
    "ImpedanceOperator",
    "MatrixFreeBackend",
    "PwsBandPreconditioner",
    "PwsImpedanceOperator",
    "gmres",
]
