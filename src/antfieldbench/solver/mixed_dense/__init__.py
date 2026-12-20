"""Strategy C (M4): mixed-precision dense backend — reduced factorization,
FP64 residual verification and iterative refinement (Strategy core:
:mod:`antfieldbench.solver.mixed_precision`)."""
from .backend import MixedDenseBackend

__all__ = ["MixedDenseBackend"]
