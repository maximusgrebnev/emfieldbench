"""Solver layer: strategy portfolio behind one canonical contract (PLAN.md §3–§4).

M1 lands Strategy A (:mod:`antfieldbench.solver.reference_dense`) — the dense
CPU FP64 reference oracle. GPU (M3+), matrix-free (M5) and hierarchical (M6)
strategies register here as they land; every backend implements
:class:`~antfieldbench.solver.protocol.SolverBackend`.
"""
from .gpu_dense import GpuDenseBackend
from .hmat import HmatBackend
from .matrix_free import MatrixFreeBackend
from .mixed_dense import MixedDenseBackend
from .nec2c import Nec2cBackend
from .protocol import (
    KNOWN_OUTPUTS,
    Provenance,
    Solution,
    SolveProblem,
    SolverBackend,
    SolverOptions,
)
from .reference_dense import ReferenceDenseBackend
from .selection import AutoBackend

#: backend registry (name -> instance); extended as strategies land (M3+).
#: ``nec2c`` (Strategy H, M2e spike) is always registered: it refuses
#: honestly at solve time when no external engine is installed. Same
#: pattern for ``gpu_dense`` (Strategy B, M3): no CUDA stack -> refusal.
BACKENDS: dict[str, SolverBackend] = {
    "reference_dense": ReferenceDenseBackend(),
    "nec2c": Nec2cBackend(),
    "gpu_dense": GpuDenseBackend(),
    "mixed_dense": MixedDenseBackend(),
    "matrix_free": MatrixFreeBackend(),
    "hmat": HmatBackend(),
    "auto": AutoBackend(),
}


def get_backend(name: str) -> SolverBackend:
    """Look up a registered solver backend by name."""
    try:
        return BACKENDS[name]
    except KeyError:
        raise NotImplementedError(
            f"solver backend {name!r} is not implemented yet — available: "
            f"{sorted(BACKENDS)} (strategy portfolio: PLAN.md §4, §7)"
        ) from None


__all__ = [
    "BACKENDS",
    "AutoBackend",
    "GpuDenseBackend",
    "KNOWN_OUTPUTS",
    "HmatBackend",
    "MatrixFreeBackend",
    "MixedDenseBackend",
    "Nec2cBackend",
    "Provenance",
    "ReferenceDenseBackend",
    "Solution",
    "SolveProblem",
    "SolverBackend",
    "SolverOptions",
    "get_backend",
]
