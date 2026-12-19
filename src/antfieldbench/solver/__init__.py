"""Solver layer: strategy portfolio behind one canonical contract (PLAN.md §3–§4).

M1 lands Strategy A (:mod:`antfieldbench.solver.reference_dense`) — the dense
CPU FP64 reference oracle. GPU (M3+), matrix-free (M5) and hierarchical (M6)
strategies register here as they land; every backend implements
:class:`~antfieldbench.solver.protocol.SolverBackend`.
"""
from .protocol import (
    KNOWN_OUTPUTS,
    Provenance,
    Solution,
    SolveProblem,
    SolverBackend,
    SolverOptions,
)
from .reference_dense import ReferenceDenseBackend

#: backend registry (name -> instance); extended as strategies land (M3+)
BACKENDS: dict[str, SolverBackend] = {"reference_dense": ReferenceDenseBackend()}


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
    "KNOWN_OUTPUTS",
    "Provenance",
    "ReferenceDenseBackend",
    "Solution",
    "SolveProblem",
    "SolverBackend",
    "SolverOptions",
    "get_backend",
]
