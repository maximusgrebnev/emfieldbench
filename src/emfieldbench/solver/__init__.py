"""Solver layer: strategy portfolio behind one canonical contract (PLAN.md §3–§4).

M1 lands Strategy A (:mod:`emfieldbench.solver.reference_dense`) — the dense
CPU FP64 reference oracle. GPU (M3+), matrix-free (M5) and hierarchical (M6)
strategies register here as they land; every backend implements
:class:`~emfieldbench.solver.protocol.SolverBackend`.
"""
from .galerkin_dense import GalerkinDenseBackend
from .galerkin_pws import GalerkinPwsBackend
from .gpu_dense import GpuDenseBackend
from .gpu_metal import GpuMetalBackend
from .hmat import HmatBackend
from .matrix_free import MatrixFreeBackend
from .mixed_dense import MixedDenseBackend
from .multilayer_25d_mom import Multilayer25dMomBackend
from .nec2c import Nec2cBackend
from .pmchwt_rwg import PmchwtRwgBackend
from .protocol import (
    KNOWN_OUTPUTS,
    Provenance,
    Solution,
    SolveProblem,
    SolverBackend,
    SolverOptions,
)
from .reference_dense import ReferenceDenseBackend
from .rwg_surface import RwgSurfaceBackend
from .selection import AutoBackend

#: backend registry (name -> instance); extended as strategies land (M3+).
#: ``nec2c`` (Strategy H, M2e spike) is always registered: it refuses
#: honestly at solve time when no external engine is installed. Same
#: pattern for ``gpu_dense`` (Strategy B, M3): no CUDA stack -> refusal.
BACKENDS: dict[str, SolverBackend] = {
    "galerkin_pws": GalerkinPwsBackend(),
    "rwg_surface": RwgSurfaceBackend(),
    "galerkin_dense": GalerkinDenseBackend(),
    "reference_dense": ReferenceDenseBackend(),
    "nec2c": Nec2cBackend(),
    "gpu_dense": GpuDenseBackend(),
    "gpu_metal": GpuMetalBackend(),
    "mixed_dense": MixedDenseBackend(),
    "matrix_free": MatrixFreeBackend(),
    "hmat": HmatBackend(),
    "pmchwt_rwg": PmchwtRwgBackend(),
    "multilayer_25d_mom": Multilayer25dMomBackend(),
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
    "GalerkinDenseBackend",
    "GalerkinPwsBackend",
    "GpuDenseBackend",
    "GpuMetalBackend",
    "KNOWN_OUTPUTS",
    "HmatBackend",
    "MatrixFreeBackend",
    "MixedDenseBackend",
    "Multilayer25dMomBackend",
    "Nec2cBackend",
    "PmchwtRwgBackend",
    "Provenance",
    "ReferenceDenseBackend",
    "RwgSurfaceBackend",
    "Solution",
    "SolveProblem",
    "SolverBackend",
    "SolverOptions",
    "get_backend",
]
