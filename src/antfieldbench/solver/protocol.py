"""Canonical solver contracts (PLAN.md §3.2).

``SolverBackend.solve(problem, options) -> Solution`` is the one interface
every strategy (dense CPU/GPU, mixed precision, matrix-free, FMM/MLFMA,
hierarchical, NEC adapter) must implement. No solver-specific matrix
representation, CUDA pointer, CuPy array, or VTK object may leak into the
document or these types (PLAN.md §3.3).

M0 status: interface sketch. M1 freezes the formulation and lands the
reference implementation; ``Solution.provenance`` becomes mandatory then.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..model.document import AntennaDocument

#: Requested output quantities (extensible at M1/M2).
KNOWN_OUTPUTS = ("zin", "currents", "powers", "farfield", "nearfield")


@dataclass
class SolveProblem:
    """Immutable-by-contract solver input.

    M0 keeps a document reference for simplicity; M1 enforces true
    immutability via a content hash snapshot (reproducibility, PLAN.md §1.6).
    """

    document: AntennaDocument
    freq_hz: float
    outputs: tuple[str, ...] = ("zin", "currents")

    def __post_init__(self) -> None:
        if not np.isfinite(self.freq_hz) or self.freq_hz <= 0.0:
            raise ValueError(f"freq_hz must be finite and > 0, got {self.freq_hz!r}")
        unknown = [o for o in self.outputs if o not in KNOWN_OUTPUTS]
        if unknown:
            raise ValueError(f"unknown output request(s): {unknown}; known: {KNOWN_OUTPUTS}")
        if not self.outputs:
            raise ValueError("at least one output must be requested")


@dataclass
class SolverOptions:
    """Backend / precision / tolerance selection (PLAN.md §2.3, §8)."""

    backend: str = "reference_dense"
    precision: str = "fp64"  # fp64 | fp32 | tf32 | fp16 | bf16 | mixed_fp64_refine
    rtol: float = 1e-9
    max_iterations: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Provenance:
    """Reproducibility metadata attached to every result (PLAN.md §9, §12.2)."""

    solver: str
    precision: str
    backend: str
    model_hash: str
    antfieldbench_version: str


@dataclass
class Solution:
    """Canonical solver output (PLAN.md §3.2).

    ``currents``: complex segment/basis currents in solve order.
    ``zin``: feed-point input impedance [Ω] of the (first) source.
    """

    currents: np.ndarray
    zin: complex
    diagnostics: dict[str, Any] = field(default_factory=dict)
    provenance: Provenance | None = None


@runtime_checkable
class SolverBackend(Protocol):
    """One interface, many strategies (PLAN.md §4 A–I)."""

    name: str

    def solve(self, problem: SolveProblem, options: SolverOptions) -> Solution: ...
