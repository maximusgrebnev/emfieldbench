"""Strategy C backend (M4): dense mixed-precision solve, FP64-verified.

Runs the SAME frozen pipeline as the reference (identical assembly, loads,
junction reduction, residual gate) with one swapped step: the linear solve
uses a reduced-mode factorization plus FP64 iterative refinement
(:func:`antfieldbench.solver.mixed_precision.mixed_solve`). The mode
evidence (history, iterations, fallback flag) lands in
``diagnostics['solver_extra']`` — the promotion record required by
PLAN.md §4 C ("only promote modes that pass all engineering checks").

Modes (``--precision``): fp32 | tf32 | fp16 | bf16 | split_fp32.
``fp64`` belongs to reference_dense. TF32/BF16 storage is emulated by
exact mantissa quantization on the host (real numerics); Tensor Core
throughput and cuBLAS accumulation behavior await the 4090 runbook,
docs/MIXED_PRECISION.md §4.
"""
from __future__ import annotations

import math

import numpy as np

from ...model.errors import ModelGuardError
from ..mixed_precision import MODES, mixed_solve
from ..protocol import SolveProblem, SolverOptions
from ..reference_dense import ReferenceDenseBackend

#: outputs (same envelope as the reference at M4)
_OUTPUTS = frozenset(("zin", "currents"))
#: refinement budget / target (measured envelope: docs/MIXED_PRECISION.md §3)
_MAX_REFINE = 60
_RESIDUAL_TOL = 1e-12


class MixedDenseBackend(ReferenceDenseBackend):
    """Dense FP32-accumulation mixed-precision backend (Strategy C, CPU)."""

    name = "mixed_dense"

    def _preflight(self, problem: SolveProblem, options: SolverOptions) -> None:
        if options.precision not in MODES:
            raise NotImplementedError(
                f"mixed_dense: precision {options.precision!r} unknown — modes: "
                f"{', '.join(MODES)} ('fp64' belongs to the reference_dense "
                "backend)"
            )
        unsupported = [o for o in problem.outputs if o not in _OUTPUTS]
        if unsupported:
            raise NotImplementedError(
                f"mixed_dense backend: outputs {unsupported} not implemented — "
                "'zin' and 'currents' only (same envelope as reference_dense)"
            )
        if not math.isfinite(problem.freq_hz) or problem.freq_hz <= 0.0:
            raise ModelGuardError(
                f"frequency must be finite and > 0, got {problem.freq_hz!r}"
            )

    def _precision_label(self, options) -> str:
        return f"{options.precision}+fp64_refine"

    def _linear_solve(self, z_op, rhs_op, options):
        try:
            result = mixed_solve(
                z_op,
                rhs_op,
                mode=options.precision,
                max_refine=_MAX_REFINE,
                residual_tol=_RESIDUAL_TOL,
            )
        except np.linalg.LinAlgError as exc:
            # same contract as the reference backend: singular/ill-conditioned
            # -> ModelGuardError (rc 2), never a traceback, never an answer
            raise ModelGuardError(
                f"impedance matrix is singular or ill-conditioned ({exc}) — "
                "check geometry, feeds and segmentation validity envelope (§7)"
            ) from exc
        extra = {
            "mode": options.precision,
            "refine_history_rel_residual": result.history,
            "refine_iterations": result.refined_iterations,
            "raw_rel_residual_unrefined": result.raw_rel_residual,
            "used_fp64_fallback": result.used_fallback,
        }
        return result.x, extra
