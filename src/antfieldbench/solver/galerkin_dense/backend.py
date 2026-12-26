"""High-accuracy CPU FP64 Galerkin EFIE solver (``AFB-EFIE-GALERKIN-2.0``).

Implements the canonical :class:`~antfieldbench.solver.protocol.SolverBackend`
contract using continuous piecewise-linear rooftop basis functions, exact
zero-current open-end boundary conditions, exact KCL junction continuity, and
analytic static near-singularity extraction (:mod:`antfieldbench.formulation.galerkin`).
"""
from __future__ import annotations

import math
import time

import numpy as np

from ... import __version__
from ...discretization.segment import discretize_document
from ...formulation.galerkin import (
    FORMULATION_GALERKIN_ID,
    assemble_galerkin_impedance,
)
from ...model.errors import ModelGuardError
from ...model.hashing import document_model_hash
from ..protocol import Provenance, Solution, SolveProblem, SolverOptions
from ..reference_dense.backend import (
    DENSE_MEMORY_CAP_BYTES,
    RESIDUAL_GATE,
    VALIDATED_ENVELOPE_SEGMENTS,
)

_SUPPORTED_OUTPUTS = frozenset(("zin", "currents"))


class GalerkinDenseBackend:
    """Dense CPU FP64 continuous-rooftop Galerkin EFIE solver (v2 formulation)."""

    name = "galerkin_dense"

    def solve(self, problem: SolveProblem, options: SolverOptions) -> Solution:
        self._preflight(problem, options)

        doc = problem.document
        t0 = time.perf_counter()
        model = discretize_document(doc, problem.freq_hz)
        t_discretize = time.perf_counter() - t0

        n = model.n_segments
        # 2N x 2N segment half-ramp matrix is 4 * 16 * N^2 bytes
        z_bytes = 64 * n * n
        if z_bytes > DENSE_MEMORY_CAP_BYTES:
            raise ModelGuardError(
                f"galerkin_dense FP64 preflight: N = {n} segments need "
                f"~{z_bytes / 1024**3:.1f} GiB for segment Galerkin blocks "
                f"(> {DENSE_MEMORY_CAP_BYTES / 1024**3:.0f} GiB cap)"
            )

        t0 = time.perf_counter()
        try:
            z_dof, basis_b, seg_avg_a, z_symmetry = assemble_galerkin_impedance(model)
        except np.linalg.LinAlgError as exc:
            raise ModelGuardError(str(exc)) from exc
        t_assemble = time.perf_counter() - t0

        m = int(basis_b.shape[1])
        if m == 0:
            raise ModelGuardError(
                "galerkin_dense: model has 0 continuous rooftop basis functions "
                "(e.g. a 1-segment wire with both ends open in free space) — "
                "use seg >= 3 on isolated open-ended wires"
            )

        # Energy-conserving lumped-load insertion: Z_dof += Z_load * w w^T
        # where w = seg_avg_a[seg], so a load on a feed shifts Zin by +Z_load.
        t0 = time.perf_counter()
        for load in model.loads:
            w = seg_avg_a[load.segment]
            z_dof = z_dof + load.impedance * np.outer(w, w)
        t_loads = time.perf_counter() - t0

        # Multi-source finite-gap RHS: V_p = V * (1/L_f) int_{s_f} f_p ds
        rhs = np.zeros((m, len(model.feeds)), dtype=np.complex128)
        for si, feed in enumerate(model.feeds):
            w_f = seg_avg_a[feed.segment]
            if not np.any(w_f):
                raise ModelGuardError(
                    f"galerkin_dense: source {si} lies on an isolated 1-segment "
                    "open-ended wire with zero interior basis functions — "
                    "increase seg to >= 3"
                )
            rhs[:, si] = feed.voltage * w_f

        t0 = time.perf_counter()
        try:
            i_dof = np.linalg.solve(z_dof, rhs)
        except np.linalg.LinAlgError as exc:
            raise ModelGuardError(
                f"Galerkin impedance matrix is singular or ill-conditioned ({exc}) — "
                "check geometry, feeds, and segmentation validity envelope"
            ) from exc
        t_solve = time.perf_counter() - t0

        if not np.all(np.isfinite(i_dof.view(np.float64))):
            raise ModelGuardError(
                "galerkin_dense produced non-finite basis currents — refusing"
            )

        scale = float(np.max(np.abs(rhs)))
        residual = (
            float(np.max(np.abs(z_dof @ i_dof - rhs))) / scale
            if scale > 0.0
            else 0.0
        )
        if not (residual <= RESIDUAL_GATE):
            raise ModelGuardError(
                f"galerkin_dense residual {residual:.3e} exceeds {RESIDUAL_GATE:.1e} — "
                "ill-conditioned system; result refused"
            )

        # Segment-average complex currents (N, n_sources)
        currents = seg_avg_a @ i_dof
        if not np.all(np.isfinite(currents.view(np.float64))):
            raise ModelGuardError(
                "galerkin_dense produced non-finite segment currents — refusing"
            )

        zin_per_source: list[complex] = []
        for si, feed in enumerate(model.feeds):
            i_feed = complex(currents[feed.segment, si])
            if i_feed == 0.0:
                raise ModelGuardError(
                    f"source {si} feed current is identically zero (open circuit)"
                )
            z_s = complex(feed.voltage / i_feed)
            if not (math.isfinite(z_s.real) and math.isfinite(z_s.imag)):
                raise ModelGuardError(
                    f"source {si} produced non-finite Zin ({z_s!r}) — refusing"
                )
            zin_per_source.append(z_s)
        zin = zin_per_source[0]

        diagnostics: dict = {
            "formulation": FORMULATION_GALERKIN_ID,
            "n_segments": n,
            "n_dofs": m,
            "n_wires": len(model.wires),
            "n_sources": len(model.feeds),
            "n_loads": len(model.loads),
            "load_segments": [ld.segment for ld in model.loads],
            "load_impedances_ohm": [ld.impedance for ld in model.loads],
            "z_symmetry_rel": z_symmetry,
            "solve_residual_rel": residual,
            "zin_per_source": zin_per_source,
            **(
                {
                    "y_port": [
                        [complex(currents[fi.segment, sj] / fj.voltage)
                         for sj, fj in enumerate(model.feeds)]
                        for fi in model.feeds
                    ]
                }
                if len(model.feeds) > 1
                else {}
            ),
            "feed_segments": [f.segment for f in model.feeds],
            "wavelength_m": model.wavelength,
            "warnings": list(model.warnings),
            "timings_s": {
                "discretize": t_discretize,
                "assemble": t_assemble,
                "loads": t_loads,
                "solve": t_solve,
            },
        }
        if n > VALIDATED_ENVELOPE_SEGMENTS:
            diagnostics["warnings"].append(
                f"N = {n} exceeds the validated dense envelope "
                f"({VALIDATED_ENVELOPE_SEGMENTS} segments)"
            )

        cur_total = (
            np.ascontiguousarray(np.sum(currents, axis=1))
            if currents.shape[1] > 1
            else None
        )
        return Solution(
            currents=np.ascontiguousarray(currents[:, 0]),
            zin=zin,
            diagnostics=diagnostics,
            provenance=Provenance(
                solver="efie_galerkin",
                precision="fp64",
                backend=self.name,
                model_hash=f"sha256:{document_model_hash(doc)}",
                antfieldbench_version=__version__,
                formulation=FORMULATION_GALERKIN_ID,
            ),
            currents_total=cur_total,
        )

    @staticmethod
    def _preflight(problem: SolveProblem, options: SolverOptions) -> None:
        if options.backend not in ("galerkin_dense", "reference_dense"):
            raise NotImplementedError(
                f"galerkin_dense backend called with mismatched backend {options.backend!r}"
            )
        if options.precision != "fp64":
            raise NotImplementedError(
                f"precision {options.precision!r} on galerkin_dense is refused — "
                "Galerkin MoM v2 is CPU FP64 only"
            )
        unsupported = [o for o in problem.outputs if o not in _SUPPORTED_OUTPUTS]
        if unsupported:
            raise NotImplementedError(
                f"galerkin_dense: outputs {unsupported} are computed by the "
                "fields/analysis layer from solved currents"
            )
