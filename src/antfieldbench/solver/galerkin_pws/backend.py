"""Piecewise-Sinusoidal Exact-Kernel Galerkin EFIE solver (``AFB-EFIE-PWS-3.0``).

Implements the canonical :class:`~antfieldbench.solver.protocol.SolverBackend`
contract using Piecewise-Sinusoidal (PWS) basis functions, exact elliptic-integral
cylindrical-surface static kernel on self/coaxial pairs, exact zero-current open
ends, exact KCL at arbitrary junctions, finite-wire Bessel skin-effect loss,
and PEC / Sommerfeld real-ground support.
"""
from __future__ import annotations

import math
import time

import numpy as np

from ... import __version__
from ...discretization.segment import discretize_document
from ...formulation.pws import FORMULATION_PWS_ID, assemble_pws_impedance
from ...model.errors import ModelGuardError
from ...model.hashing import document_model_hash
from ..protocol import Provenance, Solution, SolveProblem, SolverOptions
from ..reference_dense.backend import (
    DENSE_MEMORY_CAP_BYTES,
    RESIDUAL_GATE,
    VALIDATED_ENVELOPE_SEGMENTS,
)

_SUPPORTED_OUTPUTS = frozenset(("zin", "currents"))


class GalerkinPwsBackend:
    """Dense CPU FP64 PWS Exact-Kernel Galerkin EFIE solver (v3 formulation)."""

    name = "galerkin_pws"

    def solve(self, problem: SolveProblem, options: SolverOptions) -> Solution:
        self._preflight(problem, options)

        doc = problem.document
        t0 = time.perf_counter()
        model = discretize_document(doc, problem.freq_hz)
        t_discretize = time.perf_counter() - t0

        n = model.n_segments
        z_bytes = 64 * n * n
        if z_bytes > DENSE_MEMORY_CAP_BYTES:
            raise ModelGuardError(
                f"galerkin_pws FP64 preflight: N = {n} segments need "
                f"~{z_bytes / 1024**3:.1f} GiB (> {DENSE_MEMORY_CAP_BYTES / 1024**3:.0f} GiB cap)"
            )

        t0 = time.perf_counter()
        try:
            z_dof, basis_b, seg_avg_a, z_symmetry = assemble_pws_impedance(model)
        except np.linalg.LinAlgError as exc:
            raise ModelGuardError(str(exc)) from exc
        t_assemble = time.perf_counter() - t0

        m = int(basis_b.shape[1])
        if m == 0:
            raise ModelGuardError(
                "galerkin_pws: model has 0 continuous basis functions "
                "(e.g. a 1-segment wire with both ends open in free space) — "
                "use seg >= 3 on isolated open-ended wires"
            )

        t0 = time.perf_counter()
        for load in model.loads:
            w = seg_avg_a[load.segment]
            z_dof = z_dof + load.impedance * np.outer(w, w)
        t_loads = time.perf_counter() - t0

        rhs = np.zeros((m, len(model.feeds)), dtype=np.complex128)
        for si, feed in enumerate(model.feeds):
            w_f = seg_avg_a[feed.segment]
            if not np.any(w_f):
                raise ModelGuardError(
                    f"galerkin_pws: source {si} lies on an isolated 1-segment "
                    "open-ended wire with zero interior basis functions — "
                    "increase seg to >= 3"
                )
            rhs[:, si] = feed.voltage * w_f

        t0 = time.perf_counter()
        try:
            i_dof = np.linalg.solve(z_dof, rhs)
        except np.linalg.LinAlgError as exc:
            raise ModelGuardError(
                f"PWS impedance matrix is singular or ill-conditioned ({exc}) — "
                "check geometry, feeds, and segmentation validity envelope"
            ) from exc
        t_solve = time.perf_counter() - t0

        if not np.all(np.isfinite(i_dof.view(np.float64))):
            raise ModelGuardError(
                "galerkin_pws produced non-finite basis currents — refusing"
            )

        scale = float(np.max(np.abs(rhs)))
        residual = (
            float(np.max(np.abs(z_dof @ i_dof - rhs))) / scale
            if scale > 0.0
            else 0.0
        )
        if not (residual <= RESIDUAL_GATE):
            raise ModelGuardError(
                f"galerkin_pws residual {residual:.3e} exceeds {RESIDUAL_GATE:.1e} — "
                "ill-conditioned system; result refused"
            )

        currents = seg_avg_a @ i_dof
        if not np.all(np.isfinite(currents.view(np.float64))):
            raise ModelGuardError(
                "galerkin_pws produced non-finite segment currents — refusing"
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
            "formulation": FORMULATION_PWS_ID,
            "n_segments": n,
            "n_dofs": m,
            "n_wires": len(model.wires),
            "n_sources": len(model.feeds),
            "n_loads": len(model.loads),
            "wire_conductivity_s_per_m": model.wire_conductivity_s_per_m,
            "load_segments": [ld.segment for ld in model.loads],
            "load_impedances_ohm": [ld.impedance for ld in model.loads],
            "z_symmetry_rel": z_symmetry,
            "solve_residual_rel": residual,
            "zin_per_source": zin_per_source,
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
        if len(model.feeds) > 1:
            diagnostics["y_port"] = [
                [complex(currents[fi.segment, sj] / fj.voltage)
                 for sj, fj in enumerate(model.feeds)]
                for fi in model.feeds
            ]
            diagnostics["unit_currents_per_source"] = np.column_stack(
                [currents[:, sj] / fj.voltage for sj, fj in enumerate(model.feeds)]
            )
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
                solver="efie_pws",
                precision="fp64",
                backend=self.name,
                model_hash=f"sha256:{document_model_hash(doc)}",
                antfieldbench_version=__version__,
                formulation=FORMULATION_PWS_ID,
            ),
            currents_total=cur_total,
        )

    @staticmethod
    def _preflight(problem: SolveProblem, options: SolverOptions) -> None:
        if options.backend not in ("galerkin_pws", "reference_dense"):
            raise NotImplementedError(
                f"galerkin_pws backend called with mismatched backend {options.backend!r}"
            )
        if options.precision != "fp64":
            raise NotImplementedError(
                f"precision {options.precision!r} on galerkin_pws is refused — "
                "PWS Exact-Kernel MoM v3 is CPU FP64 only"
            )
        unsupported = [o for o in problem.outputs if o not in _SUPPORTED_OUTPUTS]
        if unsupported:
            raise NotImplementedError(
                f"galerkin_pws: outputs {unsupported} are computed by the "
                "fields/analysis layer from solved currents"
            )
