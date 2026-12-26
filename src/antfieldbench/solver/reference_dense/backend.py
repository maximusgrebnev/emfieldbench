"""Strategy A — dense CPU FP64 reference oracle (M1, PLAN.md §4).

The correctness reference every faster mode is measured against: strict
preflight guards, inspectable dense complex128 assembly (formulation
AFB-EFIE-PULSE-1.0), Lapack direct solve, mandatory provenance (model hash,
formulation id) and post-solve residual verification. This is *not* called
sparse MoM, and nothing approximate happens here: features beyond the M1
envelope are honest refusals naming their milestone (PLAN.md §8 fallback
policy applies from M3+).

Pipeline (docs/NUMERICAL_CONVENTIONS.md §4–§7):

1. preflight: precision/outputs/ground/segmentation guards (in
   :func:`~antfieldbench.discretization.segment.discretize_document`),
   dense-memory preflight;
2. discretize (unit conversion happens exactly once, here; pulse offsets
   and lumped loads resolved to segments, M2b);
3. assemble dense Z (formulation/efie — frozen kernel, never modified);
4. lumped-load diagonal insertion ``Z[s, s] += Z_load`` (M2b, §6; NEC2
   GL-card class semantics — outside the kernel, so the frozen assembly
   stays bit-identical for load-free models);
5. junction KCL reduction when multi-wire endpoint clusters exist
   (operators/junction, C @ T = 0 runtime-asserted);
6. multi-RHS direct solve (one factorization for all sources);
7. residual + finiteness verification, Zin extraction, provenance.
"""
from __future__ import annotations

import math
import time

import numpy as np

from ... import __version__
from ...discretization.segment import discretize_document
from ...formulation.efie import FORMULATION_ID, assemble_impedance
from ...model.errors import ModelGuardError
from ...model.hashing import document_model_hash
from ..protocol import Provenance, Solution, SolveProblem, SolverOptions

#: dense complex128 matrix memory preflight cap [bytes] (4 GiB -> N ~ 16k)
DENSE_MEMORY_CAP_BYTES = 4 * 1024**3
#: validated dense size envelope (docs/M1_VALIDATION.md §5); beyond -> warning
VALIDATED_ENVELOPE_SEGMENTS = 2561
#: post-solve residual gate: ||Zr Jr - Vr|| / ||Vr||
RESIDUAL_GATE = 1e-6
#: C @ T = 0 assertion tolerance (frozen prototype value)
CONSTRAINT_ATOL = 1e-12

#: outputs the M1 backend can produce
_M1_OUTPUTS = frozenset(("zin", "currents"))
#: output -> milestone that delivers it (honest refusals, PLAN.md §7)
_OUTPUT_MILESTONES = {"powers": "M2", "farfield": "M2", "nearfield": "M8"}


class ReferenceDenseBackend:
    """Dense CPU FP64 reference solver (Strategy A)."""

    name = "reference_dense"

    def solve(self, problem: SolveProblem, options: SolverOptions) -> Solution:
        self._preflight(problem, options)

        doc = problem.document
        t0 = time.perf_counter()
        model = discretize_document(doc, problem.freq_hz)
        t_discretize = time.perf_counter() - t0

        n = model.n_segments
        z_bytes = 16 * n * n  # complex128
        if z_bytes > DENSE_MEMORY_CAP_BYTES:
            raise ModelGuardError(
                f"dense FP64 preflight: N = {n} segments need ~{z_bytes / 1024**3:.1f} GiB "
                f"for Z alone (> {DENSE_MEMORY_CAP_BYTES / 1024**3:.0f} GiB cap) — "
                "outside the M1 dense envelope; matrix-free/hierarchical strategies "
                "are planned (M5/M6, PLAN.md §7)"
            )

        t0 = time.perf_counter()
        z = assemble_impedance(model)
        t_assemble = time.perf_counter() - t0

        # M2b: lumped loads — diagonal insertion at the resolved pulse segments
        # (§6, NEC2 GL-card class semantics). Insertion happens OUTSIDE the
        # frozen kernel assembly, so load-free models keep bit-identical Z.
        # Several loads on one segment sum; a load on a feed segment becomes
        # part of the driven impedance (V = I·(Z_wire + Z_load) semantics).
        t0 = time.perf_counter()
        for load in model.loads:
            z[load.segment, load.segment] += load.impedance
        t_loads = time.perf_counter() - t0

        # reciprocity invariant (numerical check of the algebraic proof, §4)
        z_max = float(np.max(np.abs(z)))
        z_symmetry = float(np.max(np.abs(z - z.T))) / z_max if z_max > 0.0 else 0.0

        # multi-source RHS: one factorization, one column per source
        rhs = np.zeros((n, len(model.feeds)), dtype=np.complex128)
        for si, feed in enumerate(model.feeds):
            rhs[feed.segment, si] = feed.voltage

        # junction KCL reduction (endpoint clusters spanning >= 2 wires)
        from ...operators.junction import constraint_t, junction_constraints

        c = junction_constraints(model.los, model.his, model.wire_of)
        junction_rows = int(c.shape[0])
        reduced_dofs = n
        if junction_rows > 0:
            t_mat = constraint_t(c)
            residual_c = float(np.max(np.abs(c @ t_mat)))
            if not (residual_c <= CONSTRAINT_ATOL):
                raise ModelGuardError(
                    f"junction constraint elimination failed: max|C @ T| = {residual_c:.3e} "
                    f"> {CONSTRAINT_ATOL:.1e} — internal error, refusing to solve"
                )
            z_op = t_mat.conj().T @ z @ t_mat
            rhs_op = t_mat.conj().T @ rhs
            reduced_dofs = int(t_mat.shape[1])
        else:
            t_mat = None
            z_op, rhs_op = z, rhs

        t0 = time.perf_counter()
        j_sol, solver_extra = self._linear_solve(z_op, rhs_op, options)
        t_solve = time.perf_counter() - t0

        currents = t_mat @ j_sol if t_mat is not None else j_sol
        if not np.all(np.isfinite(currents.view(np.float64))):
            raise ModelGuardError(
                "solver produced non-finite currents — ill-posed model or kernel "
                "failure; refusing to report a plausible-looking answer"
            )

        # post-solve residual verification (PLAN.md §8: verified, never assumed)
        scale = float(np.max(np.abs(rhs_op)))
        residual = (
            float(np.max(np.abs(z_op @ j_sol - rhs_op))) / scale if scale > 0.0 else 0.0
        )
        if not (residual <= RESIDUAL_GATE):
            raise ModelGuardError(
                f"solve residual {residual:.3e} exceeds {RESIDUAL_GATE:.1e} — "
                "ill-conditioned system; result refused (not silently reported)"
            )

        # Zin per source: driven-feed ratio V_s / I at source s's feed segment
        zin_per_source: list[complex] = []
        for si, feed in enumerate(model.feeds):
            i_feed = complex(currents[feed.segment, si])
            if i_feed == 0.0:
                raise ModelGuardError(
                    f"source {si} feed current is identically zero (open circuit) — "
                    "cannot compute finite Zin"
                )
            z_s = complex(feed.voltage / i_feed)
            if not (math.isfinite(z_s.real) and math.isfinite(z_s.imag)):
                raise ModelGuardError(
                    f"source {si} produced non-finite Zin ({z_s!r}) — refusing"
                )
            zin_per_source.append(z_s)
        zin = zin_per_source[0]

        diagnostics: dict = {
            "formulation": FORMULATION_ID,
            "n_segments": n,
            "n_wires": len(model.wires),
            "n_sources": len(model.feeds),
            "n_loads": len(model.loads),
            "load_segments": [ld.segment for ld in model.loads],
            "load_impedances_ohm": [ld.impedance for ld in model.loads],
            "junction_rows": junction_rows,
            "junction_reduced_dofs": reduced_dofs,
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
        if solver_extra:
            diagnostics["solver_extra"] = solver_extra
        if n > VALIDATED_ENVELOPE_SEGMENTS:
            diagnostics["warnings"].append(
                f"N = {n} exceeds the validated dense envelope "
                f"({VALIDATED_ENVELOPE_SEGMENTS} segments, docs/M1_VALIDATION.md §5) — "
                "results outside the envelope are unverified; matrix-free strategies "
                "are planned (M5/M6)"
            )

        cur_total = (
            np.ascontiguousarray(np.sum(currents, axis=1))
            if currents.shape[1] > 1 else None
        )
        return Solution(
            currents=np.ascontiguousarray(currents[:, 0]),
            zin=zin,
            diagnostics=diagnostics,
            provenance=Provenance(
                solver="efie_mom",
                precision=self._precision_label(options),
                backend=self.name,
                model_hash=f"sha256:{document_model_hash(doc)}",
                antfieldbench_version=__version__,
                formulation=FORMULATION_ID,
            ),
            currents_total=cur_total,
        )

    # ------------------------------------------------------------------
    def _linear_solve(self, z_op, rhs_op, options):
        """The only strategy-dependent step: direct FP64 Lapack solve.

        Returns ``(j_sol, solver_extra)``; ``solver_extra`` (a dict) is
        merged into ``diagnostics['solver_extra']`` when non-empty —
        mixed-precision strategies report their audit trail there
        (:class:`~antfieldbench.solver.mixed_dense.MixedDenseBackend`).
        """
        try:
            return np.linalg.solve(z_op, rhs_op), {}
        except np.linalg.LinAlgError as exc:
            raise ModelGuardError(
                f"impedance matrix is singular or ill-conditioned ({exc}) — "
                "check geometry, feeds and segmentation validity envelope (§7)"
            ) from exc

    def _precision_label(self, options) -> str:
        return "fp64"

    @staticmethod
    def _preflight(problem: SolveProblem, options: SolverOptions) -> None:
        """M1 envelope preflight: precision, backend, outputs, frequency."""
        if options.backend != "reference_dense":
            raise NotImplementedError(
                f"solver backend {options.backend!r} is not implemented yet "
                "(planned: M3+ GPU / matrix-free strategies — see PLAN.md §7); "
                "M1 offers 'reference_dense'"
            )
        if options.precision != "fp64":
            raise NotImplementedError(
                f"precision {options.precision!r} on reference_dense is refused — "
                "this backend is CPU FP64 by definition; reduced-precision modes "
                "(fp32/tf32/fp16/bf16/split_fp32 with FP64 residual verification) "
                "are delivered by the 'mixed_dense' backend (M4, PLAN.md §4 C)"
            )
        unsupported = [o for o in problem.outputs if o not in _M1_OUTPUTS]
        if unsupported:
            named = ", ".join(
                f"{o!r} (planned: {_OUTPUT_MILESTONES.get(o, 'M2')})" for o in unsupported
            )
            raise NotImplementedError(
                f"output(s) {named} not implemented yet — M1 produces 'zin' and "
                "'currents' only (PLAN.md §7)"
            )
        if not math.isfinite(problem.freq_hz) or problem.freq_hz <= 0.0:
            raise ModelGuardError(f"frequency must be finite and > 0, got {problem.freq_hz!r}")
        # M1 required problem.freq_hz == meta.freq_hz (sweeps were "planned: M2").
        # M2a delivers the sweep (analysis/sweep.py): off-design frequencies are
        # legitimate; the design frequency stays in meta.freq_hz for provenance.


__all__ = ["ReferenceDenseBackend"]
