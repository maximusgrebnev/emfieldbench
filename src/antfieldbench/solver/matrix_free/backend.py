"""M5 matrix-free iterative backend (PLAN.md §4 D, Strategy D).

Same frozen pipeline contracts as :class:`ReferenceDenseBackend` — same
preflight guards, discretization, junction KCL reduction with the
``C @ T = 0`` assertion, load insertion semantics, mandatory residual
verification, provenance — but the linear algebra is different: the
impedance matrix is NEVER materialized. The solve runs restarted GMRES(m)
(:func:`~antfieldbench.solver.matrix_free.gmres.gmres`) over the tiled
operator (:class:`~antfieldbench.solver.matrix_free.operator.
ImpedanceOperator`) with the measured-strong banded preconditioner
(:class:`~antfieldbench.solver.matrix_free.operator.BandPreconditioner`,
band width 12 by default; every number in docs/MATRIX_FREE.md §3 came
from the gates in ``tests/test_m5_matrix_free.py``).

Envelope (measured, docs/MATRIX_FREE.md):
* grounds: free, perfect, real+pec (frozen image path). Sommerfeld ground
  -> honest refusal (dense global remainder; M6);
* precision: fp64 arithmetic only at M5 (Krylov + reduced modes = future
  work, docs/MIXED_PRECISION.md §4);
* junction decks: matvec stays matrix-free (T applied inside the
  operator); the band preconditioner is built from the dense reduced
  operator because those decks are small (folding T into the band is M6);
* stall -> refusal naming the achieved residual and iteration budget —
  never a silently-reported Krylov stall.

Design note (M4 "never duplicate the pipeline" decision): mixed_dense
reused the reference solve() because it changed only the numerics on the
same data structures; matrix-free changes the data structures themselves
(Z does not exist), so it owns a sibling solve() built from the same
shared steps (discretize / junction operator / guards / residual gate)
and is pinned to reference parity on the benchmark decks.
"""
from __future__ import annotations

import math
import time

import numpy as np
import scipy.linalg as sla

from ... import __version__
from ...discretization.segment import discretize_document
from ...formulation.efie import FORMULATION_ID
from ...formulation.pws import FORMULATION_PWS_ID, build_pws_basis_and_caps
from ...model.errors import ModelGuardError
from ...model.hashing import document_model_hash
from ..protocol import Provenance, Solution, SolveProblem, SolverOptions
from ..reference_dense.backend import (
    CONSTRAINT_ATOL,
    DENSE_MEMORY_CAP_BYTES,
    RESIDUAL_GATE,
    VALIDATED_ENVELOPE_SEGMENTS,
    ReferenceDenseBackend,
)
from .gmres import gmres
from .operator import BandPreconditioner, ImpedanceOperator
from .pws_operator import PwsBandPreconditioner, PwsImpedanceOperator

#: defaults measured on this machine (docs/MATRIX_FREE.md §3)
_DEFAULT_TILE_ROWS = 256
_DEFAULT_BAND_WIDTH = 12
GMRES_M = 30
GMRES_MAX_RESTARTS = 50
#: matrix-free workspace refusal cap (operator tile + Krylov basis)
_WORKSPACE_CAP_BYTES = 8 * 1024**3


class MatrixFreeBackend(ReferenceDenseBackend):
    """Tiled frozen-kernel matvec + GMRES(m) + band LU (Strategy D)."""

    name = "matrix_free"

    def solve(self, problem: SolveProblem, options: SolverOptions) -> Solution:
        self._preflight(problem, options)
        form_req = str(options.extra.get("formulation", "pws")).strip().lower()
        if form_req in ("pulse_v1", "pulse", "afb-efie-pulse-1.0"):
            return self._solve_pulse_v1(problem, options)
        if form_req in ("pws", "pws_v3", "afb-efie-pws-3.0"):
            return self._solve_pws(problem, options)
        raise NotImplementedError(
            f"matrix_free formulation {form_req!r} not implemented — "
            "available: 'pws' (default, AFB-EFIE-PWS-3.0) or 'pulse_v1'"
        )

    def _solve_pws(self, problem: SolveProblem, options: SolverOptions) -> Solution:
        doc = problem.document
        t0 = time.perf_counter()
        model = discretize_document(doc, problem.freq_hz)
        t_discretize = time.perf_counter() - t0

        n = model.n_segments
        tile_rows = int(options.extra.get("tile_rows", _DEFAULT_TILE_ROWS))
        precond = str(options.extra.get("precond", "band"))
        if precond not in ("band", "none"):
            raise NotImplementedError(
                f"matrix_free preconditioner {precond!r} not implemented — "
                "available: 'band' (measured-strong) or 'none'; Jacobi was "
                "measured to be a no-op on these systems (register #35)"
            )
        band_width = int(options.extra.get("band_width", _DEFAULT_BAND_WIDTH))

        t0 = time.perf_counter()
        basis = build_pws_basis_and_caps(model)
        m = basis.m_total
        if m == 0:
            raise ModelGuardError(
                "matrix_free (PWS v3): model has 0 continuous basis functions "
                "(e.g. a 1-segment wire with both ends open in free space) — "
                "use seg >= 3 on isolated open-ended wires"
            )
        operator = PwsImpedanceOperator(model, tile_rows=tile_rows, basis=basis)
        op_ws = operator.peak_workspace_bytes()
        krylov_ws = 16 * m * (GMRES_M + 1) * 2
        need = op_ws + krylov_ws
        if need > _WORKSPACE_CAP_BYTES:
            raise ModelGuardError(
                f"matrix_free preflight: N = {n} (M = {m} DOFs) with "
                f"tile_rows = {tile_rows} needs ~{need / 1024**3:.1f} GiB "
                f"workspace (> {_WORKSPACE_CAP_BYTES / 1024**3:.0f} GiB cap)"
            )

        if precond == "band":
            pre = PwsBandPreconditioner(model, band_width, basis=basis)
            apply_precond = pre.apply
            t_precond = time.perf_counter() - t0
        else:
            apply_precond = None
            t_precond = 0.0

        m_cycle = GMRES_M
        max_restarts = GMRES_MAX_RESTARTS
        if options.max_iterations is not None:
            m_cycle = min(GMRES_M, int(options.max_iterations))
            max_restarts = max(0, (int(options.max_iterations) - 1) // m_cycle)

        rhs_cols: list[np.ndarray] = []
        for si, feed in enumerate(model.feeds):
            w_f = np.asarray(
                basis.seg_avg_csr.getrow(feed.segment).toarray()[0],
                dtype=np.float64,
            )
            if not np.any(w_f):
                raise ModelGuardError(
                    f"matrix_free (PWS v3): source {si} lies on an isolated "
                    "1-segment open-ended wire with zero interior basis "
                    "functions — increase seg to >= 3"
                )
            rhs_cols.append(feed.voltage * w_f.astype(np.complex128))

        t0 = time.perf_counter()
        solutions: list[np.ndarray] = []
        per_rhs: list[dict] = []
        for rhs in rhs_cols:
            result = gmres(
                operator.matvec,
                rhs,
                m=m_cycle,
                max_restarts=max_restarts,
                rtol=options.rtol,
                apply_precond=apply_precond,
            )
            if not result.converged:
                raise ModelGuardError(
                    f"matrix_free GMRES stalled at relative residual "
                    f"{result.residual_rel:.3e} after {result.iterations} "
                    f"iterations ({m_cycle} x {max_restarts} budget) — "
                    f"refusing to report a stalled Krylov solve; use "
                    f"'galerkin_pws' (direct FP64) for this problem"
                )
            solutions.append(result.x)
            per_rhs.append({
                "iterations": result.iterations,
                "restarts": result.restarts,
                "residual_rel": result.residual_rel,
            })
        t_solve = time.perf_counter() - t0

        i_dof = np.column_stack(solutions)
        if not np.all(np.isfinite(i_dof.view(np.float64))):
            raise ModelGuardError(
                "matrix_free (PWS v3) produced non-finite basis currents — refusing"
            )

        scale = max(float(np.max(np.abs(rr))) for rr in rhs_cols)
        residual = (
            max(
                float(np.max(np.abs(operator.matvec(i_dof[:, si]) - rhs_cols[si])))
                for si in range(len(rhs_cols))
            ) / scale
            if scale > 0.0
            else 0.0
        )
        if not (residual <= RESIDUAL_GATE):
            raise ModelGuardError(
                f"solve residual {residual:.3e} exceeds {RESIDUAL_GATE:.1e} — "
                "ill-conditioned system; result refused (not silently reported)"
            )

        currents = np.asarray(basis.seg_avg_csr @ i_dof, dtype=np.complex128)
        if not np.all(np.isfinite(currents.view(np.float64))):
            raise ModelGuardError(
                "matrix_free (PWS v3) produced non-finite segment currents — refusing"
            )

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
            "formulation": FORMULATION_PWS_ID,
            "n_segments": n,
            "n_dofs": m,
            "n_wires": len(model.wires),
            "n_sources": len(model.feeds),
            "n_loads": len(model.loads),
            "wire_conductivity_s_per_m": model.wire_conductivity_s_per_m,
            "load_segments": [ld.segment for ld in model.loads],
            "load_impedances_ohm": [ld.impedance for ld in model.loads],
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
                "preconditioner": t_precond,
                "solve": t_solve,
            },
            "solver_extra": {
                "algorithm": f"pws gmres(m={GMRES_M}, right-preconditioned)",
                "precond": precond,
                "band_width": band_width if precond == "band" else None,
                "tile_rows": tile_rows,
                "matvecs": operator.matvecs,
                "per_rhs": per_rhs,
            },
        }
        if n > VALIDATED_ENVELOPE_SEGMENTS:
            diagnostics["warnings"].append(
                f"N = {n} exceeds the validated dense envelope "
                f"({VALIDATED_ENVELOPE_SEGMENTS} segments)"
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
                solver="efie_pws",
                precision="fp64-iterative",
                backend=self.name,
                model_hash=f"sha256:{document_model_hash(doc)}",
                antfieldbench_version=__version__,
                formulation=FORMULATION_PWS_ID,
            ),
            currents_total=cur_total,
        )

    def _solve_pulse_v1(
        self, problem: SolveProblem, options: SolverOptions
    ) -> Solution:
        doc = problem.document
        t0 = time.perf_counter()
        model = discretize_document(doc, problem.freq_hz)
        t_discretize = time.perf_counter() - t0

        n = model.n_segments
        tile_rows = int(options.extra.get("tile_rows", _DEFAULT_TILE_ROWS))
        precond = str(options.extra.get("precond", "band"))
        if precond not in ("band", "none"):
            raise NotImplementedError(
                f"matrix_free preconditioner {precond!r} not implemented — "
                "available: 'band' (measured-strong) or 'none'; Jacobi was "
                "measured to be a no-op on these systems (register #35)"
            )
        band_width = int(options.extra.get("band_width", _DEFAULT_BAND_WIDTH))

        # memory preflight for the matrix-free workspace (never dense N^2)
        op_ws = ImpedanceOperator(model, tile_rows=tile_rows).peak_workspace_bytes()
        krylov_ws = 16 * n * (GMRES_M + 1) * 2  # V basis + temporaries
        need = op_ws + krylov_ws
        if need > _WORKSPACE_CAP_BYTES:
            raise ModelGuardError(
                f"matrix_free preflight: N = {n} with tile_rows = {tile_rows} "
                f"needs ~{need / 1024**3:.1f} GiB workspace "
                f"(> {_WORKSPACE_CAP_BYTES / 1024**3:.0f} GiB cap) — "
                "hierarchical methods are planned (M6, PLAN.md §4 E)"
            )

        # junction KCL reduction (same shared operator + assertion as reference)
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
            reduced_dofs = int(t_mat.shape[1])
        else:
            t_mat = None

        operator = ImpedanceOperator(model, tile_rows=tile_rows, t_mat=t_mat)

        if precond == "band":
            t0 = time.perf_counter()
            if t_mat is None:
                pre = BandPreconditioner(model, band_width)
                apply_precond = pre.apply
            else:
                z_bytes = 16 * n * n
                if z_bytes > DENSE_MEMORY_CAP_BYTES:
                    gib = z_bytes / 1024**3
                    cap = DENSE_MEMORY_CAP_BYTES / 1024**3
                    raise ModelGuardError(
                        f"matrix_free junction band preconditioner needs ~{gib:.1f} GiB "
                        f"dense Z (> {cap:.0f} GiB cap) — "
                        "pass extra={'precond': 'none'} to run unpreconditioned matrix-free"
                    )
                # junction decks are small (validated envelope): build the band
                # of the reduced operator densely (matrix-free T-folding: M6)
                from ...formulation.efie import assemble_impedance

                z_red = assemble_impedance(model)
                for ld in model.loads:
                    z_red[ld.segment, ld.segment] += ld.impedance
                z_red = t_mat.conj().T @ z_red @ t_mat
                bw = min(band_width, max(0, reduced_dofs - 1))
                ab = np.zeros((2 * bw + 1, reduced_dofs), dtype=np.complex128)
                for off in range(bw + 1):
                    ab[bw - off, off:] = np.diagonal(z_red, offset=off)
                    if off:
                        ab[bw + off, : reduced_dofs - off] = np.diagonal(
                            z_red, offset=-off
                        )

                def apply_precond(v, ab=ab, bw=bw):
                    vec = np.asarray(v, dtype=np.complex128)
                    if bw == 0:
                        return vec / ab[0]
                    return sla.solve_banded((bw, bw), ab, vec)
            t_precond = time.perf_counter() - t0
        else:
            apply_precond = None
            t_precond = 0.0

        m_cycle = GMRES_M
        max_restarts = GMRES_MAX_RESTARTS
        if options.max_iterations is not None:
            m_cycle = min(GMRES_M, int(options.max_iterations))
            max_restarts = max(0, (int(options.max_iterations) - 1) // m_cycle)

        t0 = time.perf_counter()
        rhs_cols = [np.zeros(n, dtype=np.complex128) for _ in model.feeds]
        for si, feed in enumerate(model.feeds):
            rhs_cols[si][feed.segment] = feed.voltage
        if t_mat is not None:
            rhs_cols = [t_mat.conj().T @ rr for rr in rhs_cols]

        solutions: list = []
        per_rhs: list[dict] = []
        for rhs in rhs_cols:
            result = gmres(
                operator.matvec,
                rhs,
                m=m_cycle,
                max_restarts=max_restarts,
                rtol=options.rtol,
                apply_precond=apply_precond,
            )
            if not result.converged:
                raise ModelGuardError(
                    f"matrix_free GMRES stalled at relative residual "
                    f"{result.residual_rel:.3e} after {result.iterations} "
                    f"iterations ({m_cycle} x {max_restarts} budget) — "
                    f"refusing to report a stalled Krylov solve; use "
                    f"'reference_dense' (direct FP64) for this problem"
                )
            solutions.append(result.x)
            per_rhs.append({
                "iterations": result.iterations,
                "restarts": result.restarts,
                "residual_rel": result.residual_rel,
            })
        t_solve = time.perf_counter() - t0

        j_sol = np.column_stack(solutions)
        currents = t_mat @ j_sol if t_mat is not None else j_sol
        if not np.all(np.isfinite(currents.view(np.float64))):
            raise ModelGuardError(
                "solver produced non-finite currents — ill-posed model or kernel "
                "failure; refusing to report a plausible-looking answer"
            )

        # post-solve residual verification against the operator itself
        scale = max(float(np.max(np.abs(rr))) for rr in rhs_cols)
        residual = (
            max(
                float(np.max(np.abs(operator.matvec(j_sol[:, si]) - rhs_cols[si])))
                for si in range(len(rhs_cols))
            ) / scale
            if scale > 0.0
            else 0.0
        )
        if not (residual <= RESIDUAL_GATE):
            raise ModelGuardError(
                f"solve residual {residual:.3e} exceeds {RESIDUAL_GATE:.1e} — "
                "ill-conditioned system; result refused (not silently reported)"
            )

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
                "preconditioner": t_precond,
                "solve": t_solve,
            },
            "solver_extra": {
                "algorithm": f"gmres(m={GMRES_M}, right-preconditioned)",
                "precond": precond,
                "band_width": band_width if precond == "band" else None,
                "tile_rows": tile_rows,
                "matvecs": operator.matvecs,
                "per_rhs": per_rhs,
            },
        }
        if n > VALIDATED_ENVELOPE_SEGMENTS:
            diagnostics["warnings"].append(
                f"N = {n} exceeds the validated dense envelope "
                f"({VALIDATED_ENVELOPE_SEGMENTS} segments, docs/M1_VALIDATION.md §5) — "
                "matrix-free extends memory headroom but convergence there is "
                "unverified (docs/MATRIX_FREE.md)"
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
                precision="fp64-iterative",
                backend=self.name,
                model_hash=f"sha256:{document_model_hash(doc)}",
                antfieldbench_version=__version__,
                formulation=FORMULATION_ID,
            ),
            currents_total=cur_total,
        )

    @staticmethod
    def _preflight(problem: SolveProblem, options: SolverOptions) -> None:
        if options.precision != "fp64":
            raise NotImplementedError(
                f"precision {options.precision!r} on matrix_free is refused at M5 "
                "(FP64 matvec only); reduced-precision Krylov needs the 4090 "
                "Tensor Core measurements first (docs/MIXED_PRECISION.md §4)"
            )
        unsupported = [o for o in problem.outputs if o not in ("zin", "currents")]
        if unsupported:
            raise NotImplementedError(
                f"output(s) {unsupported} not implemented — matrix_free produces "
                "'zin' and 'currents' (same envelope as reference_dense)"
            )
        if not math.isfinite(problem.freq_hz) or problem.freq_hz <= 0.0:
            raise ModelGuardError(f"frequency must be finite and > 0, got {problem.freq_hz!r}")
        if not (math.isfinite(options.rtol) and 0.0 < options.rtol < 1.0):
            raise ModelGuardError(f"rtol must be in (0, 1), got {options.rtol!r}")
        if options.max_iterations is not None and (
            isinstance(options.max_iterations, bool) or int(options.max_iterations) < 1
        ):
            raise ModelGuardError(
                f"max_iterations must be an integer >= 1, got {options.max_iterations!r}"
            )


__all__ = ["MatrixFreeBackend"]
