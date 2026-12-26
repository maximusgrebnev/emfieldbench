"""M6 hierarchical backend (Strategy E/F prototype): hmat matvec + exact polish.

Pipeline identity with matrix_free/reference (same guards, same junction
operator, same residual gate, same provenance contract) with ONE
structural addition — the M4 discipline moved from precision to
ALGORITHM:

1. GMRES runs on the APPROXIMATE hierarchical operator (near blocks
   exact, far blocks low-rank ACA) — the cheap Krylov;
2. the iterate is POLISHED by GMRES on the EXACT matrix-free operator,
   warm-started from (1) — usually a couple of iterations, measured;
3. the post-solve residual gate is evaluated against the EXACT operator
   — identical semantics to reference_dense. An over-aggressive
   approximation can therefore NEVER reach the reported answer: it
   either costs extra polish iterations or refuses.

The approximation audit (rank stats, pivot ratios, rank-saturation flag,
per-stage iteration counts) lands in ``diagnostics['solver_extra']`` —
accuracy is attributable per block class, and docs/HIERARCHICAL.md's
ladder is measured through exactly this path.
"""
from __future__ import annotations

import math
import time

import numpy as np

from ... import __version__
from ...discretization.segment import discretize_document
from ...formulation.efie import FORMULATION_ID
from ...formulation.pws import FORMULATION_PWS_ID, build_pws_basis_and_caps
from ...model.errors import ModelGuardError
from ...model.hashing import document_model_hash
from ..matrix_free.backend import GMRES_M, GMRES_MAX_RESTARTS
from ..matrix_free.gmres import gmres
from ..matrix_free.operator import BandPreconditioner, ImpedanceOperator
from ..matrix_free.pws_operator import (
    PwsBandPreconditioner,
    PwsImpedanceOperator,
)
from ..protocol import Provenance, Solution, SolveProblem, SolverOptions
from ..reference_dense.backend import (
    RESIDUAL_GATE,
    VALIDATED_ENVELOPE_SEGMENTS,
    ReferenceDenseBackend,
)
from .operator import HierarchicalImpedanceOperator
from .pws_operator import PwsHierarchicalOperator

#: hmat defaults (measured sweet spot on electrically-small wire decks,
#: docs/HIERARCHICAL.md §3): block ~ lambda/8-ish via N/13, eta 2, tol 1e-6
_DEFAULT_BLOCK_SIZE = 128
_DEFAULT_ETA = 2.0
_DEFAULT_TOL = 1e-6
_DEFAULT_MAX_RANK = 64


class HmatBackend(ReferenceDenseBackend):
    """Single-level H-matrix (ACA far blocks) + GMRES + exact polish."""

    name = "hmat"

    def solve(self, problem: SolveProblem, options: SolverOptions) -> Solution:
        self._preflight(problem, options)
        form_req = str(options.extra.get("formulation", "pws")).strip().lower()
        if form_req in ("pulse_v1", "pulse", "afb-efie-pulse-1.0"):
            return self._solve_pulse_v1(problem, options)
        if form_req in ("pws", "pws_v3", "afb-efie-pws-3.0"):
            return self._solve_pws(problem, options)
        raise NotImplementedError(
            f"hmat formulation {form_req!r} not implemented — "
            "available: 'pws' (default, AFB-EFIE-PWS-3.0) or 'pulse_v1'"
        )

    def _solve_pws(self, problem: SolveProblem, options: SolverOptions) -> Solution:
        doc = problem.document
        t0 = time.perf_counter()
        model = discretize_document(doc, problem.freq_hz)
        t_discretize = time.perf_counter() - t0

        block_size = int(options.extra.get("block_size", _DEFAULT_BLOCK_SIZE))
        eta = float(options.extra.get("eta", _DEFAULT_ETA))
        tol = float(options.extra.get("tol", _DEFAULT_TOL))
        max_rank = int(options.extra.get("max_rank", _DEFAULT_MAX_RANK))
        tile_rows = int(options.extra.get("tile_rows", 256))
        band_width = int(options.extra.get("band_width", 12))

        t0 = time.perf_counter()
        basis = build_pws_basis_and_caps(model)
        m = basis.m_total
        if m == 0:
            raise ModelGuardError(
                "hmat (PWS v3): model has 0 continuous basis functions "
                "(e.g. a 1-segment wire with both ends open in free space) — "
                "use seg >= 3 on isolated open-ended wires"
            )
        approx = PwsHierarchicalOperator(
            model,
            block_size=block_size,
            eta=eta,
            tol=tol,
            max_rank=max_rank,
            basis=basis,
        )
        t_build = time.perf_counter() - t0
        exact = PwsImpedanceOperator(model, tile_rows=tile_rows, basis=basis)
        pre = PwsBandPreconditioner(model, band_width, basis=basis)

        rhs_cols: list[np.ndarray] = []
        for si, feed in enumerate(model.feeds):
            w_f = np.asarray(
                basis.seg_avg_csr.getrow(feed.segment).toarray()[0],
                dtype=np.float64,
            )
            if not np.any(w_f):
                raise ModelGuardError(
                    f"hmat (PWS v3): source {si} lies on an isolated "
                    "1-segment open-ended wire with zero interior basis "
                    "functions — increase seg to >= 3"
                )
            rhs_cols.append(feed.voltage * w_f.astype(np.complex128))

        m_cycle = GMRES_M
        max_restarts = GMRES_MAX_RESTARTS
        if options.max_iterations is not None:
            m_cycle = min(GMRES_M, int(options.max_iterations))
            max_restarts = max(0, (int(options.max_iterations) - 1) // m_cycle)

        t0 = time.perf_counter()
        columns: list[np.ndarray] = []
        per_rhs: list[dict] = []
        for rhs in rhs_cols:
            approx_res = gmres(
                approx.matvec,
                rhs,
                m=m_cycle,
                max_restarts=max_restarts,
                rtol=options.rtol,
                apply_precond=pre.apply,
            )
            if not approx_res.converged:
                raise ModelGuardError(
                    f"hmat GMRES stalled on the APPROXIMATE operator at relative "
                    f"residual {approx_res.residual_rel:.3e} "
                    f"({m_cycle} x {max_restarts} budget) — the low-rank "
                    "envelope does not cover this problem; try eta larger / tol "
                    "smaller, or use 'matrix_free'"
                )
            polish = gmres(
                exact.matvec,
                rhs,
                m=GMRES_M,
                max_restarts=4,
                rtol=options.rtol,
                apply_precond=pre.apply,
                x0=approx_res.x,
            )
            if not polish.converged:
                raise ModelGuardError(
                    f"hmat polish stalled at relative residual "
                    f"{polish.residual_rel:.3e} against the EXACT operator — "
                    f"refusing; use 'matrix_free' directly"
                )
            columns.append(polish.x)
            per_rhs.append({
                "approx_iterations": approx_res.iterations,
                "polish_iterations": polish.iterations,
                "final_residual_rel": polish.residual_rel,
            })
        t_solve = time.perf_counter() - t0

        i_dof = np.column_stack(columns)
        if not np.all(np.isfinite(i_dof.view(np.float64))):
            raise ModelGuardError(
                "hmat (PWS v3) produced non-finite basis currents — refusing"
            )

        scale = max(float(np.max(np.abs(rr))) for rr in rhs_cols)
        residual = (
            max(
                float(np.max(np.abs(exact.matvec(i_dof[:, si]) - rhs_cols[si])))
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
                "hmat (PWS v3) produced non-finite segment currents — refusing"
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

        stats = approx.stats()
        stats["rank_saturated"] = stats["stop_by_max_rank"] > 0
        diagnostics: dict = {
            "formulation": FORMULATION_PWS_ID,
            "n_segments": model.n_segments,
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
                "hmat_build": t_build,
                "solve": t_solve,
            },
            "solver_extra": {
                "algorithm": "pws gmres(hmat approx) + gmres(exact polish)",
                "block_size": block_size,
                "eta": eta,
                "tol": tol,
                "max_rank": max_rank,
                "approx_stats": stats,
                "per_rhs": per_rhs,
                "approx_matvecs": approx.matvecs,
                "exact_matvecs": exact.matvecs,
            },
        }
        if stats["rank_saturated"]:
            diagnostics["warnings"].append(
                f"hmat rank saturated at max_rank = {max_rank} on at least one "
                "far block — the ACA stop was the cap, not the tolerance; the "
                "exact polish guarantees the answer but not the speed "
                "(docs/HIERARCHICAL.md)"
            )
        if model.n_segments > VALIDATED_ENVELOPE_SEGMENTS:
            diagnostics["warnings"].append(
                f"N = {model.n_segments} exceeds the validated dense envelope "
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
                precision="fp64-hmat",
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

        block_size = int(options.extra.get("block_size", _DEFAULT_BLOCK_SIZE))
        eta = float(options.extra.get("eta", _DEFAULT_ETA))
        tol = float(options.extra.get("tol", _DEFAULT_TOL))
        max_rank = int(options.extra.get("max_rank", _DEFAULT_MAX_RANK))
        tile_rows = int(options.extra.get("tile_rows", 256))

        # junction decks: the M5 dense-reduced band path lives inside the
        # matrix_free backend; hmat keeps its own band construction simple
        # (z_band on the unreduced model) — junction support is M7 scope
        from ...operators.junction import junction_constraints

        c = junction_constraints(model.los, model.his, model.wire_of)
        junction_rows = int(c.shape[0])
        if junction_rows > 0:
            raise NotImplementedError(
                "hmat: junction decks are routed to the matrix_free backend "
                "(band of the dense reduced operator); hmat band handling for "
                "reduced systems is M7 work"
            )
        t_mat = None
        reduced_dofs = model.n_segments

        t0 = time.perf_counter()
        approx = HierarchicalImpedanceOperator(
            model, block_size=block_size, eta=eta, tol=tol,
            max_rank=max_rank, t_mat=t_mat,
        )
        t_build = time.perf_counter() - t0
        exact = ImpedanceOperator(model, tile_rows=tile_rows, t_mat=t_mat)

        pre = BandPreconditioner(model, int(options.extra.get("band_width", 12)))

        rhs_cols = [np.zeros(model.n_segments, dtype=np.complex128)
                    for _ in model.feeds]
        for si, feed in enumerate(model.feeds):
            rhs_cols[si][feed.segment] = feed.voltage

        m_cycle = GMRES_M
        max_restarts = GMRES_MAX_RESTARTS
        if options.max_iterations is not None:
            m_cycle = min(GMRES_M, int(options.max_iterations))
            max_restarts = max(0, (int(options.max_iterations) - 1) // m_cycle)

        t0 = time.perf_counter()
        columns = []
        per_rhs = []
        for rhs in rhs_cols:
            approx_res = gmres(
                approx.matvec, rhs, m=m_cycle,
                max_restarts=max_restarts, rtol=options.rtol,
                apply_precond=pre.apply,
            )
            if not approx_res.converged:
                raise ModelGuardError(
                    f"hmat GMRES stalled on the APPROXIMATE operator at relative "
                    f"residual {approx_res.residual_rel:.3e} "
                    f"({m_cycle} x {max_restarts} budget) — the low-rank "
                    "envelope does not cover this problem; try eta larger / tol "
                    "smaller, or use 'matrix_free'"
                )
            # exact-operator polish, warm-started — the verification leg
            polish = gmres(
                exact.matvec, rhs, m=GMRES_M, max_restarts=4,
                rtol=options.rtol, apply_precond=pre.apply, x0=approx_res.x,
            )
            if not polish.converged:
                raise ModelGuardError(
                    f"hmat polish stalled at relative residual "
                    f"{polish.residual_rel:.3e} against the EXACT operator — "
                    f"refusing; use 'matrix_free' directly"
                )
            columns.append(polish.x)
            per_rhs.append({
                "approx_iterations": approx_res.iterations,
                "polish_iterations": polish.iterations,
                "final_residual_rel": polish.residual_rel,
            })
        t_solve = time.perf_counter() - t0

        j_sol = np.column_stack(columns)
        currents = t_mat @ j_sol if t_mat is not None else j_sol
        if not np.all(np.isfinite(currents.view(np.float64))):
            raise ModelGuardError(
                "solver produced non-finite currents — ill-posed model or kernel "
                "failure; refusing to report a plausible-looking answer"
            )

        # residual gate on the EXACT operator (reference semantics)
        scale = max(float(np.max(np.abs(rr))) for rr in rhs_cols)
        residual = (
            max(
                float(np.max(np.abs(exact.matvec(j_sol[:, si]) - rhs_cols[si])))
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

        stats = approx.stats()
        stats["rank_saturated"] = stats["stop_by_max_rank"] > 0
        diagnostics: dict = {
            "formulation": FORMULATION_ID,
            "n_segments": model.n_segments,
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
                "hmat_build": t_build,
                "solve": t_solve,
            },
            "solver_extra": {
                "algorithm": "gmres(hmat approx) + gmres(exact polish)",
                "block_size": block_size,
                "eta": eta,
                "tol": tol,
                "max_rank": max_rank,
                "approx_stats": stats,
                "per_rhs": per_rhs,
                "approx_matvecs": approx.matvecs,
                "exact_matvecs": exact.matvecs,
            },
        }
        if stats["rank_saturated"]:
            diagnostics["warnings"].append(
                f"hmat rank saturated at max_rank = {max_rank} on at least one "
                "far block — the ACA stop was the cap, not the tolerance; the "
                "exact polish guarantees the answer but not the speed "
                "(docs/HIERARCHICAL.md)"
            )
        if model.n_segments > VALIDATED_ENVELOPE_SEGMENTS:
            diagnostics["warnings"].append(
                f"N = {model.n_segments} exceeds the validated dense envelope "
                f"({VALIDATED_ENVELOPE_SEGMENTS} segments, docs/M1_VALIDATION.md §5) — "
                "hierarchical scaling evidence is documented in docs/HIERARCHICAL.md"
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
                precision="fp64-hmat",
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
                f"precision {options.precision!r} on hmat is refused (FP64 "
                "hierarchical prototype; reduced modes await the 4090 "
                "measurements, docs/MIXED_PRECISION.md §4)"
            )
        unsupported = [o for o in problem.outputs if o not in ("zin", "currents")]
        if unsupported:
            raise NotImplementedError(
                f"output(s) {unsupported} not implemented — hmat produces "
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


__all__ = ["HmatBackend"]
