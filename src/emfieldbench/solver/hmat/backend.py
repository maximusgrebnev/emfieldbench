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
from ...constants import C0
from ...discretization.segment import discretize_document
from ...formulation.efie import FORMULATION_ID
from ...formulation.pws import FORMULATION_PWS_ID, build_pws_basis_and_caps
from ...formulation.rwg import (
    FORMULATION_RWG_ID,
    extract_surface_ports,
    rwg_port_impedance,
    surface_port_basis_matrix,
)
from ...formulation.rwg_meshes import build_surface_mesh_from_spec
from ...model.errors import ModelGuardError
from ...model.hashing import document_model_hash
from ...settings import detect_system_ram_gb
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
from .rwg_operator import RwgHierarchicalOperator

#: hmat defaults (measured sweet spot on electrically-small wire decks,
#: docs/HIERARCHICAL.md §3): block ~ lambda/8-ish via N/13, eta 2, tol 1e-6
_DEFAULT_BLOCK_SIZE = 128
_DEFAULT_ETA = 2.0
_DEFAULT_TOL = 1e-6
_DEFAULT_MAX_RANK = 64

#: 3D RWG surface H-matrix defaults (AFB-13)
_DEFAULT_RWG_BLOCK_SIZE = 64
_DEFAULT_RWG_ETA = 1.5
_DEFAULT_RWG_TOL = 1e-5
_DEFAULT_RWG_MAX_RANK = 64
_DEFAULT_RWG_GMRES_M = 80
_DEFAULT_RWG_MAX_RESTARTS = 8
_DEFAULT_RWG_RTOL = 1e-5
_DEFAULT_RWG_ILU_K = 48
_DEFAULT_RWG_ILU_DROP_TOL = 1e-2
_DEFAULT_RWG_ILU_FILL = 10
_RWG_RESIDUAL_GATE = 1e-4
_HMAT_RAM_SAFETY_FRACTION = 0.80


class HmatBackend(ReferenceDenseBackend):
    """Single-level H-matrix (ACA far blocks) + GMRES + exact polish."""

    name = "hmat"

    def solve(self, problem: SolveProblem, options: SolverOptions) -> Solution:
        self._preflight(problem, options)
        doc = problem.document
        if doc.has_surface and not any(a.wires for a in doc.antennas):
            return self._solve_native_surface(problem, options)
        form_req = str(options.extra.get("formulation", "pws")).strip().lower()
        if form_req in ("pulse_v1", "pulse", "afb-efie-pulse-1.0"):
            return self._solve_pulse_v1(problem, options)
        if form_req in ("pws", "pws_v3", "afb-efie-pws-3.0"):
            return self._solve_pws(problem, options)
        raise NotImplementedError(
            f"hmat formulation {form_req!r} not implemented — "
            "available: 'pws' (default, AFB-EFIE-PWS-3.0), 'pulse_v1', or native 3D RWG surface"
        )

    def _solve_native_surface(
        self, problem: SolveProblem, options: SolverOptions
    ) -> Solution:
        """Solve a solid 3D metallic surface via multi-level RWG H-Matrix + preconditioned GMRES."""
        doc = problem.document
        freq_hz = float(problem.freq_hz)
        spec = doc.primary_surface
        if spec is None:  # pragma: no cover
            raise ModelGuardError("hmat surface solve called without a SurfaceSpec")
        if spec.template == "dielectric_dra" or (
            spec.substrate is not None and spec.substrate.model == "pmchwt_3d"
        ):
            from ..pmchwt_rwg import PmchwtRwgBackend

            return PmchwtRwgBackend().solve(problem, options)
        if spec.substrate is not None and spec.substrate.model == "multilayer_25d":
            from ..multilayer_25d_mom import Multilayer25dMomBackend

            return Multilayer25dMomBackend().solve(problem, options)

        gmode = doc.ground.mode
        if gmode == "real" and doc.setup.ground_impedance_mode == "sommerfeld":
            raise NotImplementedError(
                "hmat: Sommerfeld real-ground impedance is not yet supported for "
                "3D triangle meshes — switch ground_impedance_mode to 'pec' or use "
                "Free / Perfect ground"
            )
        if doc.ground.add_height_m != 0.0:
            raise NotImplementedError(
                "hmat: ground.add_height_m != 0 is not supported — set physical "
                "altitude via geometry offset_m[2]"
            )
        if doc.ground.virtual_ground:
            raise NotImplementedError("hmat: virtual_ground is not supported")

        t0 = time.perf_counter()
        prebuilt = options.extra.get("prebuilt_surface_mesh")
        if prebuilt is not None:
            verts, tris, edges, feeds, surf_meta = prebuilt
        else:
            try:
                verts, tris, edges, feeds, surf_meta = build_surface_mesh_from_spec(
                    spec, doc.meta.freq_hz
                )
            except ValueError as exc:
                raise ModelGuardError(str(exc)) from exc
        t_discretize = time.perf_counter() - t0

        m = len(edges)
        if m == 0:
            raise ModelGuardError("hmat: surface mesh has 0 interior RWG edges")
        if not feeds:
            raise ModelGuardError("hmat: surface mesh has no feed edge")

        if gmode in ("perfect", "real"):
            z_min = float(verts[:, 2].min())
            if z_min < -1.0e-6:
                raise ModelGuardError(
                    "hmat: solid 3D surface extends below the z = 0 ground plane — "
                    "raise antenna altitude or switch ground to Free space"
                )
            tri_z = verts[tris, 2]
            if bool(np.any(np.max(np.abs(tri_z), axis=1) < 1.0e-6)):
                raise ModelGuardError(
                    "hmat: solid 3D surface triangles lie directly on the z = 0 "
                    "ground plane — raise antenna altitude above z = 0 or switch "
                    "ground to Free space"
                )

        block_size = int(
            options.extra.get(
                "block_size",
                _DEFAULT_RWG_BLOCK_SIZE if m <= 8000 else 128,
            )
        )
        eta = float(options.extra.get("eta", _DEFAULT_RWG_ETA))
        tol = float(options.extra.get("tol", _DEFAULT_RWG_TOL))
        max_rank = int(options.extra.get("max_rank", _DEFAULT_RWG_MAX_RANK))
        precond_req = str(options.extra.get("precond", "ilu")).strip().lower()
        if precond_req not in ("ilu", "auto", "sgs", "jacobi", "none"):
            raise ModelGuardError(
                f"hmat (RWG 3D): unknown precond mode {precond_req!r} — "
                "use 'ilu', 'auto', 'sgs', 'jacobi', or 'none'"
            )
        ilu_pinned = "ilu_k" in options.extra
        ilu_k = int(
            options.extra["ilu_k"]
            if ilu_pinned
            else options.extra.get("ilu_k_hint", _DEFAULT_RWG_ILU_K)
        )
        ilu_drop_tol = float(options.extra.get("ilu_drop_tol", _DEFAULT_RWG_ILU_DROP_TOL))
        ilu_fill = int(options.extra.get("ilu_fill", _DEFAULT_RWG_ILU_FILL))

        mem_cap_raw = options.extra.get("memory_cap_bytes")
        if mem_cap_raw is not None:
            memory_cap_bytes = int(mem_cap_raw)
        else:
            ram_gb = detect_system_ram_gb()
            memory_cap_bytes = (
                int(ram_gb * _HMAT_RAM_SAFETY_FRACTION * (1024**3))
                if ram_gb is not None and ram_gb > 0.0
                else 0
            )

        t0 = time.perf_counter()
        op = RwgHierarchicalOperator(
            verts,
            tris,
            edges,
            freq_hz,
            ground_mode=gmode,
            sigma_s_per_m=doc.setup.wire_conductivity_s_per_m,
            block_size=block_size,
            eta=eta,
            tol=tol,
            max_rank=max_rank,
            max_memory_bytes=memory_cap_bytes if memory_cap_bytes > 0 else None,
        )
        t_build = time.perf_counter() - t0

        try:
            gmres_rtol = float(options.extra.get("rwg_rtol", _DEFAULT_RWG_RTOL))
            res_gate = float(options.extra.get("rwg_residual_gate", _RWG_RESIDUAL_GATE))
            m_cycle = int(options.extra.get("gmres_m", _DEFAULT_RWG_GMRES_M))
            max_restarts = int(
                options.extra.get("gmres_max_restarts", _DEFAULT_RWG_MAX_RESTARTS)
            )
            if options.max_iterations is not None:
                budget = int(options.max_iterations)
                m_cycle = max(1, min(m_cycle, budget))
                max_restarts = max(0, (budget - 1) // m_cycle)

            t_pre0 = time.perf_counter()
            precond_mode = precond_req
            ilu_nnz = 0
            ilu_k_used = ilu_k
            ilu_meta: dict[str, object] = {}
            probe_rng = np.random.default_rng(0x5257474F)
            op_probe = probe_rng.standard_normal(m) + 1j * probe_rng.standard_normal(m)
            op_probe /= max(float(np.linalg.norm(op_probe)), 1.0e-30)

            def _try_build_ilu(k_try: int, dt_try: float, ff_try: int):
                obj = op.build_near_ilu(
                    k_keep=k_try,
                    drop_tol=dt_try,
                    fill_factor=ff_try,
                )
                y_p = obj.solve(op_probe)
                op_err = float(np.linalg.norm(op.matvec(y_p) - op_probe))
                return obj, op_err

            if precond_req in ("ilu", "auto"):
                try:
                    best_ilu, best_op_err = _try_build_ilu(ilu_k, ilu_drop_tol, ilu_fill)
                    ilu_k_used = int(min(ilu_k, m))
                    # Fine meshes (e.g. subdiv >= 4 over thin gaps) can have >48 strong
                    # neighbors per edge: if 1-matvec operator residual is elevated,
                    # escalate near-sparsity k_keep before spending GMRES cycles.
                    if (
                        not ilu_pinned
                        and m > ilu_k_used
                        and (not math.isfinite(best_op_err) or best_op_err > 2.5)
                    ):
                        for k_next, dt_next, ff_next in (
                            (min(m, max(ilu_k * 2, 96)), ilu_drop_tol, ilu_fill),
                            (
                                min(m, max(ilu_k * 3, 144)),
                                min(ilu_drop_tol, 5.0e-3),
                                max(ilu_fill, 12),
                            ),
                        ):
                            if k_next <= ilu_k_used:
                                continue
                            try:
                                cand_ilu, cand_err = _try_build_ilu(
                                    k_next, dt_next, ff_next
                                )
                            except Exception:
                                continue
                            if math.isfinite(cand_err) and (
                                not math.isfinite(best_op_err) or cand_err < best_op_err
                            ):
                                best_ilu = cand_ilu
                                best_op_err = cand_err
                                ilu_k_used = int(k_next)
                            if math.isfinite(best_op_err) and best_op_err <= 2.5:
                                break
                    ilu_nnz = int(best_ilu.nnz)
                    ilu_meta = {
                        "ilu_k_used": int(ilu_k_used),
                        "ilu_drop_tol_used": float(best_ilu.drop_tol),
                        "ilu_fill_used": int(best_ilu.fill_factor),
                        "ilu_diag_shift": float(best_ilu.diag_shift),
                        "ilu_stability_err": float(best_ilu.stability_err),
                        "ilu_op_err": float(best_op_err),
                        "ilu_attempt": int(best_ilu.attempt),
                    }
                    apply_pre = best_ilu.solve
                    precond_mode = "near_ilu"
                except Exception as exc:
                    # Honest fallback to Block-SGS if ILU hits an unrecoverable pivot
                    apply_pre = lambda v: op.apply_precond(v, mode="sgs")  # noqa: E731
                    precond_mode = "sgs_fallback"
                    ilu_meta = {"ilu_fallback_reason": str(exc)}
            elif precond_req == "none":
                apply_pre = None
            else:
                apply_pre = lambda v: op.apply_precond(v, mode=precond_req)  # noqa: E731
            t_precond = time.perf_counter() - t_pre0

            want_mp = bool(options.extra.get("multiport_basis"))
            mp_diag: dict[str, object] = {}
            per_rhs: list[dict] = []

            def _solve_rhs(rhs_vec: np.ndarray, col_label: str) -> np.ndarray:
                nonlocal apply_pre, ilu_nnz, ilu_k_used, precond_mode, t_precond
                res = gmres(
                    op.matvec,
                    rhs_vec,
                    m=m_cycle,
                    max_restarts=max_restarts,
                    rtol=gmres_rtol,
                    apply_precond=apply_pre,
                )
                total_iters = res.iterations
                total_restarts = res.restarts
                # If GMRES stalled on a default near-ILU budget, escalate k_keep / fill
                # once and warm-start from res.x before refusing.
                if (
                    not res.converged
                    and options.max_iterations is None
                    and not ilu_pinned
                    and precond_req in ("ilu", "auto")
                    and ilu_k_used < min(m, 160)
                ):
                    k_esc = min(m, max(ilu_k_used * 2, 160))
                    dt_esc = min(ilu_drop_tol, 3.0e-3)
                    ff_esc = max(ilu_fill, 16)
                    t_e0 = time.perf_counter()
                    try:
                        esc_ilu, esc_err = _try_build_ilu(k_esc, dt_esc, ff_esc)
                        t_precond += time.perf_counter() - t_e0
                        apply_pre = esc_ilu.solve
                        ilu_nnz = int(esc_ilu.nnz)
                        ilu_k_used = int(k_esc)
                        precond_mode = "near_ilu"
                        ilu_meta.update(
                            {
                                "ilu_k_used": int(k_esc),
                                "ilu_drop_tol_used": float(esc_ilu.drop_tol),
                                "ilu_fill_used": int(esc_ilu.fill_factor),
                                "ilu_diag_shift": float(esc_ilu.diag_shift),
                                "ilu_stability_err": float(esc_ilu.stability_err),
                                "ilu_op_err": float(esc_err),
                                "ilu_attempt": int(esc_ilu.attempt),
                                "ilu_escalated_on_stall": True,
                            }
                        )
                        x_warm = (
                            res.x
                            if np.all(np.isfinite(res.x.view(np.float64)))
                            else None
                        )
                        res = gmres(
                            op.matvec,
                            rhs_vec,
                            m=m_cycle,
                            max_restarts=max_restarts,
                            rtol=gmres_rtol,
                            apply_precond=apply_pre,
                            x0=x_warm,
                        )
                        total_iters += res.iterations
                        total_restarts += res.restarts
                    except Exception:
                        t_precond += time.perf_counter() - t_e0
                if not res.converged:
                    raise ModelGuardError(
                        f"hmat (RWG 3D) GMRES stalled on {col_label} at relative "
                        f"residual {res.residual_rel:.3e} ({m_cycle} x {max_restarts + 1} "
                        f"cycles, precond={precond_mode}, k={ilu_k_used}) — refusing; "
                        "increase max_iterations, tighten tol/eta, or use dense 'rwg_surface'"
                    )
                if not np.all(np.isfinite(res.x.view(np.float64))):
                    raise ModelGuardError(
                        f"hmat (RWG 3D) produced non-finite edge currents on {col_label}"
                    )
                # Explicit post-solve residual verification on the operator
                nb = float(np.linalg.norm(rhs_vec))
                true_res = (
                    float(np.linalg.norm(op.matvec(res.x) - rhs_vec)) / nb
                    if nb > 0.0
                    else 0.0
                )
                if not (math.isfinite(true_res) and true_res <= res_gate):
                    raise ModelGuardError(
                        f"hmat (RWG 3D) residual {true_res:.3e} exceeds gate "
                        f"{res_gate:.1e} on {col_label} — refusing"
                    )
                per_rhs.append(
                    {
                        "label": col_label,
                        "iterations": total_iters,
                        "restarts": total_restarts,
                        "residual_rel": true_res,
                    }
                )
                return res.x

            t0 = time.perf_counter()
            if want_mp:
                ports = extract_surface_ports(verts, tris, edges, feeds, meta=surf_meta)
                b_mat, w_nom = surface_port_basis_matrix(m, ports)
                cols_sol = [
                    _solve_rhs(
                        np.ascontiguousarray(b_mat[:, pj], dtype=np.complex128),
                        f"port {pj + 1}",
                    )
                    for pj in range(b_mat.shape[1])
                ]
                i_unit = np.ascontiguousarray(np.column_stack(cols_sol), dtype=np.complex128)
                y_port = b_mat.T @ i_unit
                i_edge = np.ascontiguousarray(i_unit @ w_nom)
                rhs = np.ascontiguousarray(b_mat @ w_nom)
                mp_diag = {
                    "y_port": y_port.tolist(),
                    "unit_currents_per_source": i_unit,
                    "port_nominal_weights": [complex(v) for v in w_nom],
                    "surface_mesh": (verts, tris, edges),
                }
            else:
                rhs = np.zeros(m, dtype=np.complex128)
                for e_idx, v_eff in feeds:
                    rhs[e_idx] += edges[e_idx].length * complex(v_eff)
                i_edge = np.ascontiguousarray(_solve_rhs(rhs, "nominal excitation"))
            t_solve = time.perf_counter() - t0

            residual = max((r["residual_rel"] for r in per_rhs), default=0.0)
            zin, p_acc, zin_per_source, feed_segments = rwg_port_impedance(
                edges, feeds, i_edge, rhs, meta=surf_meta
            )
            stats = op.stats()
            stats["rank_saturated"] = stats["stop_by_max_rank"] > 0
            warnings: list[str] = []
            if stats["rank_saturated"]:
                warnings.append(
                    f"hmat (RWG 3D) rank saturated at max_rank = {max_rank} on "
                    f"{stats['stop_by_max_rank']} far leaf block(s) — consider "
                    "raising max_rank or eta for higher accuracy"
                )
            diagnostics: dict = {
                "formulation": FORMULATION_RWG_ID,
                "is_surface": True,
                "surface_template": spec.template,
                "n_segments": m,
                "n_triangles": int(len(tris)),
                "n_edges": m,
                "n_wires": 0,
                "n_sources": len(zin_per_source),
                "n_loads": 0,
                "p_acc_w": p_acc,
                "wire_conductivity_s_per_m": doc.setup.wire_conductivity_s_per_m,
                "solve_residual_rel": residual,
                "zin_per_source": zin_per_source,
                "feed_segments": feed_segments,
                "wavelength_m": float(C0 / freq_hz),
                "warnings": warnings,
                "timings_s": {
                    "discretize": t_discretize,
                    "hmat_build": t_build,
                    "precond": t_precond,
                    "solve": t_solve,
                },
                "solver_extra": {
                    "algorithm": f"rwg_3d multilevel hmat + gmres({m_cycle}) + {precond_mode}",
                    "block_size": block_size,
                    "eta": eta,
                    "tol": tol,
                    "max_rank": max_rank,
                    "precond": precond_mode,
                    "ilu_nnz": ilu_nnz,
                    **ilu_meta,
                    "gmres_rtol": gmres_rtol,
                    "residual_gate": res_gate,
                    "approx_stats": stats,
                    "per_rhs": per_rhs,
                    "approx_matvecs": op.matvecs,
                },
                **mp_diag,
            }
        finally:
            op.close()

        return Solution(
            currents=np.ascontiguousarray(i_edge),
            zin=zin,
            diagnostics=diagnostics,
            provenance=Provenance(
                solver="efie_rwg_3d",
                precision="fp64-hmat",
                backend=self.name,
                model_hash=f"sha256:{document_model_hash(doc)}",
                emfieldbench_version=__version__,
                formulation=FORMULATION_RWG_ID,
            ),
            currents_total=None,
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
                emfieldbench_version=__version__,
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
                emfieldbench_version=__version__,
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
