"""Full-Wave 3D Surface RWG MoM solver backend (``AFB-EFIE-RWG-3D-1.0``).

Implements the canonical :class:`~emfieldbench.solver.protocol.SolverBackend`
contract by extruding EMFieldBench wire models into finite-radius 3D polygonal
cylindrical tubes and solving the full 3D Rao–Wilton–Glisson surface EFIE with
exact Wilton ``1/R`` triangle potential extraction.
"""
from __future__ import annotations

import math
import time

import numpy as np

from ... import __version__
from ...constants import C0
from ...discretization.segment import discretize_document
from ...formulation.rwg import (
    DEFAULT_MAX_RWG_EDGES,
    FORMULATION_RWG_ID,
    assemble_rwg_impedance,
    estimate_rwg_dense_ram_gb,
    extract_surface_ports,
    extrude_wire_model_to_rwg,
    get_max_surface_rwg_edges,
    rwg_port_impedance,
    surface_port_basis_matrix,
)
from ...formulation.rwg_meshes import build_surface_mesh_from_spec
from ...model.errors import ModelGuardError
from ...model.hashing import document_model_hash
from ..protocol import Provenance, Solution, SolveProblem, SolverOptions
from ..reference_dense.backend import RESIDUAL_GATE

_SUPPORTED_OUTPUTS = frozenset(("zin", "currents"))


class RwgSurfaceBackend:
    """Dense CPU FP64 Full-Wave 3D Surface RWG MoM solver."""

    name = "rwg_surface"

    def solve(self, problem: SolveProblem, options: SolverOptions) -> Solution:
        self._preflight(problem, options)

        doc = problem.document
        if doc.has_surface and not any(a.wires for a in doc.antennas):
            return self._solve_native_surface(problem, options)

        t0 = time.perf_counter()
        model = discretize_document(doc, problem.freq_hz)
        t_discretize = time.perf_counter() - t0

        if (
            model.ground_mode == "real"
            and model.ground_impedance_mode == "sommerfeld"
        ):
            raise NotImplementedError(
                "rwg_surface: Sommerfeld real-ground impedance is not yet "
                "supported for 3D triangle meshes — use 'galerkin_pws' or "
                "switch ground_impedance_mode to 'pec'"
            )

        t0 = time.perf_counter()
        verts, tris, edges, seg_groups, feed_groups = extrude_wire_model_to_rwg(
            model, max_edges=DEFAULT_MAX_RWG_EDGES
        )
        m = len(edges)
        z_mat, z_sym = assemble_rwg_impedance(
            verts,
            tris,
            edges,
            model.freq_hz,
            ground_mode=model.ground_mode,
            sigma_s_per_m=model.wire_conductivity_s_per_m,
        )
        t_assemble = time.perf_counter() - t0

        # Build (N, M) segment axial-current extraction matrix A_seg
        n = model.n_segments
        a_seg = np.zeros((n, m), dtype=np.float64)
        for s_idx, grp in enumerate(seg_groups):
            for e_idx, w_sgn in grp:
                a_seg[s_idx, e_idx] += w_sgn * edges[e_idx].length

        # Energy-conserving lumped loads: Z += Z_load * w w^T on axial current
        t0 = time.perf_counter()
        for load in model.loads:
            w = a_seg[load.segment]
            if np.any(w):
                z_mat = z_mat + load.impedance * np.outer(w, w)
        t_loads = time.perf_counter() - t0

        # Multi-source RHS across feed cross-section rings
        rhs = np.zeros((m, len(model.feeds)), dtype=np.complex128)
        for si, (feed, grp) in enumerate(zip(model.feeds, feed_groups, strict=True)):
            for e_idx, w_sgn in grp:
                rhs[e_idx, si] += feed.voltage * w_sgn * edges[e_idx].length

        t0 = time.perf_counter()
        try:
            i_edge = np.linalg.solve(z_mat, rhs)
        except np.linalg.LinAlgError as exc:
            raise ModelGuardError(
                f"rwg_surface matrix is singular or ill-conditioned ({exc})"
            ) from exc
        t_solve = time.perf_counter() - t0

        if not np.all(np.isfinite(i_edge.view(np.float64))):
            raise ModelGuardError("rwg_surface produced non-finite edge currents")

        scale = float(np.max(np.abs(rhs)))
        residual = (
            float(np.max(np.abs(z_mat @ i_edge - rhs))) / scale
            if scale > 0.0
            else 0.0
        )
        if not (residual <= RESIDUAL_GATE):
            raise ModelGuardError(
                f"rwg_surface residual {residual:.3e} exceeds {RESIDUAL_GATE:.1e}"
            )

        currents = a_seg @ i_edge
        zin_per_source: list[complex] = []
        for si, (feed, grp) in enumerate(zip(model.feeds, feed_groups, strict=True)):
            # Port current weighted consistently with excitation weights
            i_port = sum(
                w_sgn * edges[e_idx].length * complex(i_edge[e_idx, si])
                for e_idx, w_sgn in grp
            )
            if i_port == 0.0:
                raise ModelGuardError(
                    f"source {si} 3D surface feed current is identically zero"
                )
            z_s = complex(feed.voltage / i_port)
            if not (math.isfinite(z_s.real) and math.isfinite(z_s.imag)):
                raise ModelGuardError(
                    f"source {si} produced non-finite Zin ({z_s!r})"
                )
            zin_per_source.append(z_s)
        zin = zin_per_source[0]

        cur_total = (
            np.ascontiguousarray(np.sum(currents, axis=1))
            if currents.shape[1] > 1
            else None
        )
        return Solution(
            currents=np.ascontiguousarray(currents[:, 0]),
            zin=zin,
            diagnostics={
                "formulation": FORMULATION_RWG_ID,
                "n_segments": n,
                "n_triangles": int(len(tris)),
                "n_edges": m,
                "n_wires": len(model.wires),
                "n_sources": len(model.feeds),
                "n_loads": len(model.loads),
                "wire_conductivity_s_per_m": model.wire_conductivity_s_per_m,
                "z_symmetry_rel": z_sym,
                "solve_residual_rel": residual,
                "zin_per_source": zin_per_source,
                **(
                    {
                        "y_port": [
                            [
                                sum(
                                    w_sgn * edges[e_idx].length * complex(i_edge[e_idx, sj])
                                    for e_idx, w_sgn in grp_i
                                )
                                / complex(model.feeds[sj].voltage)
                                for sj in range(len(model.feeds))
                            ]
                            for grp_i in feed_groups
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
            },
            provenance=Provenance(
                solver="efie_rwg_3d",
                precision="fp64",
                backend=self.name,
                model_hash=f"sha256:{document_model_hash(doc)}",
                emfieldbench_version=__version__,
                formulation=FORMULATION_RWG_ID,
            ),
            currents_total=cur_total,
        )

    def _solve_native_surface(
        self, problem: SolveProblem, options: SolverOptions
    ) -> Solution:
        """Solve a native solid 3D metallic surface model via RWG EFIE."""
        doc = problem.document
        freq_hz = float(problem.freq_hz)
        if not math.isfinite(freq_hz) or freq_hz <= 0.0:
            raise ModelGuardError(
                f"frequency must be finite and > 0, got {problem.freq_hz!r}"
            )
        spec = doc.primary_surface
        if spec is None:  # pragma: no cover
            raise ModelGuardError("surface solve called without a SurfaceSpec")

        # Delegate dielectric / planar-substrate surfaces to AFB-15 full-wave dielectric engines
        # while preserving true backend & formulation provenance.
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
                "rwg_surface: Sommerfeld real-ground impedance is not yet "
                "supported for 3D triangle meshes — switch "
                "ground_impedance_mode to 'pec' or use Free / Perfect ground"
            )
        if doc.ground.add_height_m != 0.0:
            raise NotImplementedError(
                "rwg_surface: ground.add_height_m != 0 is not supported — "
                "set physical altitude via geometry offset_m[2]"
            )
        if doc.ground.virtual_ground:
            raise NotImplementedError(
                "rwg_surface: virtual_ground is not supported"
            )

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
            raise ModelGuardError("rwg_surface: surface mesh has 0 interior RWG edges")
        max_edges = get_max_surface_rwg_edges()
        if m > max_edges:
            ram_gb, peak_gb = estimate_rwg_dense_ram_gb(m)
            raise ModelGuardError(
                f"rwg_surface: surface mesh has {m} RWG edges (exceeds dense cap "
                f"{max_edges}; dense FP64 matrix would require ~{ram_gb:.2f} GB "
                f"[~{peak_gb:.2f} GB peak] — reduce array size/mesh_subdiv or "
                f"raise Max 3D Surface RWG Edges in Settings)"
            )
        if not feeds:
            raise ModelGuardError("rwg_surface: surface mesh has no feed edge")

        if gmode in ("perfect", "real"):
            z_min = float(verts[:, 2].min())
            if z_min < -1.0e-6:
                raise ModelGuardError(
                    "rwg_surface: solid 3D surface extends below the z = 0 ground "
                    "plane — raise antenna altitude or switch ground to Free space"
                )
            tri_z = verts[tris, 2]
            if bool(np.any(np.max(np.abs(tri_z), axis=1) < 1.0e-6)):
                raise ModelGuardError(
                    "rwg_surface: solid 3D surface triangles lie directly on the "
                    "z = 0 ground plane — raise antenna altitude above z = 0 or "
                    "switch ground to Free space"
                )

        t0 = time.perf_counter()
        z_mat, z_sym = assemble_rwg_impedance(
            verts,
            tris,
            edges,
            freq_hz,
            ground_mode=gmode,
            sigma_s_per_m=doc.setup.wire_conductivity_s_per_m,
        )
        t_assemble = time.perf_counter() - t0

        want_mp = bool(options.extra.get("multiport_basis"))
        mp_diag: dict[str, object] = {}
        if want_mp:
            ports = extract_surface_ports(verts, tris, edges, feeds, meta=surf_meta)
            b_mat, w_nom = surface_port_basis_matrix(m, ports)
            rhs_solve = np.ascontiguousarray(b_mat, dtype=np.complex128)
            t0 = time.perf_counter()
            try:
                i_unit = np.ascontiguousarray(np.linalg.solve(z_mat, rhs_solve))
            except np.linalg.LinAlgError as exc:
                raise ModelGuardError(
                    f"rwg_surface matrix is singular or ill-conditioned ({exc})"
                ) from exc
            t_solve = time.perf_counter() - t0
            if not (np.isfinite(i_unit.real).all() and np.isfinite(i_unit.imag).all()):
                raise ModelGuardError("rwg_surface produced non-finite edge currents")
            scale = float(np.max(np.abs(rhs_solve)))
            residual = (
                float(np.max(np.abs(z_mat @ i_unit - rhs_solve))) / scale
                if scale > 0.0
                else 0.0
            )
            if not (residual <= RESIDUAL_GATE):
                raise ModelGuardError(
                    f"rwg_surface residual {residual:.3e} exceeds {RESIDUAL_GATE:.1e}"
                )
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

            t0 = time.perf_counter()
            try:
                i_edge = np.linalg.solve(z_mat, rhs)
            except np.linalg.LinAlgError as exc:
                raise ModelGuardError(
                    f"rwg_surface matrix is singular or ill-conditioned ({exc})"
                ) from exc
            t_solve = time.perf_counter() - t0

            if not np.all(np.isfinite(i_edge.view(np.float64))):
                raise ModelGuardError("rwg_surface produced non-finite edge currents")

            scale = float(np.max(np.abs(rhs)))
            residual = (
                float(np.max(np.abs(z_mat @ i_edge - rhs))) / scale
                if scale > 0.0
                else 0.0
            )
            if not (residual <= RESIDUAL_GATE):
                raise ModelGuardError(
                    f"rwg_surface residual {residual:.3e} exceeds {RESIDUAL_GATE:.1e}"
                )

        zin, p_acc, zin_per_source, feed_segments = rwg_port_impedance(
            edges, feeds, i_edge, rhs, meta=surf_meta
        )

        return Solution(
            currents=np.ascontiguousarray(i_edge),
            zin=zin,
            diagnostics={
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
                "z_symmetry_rel": z_sym,
                "solve_residual_rel": residual,
                "zin_per_source": zin_per_source,
                "feed_segments": feed_segments,
                "wavelength_m": float(C0 / freq_hz),
                "warnings": [],
                "timings_s": {
                    "discretize": t_discretize,
                    "assemble": t_assemble,
                    "loads": 0.0,
                    "solve": t_solve,
                },
                **mp_diag,
            },
            provenance=Provenance(
                solver="efie_rwg_3d",
                precision="fp64",
                backend=self.name,
                model_hash=f"sha256:{document_model_hash(doc)}",
                emfieldbench_version=__version__,
                formulation=FORMULATION_RWG_ID,
            ),
            currents_total=None,
        )

    @staticmethod
    def _preflight(problem: SolveProblem, options: SolverOptions) -> None:
        if options.backend not in ("rwg_surface", "reference_dense"):
            raise NotImplementedError(
                f"rwg_surface backend called with mismatched backend {options.backend!r}"
            )
        if options.precision != "fp64":
            raise NotImplementedError(
                f"precision {options.precision!r} on rwg_surface is refused — "
                "3D Surface RWG MoM is CPU FP64 only"
            )
        unsupported = [o for o in problem.outputs if o not in _SUPPORTED_OUTPUTS]
        if unsupported:
            raise NotImplementedError(
                f"rwg_surface: outputs {unsupported} are computed by the "
                "fields/analysis layer from solved currents"
            )
