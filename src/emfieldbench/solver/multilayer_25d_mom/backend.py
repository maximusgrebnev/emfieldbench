"""Full-Wave 2.5D Multilayer Planar Grounded-Substrate MPIE MoM Backend (AFB-15 Track B).

Solves planar 3D surface antennas printed on top of an arbitrary ``L``-layer
grounded dielectric stackup (infinite PEC ground at ``z = 0``, layers ``1..L``,
air half-space ``z > H``) using ``AFB-MPIE-25D-SUBSTRATE-1.0``.
"""
from __future__ import annotations

import math
import time

import numpy as np

from ... import __version__
from ...constants import C0
from ...formulation.rwg import (
    estimate_rwg_dense_ram_gb,
    extract_surface_ports,
    get_max_surface_rwg_edges,
    rwg_port_impedance,
    surface_port_basis_matrix,
)
from ...formulation.rwg_meshes import build_surface_mesh_from_spec
from ...formulation.substrate_25d import (
    FORMULATION_SUBSTRATE_25D_ID,
    GroundedMultilayerSlab,
    assemble_substrate_25d_impedance,
    strip_finite_ground_for_25d,
)
from ...model.errors import ModelGuardError
from ...model.hashing import document_model_hash
from ..protocol import Provenance, Solution, SolveProblem, SolverOptions

RESIDUAL_GATE = 1.0e-8


class Multilayer25dMomBackend:
    """Full-wave 2.5D multilayer planar grounded-substrate RWG MPIE MoM backend."""

    name = "multilayer_25d_mom"

    def solve(self, problem: SolveProblem, options: SolverOptions) -> Solution:
        if options.precision != "fp64":
            raise NotImplementedError(
                f"multilayer_25d_mom: precision {options.precision!r} is not supported — "
                "2.5D substrate MoM is CPU FP64 only"
            )
        doc = problem.document
        freq_hz = float(problem.freq_hz)
        if not math.isfinite(freq_hz) or freq_hz <= 0.0:
            raise ModelGuardError(
                f"frequency must be finite and > 0, got {problem.freq_hz!r}"
            )
        spec = doc.primary_surface
        if spec is None or any(a.wires for a in doc.antennas):
            raise ModelGuardError(
                "multilayer_25d_mom requires a 3D planar surface model with a "
                "SurfaceSpec.substrate (model='multilayer_25d')"
            )
        sub = spec.substrate
        if sub is None:
            raise ModelGuardError(
                "multilayer_25d_mom requires SurfaceSpec.substrate to be configured"
            )
        if sub.model != "multilayer_25d":
            raise ModelGuardError(
                f"multilayer_25d_mom requires substrate.model == 'multilayer_25d', "
                f"got {sub.model!r}"
            )

        t0 = time.perf_counter()
        prebuilt = options.extra.get("prebuilt_surface_mesh")
        if prebuilt is not None:
            verts, tris, edges, feeds, surf_meta = prebuilt
        else:
            try:
                verts, tris, edges, feeds, surf_meta = build_surface_mesh_from_spec(
                    spec, float(doc.meta.freq_hz)
                )
            except ValueError as exc:
                raise ModelGuardError(str(exc)) from exc

        # Strip explicit z = 0 finite ground plate (infinite PEC ground is in 2.5D Green's fn)
        surf_meta = dict(surf_meta) if isinstance(surf_meta, dict) else {}
        verts, tris, edges, feeds, stripped_gnd = strip_finite_ground_for_25d(
            verts, tris, edges, feeds, meta=surf_meta
        )
        t_discretize = time.perf_counter() - t0

        m = len(edges)
        if m == 0:
            raise ModelGuardError("multilayer_25d_mom: surface mesh has 0 RWG edges")
        max_edges = get_max_surface_rwg_edges()
        if m > max_edges:
            ram_gb, peak_gb = estimate_rwg_dense_ram_gb(m)
            raise ModelGuardError(
                f"multilayer_25d_mom: surface mesh has {m} RWG edges (exceeds dense cap "
                f"{max_edges}; ~{ram_gb:.2f} GB / ~{peak_gb:.2f} GB peak)"
            )
        if not feeds:
            raise ModelGuardError("multilayer_25d_mom: surface mesh has no feed edge")

        # Keep slab thickness consistent with mesh height when single-layer patch_ground is edited
        layers = sub.to_layer_specs()
        slab = GroundedMultilayerSlab(layers=layers, freq_hz=freq_hz)

        t0 = time.perf_counter()
        z_mat, z_sym, tables = assemble_substrate_25d_impedance(
            verts,
            tris,
            edges,
            freq_hz,
            slab,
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
                    f"multilayer_25d_mom matrix is singular or ill-conditioned ({exc})"
                ) from exc
            t_solve = time.perf_counter() - t0
            if not (np.isfinite(i_unit.real).all() and np.isfinite(i_unit.imag).all()):
                raise ModelGuardError("multilayer_25d_mom produced non-finite currents")
            scale = float(np.max(np.abs(rhs_solve)))
            residual = (
                float(np.max(np.abs(z_mat @ i_unit - rhs_solve))) / scale
                if scale > 0.0
                else 0.0
            )
            if residual > RESIDUAL_GATE:
                raise ModelGuardError(
                    f"multilayer_25d_mom residual {residual:.3e} exceeds {RESIDUAL_GATE:.1e}"
                )
            y_port = b_mat.T @ i_unit
            i_edge = np.ascontiguousarray(i_unit @ w_nom)
            rhs = np.ascontiguousarray(b_mat @ w_nom)
            mp_diag = {
                "y_port": y_port.tolist(),
                "unit_currents_per_source": i_unit,
                "port_nominal_weights": [complex(v) for v in w_nom],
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
                    f"multilayer_25d_mom matrix is singular or ill-conditioned ({exc})"
                ) from exc
            t_solve = time.perf_counter() - t0
            if not np.all(np.isfinite(i_edge.view(np.float64))):
                raise ModelGuardError("multilayer_25d_mom produced non-finite currents")
            scale = float(np.max(np.abs(rhs)))
            residual = (
                float(np.max(np.abs(z_mat @ i_edge - rhs))) / scale
                if scale > 0.0
                else 0.0
            )
            if residual > RESIDUAL_GATE:
                raise ModelGuardError(
                    f"multilayer_25d_mom residual {residual:.3e} exceeds {RESIDUAL_GATE:.1e}"
                )

        zin, p_acc, zin_per_source, feed_segments = rwg_port_impedance(
            edges, feeds, i_edge, rhs, meta=surf_meta
        )

        return Solution(
            zin=complex(zin),
            currents=i_edge,
            diagnostics={
                "formulation": FORMULATION_SUBSTRATE_25D_ID,
                "is_surface": True,
                "surface_mode": True,
                "surface_template": spec.template,
                "surface_meta": surf_meta,
                "substrate_25d_mode": True,
                "substrate_material": sub.material,
                "substrate_eps_r": float(slab.top_layer.eps_r),
                "substrate_tan_delta": float(slab.top_layer.tan_delta),
                "substrate_height_m": float(slab.total_height_m),
                "substrate_n_layers": len(slab.layers),
                "substrate_stripped_finite_ground": stripped_gnd,
                "tm0_pole_k_over_k0": (
                    float(tables.tm0_pole / (2.0 * math.pi * freq_hz / C0))
                    if tables.tm0_pole is not None
                    else None
                ),
                "surface_mesh": (verts, tris, edges, feeds),
                "substrate_25d": {
                    "slab": slab,
                    "tm0_pole": tables.tm0_pole,
                    "verts": verts,
                    "tris": tris,
                    "edges": edges,
                },
                "n_segments": int(m),
                "n_triangles": int(len(tris)),
                "n_edges": int(m),
                "n_rwg_edges": int(m),
                "n_wires": 0,
                "n_sources": len(zin_per_source),
                "n_loads": 0,
                "wire_conductivity_s_per_m": doc.setup.wire_conductivity_s_per_m,
                "warnings": [],
                "p_acc_w": float(p_acc),
                "z_symmetry_rel": float(z_sym),
                "solve_residual_rel": float(residual),
                "zin_per_source": zin_per_source,
                "feed_segments": feed_segments,
                "wavelength_m": C0 / freq_hz,
                **mp_diag,
                "timings_s": {
                    "discretize": t_discretize,
                    "assemble": t_assemble,
                    "loads": 0.0,
                    "solve": t_solve,
                },
            },
            provenance=Provenance(
                solver="mpie_25d_substrate",
                precision="fp64",
                backend=self.name,
                model_hash=f"sha256:{document_model_hash(doc)}",
                emfieldbench_version=__version__,
                formulation=FORMULATION_SUBSTRATE_25D_ID,
            ),
            currents_total=i_edge,
        )
