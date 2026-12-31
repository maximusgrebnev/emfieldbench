"""``GpuMetalBackend`` — Apple Silicon Metal / Accelerate dense MoM solver.

Hybrid high-accuracy pipeline for unified-memory Macs:
- **Metal GPU compute shader (FP32):** offloads the ``O(N^2)`` far-field
  Green's function matrix assembly (``pws_far_z2`` for wire models,
  ``rwg_far_s0`` for solid 3D surface meshes).
- **CPU FP64 exact near-field:** overwrites singular self/adjacent pairs using
  the exact cylindrical-surface elliptic-integral PWS kernel or Wilton ``1/R``
  triangle integral.
- **Mixed-precision LU + FP64 iterative refinement (Apple Accelerate AMX):**
  direct FP64 solve for ``M < 128``, or FP32 ``lu_factor``/``lu_solve`` with
  up to 5 FP64 iterative refinement steps for ``M >= 128`` (falling back cleanly
  to full FP64 ``np.linalg.solve`` if needed).

If Metal compilation/dispatch is unavailable on macOS, falls back transparently
to Apple Accelerate CPU assembly + solve while recording ``mode`` in diagnostics.
"""
from __future__ import annotations

import math
import sys
import time
from typing import Any

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from ... import __version__
from ...constants import C0
from ...discretization.segment import discretize_document
from ...formulation.pws import FORMULATION_PWS_ID, assemble_pws_impedance
from ...formulation.rwg import (
    FORMULATION_RWG_ID,
    assemble_rwg_impedance,
    estimate_rwg_dense_ram_gb,
    extract_surface_ports,
    get_max_surface_rwg_edges,
    rwg_port_impedance,
    surface_port_basis_matrix,
)
from ...formulation.rwg_meshes import build_surface_mesh_from_spec
from ...model.errors import ModelGuardError
from ...model.hashing import document_model_hash
from ..protocol import Provenance, Solution, SolveProblem, SolverOptions
from ..reference_dense.backend import (
    DENSE_MEMORY_CAP_BYTES,
    RESIDUAL_GATE,
    VALIDATED_ENVELOPE_SEGMENTS,
)
from .device import metal_status
from .metal_bridge import (
    metal_pws_far_z2,
    metal_rwg_assemble_z,
    metal_rwg_far_s0,
)

_SUPPORTED_OUTPUTS = frozenset(("zin", "currents"))
_MIXED_MIN_DOFS = 512
_MAX_IR_STEPS = 5
_IR_STOP_REL = 1.0e-10


def _solve_accelerate_mixed_ir(
    z_mat: np.ndarray, rhs: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve ``Z x = rhs`` via Apple Accelerate FP64 or FP32 LU + FP64 IR."""
    z_64 = np.ascontiguousarray(z_mat, dtype=np.complex128)
    rhs_64 = np.ascontiguousarray(rhs, dtype=np.complex128)
    m = int(z_64.shape[0])
    scale = float(np.max(np.abs(rhs_64))) if rhs_64.size else 0.0

    if m < _MIXED_MIN_DOFS:
        x = np.linalg.solve(z_64, rhs_64)
        return x, {"solve_method": "fp64_accelerate", "ir_steps": 0}

    try:
        z_32 = np.ascontiguousarray(z_64, dtype=np.complex64)
        lu, piv = lu_factor(z_32, overwrite_a=True, check_finite=False)
        x = np.asarray(
            lu_solve((lu, piv), rhs_64.astype(np.complex64), check_finite=False),
            dtype=np.complex128,
        )
        steps = 0
        for _ in range(_MAX_IR_STEPS):
            res = rhs_64 - z_64 @ x
            rel = float(np.max(np.abs(res))) / scale if scale > 0.0 else 0.0
            if not math.isfinite(rel):
                raise np.linalg.LinAlgError("non-finite residual in mixed IR")
            if rel <= _IR_STOP_REL:
                break
            dx = np.asarray(
                lu_solve((lu, piv), res.astype(np.complex64), check_finite=False),
                dtype=np.complex128,
            )
            x = x + dx
            steps += 1
        final_rel = (
            float(np.max(np.abs(z_64 @ x - rhs_64))) / scale if scale > 0.0 else 0.0
        )
        if (
            np.all(np.isfinite(x.view(np.float64)))
            and math.isfinite(final_rel)
            and final_rel <= RESIDUAL_GATE
        ):
            return x, {
                "solve_method": "fp32_lu_fp64_ir_accelerate",
                "ir_steps": steps,
            }
    except Exception:
        pass

    x = np.linalg.solve(z_64, rhs_64)
    return x, {"solve_method": "fp64_accelerate_fallback", "ir_steps": 0}


class GpuMetalBackend:
    """Dense Apple Silicon Metal / Accelerate MoM solver (wire PWS + 3D RWG)."""

    name = "gpu_metal"

    def solve(self, problem: SolveProblem, options: SolverOptions) -> Solution:
        self._preflight(problem, options)
        doc = problem.document
        st = metal_status()
        if doc.has_surface and not any(a.wires for a in doc.antennas):
            return self._solve_native_surface(problem, st, options=options)
        return self._solve_wire_pws(problem, st)

    def _solve_wire_pws(
        self, problem: SolveProblem, st: dict[str, Any]
    ) -> Solution:
        doc = problem.document
        t0 = time.perf_counter()
        model = discretize_document(doc, problem.freq_hz)
        t_discretize = time.perf_counter() - t0

        n = model.n_segments
        z_bytes = 64 * n * n
        if z_bytes > DENSE_MEMORY_CAP_BYTES:
            raise ModelGuardError(
                f"gpu_metal preflight: N = {n} segments need "
                f"~{z_bytes / 1024**3:.1f} GiB (> {DENSE_MEMORY_CAP_BYTES / 1024**3:.0f} GiB cap)"
            )

        use_metal_gpu = bool(st.get("metal_gpu"))
        metal_calls = 0

        def _far_z2_hook(*args: Any) -> np.ndarray | None:
            nonlocal metal_calls
            res = metal_pws_far_z2(*args)
            if res is not None:
                metal_calls += 1
            return res

        t0 = time.perf_counter()
        try:
            z_dof, basis_b, seg_avg_a, z_symmetry = assemble_pws_impedance(
                model,
                far_z2_fn=_far_z2_hook if use_metal_gpu else None,
            )
        except np.linalg.LinAlgError as exc:
            raise ModelGuardError(str(exc)) from exc
        t_assemble = time.perf_counter() - t0

        m = int(basis_b.shape[1])
        if m == 0:
            raise ModelGuardError(
                "gpu_metal: model has 0 continuous basis functions "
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
                    f"gpu_metal: source {si} lies on an isolated 1-segment "
                    "open-ended wire with zero interior basis functions — "
                    "increase seg to >= 3"
                )
            rhs[:, si] = feed.voltage * w_f

        t0 = time.perf_counter()
        try:
            i_dof, solve_meta = _solve_accelerate_mixed_ir(z_dof, rhs)
        except np.linalg.LinAlgError as exc:
            raise ModelGuardError(
                f"gpu_metal impedance matrix is singular or ill-conditioned ({exc})"
            ) from exc
        t_solve = time.perf_counter() - t0

        if not np.all(np.isfinite(i_dof.view(np.float64))):
            raise ModelGuardError(
                "gpu_metal produced non-finite basis currents — refusing"
            )

        scale = float(np.max(np.abs(rhs)))
        residual = (
            float(np.max(np.abs(z_dof @ i_dof - rhs))) / scale
            if scale > 0.0
            else 0.0
        )
        if not (residual <= RESIDUAL_GATE):
            raise ModelGuardError(
                f"gpu_metal residual {residual:.3e} exceeds {RESIDUAL_GATE:.1e} — "
                "ill-conditioned system; result refused"
            )

        currents = seg_avg_a @ i_dof
        if not np.all(np.isfinite(currents.view(np.float64))):
            raise ModelGuardError(
                "gpu_metal produced non-finite segment currents — refusing"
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

        eff_mode = (
            "metal_gpu" if (use_metal_gpu and metal_calls > 0) else "accelerate_fallback"
        )
        diagnostics: dict[str, Any] = {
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
            **(
                {
                    "y_port": [
                        [complex(currents[fi.segment, sj] / fj.voltage)
                         for sj, fj in enumerate(model.feeds)]
                        for fi in model.feeds
                    ],
                    "unit_currents_per_source": np.column_stack(
                        [currents[:, sj] / fj.voltage for sj, fj in enumerate(model.feeds)]
                    ),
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
            "metal": {
                "mode": eff_mode,
                "device": st.get("device"),
                "unified_memory_bytes": st.get("unified_memory_bytes"),
                "metal_kernel_calls": metal_calls,
                **solve_meta,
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
                solver="efie_pws",
                precision="fp64",
                backend=self.name,
                model_hash=f"sha256:{document_model_hash(doc)}",
                emfieldbench_version=__version__,
                formulation=FORMULATION_PWS_ID,
            ),
            currents_total=cur_total,
        )

    def _solve_native_surface(
        self,
        problem: SolveProblem,
        st: dict[str, Any],
        *,
        options: SolverOptions | None = None,
    ) -> Solution:
        """Solve a solid 3D metallic surface model via Metal RWG + Accelerate."""
        doc = problem.document
        freq_hz = float(problem.freq_hz)
        if not math.isfinite(freq_hz) or freq_hz <= 0.0:
            raise ModelGuardError(
                f"frequency must be finite and > 0, got {problem.freq_hz!r}"
            )
        spec = doc.primary_surface
        if spec is None:  # pragma: no cover
            raise ModelGuardError("surface solve called without a SurfaceSpec")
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
                "gpu_metal: Sommerfeld real-ground impedance is not yet "
                "supported for 3D triangle meshes — switch "
                "ground_impedance_mode to 'pec' or use Free / Perfect ground"
            )
        if doc.ground.add_height_m != 0.0:
            raise NotImplementedError(
                "gpu_metal: ground.add_height_m != 0 is not supported — "
                "set physical altitude via geometry offset_m[2]"
            )
        if doc.ground.virtual_ground:
            raise NotImplementedError(
                "gpu_metal: virtual_ground is not supported"
            )

        t0 = time.perf_counter()
        prebuilt = (
            options.extra.get("prebuilt_surface_mesh")
            if options is not None
            else None
        )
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
            raise ModelGuardError("gpu_metal: surface mesh has 0 interior RWG edges")
        max_edges = get_max_surface_rwg_edges()
        if m > max_edges:
            ram_gb, peak_gb = estimate_rwg_dense_ram_gb(m)
            raise ModelGuardError(
                f"gpu_metal: surface mesh has {m} RWG edges (exceeds dense cap "
                f"{max_edges}; dense matrix ~{ram_gb:.2f} GB [~{peak_gb:.2f} GB peak] "
                f"— reduce mesh density or raise Max 3D Surface RWG Edges in Settings)"
            )
        if not feeds:
            raise ModelGuardError("gpu_metal: surface mesh has no feed edge")

        if gmode in ("perfect", "real"):
            z_min = float(verts[:, 2].min())
            if z_min < -1.0e-6:
                raise ModelGuardError(
                    "gpu_metal: solid 3D surface extends below the z = 0 ground "
                    "plane — raise antenna altitude or switch ground to Free space"
                )
            tri_z = verts[tris, 2]
            if bool(np.any(np.max(np.abs(tri_z), axis=1) < 1.0e-6)):
                raise ModelGuardError(
                    "gpu_metal: solid 3D surface triangles lie directly on the "
                    "z = 0 ground plane — raise antenna altitude above z = 0 or "
                    "switch ground to Free space"
                )

        use_metal_gpu = bool(st.get("metal_gpu"))
        metal_calls = 0
        rwg_asm_mode = "accelerate_fallback"

        def _far_s0_hook(*args: Any) -> np.ndarray | None:
            nonlocal metal_calls
            res = metal_rwg_far_s0(*args)
            if res is not None:
                metal_calls += 1
            return res

        t0 = time.perf_counter()
        full_gpu_res = (
            metal_rwg_assemble_z(
                verts,
                tris,
                edges,
                freq_hz,
                ground_mode=gmode,
                sigma_s_per_m=doc.setup.wire_conductivity_s_per_m,
            )
            if use_metal_gpu
            else None
        )
        if full_gpu_res is not None:
            z_mat, z_sym = full_gpu_res
            metal_calls = 2 if gmode in ("perfect", "real") else 1
            rwg_asm_mode = "metal_full_gpu"
        else:
            z_mat, z_sym = assemble_rwg_impedance(
                verts,
                tris,
                edges,
                freq_hz,
                ground_mode=gmode,
                sigma_s_per_m=doc.setup.wire_conductivity_s_per_m,
                far_s0_fn=_far_s0_hook if use_metal_gpu else None,
            )
            if metal_calls > 0:
                rwg_asm_mode = "metal_far_s0"
        t_assemble = time.perf_counter() - t0

        want_mp = bool(options is not None and options.extra.get("multiport_basis"))
        mp_diag: dict[str, Any] = {}
        if want_mp:
            ports = extract_surface_ports(verts, tris, edges, feeds, meta=surf_meta)
            b_mat, w_nom = surface_port_basis_matrix(m, ports)
            rhs_solve = np.ascontiguousarray(b_mat, dtype=np.complex128)
            t0 = time.perf_counter()
            try:
                i_unit, solve_meta = _solve_accelerate_mixed_ir(z_mat, rhs_solve)
                i_unit = np.ascontiguousarray(i_unit)
            except np.linalg.LinAlgError as exc:
                raise ModelGuardError(
                    f"gpu_metal RWG matrix is singular or ill-conditioned ({exc})"
                ) from exc
            t_solve = time.perf_counter() - t0
            if not (np.isfinite(i_unit.real).all() and np.isfinite(i_unit.imag).all()):
                raise ModelGuardError("gpu_metal produced non-finite edge currents")
            scale = float(np.max(np.abs(rhs_solve)))
            residual = (
                float(np.max(np.abs(z_mat @ i_unit - rhs_solve))) / scale
                if scale > 0.0
                else 0.0
            )
            if not (residual <= RESIDUAL_GATE):
                raise ModelGuardError(
                    f"gpu_metal RWG residual {residual:.3e} exceeds {RESIDUAL_GATE:.1e}"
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
                i_edge, solve_meta = _solve_accelerate_mixed_ir(z_mat, rhs)
            except np.linalg.LinAlgError as exc:
                raise ModelGuardError(
                    f"gpu_metal RWG matrix is singular or ill-conditioned ({exc})"
                ) from exc
            t_solve = time.perf_counter() - t0

            if not np.all(np.isfinite(i_edge.view(np.float64))):
                raise ModelGuardError("gpu_metal produced non-finite edge currents")

            scale = float(np.max(np.abs(rhs)))
            residual = (
                float(np.max(np.abs(z_mat @ i_edge - rhs))) / scale
                if scale > 0.0
                else 0.0
            )
            if not (residual <= RESIDUAL_GATE):
                raise ModelGuardError(
                    f"gpu_metal RWG residual {residual:.3e} exceeds {RESIDUAL_GATE:.1e}"
                )

        zin, p_acc, zin_per_source, feed_segments = rwg_port_impedance(
            edges, feeds, i_edge, rhs, meta=surf_meta
        )

        eff_mode = (
            "metal_gpu" if (use_metal_gpu and metal_calls > 0) else "accelerate_fallback"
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
                "metal": {
                    "mode": eff_mode,
                    "rwg_assembly_mode": rwg_asm_mode,
                    "device": st.get("device"),
                    "unified_memory_bytes": st.get("unified_memory_bytes"),
                    "metal_kernel_calls": metal_calls,
                    **solve_meta,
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
        if sys.platform != "darwin":
            raise NotImplementedError(
                "gpu_metal backend: Metal / Apple Accelerate is only available "
                "on macOS — use 'galerkin_pws' (CPU) or 'gpu_dense' (NVIDIA CUDA)"
            )
        if options.precision not in ("fp64", "mixed"):
            raise NotImplementedError(
                f"precision {options.precision!r} on gpu_metal is refused — "
                "supported precisions are 'fp64' and 'mixed'"
            )
        unsupported = [o for o in problem.outputs if o not in _SUPPORTED_OUTPUTS]
        if unsupported:
            raise NotImplementedError(
                f"gpu_metal: outputs {unsupported} are computed by the "
                "fields/analysis layer from solved currents"
            )
