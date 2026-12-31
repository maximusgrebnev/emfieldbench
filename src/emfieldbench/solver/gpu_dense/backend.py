"""``GpuDenseBackend`` — NVIDIA CUDA FP64 dense MoM solver (PWS-3.0 + RWG-3D).

Upgraded to EMFieldBench's primary high-accuracy formulations:
- **Wire models (`AFB-EFIE-PWS-3.0`):** offloads the ``O(N^2)`` far-field
  Piecewise-Sinusoidal (PWS) Galerkin Green's matrix assembly onto NVIDIA CUDA
  in full FP64 (``full`` or ``tiled`` row blocks via ``options.extra``),
  combines exact cylindrical-surface elliptic-integral near-field + distributed
  wire skin-effect loss + ground/Sommerfeld terms, and solves the reduced
  linear system on-device via cuSOLVER FP64 (``xp.linalg.solve``) with
  on-device residual verification (``<= 1e-6``) and explicit H2D/D2H transfer
  accounting.
- **Native 3D solid surfaces (`AFB-EFIE-RWG-3D-1.0`):** offloads the ``O(T^2)``
  far-field RWG Green's matrix onto CUDA FP64 and solves on-device via cuSOLVER.

No CUDA stack on the machine, or a feature outside the FP64 envelope -> honest
refusal naming the CPU fallback (never a silent CPU fallback).
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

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
from .assembly import (
    TransferAccounting,
    assemble_pws_far_z2_device,
    assemble_rwg_far_s0_device,
    assemble_rwg_impedance_device,
)
from .device import device_report, get_cupy
from .kernels import has_cuda_raw_kernel

#: post-solve residual gate — the same frozen gate as the CPU reference
_RESIDUAL_GATE = 1e-6
#: row-tile default (bounded workspace: ~4 * tile_rows * N complex entries)
_DEFAULT_TILE_ROWS = 512
#: outputs the GPU backend can produce
_GPU_OUTPUTS = frozenset(("zin", "currents"))
#: minimum DOF threshold for automatic FP32 LU + FP64 iterative refinement (AFB-13)
_MIXED_IR_MIN_DOFS = 2048
_MIXED_IR_MAX_STEPS = 5
_MIXED_IR_STOP_REL = 1.0e-12
_MIXED_IR_ACCEPT_REL = 1.0e-11


def _get_lu_funcs(xp):
    """Return ``(lu_factor, lu_solve)`` matching array module ``xp`` (CuPy or NumPy)."""
    if getattr(xp, "__name__", "") == "cupy":
        import cupyx.scipy.linalg as cxl  # type: ignore[import-not-found]

        return cxl.lu_factor, cxl.lu_solve
    from scipy.linalg import lu_factor, lu_solve

    return lu_factor, lu_solve


def solve_device_mixed_ir(
    xp,
    z_dev,
    rhs_dev,
    *,
    solve_mode: str = "auto",
    min_dofs: int = _MIXED_IR_MIN_DOFS,
    max_ir_steps: int = _MIXED_IR_MAX_STEPS,
    ir_stop_rel: float = _MIXED_IR_STOP_REL,
    accept_rel: float = _MIXED_IR_ACCEPT_REL,
) -> tuple[Any, dict[str, Any]]:
    """Solve ``z_dev @ x = rhs_dev`` via FP32 LU + FP64 iterative refinement or pure FP64.

    ``xp``-parameterized (runs on NVIDIA cuSOLVER via ``cupyx.scipy.linalg`` on
    CUDA hosts, and is hermetically testable with ``xp=numpy`` on CPU hosts).

    - ``solve_mode == "fp64"`` (or ``"auto"`` when ``M < min_dofs``): direct FP64
      ``xp.linalg.solve``.
    - ``solve_mode == "mixed_ir"`` (or ``"auto"`` when ``M >= min_dofs``): factors
      ``complex64`` copy on device (``cgetrf``) and performs up to ``max_ir_steps``
      FP64 residual refinement steps against the on-device FP64 ``z_dev``,
      automatically falling back to pure FP64 LU if VRAM is tight, if a pivot is
      singular, or if FP64 residual exceeds ``accept_rel`` (``1e-11``).
    """
    m = int(z_dev.shape[0])
    mode = str(solve_mode).strip().lower()
    if mode not in ("auto", "mixed_ir", "fp64"):
        raise ModelGuardError(
            f"gpu_dense: unknown solve_precision {solve_mode!r} — use 'auto', 'mixed_ir', or 'fp64'"
        )

    use_mixed = mode == "mixed_ir" or (mode == "auto" and m >= int(min_dofs))
    if not use_mixed:
        x = xp.linalg.solve(z_dev, rhs_dev)
        return x, {"solve_method": "fp64_direct", "ir_steps": 0}

    # Check free device VRAM on CuPy before allocating the 8*M^2 FP32 factor copy
    if hasattr(xp, "cuda") and hasattr(xp.cuda, "Device"):
        try:
            free_vram, _ = xp.cuda.Device().mem_info
            if int(free_vram) < 12 * m * m:
                x = xp.linalg.solve(z_dev, rhs_dev)
                return x, {"solve_method": "fp64_vram_fallback", "ir_steps": 0}
        except Exception:
            pass

    scale = float(xp.max(xp.abs(rhs_dev))) if rhs_dev.size else 0.0
    if scale == 0.0:
        return xp.zeros_like(rhs_dev, dtype=xp.complex128), {
            "solve_method": "fp32_lu_fp64_ir",
            "ir_steps": 0,
        }

    try:
        lu_factor_fn, lu_solve_fn = _get_lu_funcs(xp)
        z_32 = z_dev.astype(xp.complex64, copy=True)
        lu, piv = lu_factor_fn(z_32, overwrite_a=True, check_finite=False)
        x = lu_solve_fn(
            (lu, piv), rhs_dev.astype(xp.complex64), check_finite=False
        ).astype(xp.complex128)

        steps = 0
        prev_rel = math.inf
        for _ in range(int(max_ir_steps)):
            res = rhs_dev - z_dev @ x
            res_max = float(xp.max(xp.abs(res)))
            rel = res_max / scale
            if not math.isfinite(rel):
                raise RuntimeError("non-finite residual in mixed-precision IR")
            if rel <= float(ir_stop_rel):
                break
            if steps >= 2 and rel > 0.5 * prev_rel:
                break
            prev_rel = rel
            # Scale residual before FP32 cast to prevent subnormal/underflow loss
            res_32 = (res / res_max).astype(xp.complex64)
            dx = (
                lu_solve_fn((lu, piv), res_32, check_finite=False).astype(xp.complex128)
                * res_max
            )
            x = x + dx
            steps += 1

        del lu, piv, z_32
        final_rel = float(xp.max(xp.abs(z_dev @ x - rhs_dev))) / scale
        if (
            _all_finite_complex(xp, x)
            and math.isfinite(final_rel)
            and final_rel <= float(accept_rel)
        ):
            return x, {
                "solve_method": "fp32_lu_fp64_ir",
                "ir_steps": steps,
            }
    except Exception:
        pass

    x = xp.linalg.solve(z_dev, rhs_dev)
    return x, {"solve_method": "fp64_fallback", "ir_steps": 0}


def _sync_device(xp) -> None:
    """Synchronize the default CUDA stream so wall timings reflect completion."""
    cuda = getattr(xp, "cuda", None)
    stream_cls = getattr(cuda, "Stream", None) if cuda is not None else None
    null_stream = getattr(stream_cls, "null", None) if stream_cls is not None else None
    if null_stream is not None and hasattr(null_stream, "synchronize"):
        null_stream.synchronize()


def _to_host(xp, arr) -> np.ndarray:
    if hasattr(xp, "asnumpy"):
        return np.ascontiguousarray(xp.asnumpy(arr))
    return np.ascontiguousarray(np.asarray(arr))


def _all_finite_complex(xp, arr) -> bool:
    """Layout-agnostic finiteness check (safe on Fortran-ordered cuSOLVER output)."""
    return bool(xp.isfinite(arr.real).all()) and bool(xp.isfinite(arr.imag).all())


class GpuDenseBackend:
    """Dense FP64 NVIDIA CUDA MoM solver (wire PWS-3.0 + 3D surface RWG)."""

    name = "gpu_dense"

    def solve(self, problem: SolveProblem, options: SolverOptions) -> Solution:
        unsupported = [o for o in problem.outputs if o not in _GPU_OUTPUTS]
        if unsupported:
            raise NotImplementedError(
                f"gpu_dense backend: outputs {unsupported} not delivered yet "
                "(far-field/near-field evaluation is backend-agnostic AFB code — "
                "run it on the solved currents)"
            )
        if options.precision != "fp64":
            raise NotImplementedError(
                f"gpu_dense backend: precision {options.precision!r} on the GPU "
                "is a 4090-gated experiment (cuBLAS TF32/BF16 accumulation modes, "
                "docs/MIXED_PRECISION.md §4); mixed-precision numerics with FP64 "
                "refinement are delivered on CPU by the 'mixed_dense' backend "
                "(M4, PLAN.md §4 C)"
            )

        xp = get_cupy()
        if xp is None:
            raise NotImplementedError(
                "gpu_dense backend: no CuPy/CUDA stack on this machine — "
                "install the optional '[gpu]' extra ('cupy-cuda12x', see "
                "docs/DEPENDENCIES.md) on an NVIDIA host. The CPU solver "
                "('galerkin_pws') computes the same AFB-EFIE-PWS-3.0 "
                "formulation without a GPU; no silent CPU fallback here "
                "(docs/GPU_BASELINE.md)"
            )
        report = device_report(xp)
        if "device_error" in report:
            raise ModelGuardError(
                f"gpu_dense backend: CUDA device unusable ({report['device_error']}) "
                "— refusing to solve; use the galerkin_pws backend"
            )

        mode = str(options.extra.get("assembly", "full"))
        if mode not in ("full", "tiled"):
            raise ModelGuardError(
                f"gpu_dense: assembly mode {mode!r} unknown — use 'full' or 'tiled'"
            )
        tile_rows = int(options.extra.get("tile_rows", _DEFAULT_TILE_ROWS))
        block_rows = None if mode == "full" else max(1, tile_rows)

        doc = problem.document
        solve_prec = str(options.extra.get("solve_precision", "auto"))
        if doc.has_surface and not any(a.wires for a in doc.antennas):
            return self._solve_native_surface(
                problem,
                xp,
                report,
                mode=mode,
                block_rows=block_rows,
                multiport_basis=bool(options.extra.get("multiport_basis")),
                solve_precision=solve_prec,
                prebuilt_surface_mesh=options.extra.get("prebuilt_surface_mesh"),
            )
        return self._solve_wire_pws(
            problem,
            xp,
            report,
            mode=mode,
            block_rows=block_rows,
            solve_precision=solve_prec,
        )

    def _solve_wire_pws(
        self,
        problem: SolveProblem,
        xp,
        report: dict[str, Any],
        *,
        mode: str,
        block_rows: int | None,
        solve_precision: str = "auto",
    ) -> Solution:
        doc = problem.document
        t0 = time.perf_counter()
        model = discretize_document(doc, problem.freq_hz)
        t_discretize = time.perf_counter() - t0

        n = model.n_segments
        self._vram_preflight(xp, report, n, mode=mode, tile_rows=block_rows)

        acc = TransferAccounting()
        cuda_calls = 0

        def _cuda_far_z2(*args: Any) -> np.ndarray:
            nonlocal cuda_calls
            cuda_calls += 1
            return assemble_pws_far_z2_device(
                *args, xp=xp, block_rows=block_rows, accounting=acc
            )

        t0 = time.perf_counter()
        try:
            z_dof_host, basis_b, seg_avg_a, z_symmetry = assemble_pws_impedance(
                model,
                far_z2_fn=_cuda_far_z2,
            )
        except Exception as exc:
            raise ModelGuardError(
                f"gpu_dense PWS assembly failed ({type(exc).__name__}: {exc})"
            ) from exc
        _sync_device(xp)
        t_assemble = time.perf_counter() - t0

        m = int(basis_b.shape[1])
        if m == 0:
            raise ModelGuardError(
                "gpu_dense: model has 0 continuous basis functions "
                "(e.g. a 1-segment wire with both ends open in free space) — "
                "use seg >= 3 on isolated open-ended wires"
            )

        t0 = time.perf_counter()
        z_host_c = np.ascontiguousarray(z_dof_host, dtype=np.complex128)
        acc.h2d_bytes += z_host_c.nbytes
        z_dev = xp.asarray(z_host_c)
        for load in model.loads:
            w = np.ascontiguousarray(seg_avg_a[load.segment], dtype=np.float64)
            acc.h2d_bytes += w.nbytes
            w_dev = xp.asarray(w)
            z_dev = z_dev + complex(load.impedance) * xp.outer(w_dev, w_dev)
        t_loads = time.perf_counter() - t0

        rhs = np.zeros((m, len(model.feeds)), dtype=np.complex128)
        for si, feed in enumerate(model.feeds):
            w_f = seg_avg_a[feed.segment]
            if not np.any(w_f):
                raise ModelGuardError(
                    f"gpu_dense: source {si} lies on an isolated 1-segment "
                    "open-ended wire with zero interior basis functions — "
                    "increase seg to >= 3"
                )
            rhs[:, si] = feed.voltage * w_f
        acc.h2d_bytes += rhs.nbytes
        rhs_dev = xp.asarray(rhs)

        t0 = time.perf_counter()
        try:
            i_dof_dev, solve_meta = solve_device_mixed_ir(
                xp, z_dev, rhs_dev, solve_mode=solve_precision
            )
        except ModelGuardError:
            raise
        except Exception as exc:
            raise ModelGuardError(
                f"GPU dense solve failed ({type(exc).__name__}: {exc}) — check "
                "geometry, feeds and the segmentation validity envelope"
            ) from exc
        _sync_device(xp)
        t_solve = time.perf_counter() - t0

        if not _all_finite_complex(xp, i_dof_dev):
            raise ModelGuardError(
                "GPU solve produced non-finite basis currents — ill-posed model "
                "or device failure; refusing to report a plausible-looking answer"
            )

        # Residual verification ON DEVICE (same frozen gate as CPU reference)
        scale = float(xp.max(xp.abs(rhs_dev)))
        residual = (
            float(xp.max(xp.abs(z_dev @ i_dof_dev - rhs_dev))) / scale
            if scale > 0.0
            else 0.0
        )
        acc.d2h_bytes += 8
        if not (residual <= _RESIDUAL_GATE):
            raise ModelGuardError(
                f"solve residual {residual:.3e} exceeds {_RESIDUAL_GATE:.1e} — "
                "ill-conditioned system; result refused (not silently reported)"
            )

        i_dof_host = _to_host(xp, i_dof_dev)
        acc.d2h_bytes += i_dof_host.nbytes
        currents_host = np.ascontiguousarray(seg_avg_a @ i_dof_host)
        if not _all_finite_complex(np, currents_host):
            raise ModelGuardError(
                "gpu_dense produced non-finite segment currents — refusing"
            )
        currents_np = np.ascontiguousarray(currents_host[:, 0])

        zin_per_source: list[complex] = []
        for si, feed in enumerate(model.feeds):
            i_feed = complex(currents_host[feed.segment, si])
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

        free_after, _total = xp.cuda.Device().mem_info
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
            "feed_segments": [f.segment for f in model.feeds],
            "wavelength_m": model.wavelength,
            "warnings": list(model.warnings) + acc.notes,
            "timings_s": {
                "discretize": t_discretize,
                "assemble": t_assemble,
                "loads": t_loads,
                "solve": t_solve,
            },
            "gpu": {
                **report,
                "assembly_mode": mode,
                "tile_rows": block_rows,
                "cuda_kernel_calls": cuda_calls,
                "transfer_bytes_h2d": acc.h2d_bytes,
                "transfer_bytes_d2h": acc.d2h_bytes,
                "vram_free_bytes_after": int(free_after),
                "z_matrix_bytes": 16 * m * m,
                **solve_meta,
            },
        }

        if len(model.feeds) > 1:
            diagnostics["y_port"] = [
                [complex(currents_host[fi.segment, sj] / fj.voltage)
                 for sj, fj in enumerate(model.feeds)]
                for fi in model.feeds
            ]
            diagnostics["unit_currents_per_source"] = np.column_stack(
                [currents_host[:, sj] / fj.voltage for sj, fj in enumerate(model.feeds)]
            )

        cur_total = (
            np.ascontiguousarray(np.sum(currents_host, axis=1))
            if currents_host.shape[1] > 1
            else None
        )
        return Solution(
            currents=currents_np,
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
        xp,
        report: dict[str, Any],
        *,
        mode: str,
        block_rows: int | None,
        multiport_basis: bool = False,
        solve_precision: str = "auto",
        prebuilt_surface_mesh: Any = None,
    ) -> Solution:
        """Solve a solid 3D metallic surface model via CUDA RWG FP64 + cuSOLVER."""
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

            sub_opts = SolverOptions(
                backend="pmchwt_rwg",
                precision="fp64",
                extra={"multiport_basis": multiport_basis},
            )
            return PmchwtRwgBackend().solve(problem, sub_opts)
        if spec.substrate is not None and spec.substrate.model == "multilayer_25d":
            from ..multilayer_25d_mom import Multilayer25dMomBackend

            sub_extra: dict[str, Any] = {"multiport_basis": multiport_basis}
            if prebuilt_surface_mesh is not None:
                sub_extra["prebuilt_surface_mesh"] = prebuilt_surface_mesh
            sub_opts = SolverOptions(
                backend="multilayer_25d_mom",
                precision="fp64",
                extra=sub_extra,
            )
            return Multilayer25dMomBackend().solve(problem, sub_opts)

        gmode = doc.ground.mode
        if gmode == "real" and doc.setup.ground_impedance_mode == "sommerfeld":
            raise NotImplementedError(
                "gpu_dense: Sommerfeld real-ground impedance is not yet "
                "supported for 3D triangle meshes — switch "
                "ground_impedance_mode to 'pec' or use Free / Perfect ground"
            )
        if doc.ground.add_height_m != 0.0:
            raise NotImplementedError(
                "gpu_dense: ground.add_height_m != 0 is not supported — "
                "set physical altitude via geometry offset_m[2]"
            )
        if doc.ground.virtual_ground:
            raise NotImplementedError(
                "gpu_dense: virtual_ground is not supported"
            )

        t0 = time.perf_counter()
        if prebuilt_surface_mesh is not None:
            verts, tris, edges, feeds, surf_meta = prebuilt_surface_mesh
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
            raise ModelGuardError("gpu_dense: surface mesh has 0 interior RWG edges")
        max_edges = get_max_surface_rwg_edges()
        if m > max_edges:
            ram_gb, peak_gb = estimate_rwg_dense_ram_gb(m)
            raise ModelGuardError(
                f"gpu_dense: surface mesh has {m} RWG edges (exceeds dense cap "
                f"{max_edges}; dense matrix ~{ram_gb:.2f} GB [~{peak_gb:.2f} GB peak] "
                f"— reduce mesh density or raise Max 3D Surface RWG Edges in Settings)"
            )
        if not feeds:
            raise ModelGuardError("gpu_dense: surface mesh has no feed edge")

        if gmode in ("perfect", "real"):
            z_min = float(verts[:, 2].min())
            if z_min < -1.0e-6:
                raise ModelGuardError(
                    "gpu_dense: solid 3D surface extends below the z = 0 ground "
                    "plane — raise antenna altitude or switch ground to Free space"
                )
            tri_z = verts[tris, 2]
            if bool(np.any(np.max(np.abs(tri_z), axis=1) < 1.0e-6)):
                raise ModelGuardError(
                    "gpu_dense: solid 3D surface triangles lie directly on the "
                    "z = 0 ground plane — raise antenna altitude above z = 0 or "
                    "switch ground to Free space"
                )

        self._vram_preflight(xp, report, m, mode=mode, tile_rows=block_rows)
        acc = TransferAccounting()
        cuda_calls = 0
        rwg_asm_mode = "cuda_far_s0"

        t0 = time.perf_counter()
        if has_cuda_raw_kernel(xp):
            try:
                z_dev, z_sym, cuda_calls = assemble_rwg_impedance_device(
                    verts,
                    tris,
                    edges,
                    freq_hz,
                    xp,
                    ground_mode=gmode,
                    sigma_s_per_m=doc.setup.wire_conductivity_s_per_m,
                    accounting=acc,
                )
                rwg_asm_mode = "cuda_full_gpu_fp64"
            except Exception as exc:
                raise ModelGuardError(
                    f"gpu_dense RWG full-GPU assembly failed ({type(exc).__name__}: {exc})"
                ) from exc
            _sync_device(xp)
            t_assemble = time.perf_counter() - t0
        else:
            def _cuda_far_s0(*args: Any) -> np.ndarray:
                nonlocal cuda_calls
                cuda_calls += 1
                return assemble_rwg_far_s0_device(
                    *args, xp=xp, block_rows=block_rows, accounting=acc
                )

            z_mat, z_sym = assemble_rwg_impedance(
                verts,
                tris,
                edges,
                freq_hz,
                ground_mode=gmode,
                sigma_s_per_m=doc.setup.wire_conductivity_s_per_m,
                far_s0_fn=_cuda_far_s0,
            )
            _sync_device(xp)
            t_assemble = time.perf_counter() - t0
            z_c = np.ascontiguousarray(z_mat, dtype=np.complex128)
            acc.h2d_bytes += z_c.nbytes
            z_dev = xp.asarray(z_c)

        mp_diag: dict[str, Any] = {}
        if multiport_basis:
            ports = extract_surface_ports(verts, tris, edges, feeds, meta=surf_meta)
            b_mat, w_nom = surface_port_basis_matrix(m, ports)
            rhs_host = np.ascontiguousarray(b_mat, dtype=np.complex128)
            acc.h2d_bytes += rhs_host.nbytes
            rhs_dev = xp.asarray(rhs_host)

            t0 = time.perf_counter()
            try:
                i_unit_dev, solve_meta = solve_device_mixed_ir(
                    xp, z_dev, rhs_dev, solve_mode=solve_precision
                )
            except ModelGuardError:
                raise
            except Exception as exc:
                raise ModelGuardError(
                    f"gpu_dense RWG matrix is singular or ill-conditioned ({exc})"
                ) from exc
            _sync_device(xp)
            t_solve = time.perf_counter() - t0

            if not _all_finite_complex(xp, i_unit_dev):
                raise ModelGuardError("gpu_dense produced non-finite edge currents")

            scale = float(xp.max(xp.abs(rhs_dev)))
            residual = (
                float(xp.max(xp.abs(z_dev @ i_unit_dev - rhs_dev))) / scale
                if scale > 0.0
                else 0.0
            )
            acc.d2h_bytes += 8
            if not (residual <= _RESIDUAL_GATE):
                raise ModelGuardError(
                    f"gpu_dense RWG residual {residual:.3e} exceeds {_RESIDUAL_GATE:.1e}"
                )

            i_unit = _to_host(xp, i_unit_dev)
            acc.d2h_bytes += i_unit.nbytes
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
            acc.h2d_bytes += rhs.nbytes
            rhs_dev = xp.asarray(rhs)

            t0 = time.perf_counter()
            try:
                i_edge_dev, solve_meta = solve_device_mixed_ir(
                    xp, z_dev, rhs_dev, solve_mode=solve_precision
                )
            except ModelGuardError:
                raise
            except Exception as exc:
                raise ModelGuardError(
                    f"gpu_dense RWG matrix is singular or ill-conditioned ({exc})"
                ) from exc
            _sync_device(xp)
            t_solve = time.perf_counter() - t0

            if not _all_finite_complex(xp, i_edge_dev):
                raise ModelGuardError("gpu_dense produced non-finite edge currents")

            scale = float(xp.max(xp.abs(rhs_dev)))
            residual = (
                float(xp.max(xp.abs(z_dev @ i_edge_dev - rhs_dev))) / scale
                if scale > 0.0
                else 0.0
            )
            acc.d2h_bytes += 8
            if not (residual <= _RESIDUAL_GATE):
                raise ModelGuardError(
                    f"gpu_dense RWG residual {residual:.3e} exceeds {_RESIDUAL_GATE:.1e}"
                )

            i_edge = _to_host(xp, i_edge_dev)
            acc.d2h_bytes += i_edge.nbytes

        zin, p_acc, zin_per_source, feed_segments = rwg_port_impedance(
            edges, feeds, i_edge, rhs, meta=surf_meta
        )

        free_after, _total = xp.cuda.Device().mem_info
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
                "warnings": list(acc.notes),
                "timings_s": {
                    "discretize": t_discretize,
                    "assemble": t_assemble,
                    "loads": 0.0,
                    "solve": t_solve,
                },
                "gpu": {
                    **report,
                    "assembly_mode": mode,
                    "rwg_assembly_mode": rwg_asm_mode,
                    "tile_rows": block_rows,
                    "cuda_kernel_calls": cuda_calls,
                    "transfer_bytes_h2d": acc.h2d_bytes,
                    "transfer_bytes_d2h": acc.d2h_bytes,
                    "vram_free_bytes_after": int(free_after),
                    "z_matrix_bytes": 16 * m * m,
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

    def _vram_preflight(self, xp, report: dict, n: int, *, mode: str,
                        tile_rows: int | None) -> None:
        """Refuse sizes that cannot fit before touching the device.

        Accounts for Z (16 N^2), the symmetry-check temporaries (32 N^2),
        the cuSOLVER factorization workspace (16 N^2) and the assembly
        temporaries for the REQUESTED mode: tiled row blocks
        (64 · min(n, tile_rows) · N bytes) or full-matrix blocks (64 N^2).
        """
        ws = 64 * min(n, tile_rows) * n if mode == "tiled" else 64 * n * n
        need = 16 * n * n + 32 * n * n + 16 * n * n + ws
        free = report.get("vram_free_bytes_at_entry")
        if free is None:
            raise ModelGuardError(
                "gpu_dense preflight: cannot read device memory — refusing to start"
            )
        if need > free:
            raise ModelGuardError(
                f"dense FP64 GPU preflight: N = {n} segments need at least "
                f"~{need / 1024**3:.1f} GiB device memory, only "
                f"{free / 1024**3:.1f} GiB free — outside this device; "
                "matrix-free/hierarchical strategies are planned (M5/M6)"
            )
