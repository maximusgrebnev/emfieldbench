"""``GpuDenseBackend`` — Strategy B dense FP64 GPU solve (M3).

Same frozen pipeline and invariants as the CPU reference (residual gate,
Z-symmetry check, junction KCL reduction, load diagonal insertion), with
the matrix math on the device via CuPy (cuBLAS/cuSOLVER) and *explicit*
host<->device transfer accounting. Two assembly modes — ``full`` (one
block) and ``tiled`` (row tiles, bounded workspace) — measurable against
each other through ``options.extra``:

    {"assembly": "tiled", "tile_rows": 512}

No CUDA stack on the machine, or a feature outside the M3 envelope
(fp32/tf32/mixed → M4; Sommerfeld ground → CPU) → honest refusal
naming the milestone and the CPU fallback.
"""
from __future__ import annotations

import math
import time

import numpy as np

from ... import __version__
from ...discretization.segment import discretize_document
from ...formulation.efie import FORMULATION_ID
from ...model.errors import ModelGuardError
from ...model.hashing import document_model_hash
from ..protocol import Provenance, Solution, SolveProblem, SolverOptions
from .assembly import TransferAccounting, assemble_impedance_device
from .device import device_report, get_cupy

#: post-solve residual gate — the same frozen gate as the CPU reference
_RESIDUAL_GATE = 1e-6
#: C @ T = 0 assertion tolerance (frozen prototype value)
_CONSTRAINT_ATOL = 1e-12
#: row-tile default (bounded workspace: ~4 * tile_rows * N complex entries)
_DEFAULT_TILE_ROWS = 512
#: outputs the M3 GPU backend can produce
_GPU_OUTPUTS = frozenset(("zin", "currents"))


def _sync_device(xp) -> None:
    """Synchronize the default CUDA stream so wall timings reflect completion."""
    cuda = getattr(xp, "cuda", None)
    stream_cls = getattr(cuda, "Stream", None) if cuda is not None else None
    null_stream = getattr(stream_cls, "null", None) if stream_cls is not None else None
    if null_stream is not None and hasattr(null_stream, "synchronize"):
        null_stream.synchronize()


class GpuDenseBackend:
    """Dense FP64 GPU solver (Strategy B, CuPy)."""

    name = "gpu_dense"

    def solve(self, problem: SolveProblem, options: SolverOptions) -> Solution:
        unsupported = [o for o in problem.outputs if o not in _GPU_OUTPUTS]
        if unsupported:
            raise NotImplementedError(
                f"gpu_dense backend: outputs {unsupported} not delivered yet "
                "(far-field/near-field evaluation is backend-agnostic AFB code — "
                "run it on the reference_dense solution until M4)"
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
                "docs/DEPENDENCIES.md) on an NVIDIA host. The CPU reference "
                "backend ('reference_dense') computes the same frozen "
                "formulation without a GPU; no silent CPU fallback here — "
                "this backend exists to measure the GPU, not to imitate it "
                "(docs/GPU_BASELINE.md)"
            )
        report = device_report(xp)
        if "device_error" in report:
            raise ModelGuardError(
                f"gpu_dense backend: CUDA device unusable ({report['device_error']}) "
                "— refusing to solve; use the reference_dense backend"
            )

        doc = problem.document
        t0 = time.perf_counter()
        model = discretize_document(doc, problem.freq_hz)
        t_discretize = time.perf_counter() - t0

        if model.ground_mode == "real" and model.ground_impedance_mode == "sommerfeld":
            raise NotImplementedError(
                "gpu_dense backend: ground_impedance_mode 'sommerfeld' is CPU-only "
                "at M3 (the surface-integral remainder is scipy quadrature); a GPU "
                "port is a post-M3 experiment (docs/GPU_BASELINE.md §4)"
            )

        n = model.n_segments
        acc = TransferAccounting()

        mode = str(options.extra.get("assembly", "full"))
        if mode not in ("full", "tiled"):
            raise ModelGuardError(
                f"gpu_dense: assembly mode {mode!r} unknown — use 'full' or 'tiled'"
            )
        tile_rows = int(options.extra.get("tile_rows", _DEFAULT_TILE_ROWS))
        block_rows = None if mode == "full" else max(1, tile_rows)
        self._vram_preflight(xp, report, n, mode=mode, tile_rows=block_rows)

        t0 = time.perf_counter()
        z = assemble_impedance_device(
            model, xp, block_rows=block_rows, accounting=acc
        )
        _sync_device(xp)
        t_assemble = time.perf_counter() - t0

        # lumped loads: diagonal insertion on the device (same values, same
        # semantics as the CPU reference — NEC2 GL-class, outside the kernel)
        for load in model.loads:
            z[load.segment, load.segment] += load.impedance

        # reciprocity invariant (same algebraic check as the CPU reference)
        t0 = time.perf_counter()
        z_max = float(xp.max(xp.abs(z)))
        z_symmetry = float(xp.max(xp.abs(z - z.T))) / z_max if z_max > 0.0 else 0.0
        acc.d2h_bytes += 8  # the two reduction scalars come back via float()

        rhs = np.zeros((n, len(model.feeds)), dtype=np.complex128)
        for si, feed in enumerate(model.feeds):
            rhs[feed.segment, si] = feed.voltage

        # junction KCL reduction: constraints stay host-side (small int
        # bookkeeping), the elimination operator transfers once (accounted)
        from ...operators.junction import constraint_t, junction_constraints

        c = junction_constraints(model.los, model.his, model.wire_of)
        junction_rows = int(c.shape[0])
        reduced_dofs = n
        if junction_rows > 0:
            t_mat = constraint_t(c)
            residual_c = float(np.max(np.abs(c @ t_mat)))
            if not (residual_c <= _CONSTRAINT_ATOL):
                raise ModelGuardError(
                    f"junction constraint elimination failed: max|C @ T| = "
                    f"{residual_c:.3e} > {_CONSTRAINT_ATOL:.1e} — internal error, "
                    "refusing to solve"
                )
            acc.h2d_bytes += t_mat.nbytes
            t_dev = xp.asarray(t_mat)
            z_op = t_dev.conj().T @ z @ t_dev
            rhs_op = t_dev.conj().T @ xp.asarray(rhs)
            reduced_dofs = int(t_mat.shape[1])
        else:
            t_dev = None
            z_op, rhs_op = z, xp.asarray(rhs)
        acc.h2d_bytes += rhs.nbytes

        t0 = time.perf_counter()
        try:
            j_sol = xp.linalg.solve(z_op, rhs_op)  # cuSOLVER getrf/getrs
        except Exception as exc:
            raise ModelGuardError(
                f"GPU dense solve failed ({type(exc).__name__}: {exc}) — check "
                "geometry, feeds and the segmentation validity envelope"
            ) from exc
        _sync_device(xp)
        t_solve = time.perf_counter() - t0

        currents = t_dev @ j_sol if t_dev is not None else j_sol
        if not bool(xp.isfinite(currents.view(xp.float64)).all()):
            raise ModelGuardError(
                "GPU solve produced non-finite currents — ill-posed model or "
                "device failure; refusing to report a plausible-looking answer"
            )

        # residual verification ON DEVICE (same gate as the CPU reference)
        scale = float(xp.max(xp.abs(rhs_op)))
        residual = (
            float(xp.max(xp.abs(z_op @ j_sol - rhs_op))) / scale if scale > 0.0 else 0.0
        )
        if not (residual <= _RESIDUAL_GATE):
            raise ModelGuardError(
                f"solve residual {residual:.3e} exceeds {_RESIDUAL_GATE:.1e} — "
                "ill-conditioned system; result refused (not silently reported)"
            )

        currents_host = np.ascontiguousarray(xp.asnumpy(currents))
        currents_np = np.ascontiguousarray(currents_host[:, 0])
        acc.d2h_bytes += currents_host.nbytes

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

        free_after, total = xp.cuda.Device().mem_info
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
            "feed_segments": [f.segment for f in model.feeds],
            "wavelength_m": model.wavelength,
            "warnings": list(model.warnings) + acc.notes,
            "timings_s": {
                "discretize": t_discretize,
                "assemble": t_assemble,
                "solve": t_solve,
            },
            "gpu": {
                **report,
                "assembly_mode": mode,
                "tile_rows": block_rows,
                "transfer_bytes_h2d": acc.h2d_bytes,
                "transfer_bytes_d2h": acc.d2h_bytes,
                "vram_free_bytes_after": int(free_after),
                "z_matrix_bytes": 16 * n * n,
            },
        }

        cur_total = (
            np.ascontiguousarray(np.sum(currents_host, axis=1))
            if currents_host.shape[1] > 1 else None
        )
        return Solution(
            currents=currents_np,
            zin=zin,
            diagnostics=diagnostics,
            provenance=Provenance(
                solver="efie_mom",
                precision="fp64",
                backend=self.name,
                model_hash=f"sha256:{document_model_hash(doc)}",
                antfieldbench_version=__version__,
                formulation=FORMULATION_ID,
            ),
            currents_total=cur_total,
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
