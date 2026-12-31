"""M7 automatic backend selection (Strategy portfolio policy).

The policy is a MEASUREMENT TABLE, not a guess: every rule cites the
measured envelope it comes from (docs/SOLVER_SELECTION.md collects the
sources: M4 mixed-precision envelope, M5 docs/MATRIX_FREE.md §3 —
including the register-#37 correction that dense LU owns CPU wall time
at all measured N — and M6 docs/HIERARCHICAL.md §4). Headline result of
the bake-off: on this CPU, dense is fastest everywhere it FITS; the
iterative/hierarchical paths exist for the memory regime and the GPU
port. The policy therefore encodes:

    fits in dense memory  -> reference_dense   (measured wall-time king)
    doesn't fit           -> hmat              (measured CPU iterative
                                                winner at N >= 3201)
    sommerfeld ground     -> dense only        (iterative paths refuse
                                                the remainder BY NAME)
    junctions + doesn't fit -> matrix_free     (hmat refuses junctions)
    precision != fp64     -> mixed_dense       (measured M4 envelope;
                                                dense-class only)

Selection is a deterministic pre-decision from model features — there
is NO runtime surprise fallback chain (a wrong choice fails loudly at
the delegate's own guards, and the full decision + feature audit lands
in ``diagnostics['auto_selection']`` so every answer says why it was
computed the way it was).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..discretization.segment import DiscretizedModel, discretize_document
from ..model.errors import ModelGuardError
from ..operators.junction import junction_constraints
from .protocol import Solution, SolveProblem, SolverOptions
from .reference_dense.backend import DENSE_MEMORY_CAP_BYTES, ReferenceDenseBackend

__all__ = ["AutoBackend", "Selection", "decide_backend"]


@dataclass(frozen=True)
class Selection:
    backend: str
    reason: str
    features: dict = field(default_factory=dict)


def decide_backend(
    model: DiscretizedModel,
    precision: str = "fp64",
    *,
    cap_bytes: int | None = None,
    junction_rows: int | None = None,
) -> Selection:
    """Deterministic policy over MEASURED envelopes (module docstring).

    ``cap_bytes`` / ``junction_rows`` are injectable for the policy
    gates; production calls read the public constant and the model.
    """
    cap = DENSE_MEMORY_CAP_BYTES if cap_bytes is None else int(cap_bytes)
    n = model.n_segments
    z_bytes = 16 * n * n
    fits = z_bytes <= cap
    if junction_rows is None:
        junction_rows = int(
            junction_constraints(model.los, model.his, model.wire_of).shape[0]
        )
    sommerfeld = (
        model.ground_mode == "real"
        and model.ground_impedance_mode == "sommerfeld"
    )
    features = {
        "n_segments": n,
        "dense_z_bytes": z_bytes,
        "dense_cap_bytes": cap,
        "fits_dense_memory": fits,
        "junction_rows": junction_rows,
        "ground_mode": model.ground_mode,
        "ground_impedance_mode": model.ground_impedance_mode,
        "precision": precision,
    }

    if precision != "fp64":
        if not fits:
            raise NotImplementedError(
                f"auto: N = {n} exceeds the dense memory cap "
                f"({z_bytes / 1024**2:.0f} MiB for Z > {cap / 1024**2:.0f} MiB) "
                f"and precision {precision!r} is a dense-class strategy "
                "(docs/MIXED_PRECISION.md) — the iterative/hmat paths are "
                "FP64-only (reduced Krylov modes await 4090 measurements, "
                "docs/MIXED_PRECISION.md §4); no backend covers this class"
            )
        return Selection("mixed_dense",
                         f"precision {precision!r} requests the Strategy C "
                         "measured envelope (docs/MIXED_PRECISION.md)",
                         features)

    if sommerfeld:
        return Selection("reference_dense",
                         "sommerfeld ground: the surface-integral remainder is "
                         "a dense global term; matrix_free/hmat refuse it by "
                         "name (docs/MATRIX_FREE.md §2, docs/HIERARCHICAL.md "
                         "§5) — dense is the only supported path",
                         features)

    if not fits:
        if junction_rows > 0:
            return Selection("matrix_free",
                             "dense-class memory cap exceeded on a junction "
                             "deck: hmat refuses junctions (band of the dense "
                             "reduced operator is the only iterative path, "
                             "docs/HIERARCHICAL.md §5)",
                             features)
        return Selection("hmat",
                         "dense-class memory cap exceeded: hmat is the "
                         "measured CPU iterative winner in the out-of-cap "
                         "regime (docs/HIERARCHICAL.md §4: hmat 46.5 s vs "
                         "matrix_free 163.3 s at N=3201; 5.8x-9.3x memory "
                         "reduction vs dense)",
                         features)

    return Selection("reference_dense",
                     "fits dense memory: reference_dense is the measured "
                     "CPU wall-time winner at every size measured (N=801.."
                     "3201, docs/HIERARCHICAL.md §4 + register #37)",
                     features)


class AutoBackend(ReferenceDenseBackend):
    """``--backend auto``: decide from model features, delegate once.

    The delegate's provenance is kept verbatim (the answer was computed
    by the named backend — ``auto`` never claims authorship); the
    decision + feature audit is appended under
    ``diagnostics['auto_selection']``.
    """

    name = "auto"

    def solve(self, problem: SolveProblem, options: SolverOptions) -> Solution:
        if not np.isfinite(problem.freq_hz) or problem.freq_hz <= 0.0:
            raise ModelGuardError(
                f"frequency must be finite and > 0, got {problem.freq_hz!r}"
            )
        if problem.document.has_surface and not any(
            a.wires for a in problem.document.antennas
        ):
            if options.precision != "fp64":
                raise NotImplementedError(
                    f"auto: precision {options.precision!r} is not supported "
                    "on solid 3D surfaces — RWG surface MoM is CPU FP64 only"
                )
            from ..formulation.rwg import get_max_surface_rwg_edges
            from ..formulation.rwg_meshes import build_surface_mesh_from_spec
            from . import get_backend

            surf = problem.document.primary_surface
            extra = dict(options.extra)
            chosen_be = "rwg_surface"
            reason = (
                "solid 3D metallic surface model uses Full-Wave 3D Surface "
                "RWG MoM (AFB-EFIE-RWG-3D-1.0)"
            )
            n_edges_est: int | None = None
            if surf is not None and (
                surf.template == "dielectric_dra"
                or (surf.substrate is not None and surf.substrate.model == "pmchwt_3d")
            ):
                chosen_be = "pmchwt_rwg"
                reason = (
                    "3D homogeneous dielectric body / DRA uses Full-Wave PMCHWT "
                    "RWG MoM (AFB-PMCHWT-RWG-3D-1.0)"
                )
            elif surf is not None and (
                surf.substrate is not None and surf.substrate.model == "multilayer_25d"
            ):
                chosen_be = "multilayer_25d_mom"
                reason = (
                    "planar dielectric substrate stackup uses Full-Wave 2.5D "
                    "Multilayer Grounded-Slab MPIE MoM (AFB-MPIE-25D-SUBSTRATE-1.0)"
                )
            elif surf is not None:
                prebuilt = extra.get("prebuilt_surface_mesh")
                if prebuilt is None:
                    try:
                        prebuilt = build_surface_mesh_from_spec(
                            surf, problem.document.meta.freq_hz
                        )
                        extra["prebuilt_surface_mesh"] = prebuilt
                    except ValueError as exc:
                        raise ModelGuardError(str(exc)) from exc
                n_edges_est = len(prebuilt[2])
                max_dense = get_max_surface_rwg_edges()
                if n_edges_est > max_dense:
                    chosen_be = "hmat"
                    reason = (
                        f"solid 3D surface M = {n_edges_est} edges exceeds dense "
                        f"cap ({max_dense}); routing to compressed multi-level "
                        "3D RWG H-Matrix solver (AFB-13)"
                    )

            delegate = SolverOptions(
                backend=chosen_be,
                precision="fp64",
                rtol=options.rtol,
                max_iterations=options.max_iterations,
                extra=extra,
            )
            sol = get_backend(chosen_be).solve(problem, delegate)
            sol.diagnostics["auto_selection"] = {
                "chosen": chosen_be,
                "reason": reason,
                "features": {
                    "surface_template": surf.template if surf is not None else "",
                    "n_edges": n_edges_est,
                    "ground_mode": problem.document.ground.mode,
                    "precision": options.precision,
                },
            }
            return sol
        model = discretize_document(problem.document, problem.freq_hz)
        sel = decide_backend(model, options.precision)
        extra = dict(options.extra)
        if sel.backend in ("hmat", "matrix_free") and "formulation" not in extra:
            # Keep legacy auto policy formulation-consistent with reference_dense
            extra["formulation"] = "pulse_v1"
        delegate = SolverOptions(
            backend=sel.backend,
            precision=options.precision,
            rtol=options.rtol,
            max_iterations=options.max_iterations,
            extra=extra,
        )
        from . import get_backend

        sol = get_backend(sel.backend).solve(problem, delegate)
        sol.diagnostics["auto_selection"] = {
            "chosen": sel.backend,
            "reason": sel.reason,
            "features": sel.features,
        }
        return sol
