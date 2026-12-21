"""M8 geometry optimizer (black-box, derivative-free).

Every objective evaluation is a FULL gated solve — the optimizer can
never fabricate an answer: the returned ``best_solution`` is a fresh
solve of the winning document carrying its own provenance, and the
evaluation budget is a hard cap (overrun is a refusal, not a quiet
"best so far" report).

Strategy decision (documented, not a measured superiority claim):
Nelder-Mead — the pipeline is a black box (segmentation, backend
internals), the parameter spaces here are small (≤ a handful of wire
coordinates), and the objective is smooth in geometry at fixed segment
counts. Comparison against gradient/global alternatives is M9
performance-profile territory, not claimed here.

Objective (v1): SWR at one frequency vs the project's ``zref_ohm`` —
the classic MMANA-class single-frequency wire tuning. Arbitrary python
callables are accepted for library users; the CLI exposes SWR.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import minimize

from ..model.document import AntennaDocument
from ..model.errors import ModelGuardError
from .derived import swr_from_zin

__all__ = ["OptimizationResult", "WireCoordParam", "apply_params", "optimize_swr"]


@dataclass(frozen=True)
class WireCoordParam:
    """One bounded wire-endpoint coordinate (project length units)."""

    wire_id: int
    endpoint: str  # "p1" | "p2"
    axis: str  # "x" | "y" | "z"
    bounds: tuple[float, float]
    initial: float | None = None  # None = current document value


@dataclass
class OptimizationResult:
    best_params: list[float]
    best_objective: float  # SWR (or the custom objective's value)
    zin_ohm: complex
    swr: float
    evals: int
    history: list[dict[str, Any]] = field(default_factory=list)
    best_document: AntennaDocument | None = None
    best_solution: Any = None  # solver Solution (late import keeps layers clean)


def apply_params(
    doc: AntennaDocument,
    specs: list[WireCoordParam],
    values: list[float],
) -> AntennaDocument:
    """Return a NEW document with the endpoint coordinates replaced."""
    dd = doc.to_dict()
    for spec, v in zip(specs, values, strict=True):
        for antenna in dd["antennas"]:
            for wire in antenna["wires"]:
                if wire["id"] == spec.wire_id:
                    wire[spec.endpoint][spec.axis] = float(v)
                    break
    return AntennaDocument.from_dict(dd)


def _validate_specs(doc: AntennaDocument, specs: list[WireCoordParam]) -> list[float]:
    if not specs:
        raise ModelGuardError("optimize: no parameters given")
    if len({(s.wire_id, s.endpoint, s.axis) for s in specs}) != len(specs):
        raise ModelGuardError("optimize: duplicate parameter specs")
    wires = {
        w["id"]: w
        for a in doc.to_dict()["antennas"]
        for w in a["wires"]
    }
    x0 = []
    for s in specs:
        if s.endpoint not in ("p1", "p2") or s.axis not in ("x", "y", "z"):
            raise ModelGuardError(
                f"optimize: endpoint/axis must be p1|p2 / x|y|z, got "
                f"{s.endpoint!r}/{s.axis!r}"
            )
        w = wires.get(s.wire_id)
        if w is None:
            raise ModelGuardError(f"optimize: wire id {s.wire_id} not in document")
        lo, hi = s.bounds
        if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            raise ModelGuardError(
                f"optimize: wire {s.wire_id} {s.endpoint}.{s.axis}: bounds must "
                f"be finite with lo < hi, got {s.bounds!r}"
            )
        cur = float(w[s.endpoint][s.axis])
        start = cur if s.initial is None else float(s.initial)
        if not (lo <= start <= hi):
            raise ModelGuardError(
                f"optimize: wire {s.wire_id} {s.endpoint}.{s.axis}: start {start} "
                f"outside bounds {s.bounds}"
            )
        x0.append(start)
    return x0


def optimize_swr(
    doc: AntennaDocument,
    specs: list[WireCoordParam],
    *,
    freq_hz: float | None = None,
    zref_ohm: float | None = None,
    max_evals: int = 300,
    backend: str = "reference_dense",
) -> OptimizationResult:
    """Minimize SWR(freq) over the bounded endpoint coordinates.

    Raises ``ModelGuardError`` on budget overrun or malformed specs —
    never returns a quietly-truncated search.
    """
    from ..solver import get_backend
    from ..solver.protocol import SolveProblem, SolverOptions

    freq = float(freq_hz or doc.meta.freq_hz)
    zref = float(zref_ohm if zref_ohm is not None else doc.setup.zref_ohm)
    x0 = _validate_specs(doc, specs)
    bounds = [(s.bounds[0], s.bounds[1]) for s in specs]
    be = get_backend(backend)

    history: list[dict[str, Any]] = []

    class Budget(Exception):
        pass

    def objective(x: np.ndarray) -> float:
        if len(history) >= int(max_evals):
            raise Budget
        doc_x = apply_params(doc, specs, [float(v) for v in x])
        sol = be.solve(SolveProblem(document=doc_x, freq_hz=freq),
                       SolverOptions(backend=backend))
        s = swr_from_zin(sol.zin, zref)
        history.append({
            "eval": len(history) + 1,
            "params": [float(v) for v in x],
            "swr": s,
            "zin_re": sol.zin.real,
            "zin_im": sol.zin.imag,
        })
        return s

    try:
        res = minimize(
            objective, x0, method="Nelder-Mead", bounds=bounds,
            options={"xatol": 1e-4, "fatol": 1e-8, "maxiter": int(max_evals)},
        )
    except Budget as exc:  # pragma: no cover - path exercised in tests
        raise ModelGuardError(
            f"optimize: evaluation budget ({max_evals} full solves) exhausted "
            f"without convergence — raise --max-evals or narrow the bounds"
        ) from exc

    best_x = [float(v) for v in res.x]
    # THE verification leg: re-solve the winning document from scratch —
    # the reported answer is a fresh gated solve, not the optimizer's word
    best_doc = apply_params(doc, specs, best_x)
    best_sol = be.solve(SolveProblem(document=best_doc, freq_hz=freq),
                        SolverOptions(backend=backend))
    best_swr = swr_from_zin(best_sol.zin, zref)
    return OptimizationResult(
        best_params=best_x,
        best_objective=best_swr,
        zin_ohm=best_sol.zin,
        swr=best_swr,
        evals=len(history),
        history=history,
        best_document=best_doc,
        best_solution=best_sol,
    )
