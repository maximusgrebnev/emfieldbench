"""AFB-06 — Tolerance Sensitivity (Tornado) & Monte Carlo Yield.

Headless (stdlib + numpy only). No PySide6 / pyvista / vtk / matplotlib /
``antfieldbench.ui`` imports. Cancellation uses
:class:`~antfieldbench.model.errors.ComputeCancelled` only.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .. import __version__
from ..core.parallel import parallel_map
from ..discretization.segment import discretize_document
from ..fields.farfield import compute_far_field
from ..model.document import AntennaDocument, ProjectFileError
from ..model.errors import ComputeCancelled, ModelGuardError
from ..model.hashing import document_model_hash
from ..solver import get_backend
from ..solver.gpu_dense.device import is_cuda_available
from ..solver.protocol import SolveProblem, SolverOptions
from .derived import swr_from_zin
from .limits import LimitRule, evaluate_limits, parse_limits

__all__ = [
    "TOLERANCE_TARGETS",
    "TOLERANCE_DISTRIBUTIONS",
    "MAX_TRIALS_CAP",
    "MAX_REFUSAL_REASONS",
    "ToleranceParam",
    "SensitivityRow",
    "MonteCarloReport",
    "parse_tolerance_spec",
    "format_tolerance_spec",
    "default_tolerance_params",
    "get_tolerance_nominal",
    "apply_tolerance_deltas",
    "resolve_tolerance_backend",
    "run_sensitivity",
    "run_monte_carlo",
]

TOLERANCE_TARGETS = ("wire_length", "wire_coord", "radius_mm", "height_z", "load_value")
TOLERANCE_DISTRIBUTIONS = ("normal", "uniform")
MAX_TRIALS_CAP = 10000
MAX_REFUSAL_REASONS = 20

_LOAD_PARAMS = {
    "rlc": ("r_ohm", "l_h", "c_f"),
    "trap": ("l_uh", "c_pf", "q"),
    "rjx": ("r_ohm", "x_ohm"),
}
_ALL_LOAD_PARAMS = ("l_h", "c_f", "r_ohm", "l_uh", "c_pf", "q", "x_ohm")
_ENDPOINTS = ("p1", "p2")
_AXES = ("x", "y", "z")


def _finite_or_none(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        obj = obj.item()
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, complex):
        return {"r_ohm": _finite_or_none(obj.real), "x_ohm": _finite_or_none(obj.imag)}
    return obj


def _call_progress(
    progress_cb: Callable | None, done: int, total: int, label: str = "solve"
) -> None:
    if progress_cb is None:
        return
    try:
        progress_cb(100.0 * done / max(1, total), label)
    except TypeError:
        try:
            progress_cb(done / max(1, total))
        except TypeError:
            progress_cb(100.0 * done / max(1, total))


def _check_cancel(cancel_check: Callable | None) -> None:
    if cancel_check is not None and cancel_check():
        raise ComputeCancelled("computation cancelled")


def _guard_surface(doc: AntennaDocument) -> None:
    if getattr(doc, "has_surface", False):
        raise ModelGuardError("wire tolerance/Monte Carlo requires a wire model")


# ---------------------------------------------------------------------------
# ToleranceParam
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToleranceParam:
    target: str
    wire_id: int | None = None
    endpoint: str | None = None
    axis: str | None = None
    load_index: int | None = None
    param: str | None = None
    tol: float = 0.0
    percent: bool = False
    distribution: str = "normal"
    label: str = ""

    def __post_init__(self) -> None:
        if self.target not in TOLERANCE_TARGETS:
            raise ModelGuardError(f"unknown tolerance target: {self.target!r}")
        if self.distribution not in TOLERANCE_DISTRIBUTIONS:
            raise ModelGuardError(f"unknown tolerance distribution: {self.distribution!r}")
        try:
            tol = float(self.tol)
        except (TypeError, ValueError) as exc:
            raise ModelGuardError(
                f"tolerance must be a finite number > 0, got {self.tol!r}"
            ) from exc
        if not math.isfinite(tol) or tol <= 0.0:
            raise ModelGuardError(f"tolerance must be finite and > 0, got {self.tol!r}")
        if self.endpoint is not None and self.endpoint not in _ENDPOINTS:
            raise ModelGuardError(f"invalid endpoint: {self.endpoint!r}")
        if self.axis is not None and self.axis not in _AXES:
            raise ModelGuardError(f"invalid axis: {self.axis!r}")
        if self.target == "wire_length" and self.wire_id is None:
            raise ModelGuardError("wire_length requires wire_id")
        if self.target == "wire_coord" and (
            self.wire_id is None or self.endpoint is None or self.axis is None
        ):
            raise ModelGuardError("wire_coord requires wire_id, endpoint and axis")
        if self.target == "radius_mm" and self.wire_id is None:
            raise ModelGuardError("radius_mm requires wire_id")
        if self.target == "load_value" and (self.load_index is None or self.param is None):
            raise ModelGuardError("load_value requires load_index and param")
        if self.param is not None and self.param not in _ALL_LOAD_PARAMS:
            raise ModelGuardError(f"invalid load param: {self.param!r}")

    def display_label(self) -> str:
        if self.label:
            base = self.label
        elif self.target == "wire_length":
            base = f"wire {self.wire_id} length"
        elif self.target == "wire_coord":
            base = f"wire {self.wire_id} {self.endpoint}.{self.axis}"
        elif self.target == "radius_mm":
            base = f"wire {self.wire_id} radius"
        elif self.target == "height_z":
            base = "height (z)"
        elif self.target == "load_value":
            base = f"load {self.load_index} {self.param}"
        else:
            base = self.target
        if self.percent:
            return f"{base} ±{float(self.tol) * 100.0:g}% ({self.distribution})"
        unit = (
            " mm"
            if self.target == "radius_mm"
            else (" m" if self.target in ("wire_length", "wire_coord", "height_z") else "")
        )
        return f"{base} ±{float(self.tol):g}{unit} ({self.distribution})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "wire_id": self.wire_id,
            "endpoint": self.endpoint,
            "axis": self.axis,
            "load_index": self.load_index,
            "param": self.param,
            "tol": float(self.tol),
            "percent": bool(self.percent),
            "distribution": self.distribution,
            "label": self.label,
        }


# ---------------------------------------------------------------------------
# Parsing / formatting
# ---------------------------------------------------------------------------


def _parse_tol_token(tok: str, spec: str) -> float:
    try:
        tol = float(tok)
    except (TypeError, ValueError) as exc:
        raise ModelGuardError(f"invalid tolerance spec: {spec!r}") from exc
    if not math.isfinite(tol) or tol <= 0.0:
        raise ModelGuardError(f"invalid tolerance spec: {spec!r} (tol must be finite and > 0)")
    return tol


def _parse_suffix(tokens: list[str], spec: str) -> tuple[bool, str]:
    percent = False
    distribution = "normal"
    for tok in tokens:
        if tok == "pct":
            if percent:
                raise ModelGuardError(f"invalid tolerance spec: {spec!r}")
            percent = True
        elif tok in TOLERANCE_DISTRIBUTIONS:
            if tok != distribution and distribution != "normal":
                raise ModelGuardError(f"invalid tolerance spec: {spec!r}")
            # allow explicit normal after default; duplicate/conflicting handled
            if distribution != "normal" and tok != distribution:
                raise ModelGuardError(f"invalid tolerance spec: {spec!r}")
            distribution = tok
        else:
            raise ModelGuardError(f"invalid tolerance spec: {spec!r}")
    return percent, distribution


def _parse_int(tok: str, spec: str) -> int:
    try:
        return int(tok)
    except (TypeError, ValueError) as exc:
        raise ModelGuardError(f"invalid tolerance spec: {spec!r}") from exc


def parse_tolerance_spec(spec: str) -> ToleranceParam:
    if not isinstance(spec, str) or not spec.strip():
        raise ModelGuardError(f"invalid tolerance spec: {spec!r}")
    parts = spec.strip().split(":")
    head = parts[0]
    try:
        if head == "wire_length":
            if len(parts) < 3:
                raise ModelGuardError(f"invalid tolerance spec: {spec!r}")
            wire_id = _parse_int(parts[1], spec)
            tol = _parse_tol_token(parts[2], spec)
            percent, dist = _parse_suffix(parts[3:], spec)
            return ToleranceParam(
                target="wire_length", wire_id=wire_id, tol=tol, percent=percent, distribution=dist
            )
        if head == "wire_coord":
            if len(parts) < 5:
                raise ModelGuardError(f"invalid tolerance spec: {spec!r}")
            wire_id = _parse_int(parts[1], spec)
            if parts[2] not in _ENDPOINTS or parts[3] not in _AXES:
                raise ModelGuardError(f"invalid tolerance spec: {spec!r}")
            tol = _parse_tol_token(parts[4], spec)
            percent, dist = _parse_suffix(parts[5:], spec)
            return ToleranceParam(
                target="wire_coord",
                wire_id=wire_id,
                endpoint=parts[2],
                axis=parts[3],
                tol=tol,
                percent=percent,
                distribution=dist,
            )
        if head in ("radius", "radius_mm"):
            if len(parts) < 3:
                raise ModelGuardError(f"invalid tolerance spec: {spec!r}")
            wire_id = _parse_int(parts[1], spec)
            tol = _parse_tol_token(parts[2], spec)
            percent, dist = _parse_suffix(parts[3:], spec)
            return ToleranceParam(
                target="radius_mm", wire_id=wire_id, tol=tol, percent=percent, distribution=dist
            )
        if head in ("height", "height_z"):
            if len(parts) < 2:
                raise ModelGuardError(f"invalid tolerance spec: {spec!r}")
            tol = _parse_tol_token(parts[1], spec)
            percent, dist = _parse_suffix(parts[2:], spec)
            return ToleranceParam(target="height_z", tol=tol, percent=percent, distribution=dist)
        if head in ("load", "load_value"):
            if len(parts) < 4:
                raise ModelGuardError(f"invalid tolerance spec: {spec!r}")
            idx = _parse_int(parts[1], spec)
            if idx < 0 or parts[2] not in _ALL_LOAD_PARAMS:
                raise ModelGuardError(f"invalid tolerance spec: {spec!r}")
            tol = _parse_tol_token(parts[3], spec)
            percent, dist = _parse_suffix(parts[4:], spec)
            return ToleranceParam(
                target="load_value",
                load_index=idx,
                param=parts[2],
                tol=tol,
                percent=percent,
                distribution=dist,
            )
    except ModelGuardError:
        raise
    except (ValueError, TypeError) as exc:
        raise ModelGuardError(f"invalid tolerance spec: {spec!r}") from exc
    raise ModelGuardError(f"invalid tolerance spec: {spec!r}")


def format_tolerance_spec(param: ToleranceParam) -> str:
    suffix = []
    if param.percent:
        suffix.append("pct")
    suffix.append(param.distribution)
    tail = ":" + ":".join(suffix) if suffix else ""
    tol = repr(float(param.tol))
    if param.target == "wire_length":
        return f"wire_length:{param.wire_id}:{tol}{tail}"
    if param.target == "wire_coord":
        return f"wire_coord:{param.wire_id}:{param.endpoint}:{param.axis}:{tol}{tail}"
    if param.target == "radius_mm":
        return f"radius:{param.wire_id}:{tol}{tail}"
    if param.target == "height_z":
        return f"height:{tol}{tail}"
    if param.target == "load_value":
        return f"load:{param.load_index}:{param.param}:{tol}{tail}"
    raise ModelGuardError(f"unknown tolerance target: {param.target!r}")


# ---------------------------------------------------------------------------
# Nominal / defaults
# ---------------------------------------------------------------------------


def _find_wire_dict(dd: dict, wire_id: int) -> dict | None:
    for a in dd.get("antennas", []):
        for w in a.get("wires", []):
            if w.get("id") == wire_id:
                return w
    return None


def get_tolerance_nominal(doc: AntennaDocument, param: ToleranceParam) -> float:
    _guard_surface(doc)
    if param.target == "wire_length":
        for a in doc.antennas:
            for w in a.wires:
                if w.id == param.wire_id:
                    return math.dist((w.p1.x, w.p1.y, w.p1.z), (w.p2.x, w.p2.y, w.p2.z))
        raise ModelGuardError(f"unknown wire_id: {param.wire_id!r}")
    if param.target == "wire_coord":
        for a in doc.antennas:
            for w in a.wires:
                if w.id == param.wire_id:
                    pt = w.p1 if param.endpoint == "p1" else w.p2
                    return float(getattr(pt, param.axis))
        raise ModelGuardError(f"unknown wire_id: {param.wire_id!r}")
    if param.target == "radius_mm":
        for a in doc.antennas:
            for w in a.wires:
                if w.id == param.wire_id:
                    return float(w.radius_mm)
        raise ModelGuardError(f"unknown wire_id: {param.wire_id!r}")
    if param.target == "height_z":
        zs = [min(w.p1.z, w.p2.z) for a in doc.antennas for w in a.wires]
        if not zs:
            raise ModelGuardError("document has no wires")
        return float(min(zs))
    if param.target == "load_value":
        if not doc.antennas:
            raise ModelGuardError("document has no antennas")
        loads = doc.antennas[0].loads
        if param.load_index is None or not (0 <= param.load_index < len(loads)):
            raise ModelGuardError(f"load_index out of range: {param.load_index!r}")
        load = loads[param.load_index]
        allowed = _LOAD_PARAMS.get(load.kind, ())
        if param.param not in allowed:
            raise ModelGuardError(
                f"invalid param {param.param!r} for load kind {load.kind!r} "
                f"(allowed: {list(allowed)})"
            )
        if param.param not in load.params:
            raise ModelGuardError(f"load {param.load_index} has no param {param.param!r}")
        return float(load.params[param.param])
    raise ModelGuardError(f"unknown tolerance target: {param.target!r}")


def default_tolerance_params(doc: AntennaDocument) -> list[ToleranceParam]:
    _guard_surface(doc)
    out: list[ToleranceParam] = []
    wires = [w for a in doc.antennas for w in a.wires]
    for w in wires[:6]:
        out.append(ToleranceParam(target="wire_length", wire_id=w.id, tol=0.01, percent=True))
    if wires:
        out.append(
            ToleranceParam(target="radius_mm", wire_id=wires[0].id, tol=0.10, percent=True)
        )
    if doc.antennas:
        for i, load in enumerate(doc.antennas[0].loads[:4]):
            for p in _LOAD_PARAMS.get(load.kind, ()):
                if p in load.params and float(load.params[p]) != 0.0:
                    out.append(
                        ToleranceParam(
                            target="load_value", load_index=i, param=p, tol=0.05, percent=True
                        )
                    )
    if getattr(doc.ground, "mode", "free") != "free":
        out.append(ToleranceParam(target="height_z", tol=0.05))
    return out


def _abs_tol(doc: AntennaDocument, param: ToleranceParam) -> float:
    if param.percent:
        return abs(float(param.tol) * get_tolerance_nominal(doc, param))
    return abs(float(param.tol))


# ---------------------------------------------------------------------------
# Mutation
# ---------------------------------------------------------------------------


def apply_tolerance_deltas(base_doc: AntennaDocument, params, deltas) -> AntennaDocument:
    _guard_surface(base_doc)
    params = list(params)
    deltas = list(deltas)
    if len(params) != len(deltas):
        raise ModelGuardError("params and deltas must have the same length")
    dd = copy.deepcopy(base_doc.to_dict())
    for param, delta in zip(params, deltas, strict=True):
        if not math.isfinite(float(delta)):
            raise ModelGuardError(f"tolerance delta must be finite, got {delta!r}")
        delta = float(delta)
        if param.target == "wire_length":
            w = _find_wire_dict(dd, param.wire_id)  # type: ignore[arg-type]
            if w is None:
                raise ModelGuardError(f"unknown wire_id: {param.wire_id!r}")
            p1, p2 = w["p1"], w["p2"]
            vec = np.array([p2[k] - p1[k] for k in ("x", "y", "z")], dtype=float)
            cur = float(np.linalg.norm(vec))
            if cur == 0:
                raise ModelGuardError(f"wire {param.wire_id} has zero length")
            new_len = cur + delta
            if new_len <= 0:
                raise ModelGuardError(f"wire {param.wire_id} length must be > 0, got {new_len!r}")
            mid = np.array([(p1[k] + p2[k]) / 2 for k in ("x", "y", "z")], dtype=float)
            new_vec = vec * (new_len / cur)
            for j, k in enumerate(("x", "y", "z")):
                p1[k] = float(mid[j] - new_vec[j] / 2)
                p2[k] = float(mid[j] + new_vec[j] / 2)
        elif param.target == "wire_coord":
            w = _find_wire_dict(dd, param.wire_id)  # type: ignore[arg-type]
            if w is None:
                raise ModelGuardError(f"unknown wire_id: {param.wire_id!r}")
            w[param.endpoint][param.axis] = float(w[param.endpoint][param.axis]) + delta  # type: ignore[index]
        elif param.target == "radius_mm":
            w = _find_wire_dict(dd, param.wire_id)  # type: ignore[arg-type]
            if w is None:
                raise ModelGuardError(f"unknown wire_id: {param.wire_id!r}")
            new_r = float(w["radius_mm"]) + delta
            if new_r <= 0:
                raise ModelGuardError(f"wire {param.wire_id} radius_mm must be > 0, got {new_r!r}")
            w["radius_mm"] = new_r
        elif param.target == "height_z":
            for a in dd.get("antennas", []):
                for w in a.get("wires", []):
                    w["p1"]["z"] = float(w["p1"]["z"]) + delta
                    w["p2"]["z"] = float(w["p2"]["z"]) + delta
        elif param.target == "load_value":
            if not dd.get("antennas"):
                raise ModelGuardError("document has no antennas")
            loads = dd["antennas"][0].get("loads", [])
            if param.load_index is None or not (0 <= param.load_index < len(loads)):
                raise ModelGuardError(f"load_index out of range: {param.load_index!r}")
            load = loads[param.load_index]
            allowed = _LOAD_PARAMS.get(load.get("kind", ""), ())
            if param.param not in allowed:
                raise ModelGuardError(
                    f"invalid param {param.param!r} for load kind "
                    f"{load.get('kind')!r} (allowed: {list(allowed)})"
                )
            if param.param not in load.get("params", {}):
                raise ModelGuardError(f"load {param.load_index} has no param {param.param!r}")
            load["params"][param.param] = float(load["params"][param.param]) + delta
        else:
            raise ModelGuardError(f"unknown tolerance target: {param.target!r}")
    try:
        cand = AntennaDocument.from_dict(dd)
    except ProjectFileError as exc:
        raise ModelGuardError(str(exc)) from exc
    errs, _warns = cand.audit()
    if errs:
        raise ModelGuardError("; ".join(errs))
    try:
        discretize_document(cand, float(cand.meta.freq_hz))
    except ModelGuardError:
        raise
    except (ProjectFileError, ValueError) as exc:
        raise ModelGuardError(str(exc)) from exc
    return cand


# ---------------------------------------------------------------------------
# Backend resolution
# ---------------------------------------------------------------------------


def resolve_tolerance_backend(backend_name: str | None) -> tuple[str, bool, str | None]:
    if backend_name is None:
        if is_cuda_available():
            return ("gpu_dense", False, None)
        return ("galerkin_pws", True, "CUDA unavailable — fell back to galerkin_pws")
    try:
        get_backend(backend_name)
    except NotImplementedError as exc:
        raise ModelGuardError(str(exc)) from exc
    if backend_name == "gpu_dense" and not is_cuda_available():
        raise ModelGuardError("gpu_dense requested explicitly, but NVIDIA CUDA is unavailable")
    return (backend_name, False, None)


# ---------------------------------------------------------------------------
# Solving helpers
# ---------------------------------------------------------------------------


def _validate_freqs(freqs_hz) -> list[float]:
    freqs = [float(f) for f in freqs_hz]
    if not freqs:
        raise ModelGuardError("at least one frequency is required")
    for f in freqs:
        if not math.isfinite(f) or f <= 0:
            raise ModelGuardError(f"frequencies must be finite and > 0, got {f!r}")
    return freqs


def _far_field_metrics(
    cand, solution, freq: float, backend_name: str
) -> tuple[float | None, float | None]:
    model = discretize_document(cand, freq)
    if not model.feeds:
        return None, None
    ff = compute_far_field(
        model,
        np.asarray(solution.effective_currents()),
        solution.provenance,
        zin=solution.zin,
        feed_segment=int(model.feeds[0].segment),
        zenith_step_deg=15.0,
        azimuth_step_deg=15.0,
        rear_sector_deg=float(cand.setup.fb_rear_sector_deg),
    )
    gain = ff.extras.get("max_gain_dbi")
    fb = ff.extras.get("fb_db")
    return (
        _finite_or_none(gain) if gain is not None else None,
        _finite_or_none(fb) if fb is not None else None,
    )


def _solve_metrics(
    cand,
    freqs: list[float],
    backend,
    backend_name: str,
    *,
    need_far_field: bool,
    far_field_all: bool = False,
) -> dict[str, Any]:
    zref = float(cand.setup.zref_ohm)
    swrs: list[float | None] = []
    points: list[dict[str, Any]] = []
    center_idx = min(range(len(freqs)), key=lambda i: abs(freqs[i] - float(cand.meta.freq_hz)))
    gain_dbi: float | None = None
    fb_db: float | None = None
    for idx, f in enumerate(freqs):
        solution = backend.solve(
            SolveProblem(document=cand, freq_hz=f, outputs=("zin", "currents")),
            SolverOptions(backend=backend_name),
        )
        zin = complex(solution.zin)
        swr_raw = swr_from_zin(zin, zref)
        swr = _finite_or_none(swr_raw)
        swrs.append(swr)
        do_ff = need_far_field and (far_field_all or idx == center_idx)
        g = b = None
        if do_ff:
            g, b = _far_field_metrics(cand, solution, f, backend_name)
            if idx == center_idx:
                gain_dbi, fb_db = g, b
        points.append(
            {
                "freq_hz": float(f),
                "swr": swr,
                "gain_dbi": g,
                "fb_db": b,
                "r_ohm": _finite_or_none(zin.real),
                "x_ohm": _finite_or_none(zin.imag),
            }
        )
    # f0 = freq with min SWR (with 3-point parabolic refinement when interior & convex)
    best_idx = min(range(len(freqs)), key=lambda i: math.inf if swrs[i] is None else swrs[i])
    f0_est = float(freqs[best_idx])
    if 0 < best_idx < len(freqs) - 1:
        y0, y1, y2 = swrs[best_idx - 1], swrs[best_idx], swrs[best_idx + 1]
        if y0 is not None and y1 is not None and y2 is not None:
            x0 = float(freqs[best_idx - 1])
            x1 = float(freqs[best_idx])
            x2 = float(freqs[best_idx + 1])
            dx1, dx2 = x1 - x0, x2 - x1
            if dx1 > 0.0 and dx2 > 0.0:
                # General 3-point parabola vertex on (x0, y0), (x1, y1), (x2, y2)
                d01 = (y1 - y0) / dx1
                d12 = (y2 - y1) / dx2
                a_quad = (d12 - d01) / (x2 - x0)
                if a_quad > 1e-30:
                    b_lin = d01 - a_quad * (x0 + x1)
                    xv = -b_lin / (2.0 * a_quad)
                    if x0 <= xv <= x2:
                        f0_est = float(xv)
    center = points[center_idx]
    return {
        "freq_hz": float(freqs[center_idx]),
        "freqs_hz": [float(f) for f in freqs],
        "swr": center["swr"],
        "swr_by_freq": list(swrs),
        "f0_hz": f0_est,
        "gain_dbi": gain_dbi,
        "fb_db": fb_db,
        "r_ohm": center["r_ohm"],
        "x_ohm": center["x_ohm"],
        "zin_ohm": {"r_ohm": center["r_ohm"], "x_ohm": center["x_ohm"]},
        "points": points,
    }


def _span(a: dict, b: dict, key: str, base: dict | None = None) -> float:
    vals: list[float] = []
    for d in (a, b) if base is None else (base, a, b):
        v = d.get(key)
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv):
            vals.append(fv)
    if len(vals) < 2:
        return 0.0
    return float(max(vals) - min(vals))


# ---------------------------------------------------------------------------
# SensitivityRow / MonteCarloReport
# ---------------------------------------------------------------------------


@dataclass
class SensitivityRow:
    param: ToleranceParam
    status: str = "ok"
    baseline: dict[str, Any] = field(default_factory=dict)
    plus: dict[str, Any] = field(default_factory=dict)
    minus: dict[str, Any] = field(default_factory=dict)
    span_swr: float = 0.0
    span_f0_hz: float = 0.0
    span_gain_dbi: float = 0.0
    span_fb_db: float = 0.0
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "param": self.param.to_dict(),
            "status": self.status,
            "baseline": _sanitize(self.baseline),
            "plus": _sanitize(self.plus),
            "minus": _sanitize(self.minus),
            "span_swr": _finite_or_none(self.span_swr),
            "span_f0_hz": _finite_or_none(self.span_f0_hz),
            "span_gain_dbi": _finite_or_none(self.span_gain_dbi),
            "span_fb_db": _finite_or_none(self.span_fb_db),
            "reason": self.reason,
        }


@dataclass
class MonteCarloReport:
    n_trials: int
    n_ok: int
    n_pass: int
    n_refused: int
    refusals: list[str]
    seed: int
    backend: str
    provenance: dict[str, Any]
    yield_percent: float
    swr_percentiles: dict[str, Any]
    freqs_hz: list[float] | None
    trial_swr: list[float | None]
    trial_swr_curves: list[list[float]] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_trials": int(self.n_trials),
            "n_ok": int(self.n_ok),
            "n_pass": int(self.n_pass),
            "n_refused": int(self.n_refused),
            "refusals": list(self.refusals),
            "seed": int(self.seed),
            "backend": self.backend,
            "provenance": _sanitize(self.provenance),
            "yield_percent": _finite_or_none(self.yield_percent),
            "swr_percentiles": _sanitize(self.swr_percentiles),
            "freqs_hz": None if self.freqs_hz is None else [float(f) for f in self.freqs_hz],
            "trial_swr": [_finite_or_none(v) for v in self.trial_swr],
            "trial_swr_curves": None
            if self.trial_swr_curves is None
            else [[_finite_or_none(v) for v in curve] for curve in self.trial_swr_curves],
        }


# ---------------------------------------------------------------------------
# Sensitivity
# ---------------------------------------------------------------------------


def run_sensitivity(
    doc, params, *, freqs_hz=None, backend_name=None, progress_cb=None, cancel_check=None
) -> list[SensitivityRow]:
    _guard_surface(doc)
    params = list(params)
    if not params:
        raise ModelGuardError("run_sensitivity requires at least one parameter")
    backend_name_resolved, _fb, _reason = resolve_tolerance_backend(backend_name)
    backend = get_backend(backend_name_resolved)
    if freqs_hz is None:
        f0 = float(doc.meta.freq_hz)
        freqs = [0.96 * f0, 0.98 * f0, f0, 1.02 * f0, 1.04 * f0]
    else:
        freqs = _validate_freqs(freqs_hz)
    _check_cancel(cancel_check)
    baseline = _solve_metrics(doc, freqs, backend, backend_name_resolved, need_far_field=True)

    tasks: list[tuple[int, int]] = []
    for pi in range(len(params)):
        tasks.append((pi, 1))
        tasks.append((pi, -1))

    def _one(
        _idx: int, task: tuple[int, int]
    ) -> tuple[int, int, dict[str, Any] | None, str | None]:
        pi, sign = task
        _check_cancel(cancel_check)
        param = params[pi]
        try:
            abs_tol = _abs_tol(doc, param)
            cand = apply_tolerance_deltas(doc, [param], [sign * abs_tol])
            metrics = _solve_metrics(
                cand, freqs, backend, backend_name_resolved, need_far_field=True
            )
            return (pi, sign, metrics, None)
        except (ModelGuardError, ProjectFileError, ValueError) as exc:
            return (pi, sign, None, str(exc))

    is_gpu = backend_name_resolved in ("gpu_dense", "gpu_metal")
    if is_gpu:
        results = []
        for idx, task in enumerate(tasks):
            _check_cancel(cancel_check)
            results.append(_one(idx, task))
            _call_progress(progress_cb, idx + 1, len(tasks), "sensitivity")
    else:

        def _prog(done: int, total: int) -> None:
            _call_progress(progress_cb, done, total, "sensitivity")

        results = parallel_map(
            tasks,
            _one,
            progress_cb=_prog if progress_cb is not None else None,
            cancel_check=cancel_check,
            min_items=2,
        )

    by_key: dict[tuple[int, int], tuple[dict[str, Any] | None, str | None]] = {}
    for pi, sign, metrics, reason in results:
        by_key[(pi, sign)] = (metrics, reason)

    rows: list[SensitivityRow] = []
    for pi, param in enumerate(params):
        plus_m, plus_r = by_key.get((pi, 1), (None, "missing"))
        minus_m, minus_r = by_key.get((pi, -1), (None, "missing"))
        if plus_m is None or minus_m is None:
            reason = plus_r or minus_r or "refused"
            rows.append(
                SensitivityRow(
                    param=param,
                    status="refused",
                    baseline=_sanitize(baseline),
                    plus=_sanitize(plus_m) if plus_m is not None else {},
                    minus=_sanitize(minus_m) if minus_m is not None else {},
                    span_swr=0.0,
                    span_f0_hz=0.0,
                    span_gain_dbi=0.0,
                    span_fb_db=0.0,
                    reason=reason,
                )
            )
        else:
            rows.append(
                SensitivityRow(
                    param=param,
                    status="ok",
                    baseline=_sanitize(baseline),
                    plus=_sanitize(plus_m),
                    minus=_sanitize(minus_m),
                    span_swr=_span(plus_m, minus_m, "swr", baseline),
                    span_f0_hz=_span(plus_m, minus_m, "f0_hz", baseline),
                    span_gain_dbi=_span(plus_m, minus_m, "gain_dbi", baseline),
                    span_fb_db=_span(plus_m, minus_m, "fb_db", baseline),
                    reason=None,
                )
            )
    ok = sorted([r for r in rows if r.status == "ok"], key=lambda r: r.span_swr, reverse=True)
    refused = [r for r in rows if r.status != "ok"]
    return ok + refused


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------


def _normalize_limit_rules(
    limit_rules, doc, target_swr
) -> tuple[list[LimitRule], str, float | None]:
    """Return (rules, source, effective_target_swr)."""
    if limit_rules is not None:
        if isinstance(limit_rules, dict):
            rules = parse_limits([limit_rules])
        elif (
            isinstance(limit_rules, (list, tuple))
            and limit_rules
            and all(isinstance(r, dict) for r in limit_rules)
        ):
            rules = parse_limits(list(limit_rules))
        else:
            rules = list(limit_rules)
        return rules, "explicit", (float(target_swr) if target_swr is not None else None)
    if getattr(doc.setup, "limits", None):
        return (
            parse_limits(doc.setup.limits),
            "doc.setup.limits",
            (float(target_swr) if target_swr is not None else None),
        )
    eff = float(target_swr if target_swr is not None else 2.0)
    return (
        [LimitRule(id="target_swr", metric="swr", op="<=", threshold=eff)],
        "default_target_swr",
        eff,
    )


def run_monte_carlo(
    doc,
    params,
    *,
    n_trials=100,
    seed=42,
    freqs_hz=None,
    backend_name=None,
    limit_rules=None,
    target_swr=None,
    progress_cb=None,
    cancel_check=None,
    _draw_hook=None,
) -> MonteCarloReport:
    _guard_surface(doc)
    if isinstance(n_trials, bool) or not isinstance(n_trials, (int, np.integer)):
        raise ModelGuardError(f"n_trials must be an integer, got {n_trials!r}")
    n_trials = int(n_trials)
    if not (1 <= n_trials <= MAX_TRIALS_CAP):
        raise ModelGuardError(f"n_trials must be in [1, {MAX_TRIALS_CAP}], got {n_trials}")
    params = list(params)
    if not params:
        raise ModelGuardError("run_monte_carlo requires at least one parameter")
    backend_name_resolved, fallback_used, fallback_reason = resolve_tolerance_backend(backend_name)
    backend = get_backend(backend_name_resolved)
    is_multi = freqs_hz is not None
    freqs = _validate_freqs(freqs_hz) if is_multi else [float(doc.meta.freq_hz)]

    rules, _source, eff_target = _normalize_limit_rules(limit_rules, doc, target_swr)
    need_far_field = any(getattr(r, "metric", None) in ("gain_dbi", "fb_db") for r in rules)

    # Pre-draw all samples upfront, deterministically.
    abs_tols: list[float] = []
    draws = np.empty((n_trials, len(params)), dtype=float)
    rng = np.random.default_rng(int(seed))
    for j, param in enumerate(params):
        abs_tol = _abs_tol(doc, param)
        abs_tols.append(float(abs_tol))
        if param.distribution == "normal":
            draws[:, j] = rng.normal(0.0, abs_tol / 3.0, size=n_trials)
        elif param.distribution == "uniform":
            draws[:, j] = rng.uniform(-abs_tol, abs_tol, size=n_trials)
        else:
            raise ModelGuardError(f"unknown tolerance distribution: {param.distribution!r}")
    if _draw_hook is not None:
        _draw_hook(draws, abs_tols)

    def _one(
        _idx: int, row_deltas: np.ndarray
    ) -> tuple[bool, bool, list[float | None] | None, str | None]:
        _check_cancel(cancel_check)
        try:
            cand = apply_tolerance_deltas(doc, params, [float(v) for v in row_deltas])
            metrics = _solve_metrics(
                cand,
                freqs,
                backend,
                backend_name_resolved,
                need_far_field=need_far_field,
                far_field_all=True,
            )
            report = evaluate_limits(rules, metrics["points"])
            return (True, bool(report.passed), list(metrics["swr_by_freq"]), None)
        except (ModelGuardError, ProjectFileError, ValueError) as exc:
            return (False, False, None, str(exc))

    is_gpu = backend_name_resolved in ("gpu_dense", "gpu_metal")
    delta_rows = [draws[i] for i in range(n_trials)]
    if is_gpu:
        results = []
        for idx, row in enumerate(delta_rows):
            _check_cancel(cancel_check)
            results.append(_one(idx, row))
            _call_progress(progress_cb, idx + 1, n_trials, "monte_carlo")
    else:

        def _prog(done: int, total: int) -> None:
            _call_progress(progress_cb, done, total, "monte_carlo")

        results = parallel_map(
            delta_rows,
            _one,
            progress_cb=_prog if progress_cb is not None else None,
            cancel_check=cancel_check,
            min_items=2,
        )

    n_ok = 0
    n_pass = 0
    refusals: list[str] = []
    trial_swr: list[float | None] = []
    curves: list[list[float]] | None = [] if is_multi else None
    ok_curves: list[list[float]] = []
    for ok, passed, swr_by_freq, reason in results:
        if not ok:
            if len(refusals) < MAX_REFUSAL_REASONS and reason:
                refusals.append(reason)
            trial_swr.append(None)
            continue
        n_ok += 1
        if passed:
            n_pass += 1
        assert swr_by_freq is not None
        # center freq = closest to meta.freq_hz
        center_idx = min(range(len(freqs)), key=lambda i: abs(freqs[i] - float(doc.meta.freq_hz)))
        trial_swr.append(swr_by_freq[center_idx])
        if is_multi:
            assert curves is not None
            ok_curves.append(list(swr_by_freq))
            if len(curves) < 80:
                curves.append(list(swr_by_freq))

    n_refused = n_trials - n_ok
    yield_percent = 100.0 * n_pass / n_trials if n_trials else 0.0

    if n_ok == 0:
        if is_multi:
            swr_percentiles: dict[str, Any] = {
                k: [None] * len(freqs) for k in ("p05", "p50", "p95")
            }
        else:
            swr_percentiles = {"p05": None, "p50": None, "p95": None}
    elif not is_multi:
        vals = (
            np.array([c[0] for c in ok_curves if c and c[0] is not None], dtype=float)
            if ok_curves
            else np.array([], dtype=float)
        )
        # ok_curves only populated in multi mode; recompute from trial_swr for single
        vals = np.array([v for v in trial_swr if v is not None], dtype=float)
        if vals.size == 0:
            swr_percentiles = {"p05": None, "p50": None, "p95": None}
        else:
            p = np.percentile(vals, [5, 50, 95])
            swr_percentiles = {"p05": float(p[0]), "p50": float(p[1]), "p95": float(p[2])}
    else:
        swr_percentiles = {}
        for key, q in (("p05", 5), ("p50", 50), ("p95", 95)):
            col_vals: list[float] = []
            for fi in range(len(freqs)):
                col = np.array(
                    [c[fi] for c in ok_curves if fi < len(c) and c[fi] is not None], dtype=float
                )
                col_vals.append(float(np.percentile(col, q)) if col.size else None)  # type: ignore[arg-type]
            swr_percentiles[key] = col_vals

    provenance: dict[str, Any] = {
        "backend": backend_name_resolved,
        "requested_backend": backend_name,
        "fallback_used": bool(fallback_used),
        "fallback_reason": fallback_reason,
        "seed": int(seed),
        "n_trials": int(n_trials),
        "pass_criterion": "evaluate_limits",
        "limit_rules": [r.to_dict() if hasattr(r, "to_dict") else dict(r) for r in rules],
        "target_swr": eff_target,
        "yield_definition": "100 * n_pass / n_trials (refused trials count as fail)",
        "model_hash": document_model_hash(doc),
        "antfieldbench_version": __version__,
        "freqs_hz": None if not is_multi else [float(f) for f in freqs],
        "n_params": len(params),
    }
    return MonteCarloReport(
        n_trials=n_trials,
        n_ok=n_ok,
        n_pass=n_pass,
        n_refused=n_refused,
        refusals=refusals,
        seed=int(seed),
        backend=backend_name_resolved,
        provenance=provenance,
        yield_percent=float(yield_percent),
        swr_percentiles=swr_percentiles,
        freqs_hz=None if not is_multi else [float(f) for f in freqs],
        trial_swr=trial_swr,
        trial_swr_curves=curves,
    )
