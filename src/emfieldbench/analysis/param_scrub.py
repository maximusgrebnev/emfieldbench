"""AFB-04 Dynamic Parameter Scrub — headless parametric grid core."""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.parallel import parallel_map
from ..discretization.segment import discretize_document
from ..fields.farfield import compute_far_field
from ..model.document import AntennaDocument, ProjectFileError
from ..model.errors import ModelGuardError
from ..solver import get_backend
from ..solver.protocol import SolveProblem, SolverOptions
from .derived import gain_dbi, swr_from_zin

__all__ = [
    "ParamTarget", "ScrubFrame", "ParametricCache", "parse_param_target",
    "format_param_target", "enumerate_doc_targets", "get_param_value",
    "apply_param_to_doc", "build_parametric_cache", "apply_scrub_frame",
]

_KINDS = ("wire_coord", "height_z", "load_value", "source_value", "frequency")
_LOAD_PARAMS = {
    "rlc": ("r_ohm", "l_h", "c_f"),
    "trap": ("l_uh", "c_pf", "q"),
    "rjx": ("r_ohm", "x_ohm"),
}
_SOURCE_PARAMS = ("voltage_v", "phase_deg")
_UNITS = {
    "r_ohm": "Ω", "x_ohm": "Ω", "l_h": "H", "c_f": "F",
    "l_uh": "µH", "c_pf": "pF", "q": "", "voltage_v": "V", "phase_deg": "°",
}


@dataclass(frozen=True)
class ParamTarget:
    kind: str
    wire_id: int | None = None
    endpoint: str | None = None
    axis: str | None = None
    load_index: int | None = None
    param: str | None = None
    source_index: int | None = None

    def validate(self, doc: AntennaDocument) -> None:
        if doc.has_surface:
            raise ModelGuardError(
                "parameter scrub is not supported for surface documents (has_surface)"
            )
        if not doc.antennas:
            raise ModelGuardError("document has no antennas")
        if self.kind not in _KINDS:
            raise ModelGuardError(f"unknown param target kind: {self.kind!r}")
        if self.kind == "wire_coord":
            if self.wire_id is None or not any(
                w.id == self.wire_id for a in doc.antennas for w in a.wires
            ):
                raise ModelGuardError(f"unknown wire_id: {self.wire_id!r}")
            if self.endpoint not in ("p1", "p2"):
                raise ModelGuardError(f"invalid endpoint: {self.endpoint!r}")
            if self.axis not in ("x", "y", "z", "length"):
                raise ModelGuardError(f"invalid axis: {self.axis!r}")
        elif self.kind == "load_value":
            loads = doc.antennas[0].loads
            if self.load_index is None or not (0 <= self.load_index < len(loads)):
                raise ModelGuardError(f"load_index out of range: {self.load_index!r}")
            load = loads[self.load_index]
            allowed = _LOAD_PARAMS.get(load.kind, ())
            if self.param not in allowed:
                raise ModelGuardError(
                    f"invalid param {self.param!r} for load kind {load.kind!r} "
                    f"(allowed: {list(allowed)})"
                )
        elif self.kind == "source_value":
            sources = doc.antennas[0].sources
            if self.source_index is None or not (0 <= self.source_index < len(sources)):
                raise ModelGuardError(f"source_index out of range: {self.source_index!r}")
            if self.param not in _SOURCE_PARAMS:
                raise ModelGuardError(f"invalid source param: {self.param!r}")

    def unit(self) -> str:
        if self.kind in ("wire_coord", "height_z"):
            return "m"
        if self.kind == "frequency":
            return "Hz"
        if self.param in _UNITS:
            return _UNITS[self.param]
        return ""


def parse_param_target(spec: str) -> ParamTarget:
    if not isinstance(spec, str) or not spec.strip():
        raise ModelGuardError(f"invalid param target spec: {spec!r}")
    s = spec.strip()
    if s in ("height", "height_z"):
        return ParamTarget(kind="height_z")
    if s == "frequency":
        return ParamTarget(kind="frequency")
    parts = s.split(":")
    try:
        if parts[0] == "wire":
            if len(parts) == 3 and parts[2] == "length":
                return ParamTarget(
                    kind="wire_coord", wire_id=int(parts[1]), endpoint="p1", axis="length"
                )
            if len(parts) == 4:
                if parts[2] not in ("p1", "p2") or parts[3] not in ("x", "y", "z", "length"):
                    raise ModelGuardError(f"invalid param target spec: {spec!r}")
                return ParamTarget(
                    kind="wire_coord", wire_id=int(parts[1]), endpoint=parts[2], axis=parts[3]
                )
            raise ModelGuardError(f"invalid param target spec: {spec!r}")
        if parts[0] == "load" and len(parts) == 3:
            idx = int(parts[1])
            allowed_load = ("r_ohm", "l_h", "c_f", "l_uh", "c_pf", "q", "x_ohm")
            if idx < 0 or parts[2] not in allowed_load:
                raise ModelGuardError(f"invalid param target spec: {spec!r}")
            return ParamTarget(kind="load_value", load_index=idx, param=parts[2])
        if parts[0] == "source" and len(parts) == 3:
            idx = int(parts[1])
            if idx < 0 or parts[2] not in _SOURCE_PARAMS:
                raise ModelGuardError(f"invalid param target spec: {spec!r}")
            return ParamTarget(kind="source_value", source_index=idx, param=parts[2])
    except ValueError as exc:
        if isinstance(exc, ModelGuardError):
            raise
        raise ModelGuardError(f"invalid param target spec: {spec!r}") from exc
    raise ModelGuardError(f"invalid param target spec: {spec!r}")


def format_param_target(target: ParamTarget) -> str:
    if target.kind == "height_z":
        return "height"
    if target.kind == "frequency":
        return "frequency"
    if target.kind == "wire_coord":
        if target.axis == "length":
            return f"wire:{target.wire_id}:length"
        return f"wire:{target.wire_id}:{target.endpoint}:{target.axis}"
    if target.kind == "load_value":
        return f"load:{target.load_index}:{target.param}"
    if target.kind == "source_value":
        return f"source:{target.source_index}:{target.param}"
    raise ModelGuardError(f"unknown param target kind: {target.kind!r}")


def enumerate_doc_targets(doc: AntennaDocument) -> list[ParamTarget]:
    out: list[ParamTarget] = []
    if not doc.antennas:
        return out
    out.append(ParamTarget(kind="height_z"))
    out.append(ParamTarget(kind="frequency"))
    for a in doc.antennas:
        for w in a.wires:
            for ep in ("p1", "p2"):
                for ax in ("x", "y", "z"):
                    out.append(
                        ParamTarget(kind="wire_coord", wire_id=w.id, endpoint=ep, axis=ax)
                    )
            out.append(
                ParamTarget(kind="wire_coord", wire_id=w.id, endpoint="p1", axis="length")
            )
    for i, load in enumerate(doc.antennas[0].loads):
        for p in _LOAD_PARAMS.get(load.kind, ()):
            out.append(ParamTarget(kind="load_value", load_index=i, param=p))
    for i in range(len(doc.antennas[0].sources)):
        for p in _SOURCE_PARAMS:
            out.append(ParamTarget(kind="source_value", source_index=i, param=p))
    return out


def get_param_value(doc: AntennaDocument, target: ParamTarget) -> float:
    target.validate(doc)
    if target.kind == "height_z":
        return min(min(w.p1.z, w.p2.z) for a in doc.antennas for w in a.wires)
    if target.kind == "frequency":
        return float(doc.meta.freq_hz)
    if target.kind == "wire_coord":
        for a in doc.antennas:
            for w in a.wires:
                if w.id == target.wire_id:
                    if target.axis == "length":
                        return math.dist(
                            (w.p1.x, w.p1.y, w.p1.z), (w.p2.x, w.p2.y, w.p2.z)
                        )
                    pt = w.p1 if target.endpoint == "p1" else w.p2
                    return float(getattr(pt, target.axis))
    if target.kind == "load_value":
        return float(
            doc.antennas[0].loads[target.load_index].params.get(target.param, 0.0)
        )
    if target.kind == "source_value":
        return float(getattr(doc.antennas[0].sources[target.source_index], target.param))
    raise ModelGuardError(f"unknown param target kind: {target.kind!r}")


def apply_param_to_doc(
    base_doc: AntennaDocument, target: ParamTarget, value: float
) -> AntennaDocument:
    target.validate(base_doc)
    if not math.isfinite(float(value)):
        raise ModelGuardError(f"param value must be finite, got {value!r}")
    value = float(value)
    dd = copy.deepcopy(base_doc.to_dict())
    if target.kind == "height_z":
        min_z = min(
            min(w["p1"]["z"], w["p2"]["z"]) for a in dd["antennas"] for w in a["wires"]
        )
        delta = value - min_z
        for a in dd["antennas"]:
            for w in a["wires"]:
                w["p1"]["z"] += delta
                w["p2"]["z"] += delta
    elif target.kind == "wire_coord":
        found = False
        for a in dd["antennas"]:
            for w in a["wires"]:
                if w["id"] == target.wire_id:
                    found = True
                    if target.axis == "length":
                        if value <= 0:
                            raise ModelGuardError(f"wire length must be > 0, got {value!r}")
                        p1, p2 = w["p1"], w["p2"]
                        vec = np.array(
                            [p2[k] - p1[k] for k in ("x", "y", "z")], dtype=float
                        )
                        cur = float(np.linalg.norm(vec))
                        if cur == 0:
                            raise ModelGuardError(f"wire {target.wire_id} has zero length")
                        mid = np.array(
                            [(p1[k] + p2[k]) / 2 for k in ("x", "y", "z")], dtype=float
                        )
                        new_vec = vec * (value / cur)
                        for j, k in enumerate(("x", "y", "z")):
                            p1[k] = float(mid[j] - new_vec[j] / 2)
                            p2[k] = float(mid[j] + new_vec[j] / 2)
                    else:
                        w[target.endpoint][target.axis] = value
        if not found:
            raise ModelGuardError(f"unknown wire_id: {target.wire_id!r}")
    elif target.kind == "load_value":
        dd["antennas"][0]["loads"][target.load_index]["params"][target.param] = value
    elif target.kind == "source_value":
        dd["antennas"][0]["sources"][target.source_index][target.param] = value
    elif target.kind == "frequency":
        if value <= 0:
            raise ModelGuardError(f"frequency must be > 0, got {value!r}")
        dd["meta"]["freq_hz"] = value
    try:
        cand = AntennaDocument.from_dict(dd)
    except ProjectFileError as exc:
        raise ModelGuardError(str(exc)) from exc
    errs, _warns = cand.audit()
    if errs:
        raise ModelGuardError("; ".join(errs))
    return cand


@dataclass
class ScrubFrame:
    value: float
    status: str
    reason: str | None = None
    doc_snapshot: dict | None = None
    zin_ohm: complex | None = None
    swr: float | None = None
    max_gain_dbi: float | None = None
    fb_db: float | None = None
    currents: np.ndarray | None = None
    ff_2d: dict | None = None
    ff_3d: object | None = None


@dataclass
class ParametricCache:
    target: ParamTarget
    values: np.ndarray
    frames: list[ScrubFrame]
    zin_array: np.ndarray
    swr_array: np.ndarray
    gain_array: np.ndarray
    best_swr_idx: int | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        def _num(x):
            return None if x is None or not math.isfinite(float(x)) else float(x)
        return {
            "target": format_param_target(self.target),
            "values": [float(v) for v in self.values],
            "statuses": [f.status for f in self.frames],
            "reasons": [f.reason for f in self.frames],
            "zin_array": [
                None
                if f.zin_ohm is None
                else {"r_ohm": float(f.zin_ohm.real), "x_ohm": float(f.zin_ohm.imag)}
                for f in self.frames
            ],
            "swr_array": [_num(f.swr) for f in self.frames],
            "gain_array": [_num(f.max_gain_dbi) for f in self.frames],
            "best_swr_idx": self.best_swr_idx,
            "best_value": (
                None if self.best_swr_idx is None else float(self.values[self.best_swr_idx])
            ),
            "n_ok": sum(1 for f in self.frames if f.status == "ok"),
            "n_refused": sum(1 for f in self.frames if f.status == "refused"),
        }


def _gain_array(ff) -> np.ndarray | None:
    try:
        p_acc = float(ff.extras.get("p_acc_w") or 0.0)
        if not p_acc > 0:
            return None
        return np.asarray(gain_dbi(ff.e_theta, ff.e_phi, p_acc), dtype=float)
    except Exception:
        return None


def _compute_ff_2d(model, currents, prov, zin, feed_segment, sector):
    az = np.arange(0.0, 360.0, 5.0)
    zen = np.arange(0.0, 181.0, 5.0)
    ff_az = compute_far_field(
        model,
        currents,
        prov,
        zin=zin,
        feed_segment=feed_segment,
        zenith_deg=np.full_like(az, 90.0),
        azimuth_deg=az,
        rear_sector_deg=sector,
    )
    ff_el = compute_far_field(
        model,
        currents,
        prov,
        zin=zin,
        feed_segment=feed_segment,
        zenith_deg=zen,
        azimuth_deg=np.full_like(zen, 0.0),
        rear_sector_deg=sector,
    )
    g_az, g_el = _gain_array(ff_az), _gain_array(ff_el)
    fb = ff_az.extras.get("fb_db")
    if fb is None:
        fb = ff_el.extras.get("fb_db")
    if g_az is None or g_el is None:
        return None, ff_az.extras.get("max_gain_dbi"), fb
    all_g = np.concatenate([g_az, g_el])
    mg = (
        float(np.nanmax(all_g))
        if all_g.size and np.isfinite(all_g).any()
        else ff_az.extras.get("max_gain_dbi")
    )
    return (
        {
            "az_angles_deg": az.tolist(),
            "az_gain_dbi": g_az.tolist(),
            "el_angles_deg": zen.tolist(),
            "el_gain_dbi": g_el.tolist(),
            "zenith_deg": np.concatenate([np.full_like(az, 90.0), zen]).tolist(),
            "azimuth_deg": np.concatenate([az, np.full_like(zen, 0.0)]).tolist(),
            "gain_dbi": all_g.tolist(),
            "max_gain_dbi": mg,
            "fb_db": fb,
        },
        mg,
        fb,
    )


def build_parametric_cache(
    base_doc,
    target,
    v_min,
    v_max,
    *,
    n_steps=31,
    backend_name="galerkin_pws",
    include_3d_pattern=False,
    progress_cb=None,
    cancel_check=None,
) -> ParametricCache:
    if n_steps < 3:
        raise ValueError(f"n_steps must be >= 3, got {n_steps}")
    if n_steps % 2 == 0:
        raise ValueError(f"n_steps must be odd, got {n_steps}")
    if not (math.isfinite(float(v_min)) and math.isfinite(float(v_max))) or not (
        float(v_min) < float(v_max)
    ):
        raise ValueError(f"require finite v_min < v_max, got {v_min!r}, {v_max!r}")
    target.validate(base_doc)
    values = np.linspace(float(v_min), float(v_max), int(n_steps))
    backend = get_backend(backend_name)
    is_gpu_backend = backend_name in ("gpu_dense", "gpu_metal")

    def _solve_frame(_idx: int, v: float) -> ScrubFrame:
        try:
            cand = apply_param_to_doc(base_doc, target, float(v))
            freq = float(cand.meta.freq_hz)
            solution = backend.solve(
                SolveProblem(document=cand, freq_hz=freq, outputs=("zin", "currents")),
                SolverOptions(backend=backend_name),
            )
            zin = complex(solution.zin)
            swr = swr_from_zin(zin, float(cand.setup.zref_ohm))
            currents = np.asarray(solution.effective_currents())
            model = discretize_document(cand, freq)
            feed_segment = int(model.feeds[0].segment)
            sector = float(cand.setup.fb_rear_sector_deg)
            ff_2d, max_gain, fb = _compute_ff_2d(
                model, currents, solution.provenance, zin, feed_segment, sector
            )
            ff_3d = None
            if include_3d_pattern:
                ff3 = compute_far_field(
                    model,
                    currents,
                    solution.provenance,
                    zin=zin,
                    feed_segment=feed_segment,
                    zenith_step_deg=10.0,
                    azimuth_step_deg=10.0,
                    rear_sector_deg=sector,
                )
                g3 = _gain_array(ff3)
                ff_3d = {
                    "zenith_deg": np.asarray(ff3.zenith_deg).tolist(),
                    "azimuth_deg": np.asarray(ff3.azimuth_deg).tolist(),
                    "gain_dbi": None if g3 is None else g3.tolist(),
                    "max_gain_dbi": ff3.extras.get("max_gain_dbi"),
                    "fb_db": ff3.extras.get("fb_db"),
                }
                if max_gain is None:
                    max_gain = ff3.extras.get("max_gain_dbi")
            return ScrubFrame(
                value=float(v),
                status="ok",
                doc_snapshot=cand.to_dict(),
                zin_ohm=zin,
                swr=float(swr),
                max_gain_dbi=None if max_gain is None else float(max_gain),
                fb_db=None if fb is None else float(fb),
                currents=currents,
                ff_2d=ff_2d,
                ff_3d=ff_3d,
            )
        except (ModelGuardError, ValueError) as exc:
            return ScrubFrame(value=float(v), status="refused", reason=str(exc))

    def _on_prog(done: int, total: int) -> None:
        if progress_cb is not None:
            progress_cb(100.0 * done / max(1, total), "solve")

    frames = parallel_map(
        [float(v) for v in values],
        _solve_frame,
        progress_cb=_on_prog if progress_cb is not None else None,
        cancel_check=cancel_check,
        min_items=2,
        max_workers_cap=1 if is_gpu_backend else None,
    )
    if progress_cb is not None:
        progress_cb(100.0, "done")
    zin_array = np.array(
        [f.zin_ohm if f.zin_ohm is not None else complex(np.nan, np.nan) for f in frames],
        dtype=complex,
    )
    swr_array = np.array(
        [f.swr if f.swr is not None else np.nan for f in frames], dtype=float
    )
    gain_array = np.array(
        [f.max_gain_dbi if f.max_gain_dbi is not None else np.nan for f in frames],
        dtype=float,
    )
    best = None
    best_val = math.inf
    for idx, f in enumerate(frames):
        if (
            f.status == "ok"
            and f.swr is not None
            and math.isfinite(f.swr)
            and f.swr < best_val
        ):
            best_val, best = f.swr, idx
    return ParametricCache(
        target=target,
        values=values,
        frames=frames,
        zin_array=zin_array,
        swr_array=swr_array,
        gain_array=gain_array,
        best_swr_idx=best,
    )


def apply_scrub_frame(cache: ParametricCache, idx: int) -> AntennaDocument:
    if not isinstance(idx, (int, np.integer)) or not (0 <= int(idx) < len(cache.frames)):
        raise ModelGuardError(f"scrub frame index out of range: {idx!r}")
    frame = cache.frames[int(idx)]
    if frame.status != "ok" or frame.doc_snapshot is None:
        raise ModelGuardError(f"scrub frame {idx} is refused: {frame.reason}")
    try:
        return AntennaDocument.from_dict(copy.deepcopy(frame.doc_snapshot))
    except ProjectFileError as exc:
        raise ModelGuardError(str(exc)) from exc
