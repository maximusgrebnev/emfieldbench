"""Parametric antenna curve retessellation (pure Python + numpy, no Qt)."""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from typing import Any

from . import builders

PARAMETRIC_CURVE_SPECS: dict[str, dict[str, Any]] = {
    "qfh": {
        "label": "QFH",
        "chord_param": "segs_per_helix",
        "chord_label_key": "lbl_curve_steps",
        "chord_min": 4,
        "chord_max": 32,
        "chord_default": 8,
        "seg_param": "seg",
        "seg_min": 2,
        "seg_max": 12,
        "seg_default": 5,
    },
    "cloverleaf": {
        "label": "Cloverleaf",
        "chord_param": "segs_arc",
        "chord_label_key": "lbl_curve_arc",
        "chord_min": 3,
        "chord_max": 24,
        "chord_default": 6,
        "secondary_param": "n_lobes",
        "sec_label_key": "lbl_curve_lobes",
        "sec_min": 3,
        "sec_max": 8,
        "sec_default": 3,
        "seg_param": "seg",
        "seg_min": 2,
        "seg_max": 10,
        "seg_default": 3,
    },
    "spiral": {
        "label": "Spiral / Helix",
        "chord_param": "segs_per_turn",
        "chord_label_key": "lbl_curve_steps",
        "chord_min": 6,
        "chord_max": 36,
        "chord_default": 8,
        "seg_param": "seg",
        "seg_min": 1,
        "seg_max": 10,
        "seg_default": 2,
    },
    "circle": {
        "label": "Circle",
        "chord_param": "sides",
        "chord_label_key": "lbl_curve_sides",
        "chord_min": 8,
        "chord_max": 96,
        "chord_default": 16,
        "seg_param": "seg",
        "seg_min": 1,
        "seg_max": 11,
        "seg_default": 3,
        "seg_odd": True,
    },
    "ellipse": {
        "label": "Ellipse",
        "chord_param": "sides",
        "chord_label_key": "lbl_curve_sides",
        "chord_min": 8,
        "chord_max": 96,
        "chord_default": 16,
        "seg_param": "seg",
        "seg_min": 1,
        "seg_max": 11,
        "seg_default": 3,
        "seg_odd": True,
    },
    "parabolic": {
        "label": "Parabolic Dish",
        "chord_param": "n_ribs",
        "chord_label_key": "lbl_curve_ribs",
        "chord_min": 4,
        "chord_max": 48,
        "chord_default": 10,
        "secondary_param": "n_rings",
        "sec_label_key": "lbl_curve_rings",
        "sec_min": 2,
        "sec_max": 20,
        "sec_default": 4,
        "seg_param": "seg",
        "seg_min": 1,
        "seg_max": 8,
        "seg_default": 2,
    },
    "conical": {
        "label": "Cone Cage",
        "chord_param": "n_ribs",
        "chord_label_key": "lbl_curve_ribs",
        "chord_min": 4,
        "chord_max": 48,
        "chord_default": 8,
        "secondary_param": "n_rings",
        "sec_label_key": "lbl_curve_rings",
        "sec_min": 1,
        "sec_max": 12,
        "sec_default": 1,
        "seg_param": "seg",
        "seg_min": 2,
        "seg_max": 15,
        "seg_default": 5,
    },
    "spherical": {
        "label": "Sphere Cage",
        "chord_param": "n_meridians",
        "chord_label_key": "lbl_curve_meridians",
        "chord_min": 4,
        "chord_max": 36,
        "chord_default": 6,
        "secondary_param": "n_rings",
        "sec_label_key": "lbl_curve_rings",
        "sec_min": 1,
        "sec_max": 16,
        "sec_default": 2,
        "seg_param": "seg",
        "seg_min": 1,
        "seg_max": 8,
        "seg_default": 2,
    },
    "biquad": {
        "label": "BiQuad Screen",
        "chord_param": "n_ref_wires",
        "chord_label_key": "lbl_curve_wires",
        "chord_min": 3,
        "chord_max": 31,
        "chord_default": 7,
        "chord_odd": True,
        "secondary_param": "n_cross_wires",
        "sec_label_key": "lbl_curve_cross",
        "sec_min": 0,
        "sec_max": 15,
        "sec_default": 0,
        "seg_param": "seg",
        "seg_min": 3,
        "seg_max": 15,
        "seg_default": 7,
        "seg_odd": True,
    },
    "corner_reflector": {
        "label": "Corner Screen",
        "chord_param": "n_wires_per_wing",
        "chord_label_key": "lbl_curve_wing",
        "chord_min": 2,
        "chord_max": 24,
        "chord_default": 6,
        "secondary_param": "n_cross_wires",
        "sec_label_key": "lbl_curve_cross",
        "sec_min": 0,
        "sec_max": 12,
        "sec_default": 0,
        "seg_param": "seg",
        "seg_min": 3,
        "seg_max": 25,
        "seg_default": 15,
        "seg_odd": True,
    },
    "gp": {
        "label": "Ground Plane",
        "chord_param": "n_radials",
        "chord_label_key": "lbl_curve_radials",
        "chord_min": 2,
        "chord_max": 32,
        "chord_default": 4,
        "seg_param": "seg",
        "seg_min": 3,
        "seg_max": 31,
        "seg_default": 7,
    },
    "star": {
        "label": "Radial Star",
        "chord_param": "points",
        "chord_label_key": "lbl_curve_pairs",
        "chord_min": 2,
        "chord_max": 12,
        "chord_default": 3,
        "seg_param": "seg",
        "seg_min": 5,
        "seg_max": 31,
        "seg_default": 9,
        "seg_odd": True,
    },
    "collinear": {
        "label": "Collinear",
        "chord_param": "n_bays",
        "chord_label_key": "lbl_curve_bays",
        "chord_min": 1,
        "chord_max": 11,
        "chord_default": 5,
        "chord_odd": True,
        "seg_param": "seg",
        "seg_min": 5,
        "seg_max": 25,
        "seg_default": 11,
        "seg_odd": True,
    },
    "lpda": {
        "label": "LPDA",
        "chord_param": "n_elements",
        "chord_label_key": "lbl_curve_elems",
        "chord_min": 3,
        "chord_max": 16,
        "chord_default": 6,
        "seg_param": "seg",
        "seg_min": 3,
        "seg_max": 21,
        "seg_default": 7,
    },
}


def get_curve_spec(template: str) -> dict[str, Any] | None:
    """Return the spec dict for *template*, or None if unknown."""
    return PARAMETRIC_CURVE_SPECS.get(str(template))


def parametric_controls_state(doc_dict: dict[str, Any]) -> dict[str, Any] | None:
    """Return control-state info for the first antenna's parametric curve, if any."""
    antennas = doc_dict.get("antennas") or []
    if not antennas or antennas[0].get("surface"):
        return None
    par = antennas[0].get("parametric")
    if not isinstance(par, dict):
        return None
    tpl = str(par.get("template", ""))
    spec = PARAMETRIC_CURVE_SPECS.get(tpl)
    if spec is None:
        return None
    params = par.get("params") or {}

    sec_param = spec.get("secondary_param")
    sec_label_key = spec.get("sec_label_key", "lbl_curve_rings")
    sec_min = spec.get("sec_min")
    sec_max = spec.get("sec_max")
    sec_val = params.get(sec_param, spec.get("sec_default")) if sec_param else None

    tert_param = None
    tert_label_key = None
    tert_min = None
    tert_max = None
    tert_val = None
    row2_label_key = None

    # Conditional flat spider-web reflector net controls for axial-mode helices
    if (
        tpl == "spiral"
        and str(params.get("arm_mode", "")).strip().lower() == "helix"
        and int(params.get("n_radials", 0)) >= 3
    ):
        sec_param = "n_radials"
        sec_label_key = "lbl_curve_ribs"
        sec_min = 3
        sec_max = 36
        sec_val = int(params.get("n_radials", 8))
        tert_param = "n_ref_rings"
        tert_label_key = "lbl_curve_rings"
        tert_min = 2
        tert_max = 12
        tert_val = int(params.get("n_ref_rings", 3))
        row2_label_key = "lbl_curve_net"

    return {
        "template": tpl,
        "label": spec["label"],
        "chord_param": spec["chord_param"],
        "chord_label_key": spec.get("chord_label_key", "lbl_curve_elems"),
        "chord_val": params.get(spec["chord_param"], spec["chord_default"]),
        "chord_min": spec["chord_min"],
        "chord_max": spec["chord_max"],
        "chord_odd": bool(spec.get("chord_odd", False)),
        "seg_param": spec["seg_param"],
        "seg_val": params.get(spec["seg_param"], spec["seg_default"]),
        "seg_min": spec["seg_min"],
        "seg_max": spec["seg_max"],
        "seg_odd": bool(spec.get("seg_odd", False)),
        "secondary_param": sec_param,
        "sec_label_key": sec_label_key if sec_param else None,
        "sec_val": sec_val,
        "sec_min": sec_min if sec_param else None,
        "sec_max": sec_max if sec_param else None,
        "tertiary_param": tert_param,
        "tert_label_key": tert_label_key,
        "tert_val": tert_val,
        "tert_min": tert_min,
        "tert_max": tert_max,
        "row2_label_key": row2_label_key,
    }


def _rotate_point(
    pt: tuple[float, float, float], rot_deg: Sequence[float]
) -> tuple[float, float, float]:
    """Apply Euler XYZ rotation (rx about X, then ry about Y, then rz about Z)."""
    x, y, z = (float(v) for v in pt)
    rx, ry, rz = (math.radians(float(a)) for a in rot_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    y, z = y * cx - z * sx, y * sx + z * cx
    cy, sy = math.cos(ry), math.sin(ry)
    x, z = x * cy + z * sy, -x * sy + z * cy
    cz, sz = math.cos(rz), math.sin(rz)
    x, y = x * cz - y * sz, x * sz + y * cz
    return (x, y, z)


def _clamp_int(value: Any, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(value)))


def retessellate_parametric(
    doc_dict: dict[str, Any],
    *,
    chord_count: int | None = None,
    seg_per_wire: int | None = None,
    secondary_count: int | None = None,
    tertiary_count: int | None = None,
) -> dict[str, Any]:
    """Rebuild the first antenna's parametric wires with new tessellation counts."""
    out = copy.deepcopy(doc_dict)
    ant = out["antennas"][0]
    par = ant.get("parametric")
    if not isinstance(par, dict):
        raise ValueError("Antenna has no parametric definition")
    tpl = str(par.get("template", ""))
    state = parametric_controls_state(out)
    if state is None:
        raise ValueError(f"Unknown parametric template: {tpl!r}")

    params = dict(par.get("params") or {})
    if chord_count is not None:
        c_val = _clamp_int(chord_count, state["chord_min"], state["chord_max"])
        if state.get("chord_odd") and c_val % 2 == 0:
            c_val = c_val + 1 if c_val < state["chord_max"] else c_val - 1
        params[state["chord_param"]] = c_val
    if seg_per_wire is not None:
        seg_val = _clamp_int(seg_per_wire, state["seg_min"], state["seg_max"])
        if state.get("seg_odd") and seg_val % 2 == 0:
            seg_val = seg_val + 1 if seg_val < state["seg_max"] else seg_val - 1
        params[state["seg_param"]] = seg_val
    sec_param = state.get("secondary_param")
    if sec_param and secondary_count is not None:
        params[sec_param] = _clamp_int(
            secondary_count, state["sec_min"], state["sec_max"]
        )
    tert_param = state.get("tertiary_param")
    if tert_param and tertiary_count is not None:
        params[tert_param] = _clamp_int(
            tertiary_count, state["tert_min"], state["tert_max"]
        )

    builder = getattr(builders, f"build_{tpl}")
    rebuilt_doc = builder(float(par["design_freq_hz"]), **params)
    rebuilt_dict = rebuilt_doc.to_dict()

    new_ant = rebuilt_dict["antennas"][0]
    new_wires = copy.deepcopy(new_ant["wires"])
    new_sources = copy.deepcopy(new_ant["sources"])

    scale = float(par.get("scale", 1.0))
    if scale != 1.0:
        for w in new_wires:
            for key in ("p1", "p2"):
                w[key]["x"] *= scale
                w[key]["y"] *= scale
                w[key]["z"] *= scale
            if float(w.get("radius_mm", 0.0)) != 0.0:
                w["radius_mm"] = float(w["radius_mm"]) * scale

    rot = par.get("rotation_deg")
    if rot:
        for w in new_wires:
            for key in ("p1", "p2"):
                w[key]["x"], w[key]["y"], w[key]["z"] = _rotate_point(
                    (w[key]["x"], w[key]["y"], w[key]["z"]), rot
                )

    off = par.get("offset_m")
    if off:
        dx, dy, dz = (float(v) for v in off)
        for w in new_wires:
            for key in ("p1", "p2"):
                w[key]["x"] += dx
                w[key]["y"] += dy
                w[key]["z"] += dz

    if out.get("ground", {}).get("mode", "free") != "free" and ant.get("wires"):
        old_min_z = min(
            min(float(w["p1"]["z"]), float(w["p2"]["z"])) for w in ant["wires"]
        )
        new_min_z = min(
            min(float(w["p1"]["z"]), float(w["p2"]["z"])) for w in new_wires
        )
        dz = old_min_z - new_min_z
        for w in new_wires:
            w["p1"]["z"] += dz
            w["p2"]["z"] += dz

    ant["wires"] = new_wires
    ant["sources"] = new_sources

    if ant.get("loads"):
        valid_ids = {int(w["id"]) for w in new_wires}
        ant["loads"] = [
            ld for ld in ant["loads"] if int(ld.get("wire", -1)) in valid_ids
        ]

    ant["parametric"]["params"] = params
    return out
