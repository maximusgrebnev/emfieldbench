"""Headless real-world antenna element editing & stepped-tube builders.

Pure-Python / NumPy geometry utilities (zero Qt / VTK imports — strict
headless-core rule). All structural operations return plain document dicts
ready for the shared ``AntennaDocument.from_dict`` + ``discretize_document``
guard chain, so every edit obeys exact-XYZ KCL junctions, thin-wire
segment-length guards (``Δ / a >= 8``), and odd center-pulse rules.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from .builders import C_M_PER_S

AXIS_NAMES = ("x", "y", "z")

#: Unit conversion multipliers to metres (for real-world element sizing).
LENGTH_UNIT_TO_M: dict[str, float] = {
    "m": 1.0,
    "cm": 0.01,
    "mm": 0.001,
}

__all__ = [
    "LENGTH_UNIT_TO_M",
    "add_attached_wire",
    "add_circle_ellipse_element",
    "add_conical_element",
    "add_loop_element",
    "add_parabolic_element",
    "add_spherical_element",
    "add_spiral_element",
    "add_star_element",
    "add_stepped_element",
    "add_straight_element",
    "add_template_element",
    "altitude_from_m",
    "altitude_to_m",
    "antenna_altitude_m",
    "antenna_ground_orientation",
    "antenna_physical_summary",
    "apply_ground_and_altitude",
    "auto_connect_endpoints",
    "auto_grid_step_m",
    "auto_segment_count",
    "delete_wire_by_id",
    "delete_wires_by_ids",
    "merge_wires_into_one",
    "parse_altitude_to_m",
    "resize_wire_real_dims",
    "rotate_antenna_3d",
    "scale_antenna_geometry",
    "scale_surface_params",
    "set_antenna_altitude_m",
    "set_antenna_orientation",
    "split_wires_into",
    "suggest_element_defaults",
    "transform_wire_cells",
    "update_wires_properties",
    "wavelength_m",
    "wire_real_dimensions",
]


def _unit_scale(doc_or_dict: Any) -> tuple[float, float]:
    """Return ``(coord_to_m, wavelength_m)`` for a document or raw dict."""
    if isinstance(doc_or_dict, dict):
        meta = doc_or_dict.get("meta", {})
        freq_hz = float(meta.get("freq_hz", 14.05e6))
        unit_mode = str(meta.get("unit_mode", "m"))
    else:
        freq_hz = float(doc_or_dict.meta.freq_hz)
        unit_mode = str(doc_or_dict.meta.unit_mode)
    lam = C_M_PER_S / max(freq_hz, 1.0)
    scale = lam if unit_mode == "lambda" else 1.0
    return scale, lam


def wire_real_dimensions(
    wire: dict[str, Any],
    *,
    unit_mode: str = "m",
    freq_hz: float = 14.05e6,
) -> dict[str, Any]:
    """Compute real-world physical dimensions for a wire dict."""
    lam = C_M_PER_S / max(float(freq_hz), 1.0)
    scale = lam if unit_mode == "lambda" else 1.0
    p1 = wire["p1"]
    p2 = wire["p2"]
    dx = (float(p2["x"]) - float(p1["x"])) * scale
    dy = (float(p2["y"]) - float(p1["y"])) * scale
    dz = (float(p2["z"]) - float(p1["z"])) * scale
    length_m = math.sqrt(dx * dx + dy * dy + dz * dz)
    r_mm = float(wire["radius_mm"])
    diam_mm = 2.0 * abs(r_mm)
    seg = int(wire.get("seg", 0))
    n_seg = seg if seg > 0 else max(1, int(round(length_m / (lam / 20.0))))
    seg_len_m = length_m / max(n_seg, 1)
    r_m = abs(r_mm) * 1e-3
    thin_ratio = (seg_len_m / r_m) if r_m > 0 else float("inf")
    horiz = math.hypot(dx, dy)
    az_deg = math.degrees(math.atan2(dy, dx)) if horiz > 1e-12 else 0.0
    el_deg = math.degrees(math.atan2(dz, horiz)) if length_m > 1e-12 else 0.0
    cx = 0.5 * (float(p1["x"]) + float(p2["x"])) * scale
    cy = 0.5 * (float(p1["y"]) + float(p2["y"])) * scale
    cz = 0.5 * (float(p1["z"]) + float(p2["z"])) * scale
    return {
        "length_m": length_m,
        "length_cm": length_m * 100.0,
        "length_mm": length_m * 1000.0,
        "length_lambda": length_m / lam,
        "radius_mm": r_mm,
        "diameter_mm": diam_mm,
        "center_m": (cx, cy, cz),
        "min_z_m": min(float(p1["z"]), float(p2["z"])) * scale,
        "max_z_m": max(float(p1["z"]), float(p2["z"])) * scale,
        "azimuth_deg": az_deg,
        "elevation_deg": el_deg,
        "seg": seg,
        "seg_len_m": seg_len_m,
        "seg_len_lambda": seg_len_m / lam,
        "thin_wire_ratio": thin_ratio,
    }


def antenna_physical_summary(doc: Any) -> dict[str, Any]:
    """Compute overall real-world physical envelope & statistics for ``doc``."""
    dd = doc.to_dict() if hasattr(doc, "to_dict") else doc
    scale, lam = _unit_scale(dd)
    unit_mode = str(dd.get("meta", {}).get("unit_mode", "m"))
    freq_hz = float(dd.get("meta", {}).get("freq_hz", 14.05e6))
    wires = [w for a in dd.get("antennas", []) for w in a.get("wires", [])]
    if not wires:
        return {
            "n_wires": 0,
            "total_length_m": 0.0,
            "total_length_lambda": 0.0,
            "bbox_m": (0.0, 0.0, 0.0),
            "bbox_lambda": (0.0, 0.0, 0.0),
            "min_z_m": 0.0,
            "max_z_m": 0.0,
            "min_diam_mm": 0.0,
            "max_diam_mm": 0.0,
            "n_junctions": 0,
            "wavelength_m": lam,
        }

    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    diams: list[float] = []
    tot_len = 0.0
    ep_counts: dict[tuple[float, float, float], int] = {}
    for w in wires:
        info = wire_real_dimensions(w, unit_mode=unit_mode, freq_hz=freq_hz)
        tot_len += info["length_m"]
        diams.append(info["diameter_mm"])
        for pt_k in ("p1", "p2"):
            pt = w[pt_k]
            x, y, z = float(pt["x"]), float(pt["y"]), float(pt["z"])
            xs.append(x * scale)
            ys.append(y * scale)
            zs.append(z * scale)
            key = (x, y, z)
            ep_counts[key] = ep_counts.get(key, 0) + 1

    wx = max(xs) - min(xs)
    wy = max(ys) - min(ys)
    wz = max(zs) - min(zs)
    n_junc = sum(1 for c in ep_counts.values() if c >= 2)
    return {
        "n_wires": len(wires),
        "total_length_m": tot_len,
        "total_length_lambda": tot_len / lam,
        "bbox_m": (wx, wy, wz),
        "bbox_lambda": (wx / lam, wy / lam, wz / lam),
        "min_z_m": min(zs),
        "max_z_m": max(zs),
        "min_diam_mm": min(diams),
        "max_diam_mm": max(diams),
        "n_junctions": n_junc,
        "wavelength_m": lam,
    }


def auto_segment_count(
    length_m: float,
    diameter_mm: float,
    freq_hz: float,
    *,
    force_odd: bool = True,
    target_per_lambda: float = 24.0,
) -> int:
    """Choose a safe segment count honoring both ``Δ <= λ/10`` and
    thin-wire ratio ``Δ / a >= 8`` (returns >= 1, odd if ``force_odd``)."""
    lam = C_M_PER_S / max(float(freq_hz), 1.0)
    r_m = abs(float(diameter_mm)) * 0.5e-3
    max_by_thin = (int(math.floor(length_m / (8.5 * r_m)))
                   if r_m > 1e-12 else 99)
    max_by_thin = max(1, max_by_thin)
    desired = max(3, int(round(length_m / (lam / target_per_lambda))))
    n = min(desired, max_by_thin, 45)
    n = max(1, n)
    if force_odd and n % 2 == 0:
        n = n - 1 if n > 1 else 1
    return max(1, n)


def _direction_vector(orientation: str, az_deg: float = 0.0,
                      el_deg: float = 0.0) -> tuple[float, float, float]:
    o = orientation.strip().lower()
    if o == "x":
        return (1.0, 0.0, 0.0)
    if o == "y":
        return (0.0, 1.0, 0.0)
    if o == "z":
        return (0.0, 0.0, 1.0)
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    ce = math.cos(el)
    return (ce * math.cos(az), ce * math.sin(az), math.sin(el))


def _next_wire_id(dd: dict[str, Any]) -> int:
    wires = [w for a in dd.get("antennas", []) for w in a.get("wires", [])]
    return max((int(w["id"]) for w in wires), default=0) + 1


def _validate_pos(val: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return f


def resize_wire_real_dims(
    wire: dict[str, Any],
    *,
    length_m: float,
    diameter_mm: float,
    unit_mode: str = "m",
    freq_hz: float = 14.05e6,
    anchor: str = "center",
) -> dict[str, Any]:
    """Return a copy of ``wire`` resized to real-world ``length_m`` and
    ``diameter_mm`` while preserving orientation and ``anchor``
    (``'center'`` | ``'p1'`` | ``'p2'``)."""
    length_m = _validate_pos(length_m, "length_m")
    diameter_mm = _validate_pos(diameter_mm, "diameter_mm")
    lam = C_M_PER_S / max(float(freq_hz), 1.0)
    scale = lam if unit_mode == "lambda" else 1.0
    target_coord_len = length_m / scale

    out = copy.deepcopy(wire)
    p1 = [float(out["p1"][ax]) for ax in AXIS_NAMES]
    p2 = [float(out["p2"][ax]) for ax in AXIS_NAMES]
    vec = [p2[i] - p1[i] for i in range(3)]
    cur_len = math.sqrt(sum(v * v for v in vec))
    u = ([0.0, 1.0, 0.0] if cur_len <= 1e-12
         else [v / cur_len for v in vec])

    if anchor == "p1":
        np1 = p1
        np2 = [p1[i] + u[i] * target_coord_len for i in range(3)]
    elif anchor == "p2":
        np2 = p2
        np1 = [p2[i] - u[i] * target_coord_len for i in range(3)]
    else:
        mid = [0.5 * (p1[i] + p2[i]) for i in range(3)]
        half = 0.5 * target_coord_len
        np1 = [mid[i] - u[i] * half for i in range(3)]
        np2 = [mid[i] + u[i] * half for i in range(3)]

    for i, ax in enumerate(AXIS_NAMES):
        out["p1"][ax] = np1[i]
        out["p2"][ax] = np2[i]
    out["radius_mm"] = diameter_mm / 2.0
    return out


def add_straight_element(
    doc_dict: dict[str, Any],
    *,
    length_m: float,
    diameter_mm: float = 2.0,
    center_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    orientation: str = "Y",
    az_deg: float = 0.0,
    el_deg: float = 0.0,
    seg: int | None = None,
    auto_connect_tol_m: float = 0.0,
) -> tuple[dict[str, Any], list[int]]:
    """Append a real-world straight element to antenna 0."""
    length_m = _validate_pos(length_m, "length_m")
    diameter_mm = _validate_pos(diameter_mm, "diameter_mm")
    dd = copy.deepcopy(doc_dict)
    scale, _lam = _unit_scale(dd)
    freq_hz = float(dd["meta"]["freq_hz"])
    ux, uy, uz = _direction_vector(orientation, az_deg, el_deg)
    cx, cy, cz = (float(center_m[0]), float(center_m[1]), float(center_m[2]))
    half = 0.5 * length_m
    p1 = {
        "x": (cx - ux * half) / scale,
        "y": (cy - uy * half) / scale,
        "z": (cz - uz * half) / scale,
    }
    p2 = {
        "x": (cx + ux * half) / scale,
        "y": (cy + uy * half) / scale,
        "z": (cz + uz * half) / scale,
    }
    n_seg = (int(seg) if (seg is not None and int(seg) != 0)
             else auto_segment_count(length_m, diameter_mm, freq_hz,
                                     force_odd=True))
    wid = _next_wire_id(dd)
    dd["antennas"][0]["wires"].append({
        "id": wid,
        "p1": p1,
        "p2": p2,
        "radius_mm": diameter_mm / 2.0,
        "seg": n_seg,
    })
    if auto_connect_tol_m > 0.0:
        dd, _ = auto_connect_endpoints(dd, tolerance_m=auto_connect_tol_m)
    return dd, [wid]


def add_attached_wire(
    doc_dict: dict[str, Any],
    *,
    attach_wire_id: int,
    attach_end: int = 1,
    length_m: float,
    diameter_mm: float = 2.0,
    orientation: str = "custom",
    az_deg: float = 0.0,
    el_deg: float = 0.0,
    seg: int | None = None,
) -> tuple[dict[str, Any], list[int]]:
    """Add a wire starting at the EXACT XYZ of an existing wire endpoint,
    forming a guaranteed KCL junction."""
    length_m = _validate_pos(length_m, "length_m")
    diameter_mm = _validate_pos(diameter_mm, "diameter_mm")
    dd = copy.deepcopy(doc_dict)
    scale, _lam = _unit_scale(dd)
    freq_hz = float(dd["meta"]["freq_hz"])

    anchor_pt = None
    for a in dd.get("antennas", []):
        for w in a.get("wires", []):
            if int(w["id"]) == int(attach_wire_id):
                anchor_pt = dict(w["p1"] if int(attach_end) == 0 else w["p2"])
                break
    if anchor_pt is None:
        raise ValueError(f"attach_wire_id {attach_wire_id} not found")

    ux, uy, uz = _direction_vector(orientation, az_deg, el_deg)
    d_coord = length_m / scale
    p2 = {
        "x": float(anchor_pt["x"]) + ux * d_coord,
        "y": float(anchor_pt["y"]) + uy * d_coord,
        "z": float(anchor_pt["z"]) + uz * d_coord,
    }
    n_seg = (int(seg) if (seg is not None and int(seg) != 0)
             else auto_segment_count(length_m, diameter_mm, freq_hz,
                                     force_odd=False))
    wid = _next_wire_id(dd)
    dd["antennas"][0]["wires"].append({
        "id": wid,
        "p1": anchor_pt,
        "p2": p2,
        "radius_mm": diameter_mm / 2.0,
        "seg": n_seg,
    })
    return dd, [wid]


def add_stepped_element(
    doc_dict: dict[str, Any],
    sections: list[dict[str, Any]],
    *,
    center_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    orientation: str = "Y",
    az_deg: float = 0.0,
    el_deg: float = 0.0,
    symmetric: bool = True,
    attach_wire_id: int | None = None,
    attach_end: int = 1,
    auto_connect_tol_m: float = 0.0,
) -> tuple[dict[str, Any], list[int]]:
    """Build and auto-connect a telescoping stepped-diameter element.

    ``sections`` is an ordered list from center/base outward:
    ``[{"length_m": float, "diameter_mm": float, "seg": int | None}, ...]``.

    - When ``symmetric=True``: section 0 spans ``[-L0/2, +L0/2]`` centered on
      ``center_m`` (odd segments so it can be center-fed `C0`), and sections
      ``1..k`` extend identically on BOTH ``-dir`` and ``+dir`` sides with
      **exact shared XYZ junctions** between every adjacent pair!
    - When ``symmetric=False``: sections ``0..k`` chain end-to-end along
      ``+dir`` starting at ``center_m`` (or at the exact endpoint of
      ``attach_wire_id`` if given) with exact shared XYZ junctions.
    """
    if not sections:
        raise ValueError("stepped element requires at least one section")
    clean_secs: list[dict[str, Any]] = []
    for idx, s in enumerate(sections):
        lm = _validate_pos(s["length_m"], f"section[{idx}].length_m")
        dm = _validate_pos(s["diameter_mm"], f"section[{idx}].diameter_mm")
        sg = s.get("seg")
        clean_secs.append({
            "length_m": lm,
            "diameter_mm": dm,
            "seg": int(sg) if (sg is not None and int(sg) != 0) else None,
        })

    dd = copy.deepcopy(doc_dict)
    scale, _lam = _unit_scale(dd)
    freq_hz = float(dd["meta"]["freq_hz"])
    ux, uy, uz = _direction_vector(orientation, az_deg, el_deg)

    # Determine starting origin in project coordinates
    if attach_wire_id is not None and not symmetric:
        origin = None
        for a in dd.get("antennas", []):
            for w in a.get("wires", []):
                if int(w["id"]) == int(attach_wire_id):
                    pt = w["p1"] if int(attach_end) == 0 else w["p2"]
                    origin = (float(pt["x"]), float(pt["y"]), float(pt["z"]))
                    break
        if origin is None:
            raise ValueError(f"attach_wire_id {attach_wire_id} not found")
    else:
        origin = (
            float(center_m[0]) / scale,
            float(center_m[1]) / scale,
            float(center_m[2]) / scale,
        )

    def _pt_along(dist_m: float) -> dict[str, float]:
        d = dist_m / scale
        return {
            "x": origin[0] + ux * d,
            "y": origin[1] + uy * d,
            "z": origin[2] + uz * d,
        }

    wid = _next_wire_id(dd)
    added_ids: list[int] = []
    new_wires: list[dict[str, Any]] = []

    if symmetric:
        # Section 0 sits symmetrically across center (-L0/2 .. +L0/2)
        s0 = clean_secs[0]
        h0 = 0.5 * s0["length_m"]
        pt_neg = _pt_along(-h0)
        pt_pos = _pt_along(+h0)
        seg0 = (s0["seg"] if s0["seg"] is not None
                else auto_segment_count(s0["length_m"], s0["diameter_mm"],
                                        freq_hz, force_odd=True))
        new_wires.append({
            "id": wid,
            "p1": dict(pt_neg),
            "p2": dict(pt_pos),
            "radius_mm": s0["diameter_mm"] / 2.0,
            "seg": seg0,
        })
        added_ids.append(wid)
        wid += 1

        # Outer sections mirror on both +dir and -dir, reusing exact endpoints
        cur_pos_d = h0
        cur_neg_d = -h0
        prev_pos_pt = pt_pos
        prev_neg_pt = pt_neg
        for sec in clean_secs[1:]:
            lm = sec["length_m"]
            dm = sec["diameter_mm"]
            sg = (sec["seg"] if sec["seg"] is not None
                  else auto_segment_count(lm, dm, freq_hz, force_odd=False))
            cur_pos_d += lm
            next_pos_pt = _pt_along(cur_pos_d)
            new_wires.append({
                "id": wid,
                "p1": dict(prev_pos_pt),
                "p2": dict(next_pos_pt),
                "radius_mm": dm / 2.0,
                "seg": sg,
            })
            added_ids.append(wid)
            wid += 1
            prev_pos_pt = next_pos_pt

            cur_neg_d -= lm
            next_neg_pt = _pt_along(cur_neg_d)
            new_wires.append({
                "id": wid,
                "p1": dict(prev_neg_pt),
                "p2": dict(next_neg_pt),
                "radius_mm": dm / 2.0,
                "seg": sg,
            })
            added_ids.append(wid)
            wid += 1
            prev_neg_pt = next_neg_pt
    else:
        # 1-sided telescoping chain from origin along +dir
        cur_d = 0.0
        prev_pt = {"x": origin[0], "y": origin[1], "z": origin[2]}
        for sec in clean_secs:
            lm = sec["length_m"]
            dm = sec["diameter_mm"]
            sg = (sec["seg"] if sec["seg"] is not None
                  else auto_segment_count(lm, dm, freq_hz, force_odd=False))
            cur_d += lm
            next_pt = _pt_along(cur_d)
            new_wires.append({
                "id": wid,
                "p1": dict(prev_pt),
                "p2": dict(next_pt),
                "radius_mm": dm / 2.0,
                "seg": sg,
            })
            added_ids.append(wid)
            wid += 1
            prev_pt = next_pt

    dd["antennas"][0]["wires"].extend(new_wires)
    if auto_connect_tol_m > 0.0:
        dd, _ = auto_connect_endpoints(dd, tolerance_m=auto_connect_tol_m)
    return dd, added_ids



def auto_connect_endpoints(
    doc_dict: dict[str, Any],
    *,
    tolerance_m: float = 0.05,
) -> tuple[dict[str, Any], int]:
    """Snap disconnected wire endpoints within ``tolerance_m`` to exact-XYZ
    shared coordinates (preferring lower wire IDs as anchor targets).

    Never collapses two endpoints of the same wire. Returns
    ``(updated_doc_dict, n_endpoints_snapped)``.
    """
    tol_m = _validate_pos(tolerance_m, "tolerance_m")
    dd = copy.deepcopy(doc_dict)
    scale, _lam = _unit_scale(dd)
    tol_coord = tol_m / scale

    # Collect references sorted by wire id ascending so lower IDs stay anchored
    refs: list[tuple[int, dict[str, Any], str]] = []
    for a in dd.get("antennas", []):
        for w in a.get("wires", []):
            wid = int(w["id"])
            refs.append((wid, w, "p1"))
            refs.append((wid, w, "p2"))
    refs.sort(key=lambda r: (r[0], 0 if r[2] == "p1" else 1))

    snapped = 0
    for i in range(len(refs)):
        wid_i, wi, pk_i = refs[i]
        pi = wi[pk_i]
        best_d = tol_coord
        best_pt = None
        for j in range(i):
            wid_j, wj, pk_j = refs[j]
            if wid_j == wid_i:
                continue
            pj = wj[pk_j]
            dx = float(pi["x"]) - float(pj["x"])
            dy = float(pi["y"]) - float(pj["y"])
            dz = float(pi["z"]) - float(pj["z"])
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            if 0.0 < d <= best_d:
                best_d = d
                best_pt = pj
        if best_pt is not None:
            for ax in AXIS_NAMES:
                pi[ax] = float(best_pt[ax])
            snapped += 1

    return dd, snapped


def _nice_125(val: float) -> float:
    """Round a positive float to the nearest clean 1 / 2 / 5 × 10^k step."""
    if not math.isfinite(val) or val <= 0.0:
        return 0.1
    exp = math.floor(math.log10(val))
    base = 10.0 ** exp
    frac = val / base
    if frac < 1.5:
        m = 1.0
    elif frac < 3.5:
        m = 2.0
    elif frac < 7.5:
        m = 5.0
    else:
        m = 10.0
    return float(round(m * base, max(0, -exp + 2)))


def auto_grid_step_m(doc_or_dict: Any) -> float:
    """Choose a clean 1-2-5 grid net step (in project units) adapted to the
    antenna's actual size — fine mm/cm steps for UHF/microwave, 0.2–1 m for HF.
    """
    dd = doc_or_dict.to_dict() if hasattr(doc_or_dict, "to_dict") else doc_or_dict
    scale, lam = _unit_scale(dd)
    wires = [w for a in dd.get("antennas", []) for w in a.get("wires", [])]
    if not wires:
        return max(0.001, min(5.0, _nice_125(0.05 * lam / scale)))

    xs, ys, zs, lens = [], [], [], []
    for w in wires:
        p1, p2 = w["p1"], w["p2"]
        xs.extend([float(p1["x"]), float(p2["x"])])
        ys.extend([float(p1["y"]), float(p2["y"])])
        zs.extend([float(p1["z"]), float(p2["z"])])
        d = math.sqrt((float(p2["x"]) - float(p1["x"])) ** 2
                      + (float(p2["y"]) - float(p1["y"])) ** 2
                      + (float(p2["z"]) - float(p1["z"])) ** 2)
        if d > 0:
            lens.append(d)
    span = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))
    lens.sort()
    med_len = lens[len(lens) // 2] if lens else (0.5 * lam / scale)
    # Use the smaller characteristic scale between overall span and ~2x median
    # element so long-boom UHF Yagis still get crisp cm-scale net cells!
    ref = max(min(span, 2.5 * med_len), med_len, 1e-3)
    return max(0.001, min(5.0, _nice_125(ref / 14.0)))


def suggest_element_defaults(doc_or_dict: Any) -> dict[str, Any]:
    """Inspect existing antenna elements and suggest physically coherent
    real-world sizes, units, diameters, height, boom offset, and stepped
    tube sections for adding a new element."""
    dd = doc_or_dict.to_dict() if hasattr(doc_or_dict, "to_dict") else doc_or_dict
    scale, lam = _unit_scale(dd)
    unit_mode = str(dd.get("meta", {}).get("unit_mode", "m"))
    freq_hz = float(dd.get("meta", {}).get("freq_hz", 14.05e6))
    wires = [w for a in dd.get("antennas", []) for w in a.get("wires", [])]

    if not wires:
        ref_len = 0.4745 * lam
        unit = "mm" if ref_len < 0.08 else ("cm" if ref_len < 1.5 else "m")
        diam_mm = max(0.4, min(20.0, round(ref_len * 0.4, 1)))
        return {
            "unit": unit,
            "length_m": ref_len,
            "director_length_m": 0.95 * ref_len,
            "branch_length_m": 0.25 * lam,
            "loop_side_m": 0.25 * lam,
            "diameter_mm": diam_mm,
            "orientation": "Y",
            "center_m": (0.15 * lam, 0.0, 0.0),
            "snap_tol_m": max(0.002, min(0.05, 0.02 * ref_len)),
            "grid_step": auto_grid_step_m(dd),
            "stepped_sections": _scaled_stepped_sections(
                ref_len, diam_mm, freq_hz),
            "wavelength_m": lam,
        }

    lens: list[float] = []
    diams: list[float] = []
    cx_list: list[float] = []
    cy_list: list[float] = []
    cz_list: list[float] = []
    axis_weights = [0.0, 0.0, 0.0]
    for w in wires:
        info = wire_real_dimensions(w, unit_mode=unit_mode, freq_hz=freq_hz)
        if info["length_m"] > 1e-6:
            lens.append(info["length_m"])
        diams.append(info["diameter_mm"])
        cx, cy, cz = info["center_m"]
        cx_list.append(cx)
        cy_list.append(cy)
        cz_list.append(cz)
        axis_weights[0] += abs(float(w["p2"]["x"]) - float(w["p1"]["x"])) * scale
        axis_weights[1] += abs(float(w["p2"]["y"]) - float(w["p1"]["y"])) * scale
        axis_weights[2] += abs(float(w["p2"]["z"]) - float(w["p1"]["z"])) * scale

    lens.sort()
    diams.sort()
    cz_list.sort()
    cy_list.sort()
    med_len = lens[len(lens) // 2] if lens else (0.4745 * lam)
    med_diam = diams[len(diams) // 2] if diams else 2.0
    med_z = cz_list[len(cz_list) // 2]
    med_y = cy_list[len(cy_list) // 2]

    dom_idx = max(range(3), key=lambda i: axis_weights[i])
    orientation = ("X", "Y", "Z")[dom_idx]

    # Pick next clean offset perpendicular to dominant axis so the new element
    # doesn't land right on top of an existing wire
    offset_step = max(0.12 * lam, min(0.25 * lam, 0.30 * med_len))
    if orientation == "Y":
        # Classic Yagi/dipole along Y -> step forward along +X boom
        x_sorted = sorted(set(round(v, 5) for v in cx_list))
        if len(x_sorted) >= 2:
            gaps = [x_sorted[i + 1] - x_sorted[i]
                    for i in range(len(x_sorted) - 1)
                    if x_sorted[i + 1] - x_sorted[i] > 1e-4]
            if gaps:
                offset_step = gaps[-1]
        center_m = (max(cx_list) + offset_step, med_y, med_z)
    elif orientation == "X":
        center_m = (cx_list[len(cx_list) // 2], max(cy_list) + offset_step, med_z)
    else:  # Vertical (Z) -> step along +X
        center_m = (max(cx_list) + offset_step, med_y, med_z)

    unit = "mm" if med_len < 0.08 else ("cm" if med_len < 1.5 else "m")
    snap_tol = max(0.002, min(0.05, 0.025 * med_len))
    return {
        "unit": unit,
        "length_m": med_len,
        "director_length_m": 0.95 * med_len,
        "branch_length_m": max(0.01, min(0.25 * lam, 0.5 * med_len)),
        "loop_side_m": max(0.01, min(0.26 * lam, med_len)),
        "diameter_mm": med_diam,
        "orientation": orientation,
        "center_m": center_m,
        "snap_tol_m": snap_tol,
        "grid_step": auto_grid_step_m(dd),
        "stepped_sections": _scaled_stepped_sections(
            med_len, med_diam, freq_hz),
        "wavelength_m": lam,
    }


def _scaled_stepped_sections(
    total_len_m: float, base_diam_mm: float, freq_hz: float,
) -> list[dict[str, float]]:
    """Build a physically coherent 3-step symmetric tube profile totaling
    ``total_len_m``, clamped so every section respects thin-wire Δ/a >= 8."""
    # Center section 26% of total, mid 19% each side, tip 18% each side => 100%
    l0 = total_len_m * 0.26
    l1 = total_len_m * 0.19
    l2 = total_len_m * 0.18
    # Keep tube diameters proportional to antenna scale & safe vs segment length
    max_safe_d0 = max(0.6, (l0 / 12.0) * 1000.0)
    d0 = min(max(base_diam_mm * 2.0, base_diam_mm + 1.0), max_safe_d0, 40.0)
    d1 = max(0.4, round(d0 * 0.78, 2))
    d2 = max(0.3, round(d0 * 0.58, 2))
    d0 = max(0.5, round(d0, 2))
    return [
        {"length_m": l0, "diameter_mm": d0},
        {"length_m": l1, "diameter_mm": d1},
        {"length_m": l2, "diameter_mm": d2},
    ]


def add_loop_element(
    doc_dict: dict[str, Any],
    *,
    side_m: float,
    diameter_mm: float = 2.0,
    center_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    plane: str = "YZ",
    shape: str = "square",
    seg: int | None = None,
) -> tuple[dict[str, Any], list[int]]:
    """Append a closed square (4-wire) or equilateral delta (3-wire) loop
    with exact-XYZ shared corners."""
    side_m = _validate_pos(side_m, "side_m")
    diameter_mm = _validate_pos(diameter_mm, "diameter_mm")
    dd = copy.deepcopy(doc_dict)
    scale, _lam = _unit_scale(dd)
    freq_hz = float(dd["meta"]["freq_hz"])
    cx, cy, cz = (float(center_m[0]), float(center_m[1]), float(center_m[2]))
    half = 0.5 * side_m

    if shape.strip().lower() == "delta":
        h_tri = side_m * math.sqrt(3.0) / 2.0
        pts_2d = [(-half, -h_tri / 3.0), (half, -h_tri / 3.0),
                  (0.0, 2.0 * h_tri / 3.0)]
    else:
        pts_2d = [(-half, -half), (half, -half), (half, half), (-half, half)]

    pl = plane.strip().upper()
    pts_3d = []
    for u, v in pts_2d:
        if pl == "XY":
            p = (cx + u, cy + v, cz)
        elif pl == "XZ":
            p = (cx + u, cy, cz + v)
        else:  # YZ
            p = (cx, cy + u, cz + v)
        pts_3d.append({"x": p[0] / scale, "y": p[1] / scale, "z": p[2] / scale})

    n_seg = (int(seg) if (seg is not None and int(seg) != 0)
             else auto_segment_count(side_m, diameter_mm, freq_hz,
                                     force_odd=True))
    wid = _next_wire_id(dd)
    added_ids: list[int] = []
    n_sides = len(pts_3d)
    for i in range(n_sides):
        dd["antennas"][0]["wires"].append({
            "id": wid,
            "p1": dict(pts_3d[i]),
            "p2": dict(pts_3d[(i + 1) % n_sides]),
            "radius_mm": diameter_mm / 2.0,
            "seg": n_seg,
        })
        added_ids.append(wid)
        wid += 1
    return dd, added_ids


def delete_wire_by_id(doc_dict: dict[str, Any], wire_id: int) -> dict[str, Any]:
    """Return a copy of ``doc_dict`` with ``wire_id`` removed (guards decide
    whether removal is valid, e.g. refusing feed/sole-wire deletion)."""
    dd = copy.deepcopy(doc_dict)
    for a in dd.get("antennas", []):
        a["wires"] = [w for w in a.get("wires", [])
                      if int(w["id"]) != int(wire_id)]
    return dd


def _plane_offset_3d(
    plane: str, cx: float, cy: float, cz: float, u: float, v: float,
) -> tuple[float, float, float]:
    pl = plane.strip().upper()
    if pl == "XY":
        return (cx + u, cy + v, cz)
    if pl == "XZ":
        return (cx + u, cy, cz + v)
    return (cx, cy + u, cz + v)  # YZ


def _axis_frame(axis: str) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]:
    """Return orthonormal ``(ax_dir, u_dir, v_dir)`` for signed axis string
    ``'+X'|'-X'|'+Y'|'-Y'|'+Z'|'-Z'`` (or bare ``'X'|'Y'|'Z'``)."""
    a = axis.strip().upper()
    if a in ("X", "+X"):
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    if a == "-X":
        return ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    if a in ("Y", "+Y"):
        return ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    if a == "-Y":
        return ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    if a == "-Z":
        return ((0.0, 0.0, -1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    return ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))


def _pt_from_frame(
    center: tuple[float, float, float],
    frame: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ],
    along: float, u: float, v: float, scale: float,
) -> dict[str, float]:
    ax, ud, vd = frame
    cx, cy, cz = center
    return {
        "x": (cx + ax[0] * along + ud[0] * u + vd[0] * v) / scale,
        "y": (cy + ax[1] * along + ud[1] * u + vd[1] * v) / scale,
        "z": (cz + ax[2] * along + ud[2] * u + vd[2] * v) / scale,
    }


def _chord_seg(
    p1: dict[str, float], p2: dict[str, float],
    scale: float, diameter_mm: float, freq_hz: float,
    seg: int | None, *, min_seg: int = 2, force_odd: bool = False,
) -> int:
    dx = (p2["x"] - p1["x"]) * scale
    dy = (p2["y"] - p1["y"]) * scale
    dz = (p2["z"] - p1["z"]) * scale
    length_m = math.sqrt(dx * dx + dy * dy + dz * dz)
    if seg is not None and int(seg) > 0:
        return int(seg)
    r_m = abs(float(diameter_mm)) * 0.5e-3
    max_thin = (max(1, int(math.floor(length_m / (8.5 * r_m))))
                if r_m > 1e-12 else 45)
    n = auto_segment_count(length_m, diameter_mm, freq_hz,
                           force_odd=force_odd)
    n = max(min(min_seg, max_thin), n)
    if force_odd and n % 2 == 0:
        n = n - 1 if n > 1 else 1
    return max(1, min(n, max_thin))


def add_circle_ellipse_element(
    doc_dict: dict[str, Any],
    *,
    rx_m: float,
    ry_m: float | None = None,
    sides: int = 16,
    diameter_mm: float = 2.0,
    center_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    plane: str = "YZ",
    seg: int | None = None,
    auto_connect_tol_m: float = 0.0,
) -> tuple[dict[str, Any], list[int]]:
    """Append a closed N-gon circular (``ry_m == rx_m``) or elliptic
    (``ry_m != rx_m``) wire loop with exact-XYZ shared vertices."""
    rx_m = _validate_pos(rx_m, "rx_m")
    ry_m = rx_m if ry_m is None else _validate_pos(ry_m, "ry_m")
    diameter_mm = _validate_pos(diameter_mm, "diameter_mm")
    if isinstance(sides, bool) or int(sides) < 6:
        raise ValueError(f"sides must be >= 6, got {sides!r}")
    n_sides = int(sides)
    dd = copy.deepcopy(doc_dict)
    scale, _lam = _unit_scale(dd)
    freq_hz = float(dd["meta"]["freq_hz"])
    cx, cy, cz = (float(center_m[0]), float(center_m[1]), float(center_m[2]))
    ang0 = -0.5 * math.pi - math.pi / n_sides
    pts = []
    for k in range(n_sides):
        ang = ang0 + 2.0 * math.pi * k / n_sides
        p = _plane_offset_3d(
            plane, cx, cy, cz, rx_m * math.cos(ang), ry_m * math.sin(ang),
        )
        pts.append({"x": p[0] / scale, "y": p[1] / scale, "z": p[2] / scale})

    wid = _next_wire_id(dd)
    added_ids: list[int] = []
    for k in range(n_sides):
        p1, p2 = pts[k], pts[(k + 1) % n_sides]
        n_s = _chord_seg(p1, p2, scale, diameter_mm, freq_hz, seg,
                         min_seg=3 if k == 0 else 2, force_odd=(k == 0))
        dd["antennas"][0]["wires"].append({
            "id": wid, "p1": dict(p1), "p2": dict(p2),
            "radius_mm": diameter_mm / 2.0, "seg": n_s,
        })
        added_ids.append(wid)
        wid += 1
    if auto_connect_tol_m > 0.0:
        dd, _ = auto_connect_endpoints(dd, tolerance_m=auto_connect_tol_m)
    return dd, added_ids



def add_star_element(
    doc_dict: dict[str, Any],
    *,
    r_outer_m: float,
    r_inner_m: float,
    points: int = 3,
    diameter_mm: float = 2.0,
    center_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    plane: str = "XY",
    seg: int | None = None,
    auto_connect_tol_m: float = 0.0,
) -> tuple[dict[str, Any], list[int]]:
    """Append a realistic open-center radial multi-dipole star (central feed
    bridge + ``2 * points`` straight radiating dipole arms)."""
    r_outer_m = _validate_pos(r_outer_m, "r_outer_m")
    r_inner_m = _validate_pos(r_inner_m, "r_inner_m")
    if r_inner_m >= r_outer_m:
        raise ValueError("r_inner_m must be < r_outer_m")
    diameter_mm = _validate_pos(diameter_mm, "diameter_mm")
    if isinstance(points, bool) or int(points) < 2:
        raise ValueError(f"points must be >= 2, got {points!r}")
    n_pts = int(points)
    dd = copy.deepcopy(doc_dict)
    scale, _lam = _unit_scale(dd)
    freq_hz = float(dd["meta"]["freq_hz"])
    cx, cy, cz = (float(center_m[0]), float(center_m[1]), float(center_m[2]))

    def _pt(u: float, v: float) -> dict[str, float]:
        p = _plane_offset_3d(plane, cx, cy, cz, u, v)
        return {"x": p[0] / scale, "y": p[1] / scale, "z": p[2] / scale}

    p_l = _pt(-r_inner_m, 0.0)
    p_r = _pt(+r_inner_m, 0.0)
    arm_len = max(r_outer_m - r_inner_m, 1e-3)
    wid = _next_wire_id(dd)
    added_ids: list[int] = []

    # Central open feed bridge
    n_feed = _chord_seg(
        p_l, p_r, scale, diameter_mm, freq_hz, None, min_seg=3, force_odd=True
    )
    dd["antennas"][0]["wires"].append({
        "id": wid, "p1": dict(p_l), "p2": dict(p_r),
        "radius_mm": diameter_mm / 2.0, "seg": n_feed,
    })
    added_ids.append(wid)
    wid += 1

    # 2 * n_pts straight radial dipole arms fanning out from the open center
    fan_span = math.radians(120.0)
    for k in range(n_pts):
        ang = (
            0.0 if n_pts == 1
            else (-0.5 * fan_span + fan_span * k / (n_pts - 1))
        )
        du = arm_len * math.cos(ang)
        dv = arm_len * math.sin(ang)
        tip_r = _pt(+r_inner_m + du, dv)
        tip_l = _pt(-r_inner_m - du, dv)
        for a, b in ((p_r, tip_r), (p_l, tip_l)):
            n_s = _chord_seg(
                a, b, scale, diameter_mm, freq_hz, seg, min_seg=5, force_odd=False
            )
            dd["antennas"][0]["wires"].append({
                "id": wid, "p1": dict(a), "p2": dict(b),
                "radius_mm": diameter_mm / 2.0, "seg": n_s,
            })
            added_ids.append(wid)
            wid += 1
    if auto_connect_tol_m > 0.0:
        dd, _ = auto_connect_endpoints(dd, tolerance_m=auto_connect_tol_m)
    return dd, added_ids



def add_spiral_element(
    doc_dict: dict[str, Any],
    *,
    r_inner_m: float,
    r_outer_m: float,
    turns: float = 2.0,
    height_m: float = 0.0,
    segs_per_turn: int = 8,
    diameter_mm: float = 2.0,
    center_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    axis: str = "+Z",
    seg: int | None = None,
    auto_connect_tol_m: float = 0.0,
) -> tuple[dict[str, Any], list[int]]:
    """Append a continuous wired spiral (``height_m == 0``), conical spiral
    (``height_m > 0, r_outer != r_inner``), or 3D cylindrical helix
    (``height_m > 0, r_outer == r_inner``) along ``axis``."""
    r_inner_m = _validate_pos(r_inner_m, "r_inner_m")
    r_outer_m = _validate_pos(r_outer_m, "r_outer_m")
    turns = _validate_pos(turns, "turns")
    if turns < 0.25:
        raise ValueError(f"turns must be >= 0.25, got {turns!r}")
    h_m = float(height_m)
    if not math.isfinite(h_m) or h_m < 0.0:
        raise ValueError(f"height_m must be finite >= 0, got {height_m!r}")
    diameter_mm = _validate_pos(diameter_mm, "diameter_mm")
    if isinstance(segs_per_turn, bool) or int(segs_per_turn) < 6:
        raise ValueError("segs_per_turn must be >= 6")
    dd = copy.deepcopy(doc_dict)
    scale, _lam = _unit_scale(dd)
    freq_hz = float(dd["meta"]["freq_hz"])
    frame = _axis_frame(axis)
    ctr = (float(center_m[0]), float(center_m[1]), float(center_m[2]))
    n_steps = max(4, int(round(turns * int(segs_per_turn))))

    pts = []
    for i in range(n_steps + 1):
        t = i / n_steps
        ang = 2.0 * math.pi * turns * t
        r = r_inner_m + (r_outer_m - r_inner_m) * t
        pts.append(_pt_from_frame(
            ctr, frame, h_m * t, r * math.cos(ang), r * math.sin(ang), scale,
        ))

    wid = _next_wire_id(dd)
    added_ids: list[int] = []
    for i in range(n_steps):
        p1, p2 = pts[i], pts[i + 1]
        n_s = _chord_seg(p1, p2, scale, diameter_mm, freq_hz, seg, min_seg=2)
        dd["antennas"][0]["wires"].append({
            "id": wid, "p1": dict(p1), "p2": dict(p2),
            "radius_mm": diameter_mm / 2.0, "seg": n_s,
        })
        added_ids.append(wid)
        wid += 1
    if auto_connect_tol_m > 0.0:
        dd, _ = auto_connect_endpoints(dd, tolerance_m=auto_connect_tol_m)
    return dd, added_ids



def add_parabolic_element(
    doc_dict: dict[str, Any],
    *,
    diameter_m: float,
    focal_ratio: float = 0.45,
    n_ribs: int = 8,
    n_rings: int = 3,
    diameter_mm: float = 2.0,
    center_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    axis: str = "+X",
    seg: int | None = None,
    auto_connect_tol_m: float = 0.0,
) -> tuple[dict[str, Any], list[int]]:
    """Append a 3D parabolic wire-grid reflector dish with vertex at
    ``center_m``, opening along ``axis`` (``+X/-X/+Y/-Y/+Z/-Z``)."""
    diameter_m = _validate_pos(diameter_m, "diameter_m")
    focal_ratio = _validate_pos(focal_ratio, "focal_ratio")
    if not (0.2 <= focal_ratio <= 1.5):
        raise ValueError("focal_ratio must be in [0.2, 1.5]")
    diameter_mm = _validate_pos(diameter_mm, "diameter_mm")
    if isinstance(n_ribs, bool) or int(n_ribs) < 4:
        raise ValueError("n_ribs must be >= 4")
    if isinstance(n_rings, bool) or int(n_rings) < 2:
        raise ValueError("n_rings must be >= 2")
    nr, ng = int(n_ribs), int(n_rings)
    dd = copy.deepcopy(doc_dict)
    scale, _lam = _unit_scale(dd)
    freq_hz = float(dd["meta"]["freq_hz"])
    frame = _axis_frame(axis)
    ctr = (float(center_m[0]), float(center_m[1]), float(center_m[2]))
    r_max = 0.5 * diameter_m
    focal_m = focal_ratio * diameter_m

    v0 = _pt_from_frame(ctr, frame, 0.0, 0.0, 0.0, scale)
    rings: list[list[dict[str, float]]] = []
    for r_idx in range(1, ng + 1):
        rho = r_max * r_idx / ng
        along = (rho * rho) / (4.0 * focal_m)
        rings.append([
            _pt_from_frame(
                ctr, frame, along,
                rho * math.cos(2.0 * math.pi * k / nr),
                rho * math.sin(2.0 * math.pi * k / nr),
                scale,
            )
            for k in range(nr)
        ])

    wid = _next_wire_id(dd)
    added_ids: list[int] = []
    for k in range(nr):
        prev = v0
        for r_idx in range(ng):
            nxt = rings[r_idx][k]
            n_s = _chord_seg(prev, nxt, scale, diameter_mm, freq_hz, seg,
                             min_seg=2)
            dd["antennas"][0]["wires"].append({
                "id": wid, "p1": dict(prev), "p2": dict(nxt),
                "radius_mm": diameter_mm / 2.0, "seg": n_s,
            })
            added_ids.append(wid)
            wid += 1
            prev = nxt
    for r_idx in range(ng):
        pts = rings[r_idx]
        for k in range(nr):
            p1, p2 = pts[k], pts[(k + 1) % nr]
            n_s = _chord_seg(p1, p2, scale, diameter_mm, freq_hz, seg,
                             min_seg=2)
            dd["antennas"][0]["wires"].append({
                "id": wid, "p1": dict(p1), "p2": dict(p2),
                "radius_mm": diameter_mm / 2.0, "seg": n_s,
            })
            added_ids.append(wid)
            wid += 1
    if auto_connect_tol_m > 0.0:
        dd, _ = auto_connect_endpoints(dd, tolerance_m=auto_connect_tol_m)
    return dd, added_ids



def add_conical_element(
    doc_dict: dict[str, Any],
    *,
    radius_m: float,
    height_m: float,
    n_ribs: int = 8,
    include_rim: bool = True,
    diameter_mm: float = 2.0,
    center_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    axis: str = "+Z",
    seg: int | None = None,
    auto_connect_tol_m: float = 0.0,
) -> tuple[dict[str, Any], list[int]]:
    """Append a 3D wire cone / conus cage with apex at ``center_m`` opening
    along ``axis`` to radius ``radius_m`` at height ``height_m``."""
    radius_m = _validate_pos(radius_m, "radius_m")
    height_m = _validate_pos(height_m, "height_m")
    diameter_mm = _validate_pos(diameter_mm, "diameter_mm")
    if isinstance(n_ribs, bool) or int(n_ribs) < 4:
        raise ValueError("n_ribs must be >= 4")
    nr = int(n_ribs)
    dd = copy.deepcopy(doc_dict)
    scale, _lam = _unit_scale(dd)
    freq_hz = float(dd["meta"]["freq_hz"])
    frame = _axis_frame(axis)
    ctr = (float(center_m[0]), float(center_m[1]), float(center_m[2]))

    apex = _pt_from_frame(ctr, frame, 0.0, 0.0, 0.0, scale)
    rim = [
        _pt_from_frame(
            ctr, frame, height_m,
            radius_m * math.cos(2.0 * math.pi * k / nr),
            radius_m * math.sin(2.0 * math.pi * k / nr),
            scale,
        )
        for k in range(nr)
    ]

    wid = _next_wire_id(dd)
    added_ids: list[int] = []
    for k in range(nr):
        n_s = _chord_seg(apex, rim[k], scale, diameter_mm, freq_hz, seg,
                         min_seg=3)
        dd["antennas"][0]["wires"].append({
            "id": wid, "p1": dict(apex), "p2": dict(rim[k]),
            "radius_mm": diameter_mm / 2.0, "seg": n_s,
        })
        added_ids.append(wid)
        wid += 1
    if include_rim:
        for k in range(nr):
            p1, p2 = rim[k], rim[(k + 1) % nr]
            n_s = _chord_seg(p1, p2, scale, diameter_mm, freq_hz, seg,
                             min_seg=2)
            dd["antennas"][0]["wires"].append({
                "id": wid, "p1": dict(p1), "p2": dict(p2),
                "radius_mm": diameter_mm / 2.0, "seg": n_s,
            })
            added_ids.append(wid)
            wid += 1
    if auto_connect_tol_m > 0.0:
        dd, _ = auto_connect_endpoints(dd, tolerance_m=auto_connect_tol_m)
    return dd, added_ids



def add_spherical_element(
    doc_dict: dict[str, Any],
    *,
    radius_m: float,
    n_meridians: int = 6,
    n_rings: int = 3,
    diameter_mm: float = 2.0,
    center_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    seg: int | None = None,
    auto_connect_tol_m: float = 0.0,
) -> tuple[dict[str, Any], list[int]]:
    """Append a 3D spherical wire cage (meridians + latitude rings) centered
    at ``center_m`` with exact-XYZ shared intersections."""
    radius_m = _validate_pos(radius_m, "radius_m")
    diameter_mm = _validate_pos(diameter_mm, "diameter_mm")
    if isinstance(n_meridians, bool) or int(n_meridians) < 3:
        raise ValueError("n_meridians must be >= 3")
    if isinstance(n_rings, bool) or int(n_rings) < 1:
        raise ValueError("n_rings must be >= 1")
    nm, nr = int(n_meridians), int(n_rings)
    dd = copy.deepcopy(doc_dict)
    scale, _lam = _unit_scale(dd)
    freq_hz = float(dd["meta"]["freq_hz"])
    cx, cy, cz = (float(center_m[0]), float(center_m[1]), float(center_m[2]))

    north = {"x": cx / scale, "y": cy / scale, "z": (cz + radius_m) / scale}
    south = {"x": cx / scale, "y": cy / scale, "z": (cz - radius_m) / scale}
    lat_rings: list[list[dict[str, float]]] = []
    for r_idx in range(1, nr + 1):
        theta = math.pi * r_idx / (nr + 1)
        rho = radius_m * math.sin(theta)
        z_l = cz + radius_m * math.cos(theta)
        lat_rings.append([
            {"x": (cx + rho * math.cos(2.0 * math.pi * k / nm)) / scale,
             "y": (cy + rho * math.sin(2.0 * math.pi * k / nm)) / scale,
             "z": z_l / scale}
            for k in range(nm)
        ])

    wid = _next_wire_id(dd)
    added_ids: list[int] = []
    for k in range(nm):
        prev = north
        for r_idx in range(nr):
            nxt = lat_rings[r_idx][k]
            n_s = _chord_seg(prev, nxt, scale, diameter_mm, freq_hz, seg,
                             min_seg=2)
            dd["antennas"][0]["wires"].append({
                "id": wid, "p1": dict(prev), "p2": dict(nxt),
                "radius_mm": diameter_mm / 2.0, "seg": n_s,
            })
            added_ids.append(wid)
            wid += 1
            prev = nxt
        n_s = _chord_seg(prev, south, scale, diameter_mm, freq_hz, seg,
                         min_seg=2)
        dd["antennas"][0]["wires"].append({
            "id": wid, "p1": dict(prev), "p2": dict(south),
            "radius_mm": diameter_mm / 2.0, "seg": n_s,
        })
        added_ids.append(wid)
        wid += 1

    for r_idx in range(nr):
        pts = lat_rings[r_idx]
        for k in range(nm):
            p1, p2 = pts[k], pts[(k + 1) % nm]
            n_s = _chord_seg(p1, p2, scale, diameter_mm, freq_hz, seg,
                             min_seg=2)
            dd["antennas"][0]["wires"].append({
                "id": wid, "p1": dict(p1), "p2": dict(p2),
                "radius_mm": diameter_mm / 2.0, "seg": n_s,
            })
            added_ids.append(wid)
            wid += 1
    if auto_connect_tol_m > 0.0:
        dd, _ = auto_connect_endpoints(dd, tolerance_m=auto_connect_tol_m)
    return dd, added_ids


def wavelength_m(
    doc_or_dict: Any, *, freq_hz: float | None = None
) -> float:
    """Return free-space wavelength λ [m] for ``doc_or_dict`` (or explicit
    ``freq_hz`` override when provided)."""
    if freq_hz is not None and math.isfinite(float(freq_hz)) and float(freq_hz) > 0.0:
        return C_M_PER_S / float(freq_hz)
    _scale, lam_m = _unit_scale(doc_or_dict)
    return float(lam_m)


def altitude_to_m(
    value: float,
    unit: str,
    doc_or_dict: Any,
    *,
    freq_hz: float | None = None,
) -> float:
    """Convert an altitude value in ``"m"`` or ``"lambda"`` into metres."""
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"altitude must be finite, got {value!r}")
    u = str(unit).strip().lower()
    if u in ("m", "м"):
        return v
    if u in ("lambda", "λ", "lam", "wl", "l"):
        return v * wavelength_m(doc_or_dict, freq_hz=freq_hz)
    raise ValueError(f"unknown altitude unit {unit!r}")


def altitude_from_m(
    meters: float,
    unit: str,
    doc_or_dict: Any,
    *,
    freq_hz: float | None = None,
) -> float:
    """Convert an altitude in metres into ``"m"`` or ``"lambda"``."""
    m = float(meters)
    if not math.isfinite(m):
        raise ValueError(f"altitude must be finite, got {meters!r}")
    u = str(unit).strip().lower()
    if u in ("m", "м"):
        return m
    if u in ("lambda", "λ", "lam", "wl", "l"):
        lam = wavelength_m(doc_or_dict, freq_hz=freq_hz)
        return m / lam if lam > 0.0 else 0.0
    raise ValueError(f"unknown altitude unit {unit!r}")


def parse_altitude_to_m(
    text: str,
    default_unit: str,
    doc_or_dict: Any,
    *,
    freq_hz: float | None = None,
) -> float:
    """Parse user altitude text (e.g. ``"0.5"``, ``"0.5λ"``, ``"0.5 lam"``,
    ``"10 m"``) into physical metres relative to ``z = 0``."""
    s = str(text).strip()
    if not s:
        raise ValueError("altitude value is empty")
    low = s.lower()
    unit = default_unit
    num_s = s
    for suf, u in (
        ("lambda", "lambda"),
        ("lam", "lambda"),
        ("wl", "lambda"),
        ("λ", "lambda"),
        ("l", "lambda"),
        ("m", "m"),
        ("м", "m"),
    ):
        if low.endswith(suf):
            cand = s[: len(s) - len(suf)].strip()
            if cand:
                num_s = cand
                unit = u
            break
    val = float(num_s)
    return altitude_to_m(val, unit, doc_or_dict, freq_hz=freq_hz)


def _primary_surface_dict(dd: dict[str, Any]) -> dict[str, Any] | None:
    """Return the first ``surface`` dict on an antenna in ``dd``, if any."""
    for ant in dd.get("antennas", ()):
        if ant.get("surface") is not None:
            return ant["surface"]
    return None


def _surface_mesh_m(
    dd: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``(verts_m, tris)`` for a surface-only document dict, or None."""
    if any(ant.get("wires") for ant in dd.get("antennas", ())):
        return None
    surf = _primary_surface_dict(dd)
    if surf is None:
        return None
    from ..formulation.rwg_meshes import build_surface_mesh_from_spec

    freq_hz = float((dd.get("meta") or {}).get("freq_hz", 14.05e6))
    verts, tris, _edges, _feeds, _meta = build_surface_mesh_from_spec(
        surf, freq_hz
    )
    return verts, tris


def _matrix_to_euler_zyx_deg(R: np.ndarray) -> tuple[float, float, float]:
    """Decompose a 3×3 proper rotation matrix ``R = Rz(rz) @ Ry(ry) @ Rx(rx)``
    back into ``(rx_deg, ry_deg, rz_deg)``."""
    sy = float(np.clip(-R[2, 0], -1.0, 1.0))
    ry = math.asin(sy)
    cy = math.cos(ry)
    if abs(cy) > 1.0e-6:
        rx = math.atan2(float(R[2, 1]), float(R[2, 2]))
        rz = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        rx = math.atan2(float(-R[1, 2]), float(R[1, 1]))
        rz = 0.0
    out = [math.degrees(a) for a in (rx, ry, rz)]
    out = [0.0 if abs(v) < 1e-9 else round(v, 6) for v in out]
    return (out[0], out[1], out[2])


def antenna_altitude_m(doc_or_dict: Any) -> tuple[float, float]:
    """Return physical ``(z_min_m, z_max_m)`` across all wires (or solid 3D
    surface vertices) in metres relative to the ``z = 0`` ground plane."""
    dd = (
        doc_or_dict.to_dict()
        if hasattr(doc_or_dict, "to_dict")
        else doc_or_dict
    )
    scale, _lam = _unit_scale(dd)
    zs: list[float] = []
    for ant in dd.get("antennas", ()):
        for w in ant.get("wires", ()):
            zs.append(float(w["p1"]["z"]) * scale)
            zs.append(float(w["p2"]["z"]) * scale)
    if not zs:
        sm = _surface_mesh_m(dd)
        if sm is not None and len(sm[0]) > 0:
            v = sm[0]
            return float(v[:, 2].min()), float(v[:, 2].max())
        return 0.0, 0.0
    return float(min(zs)), float(max(zs))


def set_antenna_altitude_m(
    doc_dict: dict[str, Any], target_z_min_m: float
) -> tuple[dict[str, Any], float]:
    """Translate all wires (or solid 3D surface) vertically so the lowest
    point sits at ``target_z_min_m`` metres above ``z = 0``. Returns
    ``(new_dd, dz_m)``."""
    target = float(target_z_min_m)
    if not math.isfinite(target):
        raise ValueError(f"altitude must be finite, got {target_z_min_m!r}")
    dd = copy.deepcopy(doc_dict)
    z_min, _z_max = antenna_altitude_m(dd)
    dz_m = target - z_min
    if abs(dz_m) <= 1e-12:
        return dd, 0.0
    scale, _lam = _unit_scale(dd)
    dz_u = dz_m / scale
    has_wires = any(ant.get("wires") for ant in dd.get("antennas", ()))
    if has_wires:
        for ant in dd.get("antennas", ()):
            for w in ant.get("wires", ()):
                w["p1"]["z"] = float(w["p1"]["z"]) + dz_u
                w["p2"]["z"] = float(w["p2"]["z"]) + dz_u
    else:
        for ant in dd.get("antennas", ()):
            surf = ant.get("surface")
            if surf is not None:
                off = list(surf.get("offset_m") or [0.0, 0.0, 0.0])
                off[2] = round(float(off[2]) + dz_m, 9)
                if any(abs(x) > 1e-12 for x in off):
                    surf["offset_m"] = off
                else:
                    surf.pop("offset_m", None)
    return dd, float(dz_m)


def apply_ground_and_altitude(
    doc_dict: dict[str, Any],
    mode: str,
    *,
    altitude_m: float | None = None,
    eps: float = 13.0,
    sigma_ms_per_m: float = 5.0,
    auto_lift: bool = True,
) -> tuple[dict[str, Any], float]:
    """One-action ground mode + physical altitude update.

    Always keeps ``ground.add_height_m = 0.0`` (honoring the frozen core
    contract) and places physical height above ground directly in the wire
    ``z`` coordinates. When ``altitude_m`` is omitted and ``auto_lift`` is
    True, switching a ``z <= 0`` antenna into ``real`` or ``perfect`` ground
    cleanly lifts it to a physically valid default clearance above ``z = 0``.
    """
    if mode not in ("free", "perfect", "real"):
        raise ValueError(f"unknown ground mode {mode!r}")
    dd = copy.deepcopy(doc_dict)
    _scale, lam_m = _unit_scale(dd)
    z_min, z_max = antenna_altitude_m(dd)

    target_h = altitude_m
    if target_h is None and auto_lift:
        scale, _ = _unit_scale(dd)
        has_wire_in_z0 = any(
            abs(float(w["p1"]["z"]) * scale) <= 1e-6
            and abs(float(w["p2"]["z"]) * scale) <= 1e-6
            for ant in dd.get("antennas", ())
            for w in ant.get("wires", ())
        )
        sm = _surface_mesh_m(dd)
        has_tri_in_z0 = False
        if sm is not None and len(sm[1]) > 0:
            v_s, t_s = sm
            has_tri_in_z0 = bool(
                np.any(np.max(np.abs(v_s[t_s, 2]), axis=1) <= 1e-6)
            )
        is_flat = (z_max - z_min) < max(0.02 * lam_m, 1e-3)
        default_h = round(
            max((0.5 if is_flat else 0.25) * lam_m, 0.05),
            2 if lam_m >= 2.0 else 3,
        )
        need_lift = (
            (mode == "real" and z_min <= 1e-6)
            or (mode == "perfect"
                and (
                    z_min < -1e-6
                    or has_wire_in_z0
                    or has_tri_in_z0
                    or (is_flat and z_max <= 1e-6)
                ))
        )
        if need_lift:
            target_h = default_h

    if target_h is not None:
        dd, _dz = set_antenna_altitude_m(dd, float(target_h))

    if mode == "free":
        dd["ground"] = {
            "mode": "free",
            "layers": [],
            "add_height_m": 0.0,
            "virtual_ground": False,
        }
    elif mode == "perfect":
        dd["ground"] = {
            "mode": "perfect",
            "layers": [],
            "add_height_m": 0.0,
            "virtual_ground": False,
        }
    else:
        eps_f = float(eps)
        sig_f = float(sigma_ms_per_m)
        if not (math.isfinite(eps_f) and eps_f >= 1.0):
            raise ValueError(f"eps_r must be >= 1, got {eps!r}")
        if not (math.isfinite(sig_f) and sig_f >= 0.0):
            raise ValueError(f"sigma [mS/m] must be >= 0, got {sigma_ms_per_m!r}")
        dd["ground"] = {
            "mode": "real",
            "layers": [{"eps": eps_f, "sigma_ms_per_m": sig_f}],
            "add_height_m": 0.0,
            "virtual_ground": False,
        }
    new_z_min, _ = antenna_altitude_m(dd)
    return dd, new_z_min


def _wire_covariance_pca(
    doc_or_dict: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Length-weighted continuous wire covariance eigen-decomposition.

    Returns ``(center_m, spreads_asc, vecs_cols_asc, total_len_m)`` where
    ``spreads_asc = [s0, s1, s2]`` (``s0 <= s1 <= s2``) and columns of
    ``vecs_cols_asc`` are the corresponding unit eigenvectors in metres.
    """
    dd = (
        doc_or_dict.to_dict()
        if hasattr(doc_or_dict, "to_dict")
        else doc_or_dict
    )
    scale, _lam = _unit_scale(dd)
    segs: list[tuple[np.ndarray, np.ndarray, float]] = []
    tot_l = 0.0
    com = np.zeros(3, dtype=float)
    for ant in dd.get("antennas", ()):
        for w in ant.get("wires", ()):
            a = np.array([float(w["p1"]["x"]), float(w["p1"]["y"]),
                          float(w["p1"]["z"])], dtype=float) * scale
            b = np.array([float(w["p2"]["x"]), float(w["p2"]["y"]),
                          float(w["p2"]["z"])], dtype=float) * scale
            ell = float(np.linalg.norm(b - a))
            if ell <= 1e-12:
                continue
            segs.append((a, b, ell))
            com += ell * 0.5 * (a + b)
            tot_l += ell
    if tot_l <= 1e-12:
        sm = _surface_mesh_m(dd)
        if sm is not None and len(sm[1]) > 0:
            v_s, t_s = sm
            p0, p1, p2 = v_s[t_s[:, 0]], v_s[t_s[:, 1]], v_s[t_s[:, 2]]
            areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=-1)
            tot_a = float(np.sum(areas))
            if tot_a > 1e-15:
                cents = (p0 + p1 + p2) / 3.0
                com_s = np.sum(cents * areas[:, None], axis=0) / tot_a
                d0 = p0 - com_s[None, :]
                d1 = p1 - com_s[None, :]
                d2 = p2 - com_s[None, :]
                w_a = (areas / (12.0 * tot_a))[:, None, None]
                # Exact continuous triangle second-moment covariance
                cov_s = np.sum(
                    w_a * (
                        2.0 * (
                            d0[:, :, None] * d0[:, None, :]
                            + d1[:, :, None] * d1[:, None, :]
                            + d2[:, :, None] * d2[:, None, :]
                        )
                        + (d0[:, :, None] * d1[:, None, :] + d1[:, :, None] * d0[:, None, :])
                        + (d1[:, :, None] * d2[:, None, :] + d2[:, :, None] * d1[:, None, :])
                        + (d2[:, :, None] * d0[:, None, :] + d0[:, :, None] * d2[:, None, :])
                    ),
                    axis=0,
                )
                cov_s = 0.5 * (cov_s + cov_s.T)
                vals_s, vecs_s = np.linalg.eigh(cov_s)
                return com_s, np.sqrt(np.maximum(vals_s, 0.0)), vecs_s, tot_a
        return np.zeros(3), np.zeros(3), np.eye(3), 0.0
    com /= tot_l
    cov = np.zeros((3, 3), dtype=float)
    for a, b, ell in segs:
        u = a - com
        v = b - com
        cov += (ell / 6.0) * (
            2.0 * np.outer(u, u)
            + np.outer(u, v)
            + np.outer(v, u)
            + 2.0 * np.outer(v, v)
        )
    cov /= tot_l
    cov = 0.5 * (cov + cov.T)
    vals, vecs = np.linalg.eigh(cov)
    spreads = np.sqrt(np.maximum(vals, 0.0))
    return com, spreads, vecs, tot_l


def antenna_ground_orientation(doc_or_dict: Any) -> dict[str, Any]:
    """Classify the antenna's geometric orientation relative to the ``z = 0``
    ground plane.

    Returns a dict with:
    - ``shape``: ``"linear"`` (1D), ``"planar"`` (2D), or ``"volumetric"`` (3D)
    - ``mode``: ``"axis"`` (prolate / linear) or ``"normal"`` (planar / oblate)
    - ``ref_vec``: unit reference vector (axis for linear/prolate, surface
      normal for planar/oblate), hemisphere-flipped to ``z >= 0``
    - ``angle_deg``: angle in ``[0, 90]`` relative to ground (``0°`` = parallel
      to ground, ``90°`` = perpendicular to ground)
    - ``state``: ``"parallel"``, ``"perpendicular"``, ``"slant_45"``, or
      ``"tilted"``
    """
    dd = (
        doc_or_dict.to_dict()
        if hasattr(doc_or_dict, "to_dict")
        else doc_or_dict
    )
    ants = dd.get("antennas") or ()
    ant0 = ants[0] if ants else {}
    surf = _primary_surface_dict(dd)
    par = ant0.get("parametric") or {}

    # 3D solid corner reflector: driven strip and 90° fold spine lie on local +Z.
    if (
        surf is not None
        and str(surf.get("template", "")).lower() == "corner_reflector"
        and not ant0.get("wires")
    ):
        from ..formulation.rwg_meshes import _euler_zyx_matrix

        rot_deg = tuple(
            float(x) for x in (surf.get("rotation_deg") or (0.0, 0.0, 0.0))
        )
        ref = _euler_zyx_matrix(rot_deg[0], rot_deg[1], rot_deg[2]) @ np.array(
            [0.0, 0.0, 1.0], dtype=float
        )
        if ref[2] < 0.0:
            ref = -ref
        nz = float(np.clip(ref[2], 0.0, 1.0))
        angle_deg = float(math.degrees(math.asin(nz)))
        if angle_deg <= 10.0:
            state = "parallel"
        elif angle_deg >= 80.0:
            state = "perpendicular"
        elif abs(angle_deg - 45.0) <= 10.0:
            state = "slant_45"
        else:
            state = "tilted"
        return {
            "shape": "volumetric",
            "mode": "axis",
            "ref_vec": ref,
            "angle_deg": angle_deg,
            "state": state,
        }

    _com, spreads, vecs, tot_l = _wire_covariance_pca(dd)
    s0, s1, s2 = float(spreads[0]), float(spreads[1]), float(spreads[2])
    if tot_l <= 1e-12 or s2 <= 1e-12:
        return {
            "shape": "linear",
            "mode": "axis",
            "ref_vec": np.array([0.0, 1.0, 0.0]),
            "angle_deg": 0.0,
            "state": "parallel",
        }
    e0, e2 = vecs[:, 0].copy(), vecs[:, 2].copy()
    if s1 < 0.08 * s2:
        shape, mode, ref = "linear", "axis", e2
    elif s0 < 0.12 * s2:
        shape, mode, ref = "planar", "normal", e0
    else:
        shape = "volumetric"
        par_tpl = str(par.get("template", "")).lower()
        par_params = par.get("params") or {}
        if par_tpl == "corner_reflector":
            # Wire corner reflector: orient by its driven dipole wire axis.
            src_list = ant0.get("sources") or ()
            wires_list = ant0.get("wires") or ()
            sw = None
            if src_list:
                sw_id = src_list[0].get("wire")
                sw = next((w for w in wires_list if w.get("id") == sw_id), None)
            if sw is not None:
                dv = np.array(
                    [
                        float(sw["p2"]["x"]) - float(sw["p1"]["x"]),
                        float(sw["p2"]["y"]) - float(sw["p1"]["y"]),
                        float(sw["p2"]["z"]) - float(sw["p1"]["z"]),
                    ],
                    dtype=float,
                )
                dnorm = float(np.linalg.norm(dv))
                if dnorm > 1e-12:
                    mode, ref = "axis", dv / dnorm
                elif (s1 / max(s0, 1e-12)) > (s2 / max(s1, 1e-12)):
                    mode, ref = "normal", e0
                else:
                    mode, ref = "axis", e2
            elif (s1 / max(s0, 1e-12)) > (s2 / max(s1, 1e-12)):
                mode, ref = "normal", e0
            else:
                mode, ref = "axis", e2
        elif par_tpl in ("conical", "cloverleaf") or (
            par_tpl == "spiral"
            and float(par_params.get("height_lambda", 0.0) or 0.0) > 1e-6
        ):
            # Axisymmetric 3D axial radiators (monocone, discone, biconical,
            # cloverleaf/SPW, conical spiral, helix): symmetry axis is mode="axis".
            if par_tpl == "spiral" and str(
                par_params.get("arm_mode", "")
            ).lower() == "two_arm":
                h_lam = float(par_params.get("height_lambda", 0.0) or 0.0)
                r_out = float(par_params.get("r_outer_lambda", 0.0) or 0.0)
                ref = e2 if (r_out > 0.0 and h_lam >= 2.0 * r_out) else e0
                mode = "axis"
            elif (s1 / max(s0, 1e-12)) > (s2 / max(s1, 1e-12)):
                mode, ref = "axis", e0
            else:
                mode, ref = "axis", e2
        # Oblate (dish) -> aperture normal; Prolate (quad, biquad, GP) -> axis.
        elif (s1 / max(s0, 1e-12)) > (s2 / max(s1, 1e-12)):
            mode, ref = "normal", e0
        else:
            mode, ref = "axis", e2

    if ref[2] < 0.0:
        ref = -ref
    nz = float(np.clip(ref[2], 0.0, 1.0))
    if mode == "axis":
        angle_deg = float(math.degrees(math.asin(nz)))
    else:
        angle_deg = float(math.degrees(math.acos(nz)))

    if angle_deg <= 10.0:
        state = "parallel"
    elif angle_deg >= 80.0:
        state = "perpendicular"
    elif abs(angle_deg - 45.0) <= 10.0:
        state = "slant_45"
    else:
        state = "tilted"
    return {
        "shape": shape,
        "mode": mode,
        "ref_vec": ref,
        "angle_deg": angle_deg,
        "state": state,
    }


def _rodrigues_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Right-handed 3×3 rotation matrix around unit ``axis`` by ``angle_rad``."""
    n = float(np.linalg.norm(axis))
    if n <= 1e-12 or abs(angle_rad) <= 1e-12:
        return np.eye(3, dtype=float)
    k = np.asarray(axis, dtype=float) / n
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    kx, ky, kz = float(k[0]), float(k[1]), float(k[2])
    K = np.array([
        [0.0, -kz, ky],
        [kz, 0.0, -kx],
        [-ky, kx, 0.0],
    ], dtype=float)
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def _apply_rotation_matrix(
    doc_dict: dict[str, Any],
    rot_m: np.ndarray,
    *,
    preserve_altitude: bool = True,
) -> dict[str, Any]:
    """Apply a 3×3 rotation ``rot_m`` about the antenna bounding-box center.

    When ground is ``perfect`` or ``real`` and ``preserve_altitude`` is True,
    the rotated antenna preserves its physical lowest clearance ``z_min``
    above ``z = 0`` (and auto-lifts if rotating places any wire on or below
    ``z = 0`` where the ground model would refuse or go singular).
    """
    dd = copy.deepcopy(doc_dict)
    scale, lam_m = _unit_scale(dd)
    pts: list[list[float]] = []
    for ant in dd.get("antennas", ()):
        for w in ant.get("wires", ()):
            for pt in ("p1", "p2"):
                pts.append([float(w[pt]["x"]), float(w[pt]["y"]),
                            float(w[pt]["z"])])
    if not pts:
        surf = _primary_surface_dict(dd)
        if surf is None:
            return dd
        from ..formulation.rwg_meshes import _euler_zyx_matrix

        z_min_before_m, _ = antenna_altitude_m(dd)
        old_rot = tuple(float(x) for x in (surf.get("rotation_deg") or (0.0, 0.0, 0.0)))
        R_old = _euler_zyx_matrix(old_rot[0], old_rot[1], old_rot[2])
        R_new = np.asarray(rot_m, dtype=float) @ R_old
        new_euler = _matrix_to_euler_zyx_deg(R_new)
        if any(abs(a) > 1e-9 for a in new_euler):
            surf["rotation_deg"] = list(new_euler)
        else:
            surf.pop("rotation_deg", None)
        gmode = str((dd.get("ground") or {}).get("mode", "free"))
        if preserve_altitude and gmode in ("perfect", "real"):
            target_z = max(z_min_before_m, 0.0)
            dd, _ = set_antenna_altitude_m(dd, target_z)
            z_now, z_hi = antenna_altitude_m(dd)
            sm = _surface_mesh_m(dd)
            has_tri_z0 = bool(
                sm is not None
                and len(sm[1]) > 0
                and np.any(np.max(np.abs(sm[0][sm[1], 2]), axis=1) <= 1e-6)
            )
            is_flat = (z_hi - z_now) < max(0.02 * lam_m, 1e-3)
            default_h = round(
                max((0.5 if is_flat else 0.25) * lam_m, 0.05),
                2 if lam_m >= 2.0 else 3,
            )
            if (gmode == "real" and z_now <= 1e-6) or (
                gmode == "perfect"
                and (z_now < -1e-6 or has_tri_z0 or (is_flat and z_hi <= 1e-6))
            ):
                dd, _ = set_antenna_altitude_m(dd, default_h)
        return dd
    arr = np.asarray(pts, dtype=float)
    pmin = arr.min(axis=0)
    pmax = arr.max(axis=0)
    center = 0.5 * (pmin + pmax)
    z_min_before_m = float(pmin[2]) * scale

    # Deterministic per-coordinate transform keeps shared endpoints bit-exact.
    R = np.asarray(rot_m, dtype=float)
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    for ant in dd.get("antennas", ()):
        for w in ant.get("wires", ()):
            for pt in ("p1", "p2"):
                dx = float(w[pt]["x"]) - cx
                dy = float(w[pt]["y"]) - cy
                dz = float(w[pt]["z"]) - cz
                nx = float(R[0, 0] * dx + R[0, 1] * dy + R[0, 2] * dz + cx)
                ny = float(R[1, 0] * dx + R[1, 1] * dy + R[1, 2] * dz + cy)
                nz = float(R[2, 0] * dx + R[2, 1] * dy + R[2, 2] * dz + cz)
                # Clean near-zero floating dust so exact planes stay exact
                w[pt]["x"] = 0.0 if abs(nx) < 1e-12 else nx
                w[pt]["y"] = 0.0 if abs(ny) < 1e-12 else ny
                w[pt]["z"] = 0.0 if abs(nz) < 1e-12 else nz

    gmode = str((dd.get("ground") or {}).get("mode", "free"))
    if preserve_altitude and gmode in ("perfect", "real"):
        target_z = max(z_min_before_m, 0.0)
        dd, _ = set_antenna_altitude_m(dd, target_z)
        z_now, z_hi = antenna_altitude_m(dd)
        has_wire_in_z0 = any(
            abs(float(w["p1"]["z"]) * scale) <= 1e-6
            and abs(float(w["p2"]["z"]) * scale) <= 1e-6
            for ant in dd.get("antennas", ())
            for w in ant.get("wires", ())
        )
        is_flat = (z_hi - z_now) < max(0.02 * lam_m, 1e-3)
        default_h = round(
            max((0.5 if is_flat else 0.25) * lam_m, 0.05),
            2 if lam_m >= 2.0 else 3,
        )
        if (gmode == "real" and z_now <= 1e-6) or (
            gmode == "perfect"
            and (z_now < -1e-6 or has_wire_in_z0 or (is_flat and z_hi <= 1e-6))
        ):
            dd, _ = set_antenna_altitude_m(dd, default_h)
    return dd


def rotate_antenna_3d(
    doc_dict: dict[str, Any],
    *,
    rx_deg: float = 0.0,
    ry_deg: float = 0.0,
    rz_deg: float = 0.0,
    preserve_altitude: bool = True,
) -> dict[str, Any]:
    """Rotate all wires around the antenna center by ``(rx_deg, ry_deg, rz_deg)``
    (Roll about X, Pitch/Tilt about Y, Yaw/Azimuth about Z)."""
    for name, val in (("rx", rx_deg), ("ry", ry_deg), ("rz", rz_deg)):
        if not math.isfinite(float(val)):
            raise ValueError(f"{name} must be finite, got {val!r}")
    rx = math.radians(float(rx_deg))
    ry = math.radians(float(ry_deg))
    rz = math.radians(float(rz_deg))
    Rx = _rodrigues_matrix(np.array([1.0, 0.0, 0.0]), rx)
    Ry = _rodrigues_matrix(np.array([0.0, 1.0, 0.0]), ry)
    Rz = _rodrigues_matrix(np.array([0.0, 0.0, 1.0]), rz)
    return _apply_rotation_matrix(
        doc_dict, Rz @ Ry @ Rx, preserve_altitude=preserve_altitude
    )


def set_antenna_orientation(
    doc_dict: dict[str, Any],
    orientation: str,
    *,
    preserve_altitude: bool = True,
) -> dict[str, Any]:
    """Arrange an antenna relative to the ``z = 0`` ground plane in one action.

    Supported ``orientation`` presets:
    - ``"parallel"``: lay antenna axis / surface parallel (flat) to ground
    - ``"perpendicular"``: stand antenna axis / surface perpendicular (upright)
      to ground (rolls flat XY booms around X so X-boom stays horizontal)
    - ``"slant_45"``: tilt antenna 45° relative to ground
    - ``"tilt_90"``: incremental +90° pitch around Y
    - ``"roll_90"``: incremental +90° roll around X
    - ``"turn_90"``: incremental +90° azimuth turn around Z
    """
    code = str(orientation).strip().lower()
    if code == "tilt_90":
        return rotate_antenna_3d(
            doc_dict, ry_deg=90.0, preserve_altitude=preserve_altitude
        )
    if code == "roll_90":
        return rotate_antenna_3d(
            doc_dict, rx_deg=90.0, preserve_altitude=preserve_altitude
        )
    if code == "turn_90":
        return rotate_antenna_3d(
            doc_dict, rz_deg=90.0, preserve_altitude=preserve_altitude
        )
    if code not in ("parallel", "perpendicular", "slant_45"):
        raise ValueError(f"unknown orientation preset {orientation!r}")

    info = antenna_ground_orientation(doc_dict)
    mode = info["mode"]
    ref = np.asarray(info["ref_vec"], dtype=float)
    z_hat = np.array([0.0, 0.0, 1.0], dtype=float)

    # Desired angle between ref_vec and z_hat:
    # - mode == "axis": parallel -> 90°, slant_45 -> 45°, perpendicular -> 0°
    # - mode == "normal": parallel -> 0°, slant_45 -> 45°, perpendicular -> 90°
    if mode == "axis":
        target_from_z = {
            "parallel": 0.5 * math.pi,
            "slant_45": 0.25 * math.pi,
            "perpendicular": 0.0,
        }[code]
    else:
        target_from_z = {
            "parallel": 0.0,
            "slant_45": 0.25 * math.pi,
            "perpendicular": 0.5 * math.pi,
        }[code]

    cur_from_z = math.acos(float(np.clip(ref[2], -1.0, 1.0)))
    delta = target_from_z - cur_from_z
    if abs(delta) <= 1e-4:
        return copy.deepcopy(doc_dict)

    horiz = np.array([ref[0], ref[1], 0.0], dtype=float)
    h_norm = float(np.linalg.norm(horiz))
    if h_norm > 1e-6:
        # Rotate inside the vertical plane containing ref and +Z:
        # axis = z_hat × h_hat rotates z_hat toward h_hat for positive delta.
        h_hat = horiz / h_norm
        axis = np.cross(z_hat, h_hat)
    else:
        # ref is currently aligned with +Z: roll around +X so any X-boom
        # (Yagi, Moxon, etc.) stays horizontal while elements stand/slant!
        axis = np.array([1.0, 0.0, 0.0], dtype=float)

    rot_m = _rodrigues_matrix(axis, delta)
    return _apply_rotation_matrix(
        doc_dict, rot_m, preserve_altitude=preserve_altitude
    )


def add_template_element(
    doc_dict: dict[str, Any],
    template: str,
    freq_hz: float,
    params: dict[str, Any] | None = None,
    *,
    center_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    auto_connect_tol_m: float = 0.0,
) -> tuple[dict[str, Any], list[int]]:
    """Build any parametric antenna template from :mod:`model.builders` and
    append its wires (translated to ``center_m`` with fresh sequential IDs)
    into ``doc_dict["antennas"][0]["wires"]``.

    Returns ``(updated_doc_dict, added_wire_ids)``. Raises ``ValueError`` if
    the template name or parameters are invalid.
    """
    from . import builders

    fn = getattr(builders, f"build_{template}", None)
    if fn is None or not callable(fn):
        raise ValueError(f"unknown antenna template {template!r}")
    built_doc = fn(float(freq_hz), **dict(params or {}))
    built_dd = built_doc.to_dict()

    dd = copy.deepcopy(doc_dict)
    scale, _lam = _unit_scale(dd)
    inv_scale = 1.0 / scale if scale > 0.0 else 1.0
    built_scale, _ = _unit_scale(built_dd)
    cx, cy, cz = (float(center_m[0]), float(center_m[1]), float(center_m[2]))

    ants = dd.setdefault(
        "antennas", [{"wires": [], "sources": [], "loads": []}]
    )
    wires = ants[0].setdefault("wires", [])
    next_id = _next_wire_id(dd)
    added_ids: list[int] = []
    for ant in built_dd.get("antennas", ()):
        for w in ant.get("wires", ()):
            wid = next_id
            next_id += 1
            p1 = w["p1"]
            p2 = w["p2"]
            wires.append({
                "id": wid,
                "p1": {
                    "x": round((float(p1["x"]) * built_scale + cx) * inv_scale, 9),
                    "y": round((float(p1["y"]) * built_scale + cy) * inv_scale, 9),
                    "z": round((float(p1["z"]) * built_scale + cz) * inv_scale, 9),
                },
                "p2": {
                    "x": round((float(p2["x"]) * built_scale + cx) * inv_scale, 9),
                    "y": round((float(p2["y"]) * built_scale + cy) * inv_scale, 9),
                    "z": round((float(p2["z"]) * built_scale + cz) * inv_scale, 9),
                },
                "radius_mm": float(w["radius_mm"]),
                "seg": int(w["seg"]),
            })
            added_ids.append(wid)
    if not added_ids:
        raise ValueError(f"template {template!r} produced no wires")
    if auto_connect_tol_m > 0.0:
        dd, _n = auto_connect_endpoints(dd, tolerance_m=float(auto_connect_tol_m))
    return dd, added_ids


def scale_surface_params(
    template: str,
    params: dict[str, float],
    factor: float,
    *,
    param_key: str | None = None,
) -> dict[str, float]:
    """Scale surface template params.

    ``unit_kind == "mm"`` params are length-scaled; ``"deg"`` / ``"frac"`` are
    never touched. ``param_key`` restricts scaling to a single mm param.
    Result is validated against ``SURFACE_PARAM_SPECS`` bounds.
    """
    from ..formulation.rwg_meshes import SURFACE_PARAM_SPECS, validate_surface_params

    factor = float(factor)
    if not math.isfinite(factor) or factor <= 0.0:
        raise ValueError(f"scale factor must be finite and > 0, got {factor!r}")
    if template not in SURFACE_PARAM_SPECS:
        raise ValueError(f"unknown surface template: {template!r}")

    out: dict[str, Any] = {}
    for k, v in params.items():
        if isinstance(v, str):
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
        else:
            out[k] = float(v)

    if param_key is None:
        for key, _lbl, unit_kind, _lo, _hi, dec, _step, _fn in SURFACE_PARAM_SPECS[template]:
            if unit_kind == "mm" and key in out:
                out[key] = round(float(out[key]) * float(factor), dec + 3)
    else:
        spec = None
        for tup in SURFACE_PARAM_SPECS[template]:
            if tup[0] == param_key:
                spec = tup
                break
        if spec is None:
            raise ValueError(f"unknown surface param: {param_key!r}")
        if spec[2] != "mm":
            raise ValueError(f"param {param_key!r} is not a length (mm) parameter")
        if param_key not in out:
            raise ValueError(f"param {param_key!r} is missing")
        dec = spec[5]
        out[param_key] = round(float(out[param_key]) * float(factor), dec + 3)

    errs = validate_surface_params(template, out)
    if errs:
        raise ValueError("; ".join(errs))
    return out


def scale_antenna_geometry(
    doc_dict: dict[str, Any],
    *,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    scale_z: float = 1.0,
    scale_diameter: float = 1.0,
    preserve_altitude: bool = True,
    wire_ids: set[int] | list[int] | tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Proportional / per-dimension antenna scaling (pure, deep-copies input).

    Wires: XYZ anchored at bbox center; radii scaled by ``scale_diameter``
    (0.0 insulated links and negative taper signs preserved). When ``wire_ids``
    is provided, only those wires are scaled (centered on their bbox) while
    ``preserve_altitude`` tracks the minimum Z across all wires.
    3D surfaces: uniform scale only (delegates to ``scale_surface_params``).
    """
    for name, v in (
        ("scale_x", scale_x),
        ("scale_y", scale_y),
        ("scale_z", scale_z),
        ("scale_diameter", scale_diameter),
    ):
        vf = float(v)
        if not math.isfinite(vf) or vf <= 0.0:
            raise ValueError(f"{name} must be finite and > 0, got {v!r}")
    sx, sy, sz, sd = float(scale_x), float(scale_y), float(scale_z), float(scale_diameter)

    dd = copy.deepcopy(doc_dict)
    scale, _lam = _unit_scale(dd)

    antennas = dd.get("antennas") or []
    has_wires = any(a.get("wires") for a in antennas)

    # ---- Wire branch -------------------------------------------------------
    if has_wires:
        target_ids = {int(i) for i in wire_ids} if wire_ids is not None else None

        def _selected(w: dict[str, Any]) -> bool:
            return target_ids is None or int(w["id"]) in target_ids

        all_z: list[float] = []
        pts: list[list[float]] = []
        for a in antennas:
            for w in a.get("wires") or []:
                selected = _selected(w)
                for pt in ("p1", "p2"):
                    p = w.get(pt)
                    if p is None:
                        continue
                    all_z.append(float(p["z"]))
                    if selected:
                        pts.append([float(p["x"]), float(p["y"]), float(p["z"])])
        if target_ids is not None and not pts:
            raise ValueError("no matching wire IDs to scale")
        if not pts:
            return dd

        arr = np.asarray(pts, dtype=float)
        pmin = arr.min(axis=0)
        pmax = arr.max(axis=0)
        cx, cy, cz = 0.5 * (pmin + pmax)
        z_min_before_m = float(min(all_z)) * scale

        def _clean(v: float) -> float:
            return 0.0 if abs(v) < 1e-12 else round(v, 9)

        for a in antennas:
            for w in a.get("wires") or []:
                if not _selected(w):
                    continue
                for pt in ("p1", "p2"):
                    w[pt]["x"] = _clean((float(w[pt]["x"]) - cx) * sx + cx)
                    w[pt]["y"] = _clean((float(w[pt]["y"]) - cy) * sy + cy)
                    w[pt]["z"] = _clean((float(w[pt]["z"]) - cz) * sz + cz)
                r = float(w["radius_mm"])
                if abs(r) > 0.0 and abs(sd - 1.0) > 1e-12:
                    w["radius_mm"] = round(math.copysign(abs(r) * sd, r), 9)

        if preserve_altitude and (dd.get("ground") or {}).get(
            "mode", "free"
        ) in ("perfect", "real"):
            dd, _ = set_antenna_altitude_m(dd, max(z_min_before_m, 0.0))
        return dd

    # ---- 3D surface branch -------------------------------------------------
    surf = _primary_surface_dict(dd)
    if surf is not None:
        if abs(sx - sy) > 1e-9 or abs(sx - sz) > 1e-9:
            raise ValueError(
                "3D surfaces require uniform scale_x==scale_y==scale_z or use scale_surface_params"
            )
        z_min_before_m, _ = antenna_altitude_m(dd)
        from ..formulation.rwg_meshes import default_surface_params

        tpl = str(surf["template"])
        freq_hz = float(dd["meta"]["freq_hz"])
        merged = {**default_surface_params(tpl, freq_hz), **(surf.get("params") or {})}
        surf["params"] = scale_surface_params(tpl, merged, sx)
        if preserve_altitude and (dd.get("ground") or {}).get(
            "mode", "free"
        ) in ("perfect", "real"):
            dd, _ = set_antenna_altitude_m(dd, max(z_min_before_m, 0.0))
        return dd

    return dd


def delete_wires_by_ids(
    doc_dict: dict[str, Any],
    wire_ids: set[int] | list[int] | tuple[int, ...],
) -> dict[str, Any]:
    """Return a deep copy of ``doc_dict`` with all matching ``wire_ids`` removed."""
    target_ids = {int(i) for i in wire_ids}
    if not target_ids:
        raise ValueError("wire_ids must be non-empty")
    dd = copy.deepcopy(doc_dict)
    for a in dd.get("antennas") or []:
        wires = a.get("wires") or []
        a["wires"] = [w for w in wires if int(w["id"]) not in target_ids]
    return dd


def update_wires_properties(
    doc_dict: dict[str, Any],
    wire_ids: set[int] | list[int] | tuple[int, ...],
    *,
    radius_mm: float | None = None,
    diameter_mm: float | None = None,
    seg: int | None = None,
    dx: float = 0.0,
    dy: float = 0.0,
    dz: float = 0.0,
) -> dict[str, Any]:
    """Batch-update radius/diameter, segmentation, and/or translation for ``wire_ids``."""
    target_ids = {int(i) for i in wire_ids}
    if not target_ids:
        raise ValueError("wire_ids must be non-empty")

    new_r: float | None = None
    if radius_mm is not None:
        vr = float(radius_mm)
        if not math.isfinite(vr) or vr < 0.0:
            raise ValueError(f"radius_mm must be finite and >= 0.0, got {radius_mm!r}")
        new_r = vr
    elif diameter_mm is not None:
        vd = float(diameter_mm)
        if not math.isfinite(vd) or vd < 0.0:
            raise ValueError(f"diameter_mm must be finite and >= 0.0, got {diameter_mm!r}")
        new_r = vd * 0.5

    if seg is not None:
        if isinstance(seg, bool) or not isinstance(seg, int):
            raise ValueError(f"seg must be an int, got {seg!r}")
        if int(seg) < -3:
            raise ValueError(f"seg must be >= -3, got {seg!r}")

    dxf, dyf, dzf = float(dx), float(dy), float(dz)
    for name, v in (("dx", dxf), ("dy", dyf), ("dz", dzf)):
        if not math.isfinite(v):
            raise ValueError(f"{name} must be finite, got {v!r}")

    dd = copy.deepcopy(doc_dict)

    def _clean(v: float) -> float:
        return 0.0 if abs(v) < 1e-12 else round(v, 9)

    shift = (dxf != 0.0) or (dyf != 0.0) or (dzf != 0.0)
    matched = 0
    for a in dd.get("antennas") or []:
        for w in a.get("wires") or []:
            if int(w["id"]) not in target_ids:
                continue
            matched += 1
            if shift:
                for pt in ("p1", "p2"):
                    w[pt]["x"] = _clean(float(w[pt]["x"]) + dxf)
                    w[pt]["y"] = _clean(float(w[pt]["y"]) + dyf)
                    w[pt]["z"] = _clean(float(w[pt]["z"]) + dzf)
            if new_r is not None:
                w["radius_mm"] = round(new_r, 9)
            if seg is not None:
                w["seg"] = int(seg)
    if matched == 0:
        raise ValueError("no matching wire IDs to update")
    return dd


def split_wires_into(
    doc_dict: dict[str, Any],
    wire_ids: set[int] | list[int] | tuple[int, ...],
    n: int,
) -> tuple[dict[str, Any], list[int]]:
    """Split each wire in ``wire_ids`` into ``n`` collinear sub-wires."""
    if isinstance(n, bool) or not isinstance(n, int) or int(n) < 2:
        raise ValueError(f"n must be an integer >= 2, got {n!r}")
    target_ids = {int(i) for i in wire_ids}
    if not target_ids:
        raise ValueError("wire_ids must be non-empty")

    dd = copy.deepcopy(doc_dict)
    next_id = _next_wire_id(dd)
    result_ids: list[int] = []
    matched = 0

    for a in dd.get("antennas") or []:
        sources = a.get("sources", [])
        new_wires: list[dict[str, Any]] = []
        for w in a.get("wires") or []:
            wid = int(w["id"])
            if wid not in target_ids:
                new_wires.append(w)
                continue
            matched += 1

            pts = [
                {
                    ax: float(w["p1"][ax])
                    + (float(w["p2"][ax]) - float(w["p1"][ax])) * (i / n)
                    for ax in AXIS_NAMES
                }
                for i in range(n + 1)
            ]

            has_c_source = any(
                int(s["wire"]) == wid
                and str(s.get("pulse", "C0")).upper().startswith("C")
                for s in sources
            )

            seg_raw = w.get("seg", 0)
            if (
                isinstance(seg_raw, int)
                and not isinstance(seg_raw, bool)
                and seg_raw > 0
            ):
                qrest = max(1, int(round(seg_raw / n)))
                q0 = qrest + 1 if (has_c_source and qrest % 2 == 0) else qrest
            else:
                q0 = seg_raw
                qrest = seg_raw

            sub_ids = [wid]
            for _j in range(1, n):
                sub_ids.append(next_id)
                next_id += 1
            for j in range(n):
                new_wires.append(
                    {
                        "id": sub_ids[j],
                        "p1": dict(pts[j]),
                        "p2": dict(pts[j + 1]),
                        "radius_mm": w["radius_mm"],
                        "seg": q0 if j == 0 else qrest,
                    }
                )
            result_ids.extend(sub_ids)
        a["wires"] = new_wires

    if matched == 0:
        raise ValueError("no matching wire IDs to split")
    return dd, result_ids


def merge_wires_into_one(
    doc_dict: dict[str, Any],
    wire_ids: set[int] | list[int] | tuple[int, ...],
) -> tuple[dict[str, Any], int]:
    """Merge a connected open chain of wires into a single wire."""
    _chain_err = "selected wires must form a single connected open chain to merge into 1 wire"
    target_ids = {int(i) for i in wire_ids}
    if len(target_ids) < 2:
        raise ValueError("select at least 2 connected wires to merge")

    dd = copy.deepcopy(doc_dict)

    def _nk(pt: dict[str, Any]) -> tuple[float, float, float]:
        return (
            round(float(pt["x"]), 5),
            round(float(pt["y"]), 5),
            round(float(pt["z"]), 5),
        )

    matched: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for a in dd.get("antennas") or []:
        for w in a.get("wires") or []:
            if int(w["id"]) in target_ids:
                matched.append((a, w))
    if len(matched) != len(target_ids):
        raise ValueError("all selected wires must exist in the same antenna")
    if len({id(a) for a, _w in matched}) != 1:
        raise ValueError("all selected wires must exist in the same antenna")
    ant = matched[0][0]

    adj: dict[tuple[float, float, float], dict[tuple[float, float, float], dict[str, Any]]] = {}
    for _a, w in matched:
        k1, k2 = _nk(w["p1"]), _nk(w["p2"])
        if k1 == k2:
            raise ValueError(_chain_err)
        adj.setdefault(k1, {})[k2] = w
        adj.setdefault(k2, {})[k1] = w

    for nbrs in adj.values():
        if len(nbrs) > 2:
            raise ValueError(_chain_err)
    ends = [k for k, nbrs in adj.items() if len(nbrs) == 1]
    if len(ends) != 2:
        raise ValueError(_chain_err)
    start_key, end_key = ends

    seen: set[tuple[float, float, float]] = set()
    stack: list[tuple[float, float, float]] = [start_key]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        for nb in adj[cur]:
            if nb not in seen:
                stack.append(nb)
    if len(seen) != len(adj):
        raise ValueError(_chain_err)

    start_pt: dict[str, Any] | None = None
    end_pt: dict[str, Any] | None = None
    prev: tuple[float, float, float] | None = None
    cur = start_key
    visited = 0
    while cur != end_key:
        options = [nb for nb in adj[cur] if nb != prev]
        if len(options) != 1:
            raise ValueError(_chain_err)
        nxt = options[0]
        w = adj[cur][nxt]
        if start_pt is None:
            start_pt = copy.deepcopy(w["p1"] if _nk(w["p1"]) == cur else w["p2"])
        if nxt == end_key:
            end_pt = copy.deepcopy(w["p1"] if _nk(w["p1"]) == nxt else w["p2"])
        visited += 1
        prev, cur = cur, nxt
    if visited != len(target_ids) or start_pt is None or end_pt is None:
        raise ValueError(_chain_err)

    kept_id = next(
        (
            int(s["wire"])
            for s in ant.get("sources", [])
            if int(s["wire"]) in target_ids
        ),
        min(target_ids),
    )

    num = 0.0
    den = 0.0
    nonzero: list[float] = []
    for _a, w in matched:
        p1, p2 = w["p1"], w["p2"]
        length = math.sqrt(
            (float(p2["x"]) - float(p1["x"])) ** 2
            + (float(p2["y"]) - float(p1["y"])) ** 2
            + (float(p2["z"]) - float(p1["z"])) ** 2
        )
        r = float(w["radius_mm"])
        if r != 0.0:
            num += length * abs(r)
            den += length
            nonzero.append(r)
    if nonzero:
        merged_r = num / den if den > 0.0 else sum(abs(r) for r in nonzero) / len(nonzero)
        if all(r < 0.0 for r in nonzero):
            merged_r = -merged_r
    else:
        merged_r = 0.0
    merged_r = round(merged_r, 9)

    segs = [int(w.get("seg", 0)) for _a, w in matched]
    if all(s > 0 for s in segs):
        merged_seg = sum(segs)
        has_c_source = any(
            int(s["wire"]) in target_ids
            and str(s.get("pulse", "C0")).upper().startswith("C")
            for s in ant.get("sources", [])
        )
        if has_c_source and merged_seg % 2 == 0:
            merged_seg += 1
    else:
        kept_wire = next(w for _a, w in matched if int(w["id"]) == kept_id)
        merged_seg = kept_wire.get("seg", 0)

    for s in ant.get("sources", []):
        if int(s["wire"]) in target_ids:
            s["wire"] = kept_id
    for ld in ant.get("loads", []):
        if int(ld["wire"]) in target_ids:
            ld["wire"] = kept_id

    first_idx = next(
        i for i, w in enumerate(ant["wires"]) if int(w["id"]) in target_ids
    )
    merged_wire = {
        "id": kept_id,
        "p1": start_pt,
        "p2": end_pt,
        "radius_mm": merged_r,
        "seg": merged_seg,
    }
    ant["wires"] = [
        w
        for i, w in enumerate(ant["wires"])
        if i != first_idx and int(w["id"]) not in target_ids
    ]
    ant["wires"].insert(first_idx, merged_wire)
    return dd, kept_id


def transform_wire_cells(
    doc_dict: dict[str, Any],
    cells: Sequence[tuple[int, int]],
    *,
    op: str,
    value: float,
    proportional: bool = False,
    preserve_altitude: bool = True,
) -> dict[str, Any]:
    """Apply an arithmetic operation to selected spreadsheet-style wire cells.

    Column indices: ``0=id`` (read-only), ``1=x1, 2=y1, 3=z1, 4=x2, 5=y2,
    6=z2, 7=radius_mm, 8=seg, 9=L_m, 10=diam_mm``. ``op`` is one of
    ``"pct"``, ``"mul"``, ``"add"``, ``"set"``. With ``proportional=True``
    and a multiplicative op, the whole selection is scaled via
    ``scale_antenna_geometry``; otherwise each selected cell is edited
    individually (length edits rescale around the wire midpoint).
    """
    if op not in ("pct", "mul", "add", "set"):
        raise ValueError(f"op must be one of 'pct', 'mul', 'add', 'set', got {op!r}")
    if not math.isfinite(float(value)):
        raise ValueError(f"value must be finite, got {value!r}")
    value = float(value)

    wires = [
        w
        for a in (doc_dict.get("antennas") or [])
        for w in (a.get("wires") or [])
    ]
    known_ids = {int(w["id"]) for w in wires}
    editable = [
        (int(wid), int(col))
        for wid, col in cells
        if int(wid) in known_ids and 1 <= int(col) <= 10
    ]
    if not editable:
        raise ValueError("No editable cells selected.")

    # ---- Proportional whole-selection scaling ------------------------------
    if proportional and op in ("pct", "mul"):
        factor = value / 100.0 if op == "pct" else value
        if factor <= 0.0:
            raise ValueError(f"Scale factor must be positive, got {factor!r}")
        wire_ids = {wid for wid, _ in editable}
        scale_diam = factor if any(c in (7, 10) for _, c in editable) else 1.0
        return scale_antenna_geometry(
            doc_dict,
            scale_x=factor,
            scale_y=factor,
            scale_z=factor,
            scale_diameter=scale_diam,
            preserve_altitude=preserve_altitude,
            wire_ids=wire_ids,
        )

    # ---- Per-cell / per-column mode ----------------------------------------
    out = copy.deepcopy(doc_dict)
    cols_by_wid: dict[int, set[int]] = {}
    for wid, col in editable:
        cols_by_wid.setdefault(wid, set()).add(col)

    factor = (value / 100.0) if op == "pct" else value
    if op in ("pct", "mul") and factor <= 0.0 and any(
        c in (7, 8, 9, 10) for cols in cols_by_wid.values() for c in cols
    ):
        raise ValueError("Scale factor must be positive for radius, seg, length, or diameter.")

    for ant in (out.get("antennas") or []):
        for w in (ant.get("wires") or []):
            wid = int(w["id"])
            if wid not in cols_by_wid:
                continue
            cols = cols_by_wid[wid]

            p1 = [float(w["p1"]["x"]), float(w["p1"]["y"]), float(w["p1"]["z"])]
            p2 = [float(w["p2"]["x"]), float(w["p2"]["y"]), float(w["p2"]["z"])]

            # Coordinate columns 1..3 -> p1, 4..6 -> p2.
            for c in (1, 2, 3):
                if c in cols:
                    v = p1[c - 1]
                    if op == "pct":
                        p1[c - 1] = v * factor
                    elif op == "mul":
                        p1[c - 1] = v * value
                    elif op == "add":
                        p1[c - 1] = v + value
                    else:
                        p1[c - 1] = value
            for c in (4, 5, 6):
                if c in cols:
                    v = p2[c - 4]
                    if op == "pct":
                        p2[c - 4] = v * factor
                    elif op == "mul":
                        p2[c - 4] = v * value
                    elif op == "add":
                        p2[c - 4] = v + value
                    else:
                        p2[c - 4] = value

            # Length column 9: rescale around midpoint unless endpoints were
            # already edited (prevents double-scaling when the full row is selected).
            if 9 in cols and not any(c in (1, 2, 3, 4, 5, 6) for c in cols):
                cur_len = math.dist(p1, p2)
                if cur_len <= 1e-12:
                    raise ValueError(f"Wire {wid} has zero length; cannot scale length.")
                if op == "pct":
                    new_len = cur_len * factor
                elif op == "mul":
                    new_len = cur_len * value
                elif op == "add":
                    new_len = cur_len + value
                else:
                    new_len = value
                if new_len <= 1e-6:
                    raise ValueError(f"Wire {wid} length must be > 1e-6 after transform.")
                mid = [(p1[i] + p2[i]) * 0.5 for i in range(3)]
                scale = new_len / cur_len
                for i in range(3):
                    p1[i] = mid[i] + (p1[i] - mid[i]) * scale
                    p2[i] = mid[i] + (p2[i] - mid[i]) * scale

            w["p1"] = {"x": p1[0], "y": p1[1], "z": p1[2]}
            w["p2"] = {"x": p2[0], "y": p2[1], "z": p2[2]}
            if math.dist(p1, p2) <= 1e-9:
                raise ValueError(f"Wire {wid} collapsed to zero length.")

            # Radius column 7.
            if 7 in cols:
                r = float(w.get("radius_mm", 1.0))
                if op in ("pct", "mul"):
                    w["radius_mm"] = r * factor
                elif op == "add":
                    if r != 0.0:
                        w["radius_mm"] = (-1.0 if r < 0 else 1.0) * max(
                            1e-6, abs(r) + value
                        )
                    else:
                        w["radius_mm"] = max(0.0, value)
                else:
                    w["radius_mm"] = value
            # Diameter column 10 (else-branch: radius takes precedence).
            elif 10 in cols:
                r = float(w.get("radius_mm", 1.0))
                diam = 2.0 * abs(r)
                sign = -1.0 if r < 0 else 1.0
                if op in ("pct", "mul"):
                    w["radius_mm"] = r * factor
                elif op == "add":
                    if diam + value <= 1e-6:
                        raise ValueError(f"Wire {wid} diameter must be > 1e-6 after transform.")
                    w["radius_mm"] = sign * (diam + value) * 0.5
                else:
                    if value < 0.0:
                        raise ValueError(f"Wire {wid} diameter must be >= 0.0.")
                    w["radius_mm"] = sign * value * 0.5

            # Segmentation column 8.
            if 8 in cols:
                seg = int(w.get("seg", -1))
                if op in ("pct", "mul"):
                    w["seg"] = max(1, int(round(seg * factor))) if seg > 0 else seg
                elif op == "add":
                    if seg > 0:
                        w["seg"] = max(1, int(round(seg + value)))
                    else:
                        w["seg"] = max(-3, int(round(seg + value)))
                else:
                    new_seg = int(round(value))
                    if new_seg < -3:
                        raise ValueError(f"seg must be >= -3, got {new_seg!r}")
                    w["seg"] = new_seg

    return out
