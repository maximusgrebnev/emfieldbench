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
from typing import Any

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
    "add_loop_element",
    "add_stepped_element",
    "add_straight_element",
    "antenna_physical_summary",
    "auto_connect_endpoints",
    "auto_grid_step_m",
    "auto_segment_count",
    "delete_wire_by_id",
    "resize_wire_real_dims",
    "suggest_element_defaults",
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
