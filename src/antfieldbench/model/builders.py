"""M9i builders: parametric generators producing GUARD-VALID documents.

Every builder returns ``AntennaDocument.from_dict(...)`` — the schema
guards ARE the builder's contract; nothing is emitted that a solve
would later refuse. Geometry conventions (documented, matching the
bench decks): wires run along y, boom along x, ground plane is z = 0,
lengths in metres ("m" unit mode), radii in mm.

Honest defaults (documented, not marketing):
- default SEG is an ODD manual uniform count (21; 3 per loop side):
  the frozen audit rule (§5) requires odd per-wire N for centre ("C")
  pulses, and taper mode auto-selects N by length — which can be even
  and would make the built document unsolvable. Builders emit
  guard-valid AND solvable documents; taper (-1) remains available
  when the pulse position allows it;
- dipole default length = 0.4745 lambda — the SOLVER-MEASURED
  resonance of the thin reference wire (M8b anchor: 10.1254 m at
  14.05 MHz), not the book shorthand 0.47;
- vertical default height = 0.23725 lambda (= the measured resonance
  halved) over PERFECT ground — NOT the geometric λ/4, which sits
  past the thin-wire resonance (measured: strongly inductive);
- Yagi: wires only — no boom is modeled (MMANA parity: a boom is
  geometry only if you draw it).

M9j adds vquad, triangle (delta loop), fan, gp (radials over REAL
ground — documented why not PERFECT), inverted-V and inverted-L (no
default heights: the resonant split is caller's choice, no number to
hide behind). M9j feeds all sit on shared endpoints and use B0, so
the §5 odd-centre audit does not bind them.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .document import AntennaDocument

C_M_PER_S = 299_792_458.0  # frozen in NUMERICAL_CONVENTIONS §1
#: solver-measured thin-wire resonance (M8b anchor), fraction of λ
RESONANT_HALF_WAVE = 0.4745

__all__ = ["build_dipole", "build_loop", "build_vertical", "build_yagi",
           "build_vquad", "build_triangle", "build_fan", "build_gp",
           "build_inverted_v", "build_inverted_l",
           "build_moxon", "build_quad", "build_biquad",
           "build_corner_reflector"]


def _template(name: str, freq_hz: float, zref_ohm: float,
              ground: dict[str, Any], wires: list[dict],
              sources: list[dict], *, gim: str = "pec") -> AntennaDocument:
    dd = {
        "schema": "antfieldbench/project@0.1",
        "meta": {"name": f"builder-{name}", "unit_mode": "m",
                 "freq_hz": float(freq_hz), "created": "",
                 "antfieldbench_version": ""},
        "ground": ground,
        "setup": {"zref_ohm": float(zref_ohm),
                  "fb_rear_sector_deg": 120.0,
                  "seg_defaults": {"mode": "taper"},
                  "ground_impedance_mode": gim},
        "antennas": [{"name": "A1", "wires": wires,
                      "sources": sources, "loads": []}],
    }
    return AntennaDocument.from_dict(dd)  # the guards decide


def _wire(wid: int, p1, p2, radius_mm: float, seg: int) -> dict:
    return {"id": wid,
            "p1": {"x": p1[0], "y": p1[1], "z": p1[2]},
            "p2": {"x": p2[0], "y": p2[1], "z": p2[2]},
            "radius_mm": float(radius_mm), "seg": int(seg)}


def _free_ground() -> dict:
    return {"mode": "free", "layers": [], "add_height_m": 0.0,
            "virtual_ground": False}


def _pos_finite(what: str, name: str, value: float) -> float:
    v = float(value)
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"{what}: {name} must be finite and > 0, got {value!r}")
    return v


def _require_odd_centre(what: str, seg: int) -> None:
    """Centre ("C") pulses need an odd per-wire count (audit §5); with
    a manual SEG we can enforce it AT BUILD TIME instead of failing
    later at solve time. Auto/taper (-1/-2/-3, 0) is left to the
    audit — the refusal, if any, is still by name."""
    if seg > 0 and seg % 2 == 0:
        raise ValueError(f"{what}: seg must be ODD for a centre-fed "
                         f"wire (audit rule §5), got {seg}")


def build_dipole(freq_hz: float, *, length_m: float | None = None,
                 radius_mm: float = 1.0, seg: int = 21,
                 zref_ohm: float = 50.0) -> AntennaDocument:
    freq_hz = _pos_finite("build_dipole", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_dipole", "radius_mm", radius_mm)
    lam = C_M_PER_S / freq_hz
    length = (
        _pos_finite("build_dipole", "length_m", length_m)
        if length_m is not None
        else RESONANT_HALF_WAVE * lam
    )
    _require_odd_centre("build_dipole", seg)
    h = length / 2.0
    return _template(
        "dipole", freq_hz, zref_ohm, _free_ground(),
        [_wire(1, (0.0, -h, 0.0), (0.0, h, 0.0), radius_mm, seg)],
        [{"wire": 1, "pulse": "C0", "voltage_v": 1.0,
          "phase_deg": 0.0}])


def build_loop(freq_hz: float, *, perimeter_lambda: float = 0.1,
               radius_mm: float = 1.0, seg: int = 3,
               zref_ohm: float = 50.0) -> AntennaDocument:
    """Square loop in the z = 0 plane, perimeter = perimeter_lambda*λ,
    corners shared at EXACT coordinates (junction clustering kicks in
    exactly like the bench-003 card)."""
    freq_hz = _pos_finite("build_loop", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_loop", "radius_mm", radius_mm)
    lam = C_M_PER_S / freq_hz
    if not (math.isfinite(perimeter_lambda) and 0 < perimeter_lambda <= 0.3):
        raise ValueError("build_loop: perimeter_lambda in (0, 0.3] "
                         "validated envelope (card bench-003 class)")
    _require_odd_centre("build_loop", seg)
    side = perimeter_lambda * lam / 4.0
    a = side / 2.0
    corners = [(-a, -a), (a, -a), (a, a), (-a, a)]
    wires = [_wire(i + 1, (*corners[i], 0.0), (*corners[(i + 1) % 4],
                           0.0), radius_mm, seg)
             for i in range(4)]
    return _template("loop", freq_hz, zref_ohm, _free_ground(), wires,
                     [{"wire": 1, "pulse": "C0", "voltage_v": 1.0,
                       "phase_deg": 0.0}])


def build_vertical(freq_hz: float, *, height_m: float | None = None,
                   radius_mm: float = 1.0, seg: int = 15,
                   zref_ohm: float = 50.0) -> AntennaDocument:
    """Monopole at the origin, z from 0 to h, over PERFECT ground
    (image theory — the validated monopole class, cards 002/005).
    Default height = RESONANT_HALF_WAVE/2 * λ (the measured thin-wire
    resonance halved), fed B0 at the ground-plane end."""
    freq_hz = _pos_finite("build_vertical", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_vertical", "radius_mm", radius_mm)
    lam = C_M_PER_S / freq_hz
    h = (
        _pos_finite("build_vertical", "height_m", height_m)
        if height_m is not None
        else RESONANT_HALF_WAVE / 2.0 * lam
    )
    ground = {"mode": "perfect", "layers": [], "add_height_m": 0.0,
              "virtual_ground": False}
    return _template(
        "vertical", freq_hz, zref_ohm, ground,
        [_wire(1, (0.0, 0.0, 0.0), (0.0, 0.0, h), radius_mm, seg)],
        [{"wire": 1, "pulse": "B0", "voltage_v": 1.0,
          "phase_deg": 0.0}])


def build_yagi(freq_hz: float,
               elements: list[dict[str, Any]], *, source_index: int = 0,
               radius_mm: float = 1.0, zref_ohm: float = 50.0,
               seg: int = 21, height_m: float = 0.0,
               ground_mode: str = "free", eps: float = 13.0,
               sigma_ms_per_m: float = 5.0) -> AntennaDocument:
    """Collinear-axis yagi: each element is a wire along y centered at
    (x, 0, height_m). elements = [{\"x\": m, \"length\": m, \"seg\": opt}].
    Optional ``height_m`` and ``ground_mode`` ('free'|'perfect'|'real')
    support elevated DX beams over ground. Wires only — no boom."""
    freq_hz = _pos_finite("build_yagi", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_yagi", "radius_mm", radius_mm)
    lam = C_M_PER_S / freq_hz
    hz = float(height_m)
    if not math.isfinite(hz) or hz < 0.0:
        raise ValueError(f"build_yagi: height_m must be finite >= 0, got {height_m!r}")
    if ground_mode == "free":
        ground = _free_ground()
    elif ground_mode == "perfect":
        if hz <= 0.0:
            raise ValueError("build_yagi: perfect ground requires height_m > 0")
        ground = {"mode": "perfect", "layers": [], "add_height_m": 0.0,
                  "virtual_ground": False}
    elif ground_mode == "real":
        if hz < 0.1 * lam:
            raise ValueError(
                f"build_yagi: real ground requires height_m >= 0.1*lambda "
                f"({0.1 * lam:.4g} m), got {hz:.4g} m"
            )
        ground = {"mode": "real",
                  "layers": [{"eps": float(eps),
                              "sigma_ms_per_m": float(sigma_ms_per_m)}],
                  "add_height_m": 0.0, "virtual_ground": False}
    else:
        raise ValueError(f"build_yagi: unknown ground_mode {ground_mode!r}")
    if not elements:
        raise ValueError("build_yagi: needs at least one element")
    if not 0 <= source_index < len(elements):
        raise ValueError(f"build_yagi: source_index {source_index} out "
                         f"of range for {len(elements)} elements")
    wires = []
    for i, el in enumerate(elements):
        try:
            x, length = float(el["x"]), float(el["length"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"build_yagi: element {i} needs numeric x and length"
            ) from exc
        if not math.isfinite(x):
            raise ValueError(f"build_yagi: element {i} x must be finite")
        if not math.isfinite(length) or length <= 0:
            raise ValueError(f"build_yagi: element {i} length must be > 0")
        el_r = _pos_finite(
            f"build_yagi element {i}",
            "radius_mm",
            float(el.get("radius_mm", radius_mm)),
        )
        el_seg = int(el.get("seg", seg))
        _require_odd_centre(f"build_yagi element {i}", el_seg)
        wires.append(_wire(i + 1, (x, -length / 2.0, hz),
                           (x, length / 2.0, hz),
                           el_r, el_seg))
    return _template("yagi", freq_hz, zref_ohm, ground, wires,
                     [{"wire": source_index + 1, "pulse": "C0",
                       "voltage_v": 1.0, "phase_deg": 0.0}])


# -- M9j: more parametric forms ----------------------------------------
# All M9j feeds sit on a SHARED ENDPOINT (junction cluster) and use B0
# (first segment), never C — so the odd-centre audit rule (§5) does not
# bind them; odd SEG defaults are kept for uniformity, not enforced.

def build_vquad(freq_hz: float, *, perimeter_lambda: float = 0.1,
                radius_mm: float = 1.0, seg: int = 21,
                zref_ohm: float = 50.0) -> AntennaDocument:
    """Square loop in the VERTICAL y-z plane at x = 0, bottom corner at
    the origin, fed B0 there. Perimeter envelope (0, 0.3] like the
    horizontal loop: same small-loop (magnetic dipole) class."""
    freq_hz = _pos_finite("build_vquad", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_vquad", "radius_mm", radius_mm)
    lam = C_M_PER_S / freq_hz
    if not (math.isfinite(perimeter_lambda) and 0 < perimeter_lambda <= 0.3):
        raise ValueError("build_vquad: perimeter_lambda in (0, 0.3] "
                         "validated envelope (card bench-003 class)")
    s = perimeter_lambda * lam / 4.0
    corners = [(0.0, 0.0), (0.0, s), (s, s), (s, 0.0)]  # (y, z)
    wires = [_wire(i + 1, (0.0, *corners[i]), (0.0, *corners[(i + 1) % 4]),
                   radius_mm, seg) for i in range(4)]
    return _template("vquad", freq_hz, zref_ohm, _free_ground(), wires,
                     [{"wire": 1, "pulse": "B0", "voltage_v": 1.0,
                       "phase_deg": 0.0}])


def build_triangle(freq_hz: float, *, perimeter_lambda: float = 0.1,
                   radius_mm: float = 1.0, seg: int = 21,
                   zref_ohm: float = 50.0) -> AntennaDocument:
    """Equilateral delta loop in z = 0, fed B0 at a base corner;
    corners shared at EXACT coordinates. Same (0, 0.3] envelope."""
    freq_hz = _pos_finite("build_triangle", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_triangle", "radius_mm", radius_mm)
    lam = C_M_PER_S / freq_hz
    if not (math.isfinite(perimeter_lambda) and 0 < perimeter_lambda <= 0.3):
        raise ValueError("build_triangle: perimeter_lambda in (0, 0.3] "
                         "validated envelope (card bench-003 class)")
    side = perimeter_lambda * lam / 3.0
    pts = [(0.0, 0.0), (side, 0.0), (side / 2.0, side * (0.75 ** 0.5))]
    wires = [_wire(i + 1, (*pts[i], 0.0), (*pts[(i + 1) % 3], 0.0),
                   radius_mm, seg) for i in range(3)]
    return _template("triangle", freq_hz, zref_ohm, _free_ground(),
                     wires, [{"wire": 1, "pulse": "B0",
                              "voltage_v": 1.0, "phase_deg": 0.0}])


def build_fan(freq_hz: float, arms: list[dict[str, Any]], *,
              radius_mm: float = 1.0, seg: int = 21,
              zref_ohm: float = 50.0) -> AntennaDocument:
    """Parallel-fed fan dipole in z = 0: a 1-segment center feed bridge
    aligned with arm 0 (driven B0) feeds every arm in parallel.
    Each arm ``{\"angle_deg\": a, \"length\": L}`` connects its ``+`` half
    to ``p_plus`` and its ``-`` half to ``p_minus``, with per-arm segment
    counts matched to the feed-segment length so KCL enforces true
    parallel excitation without segment-length-jump artifacts."""
    freq_hz = _pos_finite("build_fan", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_fan", "radius_mm", radius_mm)
    if not arms:
        raise ValueError("build_fan: needs at least one arm")
    parsed_arms: list[tuple[float, float]] = []
    for i, arm in enumerate(arms):
        try:
            ang, length = float(arm["angle_deg"]), float(arm["length"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"build_fan: arm {i} needs numeric angle_deg and length"
            ) from exc
        if not math.isfinite(ang):
            raise ValueError(f"build_fan: arm {i} angle_deg must be finite")
        if not math.isfinite(length) or length <= 0:
            raise ValueError(f"build_fan: arm {i} length must be > 0")
        parsed_arms.append((ang, length))
    lam = C_M_PER_S / freq_hz
    min_len = min(length for _ang, length in parsed_arms)
    min_gap = 10.0 * radius_mm * 1.0e-3
    if seg > 0:
        n_half_base = max(1, (int(seg) - 1) // 2)
        gap = max(min_gap, min_len / (2 * n_half_base + 1))
    else:
        gap = max(min_gap, min(0.02 * lam, min_len / 5.0))
    if gap >= 0.9 * min_len:
        gap = min_len / 3.0
    a0 = np.radians(parsed_arms[0][0])
    u0x, u0y = float(np.cos(a0)), float(np.sin(a0))
    p_minus = (-0.5 * gap * u0x, -0.5 * gap * u0y, 0.0)
    p_plus = (0.5 * gap * u0x, 0.5 * gap * u0y, 0.0)
    wires: list[dict] = [_wire(1, p_minus, p_plus, radius_mm, 1)]
    for ang, length in parsed_arms:
        a = np.radians(ang)
        ux, uy = float(np.cos(a)), float(np.sin(a))
        h = length / 2.0
        half_len = float(np.hypot(ux * h - p_plus[0], uy * h - p_plus[1]))
        n_half = max(1, int(round(half_len / gap))) if seg > 0 else int(seg)
        wires.append(_wire(len(wires) + 1, p_plus,
                           (ux * h, uy * h, 0.0), radius_mm, n_half))
        wires.append(_wire(len(wires) + 1, (-ux * h, -uy * h, 0.0),
                           p_minus, radius_mm, n_half))
    return _template("fan", freq_hz, zref_ohm, _free_ground(), wires,
                     [{"wire": 1, "pulse": "B0", "voltage_v": 1.0,
                       "phase_deg": 0.0}])


def build_gp(freq_hz: float, *, n_radials: int = 4,
             radial_length_m: float | None = None,
             feed_height_m: float | None = None,
             height_m: float | None = None,
             radial_tilt_deg: float = 0.0,
             radius_mm: float = 1.0, seg: int = 15,
             zref_ohm: float = 50.0, eps: float = 10.0,
             sigma_ms_per_m: float = 2.0) -> AntennaDocument:
    """ELEVATED ground-plane vertical over REAL ground (the validated
    M2d-A clearance class, cf. deck real_pec_h02): mast (0,0,a) ->
    (0,0,a+h) plus N radials starting EXACTLY at the feed point
    (0,0,a), evenly in azimuth, drooping by radial_tilt_deg.
    Every endpoint is kept >= 0.1*lambda above ground AT BUILD TIME —
    the documented M2d-A validity floor (docs/NUMERICAL_CONVENTIONS.md
    §11; the guard enforces the same window at solve time).

    WHY elevated, stated in the refusal: radials ON real ground are
    formulation-degenerate here — the reflection-coefficient (pec)
    path refuses any ground contact, and the Sommerfeld path refuses
    edges LYING in the plane (compose-remainder R1 = 0 divergence;
    momwire refuses the same geometry). MMANA's on-ground radials are
    a model this physics base has explicitly refuted; the builder
    emits the configuration that IS valid: elevated radials
    (rooftop GP)."""
    freq_hz = _pos_finite("build_gp", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_gp", "radius_mm", radius_mm)
    lam = C_M_PER_S / freq_hz
    if isinstance(n_radials, bool) or n_radials < 1:
        raise ValueError(f"build_gp: n_radials must be >= 1, got "
                         f"{n_radials}")
    if not (
        math.isfinite(eps)
        and eps > 0
        and math.isfinite(sigma_ms_per_m)
        and sigma_ms_per_m >= 0
    ):
        raise ValueError("build_gp: needs finite eps > 0 and sigma >= 0 for "
                         "real ground")
    a = (float(feed_height_m) if feed_height_m is not None
         else 0.15 * lam)
    if not math.isfinite(a) or a < 0.1 * lam:
        raise ValueError(
            "build_gp: feed_height_m must be >= 0.1*lambda "
            "(M2d-A validity floor, NUMERICAL_CONVENTIONS §11) — "
            "on-ground radials are formulation-degenerate (pec mode "
            "refuses contact, Sommerfeld refuses in-plane edges)")
    h = (float(height_m) if height_m is not None
         else RESONANT_HALF_WAVE / 2.0 * lam)
    rl = (float(radial_length_m) if radial_length_m is not None
          else 0.1 * lam)
    if not (math.isfinite(h) and h > 0 and math.isfinite(rl) and rl > 0):
        raise ValueError("build_gp: height and radial length must be > 0")
    tilt_deg = float(radial_tilt_deg)
    if not (math.isfinite(tilt_deg) and -89.0 <= tilt_deg <= 89.0):
        raise ValueError(
            f"build_gp: radial_tilt_deg must be in [-89, 89], got {radial_tilt_deg!r}"
        )
    tilt = np.radians(tilt_deg)
    far_z = a - rl * float(np.sin(tilt))
    if far_z < 0.1 * lam:
        raise ValueError(
            f"build_gp: radial far end would drop to z = {far_z:.4g} m "
            f"(< 0.1*lambda = {0.1 * lam:.4g} m) — outside the M2d-A "
            "clearance window; shorten the radials, reduce the tilt "
            "or raise the feed point")
    wires = [_wire(1, (0.0, 0.0, a), (0.0, 0.0, a + h), radius_mm, seg)]
    for k in range(n_radials):
        ang = 2.0 * np.pi * k / n_radials
        horiz = rl * float(np.cos(tilt))
        wires.append(_wire(k + 2, (0.0, 0.0, a),
                           (horiz * float(np.cos(ang)), horiz * float(np.sin(ang)),
                            far_z),
                           radius_mm, seg))
    ground = {"mode": "real",
              "layers": [{"eps": float(eps),
                          "sigma_ms_per_m": float(sigma_ms_per_m)}],
              "add_height_m": 0.0, "virtual_ground": False}
    return _template("gp", freq_hz, zref_ohm, ground, wires,
                     [{"wire": 1, "pulse": "B0", "voltage_v": 1.0,
                       "phase_deg": 0.0}])


def build_inverted_v(freq_hz: float, *, leg_length_m: float | None = None,
                     included_angle_deg: float = 90.0,
                     radius_mm: float = 1.0, seg: int = 21,
                     zref_ohm: float = 50.0) -> AntennaDocument:
    """Inverted-V dipole: two legs from the apex (0,0,h apex) down at
    +-included_angle/2 from vertical, fed B0 AT THE APEX (shared
    endpoint). Default leg = half the measured resonant length, so the
    TOTAL wire is at the measured 0.4745-lambda anchor; the V bends
    the input impedance down (window, not a fitted value)."""
    freq_hz = _pos_finite("build_inverted_v", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_inverted_v", "radius_mm", radius_mm)
    lam = C_M_PER_S / freq_hz
    if not (math.isfinite(included_angle_deg) and 0 < included_angle_deg < 180):
        raise ValueError("build_inverted_v: included_angle_deg in (0, "
                         "180) — a flat V is a straight wire, a closed "
                         "one is not a V")
    L = (float(leg_length_m) if leg_length_m is not None
         else RESONANT_HALF_WAVE / 2.0 * lam)
    if not math.isfinite(L) or L <= 0:
        raise ValueError("build_inverted_v: leg length must be > 0")
    t = np.radians(included_angle_deg / 2.0)
    st, ct = float(np.sin(t)), float(np.cos(t))
    apex = (0.0, 0.0, L * ct)
    wires = [
        _wire(1, apex, (-L * st, 0.0, 0.0), radius_mm, seg),
        _wire(2, apex, (L * st, 0.0, 0.0), radius_mm, seg),
    ]
    return _template("inverted_v", freq_hz, zref_ohm, _free_ground(),
                     wires, [{"wire": 1, "pulse": "B0",
                              "voltage_v": 1.0, "phase_deg": 0.0}])


def build_inverted_l(freq_hz: float, *, height_m: float, top_m: float,
                     radius_mm: float = 1.0, seg: int = 15,
                     zref_ohm: float = 50.0) -> AntennaDocument:
    """Inverted-L over PERFECT ground: riser (0,0,0)->(0,0,H), top
    (0,0,H)->(0,T,H), fed B0 at the base. No default heights — the
    resonant total length depends on the H:T split (no honest default
    to hide behind), so the caller must specify both (> 0)."""
    freq_hz = _pos_finite("build_inverted_l", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_inverted_l", "radius_mm", radius_mm)
    h, t = float(height_m), float(top_m)
    if not (math.isfinite(h) and h > 0 and math.isfinite(t) and t > 0):
        raise ValueError("build_inverted_l: height_m and top_m must "
                         "both be > 0 (no default: resonance depends "
                         "on the H:T split)")
    ground = {"mode": "perfect", "layers": [], "add_height_m": 0.0,
              "virtual_ground": False}
    wires = [_wire(1, (0.0, 0.0, 0.0), (0.0, 0.0, h), radius_mm, seg),
             _wire(2, (0.0, 0.0, h), (0.0, t, h), radius_mm, seg)]
    return _template("inverted_l", freq_hz, zref_ohm, ground, wires,
                     [{"wire": 1, "pulse": "B0", "voltage_v": 1.0,
                       "phase_deg": 0.0}])


# -- Complex volumetric / multi-element builders -------------------------

def build_moxon(freq_hz: float, *, width_m: float | None = None,
                driven_tail_m: float | None = None,
                reflector_tail_m: float | None = None,
                gap_m: float | None = None,
                radius_mm: float = 1.0, seg: int = 15,
                zref_ohm: float = 50.0) -> AntennaDocument:
    """2-element Moxon Rectangle in z = 0 pointing toward +x.

    Driven element sits at x = +depth/2 (center-fed C0) with tails folded
    back toward -x; parasitic reflector sits at x = -depth/2 with tails
    folded forward toward +x separated by ``gap_m``. Defaults follow
    classic Cebik thin-wire ratios (compact ~0.36λ × 0.13λ footprint).
    """
    freq_hz = _pos_finite("build_moxon", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_moxon", "radius_mm", radius_mm)
    _require_odd_centre("build_moxon", seg)
    lam = C_M_PER_S / freq_hz
    w = (_pos_finite("build_moxon", "width_m", width_m)
         if width_m is not None else 0.362 * lam)
    dt = (_pos_finite("build_moxon", "driven_tail_m", driven_tail_m)
          if driven_tail_m is not None else 0.058 * lam)
    rt = (_pos_finite("build_moxon", "reflector_tail_m", reflector_tail_m)
          if reflector_tail_m is not None else 0.067 * lam)
    gap = (_pos_finite("build_moxon", "gap_m", gap_m)
           if gap_m is not None else 0.015 * lam)
    depth = dt + gap + rt
    xd = depth / 2.0
    xr = -depth / 2.0
    hy = w / 2.0
    # Match tail segment length roughly to main-wire segment length
    dl_main = w / max(seg, 1)
    seg_dt = max(3, int(round(dt / dl_main))) if seg > 0 else seg
    seg_rt = max(3, int(round(rt / dl_main))) if seg > 0 else seg
    wires = [
        # Driven element + two tails
        _wire(1, (xd, -hy, 0.0), (xd, hy, 0.0), radius_mm, seg),
        _wire(2, (xd, hy, 0.0), (xd - dt, hy, 0.0), radius_mm, seg_dt),
        _wire(3, (xd, -hy, 0.0), (xd - dt, -hy, 0.0), radius_mm, seg_dt),
        # Reflector element + two tails
        _wire(4, (xr, -hy, 0.0), (xr, hy, 0.0), radius_mm, seg),
        _wire(5, (xr, hy, 0.0), (xr + rt, hy, 0.0), radius_mm, seg_rt),
        _wire(6, (xr, -hy, 0.0), (xr + rt, -hy, 0.0), radius_mm, seg_rt),
    ]
    return _template("moxon", freq_hz, zref_ohm, _free_ground(), wires,
                     [{"wire": 1, "pulse": "C0", "voltage_v": 1.0,
                       "phase_deg": 0.0}])


def build_quad(freq_hz: float, *, spacing_lambda: float = 0.16,
               driven_perim_lambda: float = 1.045,
               reflector_perim_lambda: float = 1.095,
               radius_mm: float = 1.0, seg: int = 11,
               zref_ohm: float = 50.0) -> AntennaDocument:
    """2-element full-wave Cubical Quad beam pointing toward +x.

    Two square wire loops in vertical y-z planes: driven loop at x = 0
    (center-fed C0 on the bottom wire, horizontal polarization) and
    parasitic reflector loop at x = -spacing_lambda * λ.
    """
    freq_hz = _pos_finite("build_quad", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_quad", "radius_mm", radius_mm)
    sp = _pos_finite("build_quad", "spacing_lambda", spacing_lambda)
    dp = _pos_finite("build_quad", "driven_perim_lambda", driven_perim_lambda)
    rp = _pos_finite("build_quad", "reflector_perim_lambda",
                     reflector_perim_lambda)
    _require_odd_centre("build_quad", seg)
    lam = C_M_PER_S / freq_hz

    def _loop_wires(start_id: int, x: float, perim_lam: float) -> list[dict]:
        half = perim_lam * lam / 8.0
        pts = [(-half, -half), (half, -half), (half, half), (-half, half)]
        return [
            _wire(start_id + i, (x, pts[i][0], pts[i][1]),
                  (x, pts[(i + 1) % 4][0], pts[(i + 1) % 4][1]),
                  radius_mm, seg)
            for i in range(4)
        ]

    wires = (_loop_wires(1, 0.0, dp)
             + _loop_wires(5, -sp * lam, rp))
    return _template("quad", freq_hz, zref_ohm, _free_ground(), wires,
                     [{"wire": 1, "pulse": "C0", "voltage_v": 1.0,
                       "phase_deg": 0.0}])


def build_biquad(freq_hz: float, *, side_lambda: float = 0.25,
                 reflector_dist_lambda: float = 0.13,
                 n_ref_wires: int = 7, radius_mm: float = 0.4,
                 seg: int = 7, zref_ohm: float = 50.0) -> AntennaDocument:
    """Double-quad (BiQuad) figure-8 element over a parallel wire reflector
    grid, pointing toward +x.

    A matched-length 1-segment vertical center bridge (driven B0 along z)
    excites the left and right diamond loops in phase (vertical Z
    polarization) in the x = 0 plane; ``n_ref_wires`` parallel Z-directed
    reflector wires sit at x = -reflector_dist_lambda*λ behind the element.
    """
    freq_hz = _pos_finite("build_biquad", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_biquad", "radius_mm", radius_mm)
    sl = _pos_finite("build_biquad", "side_lambda", side_lambda)
    rd = _pos_finite("build_biquad", "reflector_dist_lambda",
                     reflector_dist_lambda)
    if isinstance(n_ref_wires, bool) or n_ref_wires < 2:
        raise ValueError("build_biquad: n_ref_wires must be >= 2")
    lam = C_M_PER_S / freq_hz
    side = sl * lam
    diag = side * math.sqrt(2.0)
    hdiag = diag / 2.0
    n_side = max(3, int(seg)) if seg > 0 else 7
    gap = max(10.0 * radius_mm * 1e-3, side / n_side)
    hg = gap / 2.0

    # Vertical center feed bridge along z at (0, 0, -hg..+hg), driven B0
    p_bot = (0.0, 0.0, -hg)
    p_top = (0.0, 0.0, hg)
    # Right diamond centered at y = +hdiag, left diamond centered at y = -hdiag
    rt_top = (0.0, hdiag, hdiag)
    rt_out = (0.0, diag, 0.0)
    rt_bot = (0.0, hdiag, -hdiag)
    lt_top = (0.0, -hdiag, hdiag)
    lt_out = (0.0, -diag, 0.0)
    lt_bot = (0.0, -hdiag, -hdiag)

    wires = [
        _wire(1, p_bot, p_top, radius_mm, 1),
        # Right diamond (fed in parallel across p_top / p_bot)
        _wire(2, p_top, rt_top, radius_mm, n_side),
        _wire(3, rt_top, rt_out, radius_mm, n_side),
        _wire(4, rt_out, rt_bot, radius_mm, n_side),
        _wire(5, rt_bot, p_bot, radius_mm, n_side),
        # Left diamond (in phase with right diamond -> Z-polarized)
        _wire(6, p_top, lt_top, radius_mm, n_side),
        _wire(7, lt_top, lt_out, radius_mm, n_side),
        _wire(8, lt_out, lt_bot, radius_mm, n_side),
        _wire(9, lt_bot, p_bot, radius_mm, n_side),
    ]
    # Parallel Z-directed wire-grid reflector plane at x = -rd * lam
    xr = -rd * lam
    ref_half_y = 1.05 * diag
    ref_half_z = 0.72 * diag
    ref_seg = max(7, int(round(2.0 * ref_half_z / (side / n_side))))
    if ref_seg % 2 == 0:
        ref_seg += 1
    for i in range(n_ref_wires):
        y_i = -ref_half_y + 2.0 * ref_half_y * i / (n_ref_wires - 1)
        wires.append(_wire(len(wires) + 1,
                           (xr, y_i, -ref_half_z),
                           (xr, y_i, ref_half_z),
                           radius_mm, ref_seg))
    return _template("biquad", freq_hz, zref_ohm, _free_ground(), wires,
                     [{"wire": 1, "pulse": "B0", "voltage_v": 1.0,
                       "phase_deg": 0.0}])


def build_corner_reflector(freq_hz: float, *, wing_angle_deg: float = 90.0,
                           dipole_offset_lambda: float = 0.50,
                           n_wires_per_wing: int = 6,
                           wing_length_lambda: float = 1.00,
                           wire_height_lambda: float = 0.6,
                           radius_mm: float = 1.0, seg: int = 15,
                           zref_ohm: float = 50.0) -> AntennaDocument:
    """Wire-grid corner reflector antenna pointing toward +x.

    A vertically polarized half-wave driven dipole (along z, center-fed C0)
    sits at (dipole_offset_lambda*λ, 0, 0) inside a V-shaped reflector formed
    by an apex wire at x=0 and ``n_wires_per_wing`` parallel vertical wires
    along each wing at ±wing_angle_deg/2 from +x.
    """
    freq_hz = _pos_finite("build_corner_reflector", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_corner_reflector", "radius_mm", radius_mm)
    off = _pos_finite("build_corner_reflector", "dipole_offset_lambda",
                      dipole_offset_lambda)
    wlen = _pos_finite("build_corner_reflector", "wing_length_lambda",
                       wing_length_lambda)
    wh = _pos_finite("build_corner_reflector", "wire_height_lambda",
                     wire_height_lambda)
    ang = float(wing_angle_deg)
    if not (math.isfinite(ang) and 20.0 <= ang <= 170.0):
        raise ValueError(
            "build_corner_reflector: wing_angle_deg must be in [20, 170]"
        )
    if isinstance(n_wires_per_wing, bool) or n_wires_per_wing < 1:
        raise ValueError(
            "build_corner_reflector: n_wires_per_wing must be >= 1"
        )
    _require_odd_centre("build_corner_reflector", seg)
    lam = C_M_PER_S / freq_hz
    d_half = RESONANT_HALF_WAVE * lam / 2.0
    r_half = wh * lam / 2.0
    xd = off * lam
    wires = [
        # Driven dipole at focus
        _wire(1, (xd, 0.0, -d_half), (xd, 0.0, d_half), radius_mm, seg),
        # Apex reflector wire
        _wire(2, (0.0, 0.0, -r_half), (0.0, 0.0, r_half), radius_mm, seg),
    ]
    half_ang = math.radians(ang / 2.0)
    for k in range(1, n_wires_per_wing + 1):
        s = wlen * lam * k / n_wires_per_wing
        wx = s * math.cos(half_ang)
        wy = s * math.sin(half_ang)
        wires.append(_wire(len(wires) + 1, (wx, wy, -r_half),
                           (wx, wy, r_half), radius_mm, seg))
        wires.append(_wire(len(wires) + 1, (wx, -wy, -r_half),
                           (wx, -wy, r_half), radius_mm, seg))
    return _template("corner_reflector", freq_hz, zref_ohm, _free_ground(),
                     wires, [{"wire": 1, "pulse": "C0", "voltage_v": 1.0,
                              "phase_deg": 0.0}])
