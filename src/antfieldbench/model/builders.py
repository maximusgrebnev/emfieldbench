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

from typing import Any

import numpy as np

from .document import AntennaDocument

C_M_PER_S = 299_792_458.0  # frozen in NUMERICAL_CONVENTIONS §1
#: solver-measured thin-wire resonance (M8b anchor), fraction of λ
RESONANT_HALF_WAVE = 0.4745

__all__ = ["build_dipole", "build_loop", "build_vertical", "build_yagi",
           "build_vquad", "build_triangle", "build_fan", "build_gp",
           "build_inverted_v", "build_inverted_l"]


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
    lam = C_M_PER_S / float(freq_hz)
    length = (float(length_m) if length_m is not None
              else RESONANT_HALF_WAVE * lam)
    if length <= 0 or radius_mm <= 0:
        raise ValueError("build_dipole: length and radius must be > 0")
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
    lam = C_M_PER_S / float(freq_hz)
    if not 0 < perimeter_lambda <= 0.3:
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
    lam = C_M_PER_S / float(freq_hz)
    h = (float(height_m) if height_m is not None
         else RESONANT_HALF_WAVE / 2.0 * lam)
    if h <= 0 or radius_mm <= 0:
        raise ValueError("build_vertical: height and radius must be > 0")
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
               seg: int = 21) -> AntennaDocument:
    """Collinear-axis yagi in free space: each element is a wire along
    y centered at (x, 0, 0). elements = [{\"x\": m, \"length\": m,
    \"seg\": optional}]. Wires only — no boom (documented)."""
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
        if length <= 0:
            raise ValueError(f"build_yagi: element {i} length must be > 0")
        _require_odd_centre(f"build_yagi element {i}",
                            int(el.get("seg", seg)))
        wires.append(_wire(i + 1, (x, -length / 2.0, 0.0),
                           (x, length / 2.0, 0.0),
                           float(el.get("radius_mm", radius_mm)),
                           int(el.get("seg", seg))))
    return _template("yagi", freq_hz, zref_ohm, _free_ground(), wires,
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
    lam = C_M_PER_S / float(freq_hz)
    if not 0 < perimeter_lambda <= 0.3:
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
    lam = C_M_PER_S / float(freq_hz)
    if not 0 < perimeter_lambda <= 0.3:
        raise ValueError("build_triangle: perimeter_lambda in (0, 0.3] "
                         "validated envelope (card bench-003 class)")
    side = perimeter_lambda * lam / 3.0
    pts = [(0.0, 0.0), (side, 0.0), (side / 2.0, side * 0.5 ** 0.5)]
    wires = [_wire(i + 1, (*pts[i], 0.0), (*pts[(i + 1) % 3], 0.0),
                   radius_mm, seg) for i in range(3)]
    return _template("triangle", freq_hz, zref_ohm, _free_ground(),
                     wires, [{"wire": 1, "pulse": "B0",
                              "voltage_v": 1.0, "phase_deg": 0.0}])


def build_fan(freq_hz: float, arms: list[dict[str, Any]], *,
              radius_mm: float = 1.0, seg: int = 21,
              zref_ohm: float = 50.0) -> AntennaDocument:
    """Fan dipole in z = 0: each arm {\"angle_deg\": a, \"length\": L}
    is two half-wires meeting at the ORIGIN, so every endpoint that
    touches the feed point is EXACTLY (0,0,0) — the junction rule does
    the bonding. Driven by B0 on wire 1's origin endpoint.
    (A fan is NOT a trap: all arms are real wires, all coupled — the
    M9i Yagi gate style applies: expect every arm to matter.)"""
    if not arms:
        raise ValueError("build_fan: needs at least one arm")
    wires: list[dict] = []
    for i, arm in enumerate(arms):
        try:
            ang, length = float(arm["angle_deg"]), float(arm["length"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"build_fan: arm {i} needs numeric angle_deg and length"
            ) from exc
        if length <= 0:
            raise ValueError(f"build_fan: arm {i} length must be > 0")
        a = np.radians(ang)
        ux, uy = np.cos(a), np.sin(a)
        h = length / 2.0
        wires.append(_wire(len(wires) + 1, (0.0, 0.0, 0.0),
                           (ux * h, uy * h, 0.0), radius_mm, seg))
        wires.append(_wire(len(wires) + 1, (-ux * h, -uy * h, 0.0),
                           (0.0, 0.0, 0.0), radius_mm, seg))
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
    lam = C_M_PER_S / float(freq_hz)
    if n_radials < 1:
        raise ValueError(f"build_gp: n_radials must be >= 1, got "
                         f"{n_radials}")
    if eps <= 0 or sigma_ms_per_m < 0:
        raise ValueError("build_gp: needs eps > 0 and sigma >= 0 for "
                         "real ground")
    a = (float(feed_height_m) if feed_height_m is not None
         else 0.15 * lam)
    if a < 0.1 * lam:
        raise ValueError(
            "build_gp: feed_height_m must be >= 0.1*lambda "
            "(M2d-A validity floor, NUMERICAL_CONVENTIONS §11) — "
            "on-ground radials are formulation-degenerate (pec mode "
            "refuses contact, Sommerfeld refuses in-plane edges)")
    h = (float(height_m) if height_m is not None
         else RESONANT_HALF_WAVE / 2.0 * lam)
    rl = (float(radial_length_m) if radial_length_m is not None
          else 0.1 * lam)
    if h <= 0 or rl <= 0:
        raise ValueError("build_gp: height and radial length must be > 0")
    tilt = np.radians(float(radial_tilt_deg))
    far_z = a - rl * np.sin(max(tilt, 0.0))
    if far_z < 0.1 * lam:
        raise ValueError(
            f"build_gp: radial far end would drop to z = {far_z:.4g} m "
            f"(< 0.1*lambda = {0.1 * lam:.4g} m) — outside the M2d-A "
            "clearance window; shorten the radials, reduce the tilt "
            "or raise the feed point")
    wires = [_wire(1, (0.0, 0.0, a), (0.0, 0.0, a + h), radius_mm, seg)]
    for k in range(n_radials):
        ang = 2.0 * np.pi * k / n_radials
        horiz = rl * np.cos(tilt)
        wires.append(_wire(k + 2, (0.0, 0.0, a),
                           (horiz * np.cos(ang), horiz * np.sin(ang),
                            a - rl * np.sin(tilt)),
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
    lam = C_M_PER_S / float(freq_hz)
    if not 0 < included_angle_deg < 180:
        raise ValueError("build_inverted_v: included_angle_deg in (0, "
                         "180) — a flat V is a straight wire, a closed "
                         "one is not a V")
    L = (float(leg_length_m) if leg_length_m is not None
         else RESONANT_HALF_WAVE / 2.0 * lam)
    if L <= 0:
        raise ValueError("build_inverted_v: leg length must be > 0")
    t = np.radians(included_angle_deg / 2.0)
    st, ct = np.sin(t), np.cos(t)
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
    h, t = float(height_m), float(top_m)
    if h <= 0 or t <= 0:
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
