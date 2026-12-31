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
           "build_corner_reflector",
           "build_circle", "build_ellipse", "build_spiral", "build_star",
           "build_parabolic", "build_conical", "build_spherical",
           "build_vbeam", "build_rhombic", "build_collinear", "build_surface",
           "build_phased_array", "build_reflectarray"]


def _template(name: str, freq_hz: float, zref_ohm: float,
              ground: dict[str, Any], wires: list[dict],
              sources: list[dict], *, gim: str = "pec",
              loads: list[dict] | None = None) -> AntennaDocument:
    dd = {
        "schema": "emfieldbench/project@0.1",
        "meta": {"name": f"builder-{name}", "unit_mode": "m",
                 "freq_hz": float(freq_hz), "created": "",
                 "emfieldbench_version": ""},
        "ground": ground,
        "setup": {"zref_ohm": float(zref_ohm),
                  "fb_rear_sector_deg": 120.0,
                  "seg_defaults": {"mode": "taper"},
                  "ground_impedance_mode": gim},
        "antennas": [{"name": "A1", "wires": wires,
                      "sources": sources, "loads": list(loads or [])}],
    }
    return AntennaDocument.from_dict(dd)


def _with_parametric(
    doc: AntennaDocument,
    template: str,
    design_freq_hz: float,
    params: dict[str, Any],
) -> AntennaDocument:
    from .document import ParametricSpec

    clean = {k: v for k, v in params.items() if v is not None}
    doc.antennas[0].parametric = ParametricSpec(
        template=template,
        design_freq_hz=float(design_freq_hz),
        params=clean,
    )
    return doc


def _wire(wid: int, p1, p2, radius_mm: float, seg: int) -> dict:
    return {"id": wid,
            "p1": {"x": p1[0], "y": p1[1], "z": p1[2]},
            "p2": {"x": p2[0], "y": p2[1], "z": p2[2]},
            "radius_mm": float(radius_mm), "seg": int(seg)}


def _free_ground() -> dict:
    return {"mode": "free", "layers": [], "add_height_m": 0.0,
            "virtual_ground": False}


def _ground_spec_for_mode(ground_mode: str) -> dict[str, Any]:
    gmode = str(ground_mode).strip().lower()
    if gmode == "free":
        return _free_ground()
    if gmode == "perfect":
        return {"mode": "perfect", "layers": [], "add_height_m": 0.0,
                "virtual_ground": False}
    if gmode == "real":
        return {"mode": "real",
                "layers": [{"eps": 13.0, "sigma_ms_per_m": 5.0}],
                "add_height_m": 0.0, "virtual_ground": False}
    raise ValueError(
        f"ground_mode must be 'free', 'perfect', or 'real', got {ground_mode!r}"
    )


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
                 height_m: float = 0.0, ground_mode: str = "free",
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
    gmode = str(ground_mode).strip().lower()
    ground = _ground_spec_for_mode(gmode)
    z_wire = 0.0
    if gmode != "free":
        z_wire = float(height_m)
        if not math.isfinite(z_wire) or z_wire < 0.0:
            raise ValueError(f"build_dipole: height_m must be finite >= 0, got {height_m!r}")
        if gmode == "real" and z_wire < 0.1 * lam:
            raise ValueError(
                f"build_dipole: height_m={z_wire:.3g} m < 0.1*lambda over real ground"
            )
        if gmode == "perfect" and z_wire <= 0.0:
            raise ValueError("build_dipole: height_m must be > 0 over perfect ground")
    h = length / 2.0
    return _template(
        "dipole", freq_hz, zref_ohm, ground,
        [_wire(1, (0.0, -h, z_wire), (0.0, h, z_wire), radius_mm, seg)],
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
              height_m: float = 0.0, ground_mode: str = "free",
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
    gmode = str(ground_mode).strip().lower()
    ground = _ground_spec_for_mode(gmode)
    z_wire = 0.0
    if gmode != "free":
        z_wire = float(height_m)
        if not math.isfinite(z_wire) or z_wire < 0.0:
            raise ValueError(f"build_fan: height_m must be finite >= 0, got {height_m!r}")
        if gmode == "real" and z_wire < 0.1 * lam:
            raise ValueError(
                f"build_fan: height_m={z_wire:.3g} m < 0.1*lambda over real ground"
            )
        if gmode == "perfect" and z_wire <= 0.0:
            raise ValueError("build_fan: height_m must be > 0 over perfect ground")
    a0 = np.radians(parsed_arms[0][0])
    u0x, u0y = float(np.cos(a0)), float(np.sin(a0))
    p_minus = (-0.5 * gap * u0x, -0.5 * gap * u0y, z_wire)
    p_plus = (0.5 * gap * u0x, 0.5 * gap * u0y, z_wire)
    wires: list[dict] = [_wire(1, p_minus, p_plus, radius_mm, 1)]
    for ang, length in parsed_arms:
        a = np.radians(ang)
        ux, uy = float(np.cos(a)), float(np.sin(a))
        h = length / 2.0
        half_len = float(np.hypot(ux * h - p_plus[0], uy * h - p_plus[1]))
        n_half = max(1, int(round(half_len / gap))) if seg > 0 else int(seg)
        wires.append(_wire(len(wires) + 1, p_plus,
                           (ux * h, uy * h, z_wire), radius_mm, n_half))
        wires.append(_wire(len(wires) + 1, (-ux * h, -uy * h, z_wire),
                           p_minus, radius_mm, n_half))
    return _template("fan", freq_hz, zref_ohm, ground, wires,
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
    doc = _template("gp", freq_hz, zref_ohm, ground, wires,
                    [{"wire": 1, "pulse": "B0", "voltage_v": 1.0,
                      "phase_deg": 0.0}])
    return _with_parametric(doc, "gp", freq_hz, dict(
        n_radials=int(n_radials), radial_length_m=rl, feed_height_m=a,
        height_m=h, radial_tilt_deg=tilt_deg, radius_mm=radius_mm,
        seg=int(seg), zref_ohm=zref_ohm, eps=float(eps),
        sigma_ms_per_m=float(sigma_ms_per_m),
    ))


def build_inverted_v(freq_hz: float, *, leg_length_m: float | None = None,
                     included_angle_deg: float = 90.0,
                     height_m: float | None = None,
                     ground_mode: str = "free",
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
    gmode = str(ground_mode).strip().lower()
    ground = _ground_spec_for_mode(gmode)
    if gmode == "free" and height_m is None:
        apex_z = L * ct
        end_z = 0.0
    else:
        apex_z = float(height_m) if height_m is not None else (L * ct + 0.15 * lam)
        if not math.isfinite(apex_z):
            raise ValueError(f"build_inverted_v: height_m must be finite, got {height_m!r}")
        end_z = apex_z - L * ct
        if gmode == "real" and end_z < 0.1 * lam:
            raise ValueError(
                f"build_inverted_v: leg end z={end_z:.3g} m < 0.1*lambda over real ground"
            )
        if gmode == "perfect" and end_z < 0.0:
            raise ValueError(
                f"build_inverted_v: leg end z={end_z:.3g} m < 0 over perfect ground"
            )
    apex = (0.0, 0.0, apex_z)
    wires = [
        _wire(1, apex, (-L * st, 0.0, end_z), radius_mm, seg),
        _wire(2, apex, (L * st, 0.0, end_z), radius_mm, seg),
    ]
    return _template("inverted_v", freq_hz, zref_ohm, ground,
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
               height_m: float = 0.0, ground_mode: str = "free",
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
    gmode = str(ground_mode).strip().lower()
    ground = _ground_spec_for_mode(gmode)
    z_off = 0.0
    if gmode != "free":
        z_off = float(height_m)
        if not math.isfinite(z_off):
            raise ValueError(f"build_quad: height_m must be finite, got {height_m!r}")
        low_z = z_off - max(dp, rp) * lam / 8.0
        if gmode == "real" and low_z < 0.1 * lam:
            raise ValueError(
                f"build_quad: bottom wire z={low_z:.3g} m < 0.1*lambda over real ground"
            )
        if gmode == "perfect" and low_z < 0.0:
            raise ValueError(
                f"build_quad: bottom wire z={low_z:.3g} m < 0 over perfect ground"
            )

    def _loop_wires(start_id: int, x: float, perim_lam: float) -> list[dict]:
        half = perim_lam * lam / 8.0
        pts = [(-half, -half), (half, -half), (half, half), (-half, half)]
        return [
            _wire(start_id + i, (x, pts[i][0], pts[i][1] + z_off),
                  (x, pts[(i + 1) % 4][0], pts[(i + 1) % 4][1] + z_off),
                  radius_mm, seg)
            for i in range(4)
        ]

    wires = (_loop_wires(1, 0.0, dp)
             + _loop_wires(5, -sp * lam, rp))
    return _template("quad", freq_hz, zref_ohm, ground, wires,
                     [{"wire": 1, "pulse": "C0", "voltage_v": 1.0,
                       "phase_deg": 0.0}])


def build_biquad(freq_hz: float, *, side_lambda: float = 0.25,
                 reflector_dist_lambda: float = 0.13,
                 n_ref_wires: int = 7, n_cross_wires: int = 0,
                 radius_mm: float = 0.4,
                 seg: int = 7, zref_ohm: float = 50.0) -> AntennaDocument:
    """Double-quad (BiQuad) figure-8 element over a parallel wire reflector
    grid, pointing toward +x.

    A matched-length 1-segment vertical center bridge (driven B0 along z)
    excites the left and right diamond loops in phase (vertical Z
    polarization) in the x = 0 plane; ``n_ref_wires`` parallel Z-directed
    reflector wires sit at x = -reflector_dist_lambda*λ behind the element,
    optionally crossed by ``n_cross_wires`` horizontal Y-directed tie wires
    (forming a full KCL-joined 2D mesh when ``n_cross_wires >= 1``).
    """
    freq_hz = _pos_finite("build_biquad", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_biquad", "radius_mm", radius_mm)
    sl = _pos_finite("build_biquad", "side_lambda", side_lambda)
    rd = _pos_finite("build_biquad", "reflector_dist_lambda",
                     reflector_dist_lambda)
    if isinstance(n_ref_wires, bool) or n_ref_wires < 2:
        raise ValueError("build_biquad: n_ref_wires must be >= 2")
    if isinstance(n_cross_wires, bool) or n_cross_wires < 0:
        raise ValueError("build_biquad: n_cross_wires must be >= 0")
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
    ys_ref = [
        -ref_half_y + 2.0 * ref_half_y * i / (n_ref_wires - 1)
        for i in range(n_ref_wires)
    ]
    if n_cross_wires == 0:
        for y_i in ys_ref:
            wires.append(_wire(len(wires) + 1,
                               (xr, y_i, -ref_half_z),
                               (xr, y_i, ref_half_z),
                               radius_mm, ref_seg))
    else:
        if n_cross_wires == 1:
            z_levels = [0.0]
            z_nodes = [-ref_half_z, 0.0, ref_half_z]
        else:
            z_levels = [
                -ref_half_z + 2.0 * ref_half_z * j / (n_cross_wires - 1)
                for j in range(n_cross_wires)
            ]
            z_nodes = list(z_levels)
        v_base = max(2, ref_seg // max(1, len(z_nodes) - 1))
        for y_i in ys_ref:
            for j in range(len(z_nodes) - 1):
                p1 = (xr, y_i, z_nodes[j])
                p2 = (xr, y_i, z_nodes[j + 1])
                ns_v = _safe_wire_seg(_dist3(p1, p2), radius_mm, lam, v_base)
                wires.append(_wire(len(wires) + 1, p1, p2, radius_mm, ns_v))
        for z_l in z_levels:
            for i in range(len(ys_ref) - 1):
                p1 = (xr, ys_ref[i], z_l)
                p2 = (xr, ys_ref[i + 1], z_l)
                ns_h = _safe_wire_seg(_dist3(p1, p2), radius_mm, lam, 2)
                wires.append(_wire(len(wires) + 1, p1, p2, radius_mm, ns_h))
    doc = _template("biquad", freq_hz, zref_ohm, _free_ground(), wires,
                    [{"wire": 1, "pulse": "B0", "voltage_v": 1.0,
                      "phase_deg": 0.0}])
    return _with_parametric(doc, "biquad", freq_hz, dict(
        side_lambda=sl, reflector_dist_lambda=rd, n_ref_wires=int(n_ref_wires),
        n_cross_wires=int(n_cross_wires),
        radius_mm=radius_mm, seg=n_side, zref_ohm=zref_ohm,
    ))


def build_corner_reflector(freq_hz: float, *, wing_angle_deg: float = 90.0,
                           dipole_offset_lambda: float = 0.50,
                           n_wires_per_wing: int = 6,
                           n_cross_wires: int = 0,
                           wing_length_lambda: float = 1.00,
                           wire_height_lambda: float = 0.6,
                           radius_mm: float = 1.0, seg: int = 15,
                           zref_ohm: float = 50.0) -> AntennaDocument:
    """Wire-grid corner reflector antenna pointing toward +x.

    A vertically polarized half-wave driven dipole (along z, center-fed C0)
    sits at (dipole_offset_lambda*λ, 0, 0) inside a V-shaped reflector formed
    by an apex wire at x=0 and ``n_wires_per_wing`` parallel vertical wires
    along each wing at ±wing_angle_deg/2 from +x, optionally tied by
    ``n_cross_wires`` horizontal cross-bars per level for a 2D V-mesh.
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
    if isinstance(n_cross_wires, bool) or n_cross_wires < 0:
        raise ValueError(
            "build_corner_reflector: n_cross_wires must be >= 0"
        )
    _require_odd_centre("build_corner_reflector", seg)
    lam = C_M_PER_S / freq_hz
    d_half = RESONANT_HALF_WAVE * lam / 2.0
    r_half = wh * lam / 2.0
    xd = off * lam
    half_ang = math.radians(ang / 2.0)
    if n_cross_wires == 0:
        wires = [
            # Driven dipole at focus
            _wire(1, (xd, 0.0, -d_half), (xd, 0.0, d_half), radius_mm, seg),
            # Apex reflector wire
            _wire(2, (0.0, 0.0, -r_half), (0.0, 0.0, r_half), radius_mm, seg),
        ]
        for k in range(1, n_wires_per_wing + 1):
            s = wlen * lam * k / n_wires_per_wing
            wx = s * math.cos(half_ang)
            wy = s * math.sin(half_ang)
            wires.append(_wire(len(wires) + 1, (wx, wy, -r_half),
                               (wx, wy, r_half), radius_mm, seg))
            wires.append(_wire(len(wires) + 1, (wx, -wy, -r_half),
                               (wx, -wy, r_half), radius_mm, seg))
    else:
        wires = [
            _wire(1, (xd, 0.0, -d_half), (xd, 0.0, d_half), radius_mm, seg),
        ]
        if n_cross_wires == 1:
            z_levels = [0.0]
            z_nodes = [-r_half, 0.0, r_half]
        else:
            z_levels = [
                -r_half + 2.0 * r_half * j / (n_cross_wires - 1)
                for j in range(n_cross_wires)
            ]
            z_nodes = list(z_levels)
        v_base = max(2, int(seg) // max(1, len(z_nodes) - 1))
        wing_pos: list[tuple[float, float]] = [(0.0, 0.0)]
        wing_neg: list[tuple[float, float]] = [(0.0, 0.0)]
        for k in range(1, n_wires_per_wing + 1):
            s = wlen * lam * k / n_wires_per_wing
            wx = s * math.cos(half_ang)
            wy = s * math.sin(half_ang)
            wing_pos.append((wx, wy))
            wing_neg.append((wx, -wy))
        all_cols = [(0.0, 0.0)] + wing_pos[1:] + wing_neg[1:]
        for wx, wy in all_cols:
            for j in range(len(z_nodes) - 1):
                p1 = (wx, wy, z_nodes[j])
                p2 = (wx, wy, z_nodes[j + 1])
                ns_v = _safe_wire_seg(_dist3(p1, p2), radius_mm, lam, v_base)
                wires.append(_wire(len(wires) + 1, p1, p2, radius_mm, ns_v))
        for z_l in z_levels:
            for wing in (wing_pos, wing_neg):
                for k in range(len(wing) - 1):
                    p1 = (wing[k][0], wing[k][1], z_l)
                    p2 = (wing[k + 1][0], wing[k + 1][1], z_l)
                    ns_h = _safe_wire_seg(_dist3(p1, p2), radius_mm, lam, 2)
                    wires.append(_wire(len(wires) + 1, p1, p2, radius_mm, ns_h))
    doc = _template("corner_reflector", freq_hz, zref_ohm, _free_ground(),
                    wires, [{"wire": 1, "pulse": "C0", "voltage_v": 1.0,
                             "phase_deg": 0.0}])
    return _with_parametric(doc, "corner_reflector", freq_hz, dict(
        wing_angle_deg=ang, dipole_offset_lambda=off,
        n_wires_per_wing=int(n_wires_per_wing),
        n_cross_wires=int(n_cross_wires), wing_length_lambda=wlen,
        wire_height_lambda=wh, radius_mm=radius_mm, seg=int(seg),
        zref_ohm=zref_ohm,
    ))


# -- Geometric & 3D wired shapes + complex multi-lobe pattern builders ---

def _plane_xyz(plane: str, u: float, v: float) -> tuple[float, float, float]:
    pl = plane.strip().upper()
    if pl == "XY":
        return (u, v, 0.0)
    if pl == "XZ":
        return (u, 0.0, v)
    if pl == "YZ":
        return (0.0, u, v)
    raise ValueError(f"plane must be 'XY', 'XZ', or 'YZ', got {plane!r}")


def _dist3(a: tuple[float, float, float],
           b: tuple[float, float, float]) -> float:
    return math.sqrt(
        (b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 + (b[2] - a[2]) ** 2
    )


def _safe_wire_seg(
    length_m: float, radius_mm: float, lam: float, base_seg: int,
    *, force_odd: bool = False,
) -> int:
    """Adjust ``base_seg`` for a chord so it honors both thin-wire ``Δ/a >= 8``
    and coarse-segment ``Δ <= 0.16*λ`` whenever physically feasible."""
    r_m = abs(float(radius_mm)) * 1e-3
    max_thin = max(1, int(math.floor(length_m / (8.5 * r_m)))) if r_m > 0 else 99
    min_coarse = max(1, int(math.ceil(length_m / (0.16 * lam))))
    n = max(int(base_seg), min_coarse)
    n = min(n, max_thin)
    n = max(1, n)
    if force_odd and n % 2 == 0:
        n = n - 1 if n > 1 else 1
    return n


def _ground_for_mode(
    what: str, ground_mode: str, height_m: float, lam: float,
    eps: float = 13.0, sigma_ms_per_m: float = 5.0,
) -> dict[str, Any]:
    if ground_mode == "free":
        return _free_ground()
    if ground_mode == "perfect":
        if height_m <= 0.0:
            raise ValueError(f"{what}: perfect ground requires height > 0")
        return {"mode": "perfect", "layers": [], "add_height_m": 0.0,
                "virtual_ground": False}
    if ground_mode == "real":
        if height_m < 0.1 * lam:
            raise ValueError(
                f"{what}: real ground requires height >= 0.1*lambda "
                f"({0.1 * lam:.4g} m), got {height_m:.4g} m"
            )
        return {"mode": "real",
                "layers": [{"eps": float(eps),
                            "sigma_ms_per_m": float(sigma_ms_per_m)}],
                "add_height_m": 0.0, "virtual_ground": False}
    raise ValueError(f"{what}: unknown ground_mode {ground_mode!r}")


def build_circle(freq_hz: float, *, radius_lambda: float = 0.192,
                 sides: int = 16, plane: str = "YZ",
                 radius_mm: float = 1.0, seg: int = 3,
                 zref_ohm: float = 50.0) -> AntennaDocument:
    """N-gon circular wire loop in ``plane`` ('XY'|'XZ'|'YZ'), center-fed C0
    on the bottom chord. Default ``radius_lambda = 0.192`` sits at the
    measured 16-gon thin-wire full-wave resonance (~158 Ω, +4.16 dBi)."""
    freq_hz = _pos_finite("build_circle", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_circle", "radius_mm", radius_mm)
    rl = _pos_finite("build_circle", "radius_lambda", radius_lambda)
    if isinstance(sides, bool) or sides < 6:
        raise ValueError(f"build_circle: sides must be >= 6, got {sides!r}")
    _require_odd_centre("build_circle", seg)
    lam = C_M_PER_S / freq_hz
    r_m = rl * lam
    ang0 = -0.5 * math.pi - math.pi / sides
    pts = [
        _plane_xyz(
            plane,
            r_m * math.cos(ang0 + 2.0 * math.pi * k / sides),
            r_m * math.sin(ang0 + 2.0 * math.pi * k / sides),
        )
        for k in range(sides)
    ]
    chord = _dist3(pts[0], pts[1])
    n_seg = _safe_wire_seg(chord, radius_mm, lam, seg, force_odd=True)
    wires = [
        _wire(k + 1, pts[k], pts[(k + 1) % sides], radius_mm, n_seg)
        for k in range(sides)
    ]
    doc = _template("circle", freq_hz, zref_ohm, _free_ground(), wires,
                    [{"wire": 1, "pulse": "C0", "voltage_v": 1.0,
                      "phase_deg": 0.0}])
    return _with_parametric(doc, "circle", freq_hz, dict(
        radius_lambda=rl, sides=sides, plane=plane, radius_mm=radius_mm,
        seg=seg, zref_ohm=zref_ohm))


def build_ellipse(freq_hz: float, *, rx_lambda: float = 0.245,
                  ry_lambda: float = 0.135, sides: int = 16,
                  plane: str = "YZ", radius_mm: float = 1.0, seg: int = 3,
                  zref_ohm: float = 50.0) -> AntennaDocument:
    """N-gon elliptic wire loop in ``plane`` ('XY'|'XZ'|'YZ') with semi-axes
    ``rx_lambda*λ`` and ``ry_lambda*λ``, center-fed C0 on wire 1."""
    freq_hz = _pos_finite("build_ellipse", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_ellipse", "radius_mm", radius_mm)
    rx = _pos_finite("build_ellipse", "rx_lambda", rx_lambda)
    ry = _pos_finite("build_ellipse", "ry_lambda", ry_lambda)
    if isinstance(sides, bool) or sides < 6:
        raise ValueError(f"build_ellipse: sides must be >= 6, got {sides!r}")
    _require_odd_centre("build_ellipse", seg)
    lam = C_M_PER_S / freq_hz
    a_m, b_m = rx * lam, ry * lam
    ang0 = -0.5 * math.pi - math.pi / sides
    pts = [
        _plane_xyz(
            plane,
            a_m * math.cos(ang0 + 2.0 * math.pi * k / sides),
            b_m * math.sin(ang0 + 2.0 * math.pi * k / sides),
        )
        for k in range(sides)
    ]
    wires = []
    for k in range(sides):
        p1, p2 = pts[k], pts[(k + 1) % sides]
        n_seg = _safe_wire_seg(
            _dist3(p1, p2), radius_mm, lam, seg, force_odd=(k == 0),
        )
        wires.append(_wire(k + 1, p1, p2, radius_mm, n_seg))
    doc = _template("ellipse", freq_hz, zref_ohm, _free_ground(), wires,
                    [{"wire": 1, "pulse": "C0", "voltage_v": 1.0,
                      "phase_deg": 0.0}])
    return _with_parametric(doc, "ellipse", freq_hz, dict(
        rx_lambda=rx, ry_lambda=ry, sides=sides, plane=plane,
        radius_mm=radius_mm, seg=seg, zref_ohm=zref_ohm))


def _plane_xyz_3d(plane: str, u: float, v: float, w: float) -> tuple[float, float, float]:
    """Map in-plane ``(u, v)`` + normal offset ``w`` into ``(x, y, z)``."""
    p = plane.upper()
    if p == "XY":
        return (u, v, w)
    if p == "XZ":
        return (u, w, v)
    if p == "YZ":
        return (w, u, v)
    raise ValueError(f"plane must be 'XY', 'XZ', or 'YZ', got {plane!r}")


def build_star(freq_hz: float, *, points: int = 3,
               r_outer_lambda: float = 0.215,
               r_inner_lambda: float = 0.018, plane: str = "XY",
               phased: bool = False,
               radius_mm: float = 1.0, seg: int = 9,
               zref_ohm: float = 50.0) -> AntennaDocument:
    """Realistic open-center radial multi-dipole star antenna in ``plane``.

    Two physical real-world modes:
    - ``phased=False`` (default): **Single-feed Open-Center Radial Fan-Dipole
      Star** — a compact open central feed bridge (``2 * r_inner``) with
      ``points`` straight resonant dipole arms fanning symmetrically out from
      each pole (``2 * points`` total radial legs) for wideband operation from
      a single 50 Ω coax feed.
    - ``phased=True``: **Progressively Phased Crossed-Dipole Star** —
      ``points`` straight center-fed half-wave dipoles (``points=2`` -> classic
      90° RHCP Turnstile; ``points=3`` -> 6-arm 60° CP Star) separated along
      the normal axis by insulated hub spacing ``r_inner_lambda`` and driven
      with progressive quadrature phase ``-180° * k / points`` for pure
      circular polarization (``AR < 1 dB`` on boresight).
    """
    freq_hz = _pos_finite("build_star", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_star", "radius_mm", radius_mm)
    ro = _pos_finite("build_star", "r_outer_lambda", r_outer_lambda)
    ri = _pos_finite("build_star", "r_inner_lambda", r_inner_lambda)
    if isinstance(points, bool) or points < 2:
        raise ValueError(f"build_star: points must be >= 2, got {points!r}")
    if ri >= ro:
        raise ValueError("build_star: r_inner_lambda must be < r_outer_lambda")
    _require_odd_centre("build_star", seg)
    lam = C_M_PER_S / freq_hz

    if phased:
        wires = []
        sources = []
        half_len = ro * lam
        full_len = 2.0 * half_len
        n_seg = _safe_wire_seg(full_len, radius_mm, lam, max(seg, 11), force_odd=True)
        hub_gap = ri * lam
        for k in range(points):
            ang = math.pi * k / points
            w_off = k * hub_gap
            p1 = _plane_xyz_3d(
                plane, -half_len * math.cos(ang), -half_len * math.sin(ang), w_off
            )
            p2 = _plane_xyz_3d(
                plane, +half_len * math.cos(ang), +half_len * math.sin(ang), w_off
            )
            wires.append(_wire(k + 1, p1, p2, radius_mm, n_seg))
            sources.append({
                "wire": k + 1,
                "pulse": "C0",
                "voltage_v": 1.0,
                "phase_deg": -180.0 * k / points,
            })
        doc = _template("star", freq_hz, zref_ohm, _free_ground(), wires, sources)
        return _with_parametric(doc, "star", freq_hz, dict(
            points=int(points), r_outer_lambda=ro, r_inner_lambda=ri,
            plane=plane, phased=bool(phased), radius_mm=radius_mm,
            seg=int(seg), zref_ohm=zref_ohm,
        ))

    # Single-feed Open-Center Radial Multi-Dipole Star (2*points radial arms)
    arm_seg = _safe_wire_seg(
        max((ro - ri) * lam, 1e-3), radius_mm, lam, max(seg, 7), force_odd=False
    )
    # Match feed-bridge segment length to arm segment length for clean KCL!
    delta_target = (ro * lam) / (arm_seg + 1.5)
    r_in_m = max(ri * lam, 1.5 * delta_target)
    r_in_m = min(r_in_m, 0.35 * ro * lam)
    arm_len_m = max(ro * lam - r_in_m, 0.05 * lam)
    feed_seg = _safe_wire_seg(2.0 * r_in_m, radius_mm, lam, 3, force_odd=True)
    arm_seg = _safe_wire_seg(arm_len_m, radius_mm, lam, arm_seg, force_odd=False)

    p_l = _plane_xyz_3d(plane, -r_in_m, 0.0, 0.0)
    p_r = _plane_xyz_3d(plane, +r_in_m, 0.0, 0.0)
    wires = [_wire(1, p_l, p_r, radius_mm, feed_seg)]
    wid = 2
    fan_span = math.radians(120.0)
    for k in range(points):
        ang = (
            0.0 if points == 1
            else (-0.5 * fan_span + fan_span * k / (points - 1))
        )
        du = arm_len_m * math.cos(ang)
        dv = arm_len_m * math.sin(ang)
        tip_r = _plane_xyz_3d(plane, +r_in_m + du, dv, 0.0)
        tip_l = _plane_xyz_3d(plane, -r_in_m - du, dv, 0.0)
        wires.append(_wire(wid, p_r, tip_r, radius_mm, arm_seg))
        wid += 1
        wires.append(_wire(wid, p_l, tip_l, radius_mm, arm_seg))
        wid += 1
    doc = _template(
        "star", freq_hz, zref_ohm, _free_ground(), wires,
        [{"wire": 1, "pulse": "C0", "voltage_v": 1.0, "phase_deg": 0.0}],
    )
    return _with_parametric(doc, "star", freq_hz, dict(
        points=int(points), r_outer_lambda=ro, r_inner_lambda=ri,
        plane=plane, phased=bool(phased), radius_mm=radius_mm,
        seg=int(seg), zref_ohm=zref_ohm,
    ))


def build_spiral(freq_hz: float, *, turns: float = 2.0,
                 r_inner_lambda: float = 0.035,
                 r_outer_lambda: float = 0.28,
                 height_lambda: float = 0.0,
                 segs_per_turn: int = 8,
                 arm_mode: str = "two_arm",
                 n_radials: int = 0,
                 n_ref_rings: int = 3,
                 radius_mm: float = 0.6, seg: int = 2,
                 zref_ohm: float = 50.0) -> AntennaDocument:
    """Wired spiral / conical spiral / 3D axial-mode helix antenna.

    - ``arm_mode='two_arm'``: balanced 2-arm Archimedean spiral in XY
      (``height_lambda == 0``) or 3D conical spiral (``height_lambda > 0``),
      fed C0 across a 3-segment center bridge ``(-r_in,0,0)->(+r_in,0,0)``.
    - ``arm_mode='helix'``: Kraus axial-mode 3D helical beam winding upward
      along ``+Z`` over a perfect ground plane at ``z = 0`` (or a free-space
      ``n_radials`` counterpoise screen if ``n_radials >= 3``), fed B0 on a
      vertical riser pin so there is no short-circuit parallel to ground.
    """
    freq_hz = _pos_finite("build_spiral", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_spiral", "radius_mm", radius_mm)
    turns = _pos_finite("build_spiral", "turns", turns)
    if turns < 0.5:
        raise ValueError(f"build_spiral: turns must be >= 0.5, got {turns!r}")
    r_in = _pos_finite("build_spiral", "r_inner_lambda", r_inner_lambda)
    r_out = _pos_finite("build_spiral", "r_outer_lambda", r_outer_lambda)
    h_lam = float(height_lambda)
    if not math.isfinite(h_lam) or h_lam < 0.0:
        raise ValueError("build_spiral: height_lambda must be finite >= 0")
    if isinstance(segs_per_turn, bool) or segs_per_turn < 6:
        raise ValueError("build_spiral: segs_per_turn must be >= 6")
    # In pulse-basis EFIE with KCL junction rows, chained chords need >= 2 segs
    chord_seg = max(2, int(seg))
    lam = C_M_PER_S / freq_hz
    n_steps = max(6, int(round(turns * segs_per_turn)))
    mode = arm_mode.strip().lower()

    if mode == "two_arm":
        ri_m, ro_m, h_m = r_in * lam, r_out * lam, h_lam * lam
        feed_seg = _safe_wire_seg(
            2.0 * ri_m, radius_mm, lam, 3, force_odd=True)
        if 2.0 * ri_m / feed_seg < 8.0 * radius_mm * 1e-3:
            raise ValueError(
                "build_spiral: 2*r_inner_lambda too small for thin-wire feed "
                "bridge (increase r_inner_lambda or reduce radius_mm)"
            )
        p_neg = (-ri_m, 0.0, 0.0)
        p_pos = (ri_m, 0.0, 0.0)
        wires: list[dict] = [_wire(1, p_neg, p_pos, radius_mm, feed_seg)]
        for arm_phase, start_pt in ((0.0, p_pos), (math.pi, p_neg)):
            prev = start_pt
            for i in range(1, n_steps + 1):
                t = i / n_steps
                ang = arm_phase + 2.0 * math.pi * turns * t
                r_cur = ri_m + (ro_m - ri_m) * t
                nxt = (r_cur * math.cos(ang), r_cur * math.sin(ang), h_m * t)
                n_s = _safe_wire_seg(
                    _dist3(prev, nxt), radius_mm, lam, chord_seg)
                wires.append(_wire(len(wires) + 1, prev, nxt, radius_mm, n_s))
                prev = nxt
        doc = _template("spiral", freq_hz, zref_ohm, _free_ground(), wires,
                        [{"wire": 1, "pulse": "C0", "voltage_v": 1.0,
                          "phase_deg": 0.0}])
        return _with_parametric(doc, "spiral", freq_hz, dict(
            turns=turns, r_inner_lambda=r_in, r_outer_lambda=r_out,
            height_lambda=h_lam, segs_per_turn=segs_per_turn,
            arm_mode=mode, n_radials=n_radials, n_ref_rings=int(n_ref_rings),
            radius_mm=radius_mm, seg=chord_seg, zref_ohm=zref_ohm))

    if mode == "helix":
        if h_lam <= 0.0:
            raise ValueError(
                "build_spiral (helix): height_lambda must be > 0"
            )
        if isinstance(n_radials, bool) or n_radials < 0:
            raise ValueError("build_spiral (helix): n_radials must be >= 0")
        if n_radials >= 3 and (isinstance(n_ref_rings, bool) or n_ref_rings < 2):
            raise ValueError("build_spiral (helix): n_ref_rings must be >= 2")
        ri_m, ro_m, h_m = r_in * lam, r_out * lam, h_lam * lam
        z0 = max(0.05 * lam, 20.0 * radius_mm * 1e-3)
        base_pt = (ri_m, 0.0, 0.0)
        h_start = (ri_m, 0.0, z0)
        riser_seg = _safe_wire_seg(_dist3(base_pt, h_start), radius_mm, lam, 2)
        wires = [_wire(1, base_pt, h_start, radius_mm, riser_seg)]

        if n_radials >= 3:
            # Centered ~0.96 λ diameter wire-grid ground reflector at z = 0
            # with inner ring passing directly through base_pt = (ri_m, 0, 0).
            r_ref = max(0.48 * lam, 2.2 * max(ri_m, ro_m))
            ring_radii = tuple(
                ri_m + (r_ref - ri_m) * i / (int(n_ref_rings) - 1)
                for i in range(int(n_ref_rings))
            )
            center = (0.0, 0.0, 0.0)
            ring_pts = [
                [
                    (rr * math.cos(2.0 * math.pi * k / n_radials),
                     rr * math.sin(2.0 * math.pi * k / n_radials), 0.0)
                    for k in range(n_radials)
                ]
                for rr in ring_radii
            ]
            for k in range(n_radials):
                prev_r = center
                for r_idx in range(len(ring_radii)):
                    nxt_r = ring_pts[r_idx][k]
                    sp_seg = _safe_wire_seg(
                        _dist3(prev_r, nxt_r), radius_mm, lam, 2)
                    wires.append(_wire(len(wires) + 1, prev_r, nxt_r,
                                       radius_mm, sp_seg))
                    prev_r = nxt_r
            for pts in ring_pts:
                for k in range(n_radials):
                    p1, p2 = pts[k], pts[(k + 1) % n_radials]
                    rg_seg = _safe_wire_seg(
                        _dist3(p1, p2), radius_mm, lam, 2)
                    wires.append(_wire(len(wires) + 1, p1, p2,
                                       radius_mm, rg_seg))
            ground = _free_ground()
        else:
            ground = {"mode": "perfect", "layers": [], "add_height_m": 0.0,
                      "virtual_ground": False}

        # 3D helical winding along +Z
        prev = h_start
        for i in range(1, n_steps + 1):
            t = i / n_steps
            ang = 2.0 * math.pi * turns * t
            r_cur = ri_m + (ro_m - ri_m) * t
            nxt = (r_cur * math.cos(ang), r_cur * math.sin(ang), z0 + h_m * t)
            n_s = _safe_wire_seg(_dist3(prev, nxt), radius_mm, lam, chord_seg)
            wires.append(_wire(len(wires) + 1, prev, nxt, radius_mm, n_s))
            prev = nxt
        doc = _template("spiral", freq_hz, zref_ohm, ground, wires,
                        [{"wire": 1, "pulse": "B0", "voltage_v": 1.0,
                          "phase_deg": 0.0}])
        return _with_parametric(doc, "spiral", freq_hz, dict(
            turns=turns, r_inner_lambda=r_in, r_outer_lambda=r_out,
            height_lambda=h_lam, segs_per_turn=segs_per_turn,
            arm_mode=mode, n_radials=n_radials, radius_mm=radius_mm,
            seg=chord_seg, zref_ohm=zref_ohm))

    raise ValueError(
        f"build_spiral: arm_mode must be 'two_arm' or 'helix', got {arm_mode!r}"
    )


def build_parabolic(freq_hz: float, *, diameter_lambda: float = 1.6,
                    focal_ratio: float = 0.45, n_ribs: int = 8,
                    n_rings: int = 3, radius_mm: float = 0.4, seg: int = 2,
                    zref_ohm: float = 50.0) -> AntennaDocument:
    """3D parabolic wire-grid dish reflector (vertex at origin, beam toward
    ``+X``) with a center-fed half-wave driven dipole at the focus ``(f,0,0)``.
    Surface equation: ``x = (y² + z²) / (4 f)``, ``f = focal_ratio * D``."""
    freq_hz = _pos_finite("build_parabolic", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_parabolic", "radius_mm", radius_mm)
    d_lam = _pos_finite("build_parabolic", "diameter_lambda", diameter_lambda)
    f_d = _pos_finite("build_parabolic", "focal_ratio", focal_ratio)
    if not (0.2 <= f_d <= 1.5):
        raise ValueError("build_parabolic: focal_ratio must be in [0.2, 1.5]")
    if isinstance(n_ribs, bool) or n_ribs < 4:
        raise ValueError("build_parabolic: n_ribs must be >= 4")
    if isinstance(n_rings, bool) or n_rings < 2:
        raise ValueError("build_parabolic: n_rings must be >= 2")
    lam = C_M_PER_S / freq_hz
    r_max = 0.5 * d_lam * lam
    focal_m = f_d * d_lam * lam
    dip_half = 0.5 * RESONANT_HALF_WAVE * lam
    dip_seg = _safe_wire_seg(
        2.0 * dip_half, radius_mm, lam, 11, force_odd=True)
    wires: list[dict] = [
        _wire(1, (focal_m, 0.0, -dip_half), (focal_m, 0.0, dip_half),
              radius_mm, dip_seg),
    ]
    v0 = (0.0, 0.0, 0.0)
    rings: list[list[tuple[float, float, float]]] = []
    for r_idx in range(1, n_rings + 1):
        rho = r_max * r_idx / n_rings
        x_r = (rho * rho) / (4.0 * focal_m)
        ring_pts = [
            (x_r, rho * math.cos(2.0 * math.pi * k / n_ribs),
             rho * math.sin(2.0 * math.pi * k / n_ribs))
            for k in range(n_ribs)
        ]
        rings.append(ring_pts)

    # Radial parabolic ribs from vertex through each ring
    for k in range(n_ribs):
        prev = v0
        for r_idx in range(n_rings):
            nxt = rings[r_idx][k]
            ns = _safe_wire_seg(_dist3(prev, nxt), radius_mm, lam, seg)
            wires.append(_wire(len(wires) + 1, prev, nxt, radius_mm, ns))
            prev = nxt
    # Concentric parabolic rings
    for r_idx in range(n_rings):
        ring_pts = rings[r_idx]
        for k in range(n_ribs):
            p1, p2 = ring_pts[k], ring_pts[(k + 1) % n_ribs]
            ns = _safe_wire_seg(_dist3(p1, p2), radius_mm, lam, seg)
            wires.append(_wire(len(wires) + 1, p1, p2, radius_mm, ns))

    doc = _template("parabolic", freq_hz, zref_ohm, _free_ground(), wires,
                    [{"wire": 1, "pulse": "C0", "voltage_v": 1.0,
                      "phase_deg": 0.0}])
    return _with_parametric(doc, "parabolic", freq_hz, dict(
        diameter_lambda=d_lam, focal_ratio=f_d, n_ribs=n_ribs,
        n_rings=n_rings, radius_mm=radius_mm, seg=seg, zref_ohm=zref_ohm))


def build_conical(freq_hz: float, *, kind: str = "discone", n_ribs: int = 8,
                  n_rings: int = 1,
                  height_lambda: float = 0.22, radius_lambda: float = 0.18,
                  radius_mm: float = 1.0, seg: int = 5,
                  zref_ohm: float = 50.0) -> AntennaDocument:
    """3D conical wire-cage antennas: ``'discone'``, ``'biconical'``, or
    ``'cone'`` (inverted monocone / conus over perfect ground)."""
    freq_hz = _pos_finite("build_conical", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_conical", "radius_mm", radius_mm)
    h_lam = _pos_finite("build_conical", "height_lambda", height_lambda)
    r_lam = _pos_finite("build_conical", "radius_lambda", radius_lambda)
    if isinstance(n_ribs, bool) or n_ribs < 4:
        raise ValueError("build_conical: n_ribs must be >= 4")
    if isinstance(n_rings, bool) or n_rings < 1:
        raise ValueError("build_conical: n_rings must be >= 1")
    lam = C_M_PER_S / freq_hz
    h_m, r_m = h_lam * lam, r_lam * lam
    gap = max(0.03 * lam, 20.0 * radius_mm * 1e-3)
    knd = kind.strip().lower()

    def _add_cone(wires_list: list[dict], apex: tuple[float, float, float],
                  rim_z: float, rim_r: float) -> None:
        if int(n_rings) == 1:
            rim = [
                (rim_r * math.cos(2.0 * math.pi * k / n_ribs),
                 rim_r * math.sin(2.0 * math.pi * k / n_ribs), rim_z)
                for k in range(n_ribs)
            ]
            for k in range(n_ribs):
                ns = _safe_wire_seg(_dist3(apex, rim[k]), radius_mm, lam, seg)
                wires_list.append(_wire(len(wires_list) + 1, apex, rim[k],
                                        radius_mm, ns))
            for k in range(n_ribs):
                p1, p2 = rim[k], rim[(k + 1) % n_ribs]
                ns = _safe_wire_seg(
                    _dist3(p1, p2), radius_mm, lam, max(2, seg // 2))
                wires_list.append(_wire(len(wires_list) + 1, p1, p2,
                                        radius_mm, ns))
            return

        min_ring_r = (9.0 * radius_mm * 1e-3) / max(
            1e-9, 2.0 * math.sin(math.pi / n_ribs)
        )
        r_start = min(max(rim_r / int(n_rings), min_ring_r), 0.85 * rim_r)
        levels: list[list[tuple[float, float, float]]] = []
        for idx in range(int(n_rings)):
            r_l = r_start + (rim_r - r_start) * idx / (int(n_rings) - 1)
            frac = r_l / max(rim_r, 1e-12)
            z_l = apex[2] + (rim_z - apex[2]) * frac
            levels.append([
                (r_l * math.cos(2.0 * math.pi * k / n_ribs),
                 r_l * math.sin(2.0 * math.pi * k / n_ribs), z_l)
                for k in range(n_ribs)
            ])
        rib_base = max(1, int(seg) // int(n_rings))
        ring_base = max(1, int(seg) // 2)
        for k in range(n_ribs):
            prev = apex
            for lvl in levels:
                nxt = lvl[k]
                ns = _safe_wire_seg(_dist3(prev, nxt), radius_mm, lam, rib_base)
                wires_list.append(_wire(len(wires_list) + 1, prev, nxt,
                                        radius_mm, ns))
                prev = nxt
        for lvl in levels:
            for k in range(n_ribs):
                p1, p2 = lvl[k], lvl[(k + 1) % n_ribs]
                ns = _safe_wire_seg(_dist3(p1, p2), radius_mm, lam, ring_base)
                wires_list.append(_wire(len(wires_list) + 1, p1, p2,
                                        radius_mm, ns))

    if knd == "discone":
        p_bot = (0.0, 0.0, -0.5 * gap)
        p_top = (0.0, 0.0, 0.5 * gap)
        f_seg = _safe_wire_seg(gap, radius_mm, lam, 3, force_odd=True)
        wires = [_wire(1, p_bot, p_top, radius_mm, f_seg)]
        _add_cone(wires, p_top, 0.5 * gap, 0.65 * r_m)
        _add_cone(wires, p_bot, -0.5 * gap - h_m, r_m)
        doc = _template("conical", freq_hz, zref_ohm, _free_ground(), wires,
                        [{"wire": 1, "pulse": "C0", "voltage_v": 1.0,
                          "phase_deg": 0.0}])
        return _with_parametric(doc, "conical", freq_hz, dict(
            kind=knd, n_ribs=n_ribs, n_rings=int(n_rings),
            height_lambda=h_lam, radius_lambda=r_lam,
            radius_mm=radius_mm, seg=seg, zref_ohm=zref_ohm))

    if knd == "biconical":
        p_bot = (0.0, 0.0, -0.5 * gap)
        p_top = (0.0, 0.0, 0.5 * gap)
        f_seg = _safe_wire_seg(gap, radius_mm, lam, 3, force_odd=True)
        wires = [_wire(1, p_bot, p_top, radius_mm, f_seg)]
        _add_cone(wires, p_top, 0.5 * gap + h_m, r_m)
        _add_cone(wires, p_bot, -0.5 * gap - h_m, r_m)
        doc = _template("conical", freq_hz, zref_ohm, _free_ground(), wires,
                        [{"wire": 1, "pulse": "C0", "voltage_v": 1.0,
                          "phase_deg": 0.0}])
        return _with_parametric(doc, "conical", freq_hz, dict(
            kind=knd, n_ribs=n_ribs, n_rings=int(n_rings),
            height_lambda=h_lam, radius_lambda=r_lam,
            radius_mm=radius_mm, seg=seg, zref_ohm=zref_ohm))

    if knd == "cone":
        p_base = (0.0, 0.0, 0.0)
        p_apex = (0.0, 0.0, gap)
        f_seg = _safe_wire_seg(gap, radius_mm, lam, 2)
        wires = [_wire(1, p_base, p_apex, radius_mm, f_seg)]
        _add_cone(wires, p_apex, gap + h_m, r_m)
        ground = {"mode": "perfect", "layers": [], "add_height_m": 0.0,
                  "virtual_ground": False}
        doc = _template("conical", freq_hz, zref_ohm, ground, wires,
                        [{"wire": 1, "pulse": "B0", "voltage_v": 1.0,
                          "phase_deg": 0.0}])
        return _with_parametric(doc, "conical", freq_hz, dict(
            kind=knd, n_ribs=n_ribs, n_rings=int(n_rings),
            height_lambda=h_lam, radius_lambda=r_lam,
            radius_mm=radius_mm, seg=seg, zref_ohm=zref_ohm))

    raise ValueError(
        "build_conical: kind must be 'discone', 'biconical', or 'cone', "
        f"got {kind!r}"
    )


def build_spherical(freq_hz: float, *, radius_lambda: float = 0.16,
                    n_meridians: int = 6, n_rings: int = 2,
                    radius_mm: float = 1.0, seg: int = 2,
                    zref_ohm: float = 50.0) -> AntennaDocument:
    """3D spherical wire-cage dipole: split upper and lower hemisphere wire
    domes (meridians + latitude rings) excited across an equatorial center
    feed bridge (driven B0)."""
    freq_hz = _pos_finite("build_spherical", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_spherical", "radius_mm", radius_mm)
    r_lam = _pos_finite("build_spherical", "radius_lambda", radius_lambda)
    if isinstance(n_meridians, bool) or n_meridians < 3:
        raise ValueError("build_spherical: n_meridians must be >= 3")
    if isinstance(n_rings, bool) or n_rings < 1:
        raise ValueError("build_spherical: n_rings must be >= 1")
    lam = C_M_PER_S / freq_hz
    r_m = r_lam * lam
    z_gap = max(0.08 * r_m, 14.0 * radius_mm * 1e-3)
    if z_gap >= 0.75 * r_m:
        raise ValueError(
            "build_spherical: radius_lambda too small vs wire radius_mm"
        )
    p_bot = (0.0, 0.0, -z_gap)
    p_top = (0.0, 0.0, z_gap)
    f_seg = _safe_wire_seg(2.0 * z_gap, radius_mm, lam, 3, force_odd=True)
    wires: list[dict] = [_wire(1, p_bot, p_top, radius_mm, f_seg)]
    theta_eq = math.acos(z_gap / r_m)

    for sign, hub in ((1.0, p_top), (-1.0, p_bot)):
        pole = (0.0, 0.0, sign * r_m)
        ring_levels: list[list[tuple[float, float, float]]] = []
        for lvl in range(n_rings):
            th = theta_eq * (n_rings - lvl) / n_rings
            rho = r_m * math.sin(th)
            z_l = sign * r_m * math.cos(th)
            ring_levels.append([
                (rho * math.cos(2.0 * math.pi * k / n_meridians),
                 rho * math.sin(2.0 * math.pi * k / n_meridians), z_l)
                for k in range(n_meridians)
            ])
        # Spokes from feed hub to equatorial collar + meridian arcs to pole
        for k in range(n_meridians):
            prev = hub
            for lvl in range(n_rings):
                nxt = ring_levels[lvl][k]
                ns = _safe_wire_seg(_dist3(prev, nxt), radius_mm, lam, seg)
                wires.append(_wire(len(wires) + 1, prev, nxt, radius_mm, ns))
                prev = nxt
            ns_p = _safe_wire_seg(_dist3(prev, pole), radius_mm, lam, seg)
            wires.append(_wire(len(wires) + 1, prev, pole, radius_mm, ns_p))
        # Closed circular latitude rings
        for lvl in range(n_rings):
            pts = ring_levels[lvl]
            for k in range(n_meridians):
                p1, p2 = pts[k], pts[(k + 1) % n_meridians]
                ns = _safe_wire_seg(_dist3(p1, p2), radius_mm, lam, seg)
                wires.append(_wire(len(wires) + 1, p1, p2, radius_mm, ns))

    doc = _template("spherical", freq_hz, zref_ohm, _free_ground(), wires,
                    [{"wire": 1, "pulse": "C0", "voltage_v": 1.0,
                      "phase_deg": 0.0}])
    return _with_parametric(doc, "spherical", freq_hz, dict(
        radius_lambda=r_lam, n_meridians=n_meridians, n_rings=n_rings,
        radius_mm=radius_mm, seg=seg, zref_ohm=zref_ohm))


def build_vbeam(freq_hz: float, *, leg_lambda: float = 2.0,
                apex_angle_deg: float = 60.0, height_lambda: float = 0.0,
                ground_mode: str = "free", eps: float = 13.0,
                sigma_ms_per_m: float = 5.0, radius_mm: float = 1.0,
                seg: int = 35, zref_ohm: float = 50.0) -> AntennaDocument:
    """Horizontal long-wire V-Beam pointing along ``+X``, fed B0 at the apex.
    Multi-wavelength legs (1.5–3 λ) create striking multi-petal 3D rosettes."""
    freq_hz = _pos_finite("build_vbeam", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_vbeam", "radius_mm", radius_mm)
    l_lam = _pos_finite("build_vbeam", "leg_lambda", leg_lambda)
    ang = float(apex_angle_deg)
    if not (math.isfinite(ang) and 10.0 <= ang <= 170.0):
        raise ValueError("build_vbeam: apex_angle_deg must be in [10, 170]")
    h_lam = float(height_lambda)
    if not math.isfinite(h_lam) or h_lam < 0.0:
        raise ValueError("build_vbeam: height_lambda must be finite >= 0")
    lam = C_M_PER_S / freq_hz
    hz = h_lam * lam
    ground = _ground_for_mode("build_vbeam", ground_mode, hz, lam,
                              eps, sigma_ms_per_m)
    leg = l_lam * lam
    ha = math.radians(0.5 * ang)
    apex = (0.0, 0.0, hz)
    p_l = (leg * math.cos(ha), leg * math.sin(ha), hz)
    p_r = (leg * math.cos(ha), -leg * math.sin(ha), hz)
    n_seg = _safe_wire_seg(leg, radius_mm, lam, seg)
    wires = [
        _wire(1, apex, p_l, radius_mm, n_seg),
        _wire(2, apex, p_r, radius_mm, n_seg),
    ]
    return _template("vbeam", freq_hz, zref_ohm, ground, wires,
                     [{"wire": 1, "pulse": "B0", "voltage_v": 1.0,
                       "phase_deg": 0.0}])


def build_rhombic(freq_hz: float, *, leg_lambda: float = 2.0,
                  tilt_deg: float = 65.0, height_lambda: float = 0.5,
                  ground_mode: str = "real", load_ohm: float = 600.0,
                  eps: float = 13.0, sigma_ms_per_m: float = 5.0,
                  radius_mm: float = 1.0, seg: int = 25,
                  zref_ohm: float = 600.0) -> AntennaDocument:
    """Horizontal traveling-wave Rhombic beam pointing along ``+X``: 4-wire
    diamond fed B0 at the near apex and terminated with a lumped ``rjx`` load
    (``load_ohm``) at the far apex."""
    freq_hz = _pos_finite("build_rhombic", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_rhombic", "radius_mm", radius_mm)
    l_lam = _pos_finite("build_rhombic", "leg_lambda", leg_lambda)
    tilt = float(tilt_deg)
    if not (math.isfinite(tilt) and 20.0 <= tilt <= 80.0):
        raise ValueError("build_rhombic: tilt_deg must be in [20, 80]")
    h_lam = float(height_lambda)
    if not math.isfinite(h_lam) or h_lam < 0.0:
        raise ValueError("build_rhombic: height_lambda must be finite >= 0")
    load_r = float(load_ohm)
    if not math.isfinite(load_r) or load_r < 0.0:
        raise ValueError("build_rhombic: load_ohm must be finite >= 0")
    lam = C_M_PER_S / freq_hz
    hz = h_lam * lam
    ground = _ground_for_mode("build_rhombic", ground_mode, hz, lam,
                              eps, sigma_ms_per_m)
    leg = l_lam * lam
    alpha = math.radians(90.0 - tilt)
    dx = leg * math.cos(alpha)
    dy = leg * math.sin(alpha)
    a_pt = (0.0, 0.0, hz)
    b_pt = (dx, dy, hz)
    c_pt = (2.0 * dx, 0.0, hz)
    d_pt = (dx, -dy, hz)
    n_seg = _safe_wire_seg(leg, radius_mm, lam, seg)
    wires = [
        _wire(1, a_pt, b_pt, radius_mm, n_seg),
        _wire(2, b_pt, c_pt, radius_mm, n_seg),
        _wire(3, c_pt, d_pt, radius_mm, n_seg),
        _wire(4, d_pt, a_pt, radius_mm, n_seg),
    ]
    loads = (
        [{"kind": "rjx", "wire": 2, "pulse": "E0",
          "params": {"r_ohm": load_r, "x_ohm": 0.0}}]
        if load_r > 0.0 else []
    )
    return _template("rhombic", freq_hz, zref_ohm, ground, wires,
                     [{"wire": 1, "pulse": "B0", "voltage_v": 1.0,
                       "phase_deg": 0.0}],
                     loads=loads)


def build_collinear(freq_hz: float, *, n_bays: int = 3,
                    stub_lambda: float = 0.24, radius_mm: float = 1.0,
                    seg: int = 11, zref_ohm: float = 50.0) -> AntennaDocument:
    """Stacked vertical Franklin collinear array along ``Z`` with odd
    ``n_bays`` (3, 5, …) half-wave radiators joined by compact quarter-wave
    hairpin phasing stubs along ``+X``, center-fed C0 on the middle bay."""
    freq_hz = _pos_finite("build_collinear", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_collinear", "radius_mm", radius_mm)
    st_lam = _pos_finite("build_collinear", "stub_lambda", stub_lambda)
    if isinstance(n_bays, bool) or n_bays < 1 or n_bays % 2 == 0:
        raise ValueError(
            f"build_collinear: n_bays must be an odd integer >= 1, got {n_bays!r}"
        )
    _require_odd_centre("build_collinear", seg)
    lam = C_M_PER_S / freq_hz
    bay_len = RESONANT_HALF_WAVE * lam
    stub_len = st_lam * lam
    gap = max(0.02 * lam, 10.0 * radius_mm * 1e-3)
    bay_seg = _safe_wire_seg(bay_len, radius_mm, lam, seg, force_odd=True)
    stub_seg = _safe_wire_seg(stub_len, radius_mm, lam, max(5, seg // 2))
    gap_seg = _safe_wire_seg(gap, radius_mm, lam, 1)

    # Wire 1: central radiating bay centered on z = 0 (driven C0)
    z_top = 0.5 * bay_len
    z_bot = -0.5 * bay_len
    wires: list[dict] = [
        _wire(1, (0.0, 0.0, z_bot), (0.0, 0.0, z_top), radius_mm, bay_seg),
    ]
    n_pairs = (n_bays - 1) // 2
    for _ in range(n_pairs):
        # Upper hairpin stub + upper bay
        p0 = (0.0, 0.0, z_top)
        p1 = (stub_len, 0.0, z_top)
        p2 = (stub_len, 0.0, z_top + gap)
        p3 = (0.0, 0.0, z_top + gap)
        p4 = (0.0, 0.0, z_top + gap + bay_len)
        wires.append(_wire(len(wires) + 1, p0, p1, radius_mm, stub_seg))
        wires.append(_wire(len(wires) + 1, p1, p2, radius_mm, gap_seg))
        wires.append(_wire(len(wires) + 1, p2, p3, radius_mm, stub_seg))
        wires.append(_wire(len(wires) + 1, p3, p4, radius_mm, bay_seg))
        z_top = p4[2]

        # Lower hairpin stub + lower bay
        q0 = (0.0, 0.0, z_bot)
        q1 = (stub_len, 0.0, z_bot)
        q2 = (stub_len, 0.0, z_bot - gap)
        q3 = (0.0, 0.0, z_bot - gap)
        q4 = (0.0, 0.0, z_bot - gap - bay_len)
        wires.append(_wire(len(wires) + 1, q0, q1, radius_mm, stub_seg))
        wires.append(_wire(len(wires) + 1, q1, q2, radius_mm, gap_seg))
        wires.append(_wire(len(wires) + 1, q2, q3, radius_mm, stub_seg))
        wires.append(_wire(len(wires) + 1, q3, q4, radius_mm, bay_seg))
        z_bot = q4[2]

    doc = _template("collinear", freq_hz, zref_ohm, _free_ground(), wires,
                    [{"wire": 1, "pulse": "C0", "voltage_v": 1.0,
                      "phase_deg": 0.0}])
    return _with_parametric(doc, "collinear", freq_hz, dict(
        n_bays=int(n_bays), stub_lambda=st_lam, radius_mm=radius_mm,
        seg=int(seg), zref_ohm=zref_ohm,
    ))


def build_jpole(
    freq_hz: float,
    *,
    kind: str = "jpole",
    stub_spacing_lambda: float = 0.035,
    tap_height_lambda: float = 0.088,
    stub_height_lambda: float = 0.275,
    radiator_height_lambda: float = 0.735,
    radius_mm: float = 2.0,
    seg: int = 7,
    zref_ohm: float = 50.0,
) -> AntennaDocument:
    """End-fed half-wave vertical matched by a shorted λ/4 parallel stub.

    - ``kind='jpole'``: classic 6-wire J-Pole (open-top λ/2 radiator extending
      above the λ/4 stub, tapped at ``tap_height_lambda`` for ~50 Ω match).
    - ``kind='slim_jim'``: 8-wire Slim Jim folded-element variant closing the
      top of the λ/2 section above a narrow feed-gap notch.
    """
    freq_hz = _pos_finite("build_jpole", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_jpole", "radius_mm", radius_mm)
    sp_lam = _pos_finite("build_jpole", "stub_spacing_lambda", stub_spacing_lambda)
    tap_lam = _pos_finite("build_jpole", "tap_height_lambda", tap_height_lambda)
    st_lam = _pos_finite("build_jpole", "stub_height_lambda", stub_height_lambda)
    rad_lam = _pos_finite("build_jpole", "radiator_height_lambda", radiator_height_lambda)
    mode = kind.strip().lower()
    if mode not in ("jpole", "slim_jim"):
        raise ValueError(f"build_jpole: kind must be 'jpole' or 'slim_jim', got {kind!r}")
    if not (tap_lam < st_lam < rad_lam):
        raise ValueError(
            "build_jpole: require tap_height_lambda < stub_height_lambda < radiator_height_lambda"
        )
    lam = C_M_PER_S / freq_hz
    s = sp_lam * lam
    ht = tap_lam * lam
    hs = st_lam * lam
    hr = rad_lam * lam
    n_s = _safe_wire_seg(s, radius_mm, lam, 3)
    n_feed = _safe_wire_seg(s, radius_mm, lam, 3, force_odd=True)
    n_low = _safe_wire_seg(ht, radius_mm, lam, 3)
    n_st = _safe_wire_seg(hs - ht, radius_mm, lam, max(seg, 5))
    n_rad = _safe_wire_seg(hr - ht, radius_mm, lam, max(seg * 2, 15))
    wires = [
        _wire(1, (0.0, 0.0, 0.0), (s, 0.0, 0.0), radius_mm, n_s),
        _wire(2, (0.0, 0.0, 0.0), (0.0, 0.0, ht), radius_mm, n_low),
        _wire(3, (s, 0.0, 0.0), (s, 0.0, ht), radius_mm, n_low),
        _wire(4, (0.0, 0.0, ht), (s, 0.0, ht), radius_mm, n_feed),
        _wire(5, (s, 0.0, ht), (s, 0.0, hs), radius_mm, n_st),
        _wire(6, (0.0, 0.0, ht), (0.0, 0.0, hr), radius_mm, n_rad),
    ]
    if mode == "slim_jim":
        gap = max(0.015 * lam, 4.0 * radius_mm * 1e-3)
        h_gap_top = hs + gap
        if h_gap_top >= hr - 0.05 * lam:
            raise ValueError("build_jpole: slim_jim gap exceeds radiator height")
        wires.append(_wire(7, (0.0, 0.0, hr), (s, 0.0, hr), radius_mm, n_s))
        wires.append(
            _wire(
                8,
                (s, 0.0, hr),
                (s, 0.0, h_gap_top),
                radius_mm,
                _safe_wire_seg(hr - h_gap_top, radius_mm, lam, max(seg * 2, 13)),
            )
        )
    return _template(
        "jpole",
        freq_hz,
        zref_ohm,
        _free_ground(),
        wires,
        [{"wire": 4, "pulse": "C0", "voltage_v": 1.0, "phase_deg": 0.0}],
    )


def build_folded_dipole(
    freq_hz: float,
    *,
    length_lambda: float = 0.460,
    spacing_lambda: float = 0.018,
    radius_mm: float = 2.0,
    seg: int = 15,
    zref_ohm: float = 300.0,
) -> AntennaDocument:
    """2-wire balanced half-wave Folded Dipole (~300 Ω twin-lead / FM / Yagi driven)."""
    freq_hz = _pos_finite("build_folded_dipole", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_folded_dipole", "radius_mm", radius_mm)
    l_lam = _pos_finite("build_folded_dipole", "length_lambda", length_lambda)
    s_lam = _pos_finite("build_folded_dipole", "spacing_lambda", spacing_lambda)
    _require_odd_centre("build_folded_dipole", seg)
    lam = C_M_PER_S / freq_hz
    hl = 0.5 * l_lam * lam
    sp = s_lam * lam
    n_main = _safe_wire_seg(2.0 * hl, radius_mm, lam, seg, force_odd=True)
    n_end = _safe_wire_seg(sp, radius_mm, lam, 3)
    wires = [
        _wire(1, (0.0, -hl, 0.0), (0.0, +hl, 0.0), radius_mm, n_main),
        _wire(2, (0.0, +hl, 0.0), (0.0, +hl, sp), radius_mm, n_end),
        _wire(3, (0.0, +hl, sp), (0.0, -hl, sp), radius_mm, n_main),
        _wire(4, (0.0, -hl, sp), (0.0, -hl, 0.0), radius_mm, n_end),
    ]
    return _template(
        "folded_dipole",
        freq_hz,
        zref_ohm,
        _free_ground(),
        wires,
        [{"wire": 1, "pulse": "C0", "voltage_v": 1.0, "phase_deg": 0.0}],
    )


def build_ocfd(
    freq_hz: float,
    *,
    length_lambda: float = 0.483,
    feed_fraction: float = 0.22,
    height_m: float = 10.0,
    ground_mode: str = "real",
    radius_mm: float = 1.0,
    seg: int = 25,
    zref_ohm: float = 200.0,
) -> AntennaDocument:
    """Off-Center-Fed Dipole (Windom / Buckmaster multi-band HF wire antenna).

    Fed at ``feed_fraction`` along the total half-wave span (~200 Ω for a 4:1
    current balun), providing harmonic resonances on 40/20/10 m.
    """
    freq_hz = _pos_finite("build_ocfd", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_ocfd", "radius_mm", radius_mm)
    l_lam = _pos_finite("build_ocfd", "length_lambda", length_lambda)
    ff = _pos_finite("build_ocfd", "feed_fraction", feed_fraction)
    if not (0.10 <= ff <= 0.50):
        raise ValueError(f"build_ocfd: feed_fraction must lie in [0.10, 0.50], got {ff!r}")
    h_m = float(height_m)
    if not math.isfinite(h_m) or h_m < 0.0:
        raise ValueError(f"build_ocfd: height_m must be finite >= 0, got {height_m!r}")
    gmode = ground_mode.strip().lower()
    if gmode not in ("free", "perfect", "real"):
        raise ValueError(f"build_ocfd: ground_mode must be free|perfect|real, got {ground_mode!r}")
    lam = C_M_PER_S / freq_hz
    total_len = l_lam * lam
    delta = total_len / max(int(seg), 15)
    hf = max(1.5 * delta, 12.0 * radius_mm * 1e-3)
    yf = (-0.5 + ff) * total_len
    y0, y1 = -0.5 * total_len, +0.5 * total_len
    ya, yb = yf - hf, yf + hf
    if ya <= y0 + delta or yb >= y1 - delta:
        raise ValueError("build_ocfd: feed bridge too close to wire end")
    z_wire = h_m if gmode != "free" else 0.0
    if gmode != "free" and z_wire < 0.1 * lam:
        raise ValueError(f"build_ocfd: height_m={z_wire:.3g} m < 0.1*lambda over {gmode} ground")
    n_l = _safe_wire_seg(ya - y0, radius_mm, lam, max(5, int(round((ya - y0) / delta))))
    n_r = _safe_wire_seg(y1 - yb, radius_mm, lam, max(7, int(round((y1 - yb) / delta))))
    wires = [
        _wire(1, (0.0, ya, z_wire), (0.0, yb, z_wire), radius_mm, 3),
        _wire(2, (0.0, y0, z_wire), (0.0, ya, z_wire), radius_mm, n_l),
        _wire(3, (0.0, yb, z_wire), (0.0, y1, z_wire), radius_mm, n_r),
    ]
    if gmode == "free":
        ground = _free_ground()
    elif gmode == "perfect":
        ground = {"mode": "perfect", "add_height_m": 0.0, "layers": []}
    else:
        ground = {
            "mode": "real",
            "add_height_m": 0.0,
            "layers": [{"eps": 13.0, "sigma_ms_per_m": 5.0}],
        }
    return _template(
        "ocfd",
        freq_hz,
        zref_ohm,
        ground,
        wires,
        [{"wire": 1, "pulse": "C0", "voltage_v": 1.0, "phase_deg": 0.0}],
    )


def build_lpda(
    freq_hz: float,
    *,
    n_elements: int = 6,
    tau: float = 0.87,
    sigma: float = 0.145,
    boom_spacing_lambda: float = 0.020,
    lead_lambda: float = 0.053,
    radius_mm: float = 0.7,
    seg: int = 7,
    zref_ohm: float = 50.0,
) -> AntennaDocument:
    """Carrel physical twin-boom Log-Periodic Dipole Array (LPDA).

    Alternating-polarity half-dipoles attach directly to upper/lower parallel
    boom conductors, driven across a short front apex feed bridge and shorted
    by a rear λ/8 stub — genuinely wideband across frequency sweeps.
    """
    freq_hz = _pos_finite("build_lpda", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_lpda", "radius_mm", radius_mm)
    tau = _pos_finite("build_lpda", "tau", tau)
    sigma = _pos_finite("build_lpda", "sigma", sigma)
    sp_lam = _pos_finite("build_lpda", "boom_spacing_lambda", boom_spacing_lambda)
    ld_lam = _pos_finite("build_lpda", "lead_lambda", lead_lambda)
    if isinstance(n_elements, bool) or n_elements < 3 or n_elements > 16:
        raise ValueError(f"build_lpda: n_elements must be in [3, 16], got {n_elements!r}")
    if not (0.70 <= tau <= 0.96):
        raise ValueError(f"build_lpda: tau must lie in [0.70, 0.96], got {tau!r}")
    if not (0.06 <= sigma <= 0.25):
        raise ValueError(f"build_lpda: sigma must lie in [0.06, 0.25], got {sigma!r}")
    lam = C_M_PER_S / freq_hz
    mid_idx = 0.5 * (n_elements - 1)
    lengths = [0.49 * lam * (tau ** (k - mid_idx)) for k in range(n_elements)]
    xs = [0.0]
    for k in range(n_elements - 1):
        xs.append(xs[-1] + 2.0 * sigma * lengths[k])
    x_mid = 0.5 * (xs[0] + xs[-1])
    xs = [x - x_mid for x in xs]
    g = sp_lam * lam
    zb, zt = 0.0, g
    xf = xs[-1] + ld_lam * lam
    wires: list[dict] = [
        _wire(
            1,
            (xf, 0.0, zb),
            (xf, 0.0, zt),
            radius_mm,
            _safe_wire_seg(g, radius_mm, lam, 3, force_odd=True),
        )
    ]
    wid = 2
    ns_ld = _safe_wire_seg(xf - xs[-1], radius_mm, lam, 3)
    wires.append(_wire(wid, (xs[-1], 0.0, zt), (xf, 0.0, zt), radius_mm, ns_ld))
    wid += 1
    wires.append(_wire(wid, (xs[-1], 0.0, zb), (xf, 0.0, zb), radius_mm, ns_ld))
    wid += 1
    for k in range(n_elements - 1):
        ns = _safe_wire_seg(xs[k + 1] - xs[k], radius_mm, lam, 3)
        wires.append(_wire(wid, (xs[k], 0.0, zt), (xs[k + 1], 0.0, zt), radius_mm, ns))
        wid += 1
        wires.append(_wire(wid, (xs[k], 0.0, zb), (xs[k + 1], 0.0, zb), radius_mm, ns))
        wid += 1
    xr = xs[0] - 0.12 * lengths[0]
    ns_st = _safe_wire_seg(xs[0] - xr, radius_mm, lam, 3)
    wires.append(_wire(wid, (xr, 0.0, zt), (xs[0], 0.0, zt), radius_mm, ns_st))
    wid += 1
    wires.append(_wire(wid, (xr, 0.0, zb), (xs[0], 0.0, zb), radius_mm, ns_st))
    wid += 1
    wires.append(
        _wire(wid, (xr, 0.0, zb), (xr, 0.0, zt), radius_mm, _safe_wire_seg(g, radius_mm, lam, 3))
    )
    wid += 1
    for k in range(n_elements):
        hl = 0.5 * lengths[k]
        ns_d = _safe_wire_seg(hl, radius_mm, lam, max(int(seg), 5))
        z_p = zt if (k % 2 == 0) else zb
        z_n = zb if (k % 2 == 0) else zt
        wires.append(_wire(wid, (xs[k], 0.0, z_p), (xs[k], +hl, z_p), radius_mm, ns_d))
        wid += 1
        wires.append(_wire(wid, (xs[k], 0.0, z_n), (xs[k], -hl, z_n), radius_mm, ns_d))
        wid += 1
    doc = _template(
        "lpda",
        freq_hz,
        zref_ohm,
        _free_ground(),
        wires,
        [{"wire": 1, "pulse": "C0", "voltage_v": 1.0, "phase_deg": 0.0}],
    )
    return _with_parametric(doc, "lpda", freq_hz, dict(
        n_elements=int(n_elements), tau=tau, sigma=sigma,
        boom_spacing_lambda=sp_lam, lead_lambda=ld_lam,
        radius_mm=radius_mm, seg=int(seg), zref_ohm=zref_ohm,
    ))


def build_qfh(
    freq_hz: float,
    *,
    turns: float = 0.5,
    diameter_height_ratio: float = 0.52,
    loop_length_lambda: float = 1.065,
    segs_per_helix: int = 8,
    wind_sense: str = "rhcp",
    radius_mm: float = 2.0,
    seg: int = 5,
    zref_ohm: float = 50.0,
) -> AntennaDocument:
    """Quadrifilar Helix (QFH) weather-satellite circularly polarized antenna.

    Two orthogonal ``0.5``-turn bifilar helical loops fed in ``0° / -90°``
    quadrature across insulated top crossbars, producing wide hemispherical
    cardioid RHCP (or LHCP) horizon-to-zenith coverage (AR < 0.5 dB).
    """
    freq_hz = _pos_finite("build_qfh", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_qfh", "radius_mm", radius_mm)
    turns = _pos_finite("build_qfh", "turns", turns)
    dh = _pos_finite("build_qfh", "diameter_height_ratio", diameter_height_ratio)
    ll = _pos_finite("build_qfh", "loop_length_lambda", loop_length_lambda)
    if isinstance(segs_per_helix, bool) or segs_per_helix < 4:
        raise ValueError(f"build_qfh: segs_per_helix must be >= 4, got {segs_per_helix!r}")
    sense = wind_sense.strip().lower()
    if sense not in ("rhcp", "lhcp"):
        raise ValueError(f"build_qfh: wind_sense must be 'rhcp' or 'lhcp', got {wind_sense!r}")
    wind_sign = 1.0 if sense == "rhcp" else -1.0
    chord_seg = max(2, int(seg))
    lam = C_M_PER_S / freq_hz
    perim_per_h = 2.0 * dh + 2.0 * math.sqrt(1.0 + (math.pi * turns * dh) ** 2)
    h_m = (ll * lam) / perim_per_h
    r_m = 0.5 * dh * h_m
    z_sep = max(0.012 * lam, 6.0 * radius_mm * 1e-3)
    n_bar = _safe_wire_seg(2.0 * r_m, radius_mm, lam, 5, force_odd=True)
    wires: list[dict] = []
    sources: list[dict] = []
    wid = 1
    for phi0, phase_deg, z_off in ((0.0, 0.0, 0.0), (0.5 * math.pi, -90.0, z_sep)):
        z_top = h_m + z_off
        p_top_a = (r_m * math.cos(phi0), r_m * math.sin(phi0), z_top)
        p_top_b = (-r_m * math.cos(phi0), -r_m * math.sin(phi0), z_top)
        wires.append(_wire(wid, p_top_a, p_top_b, radius_mm, n_bar))
        sources.append({
            "wire": wid,
            "pulse": "C0",
            "voltage_v": 1.0,
            "phase_deg": phase_deg,
        })
        wid += 1
        bot_pts: list[tuple[float, float, float]] = []
        for arm_off in (0.0, math.pi):
            prev = (
                r_m * math.cos(phi0 + arm_off),
                r_m * math.sin(phi0 + arm_off),
                z_top,
            )
            for i in range(1, segs_per_helix + 1):
                t = i / segs_per_helix
                ang = phi0 + arm_off + wind_sign * 2.0 * math.pi * turns * t
                zc = z_top - h_m * t
                nxt = (r_m * math.cos(ang), r_m * math.sin(ang), zc)
                n_c = _safe_wire_seg(_dist3(prev, nxt), radius_mm, lam, chord_seg)
                wires.append(_wire(wid, prev, nxt, radius_mm, n_c))
                wid += 1
                prev = nxt
            bot_pts.append(prev)
        wires.append(_wire(wid, bot_pts[0], bot_pts[1], radius_mm, n_bar))
        wid += 1
    doc = _template("qfh", freq_hz, zref_ohm, _free_ground(), wires, sources)
    return _with_parametric(doc, "qfh", freq_hz, dict(
        turns=turns, diameter_height_ratio=dh, loop_length_lambda=ll,
        segs_per_helix=segs_per_helix, wind_sense=sense,
        radius_mm=radius_mm, seg=chord_seg, zref_ohm=zref_ohm))


def build_cloverleaf(
    freq_hz: float,
    *,
    n_lobes: int = 3,
    lobe_perimeter_lambda: float = 0.88,
    tilt_deg: float = 17.0,
    alpha_deg: float = 115.0,
    gap_lambda: float = 0.042,
    segs_arc: int = 5,
    radius_mm: float = 0.25,
    seg: int = 2,
    zref_ohm: float = 50.0,
) -> AntennaDocument:
    """Circularly polarized FPV Cloverleaf (3-lobe) / Skew-Planar Wheel (4-lobe).

    ``n_lobes`` tilted wire petals radiate symmetrically around a matched
    central coaxial feed stub, producing omnidirectional horizon RHCP (or LHCP
    for negative ``tilt_deg``) with ~50 Ω match.
    """
    freq_hz = _pos_finite("build_cloverleaf", "freq_hz", freq_hz)
    radius_mm = _pos_finite("build_cloverleaf", "radius_mm", radius_mm)
    lp_lam = _pos_finite("build_cloverleaf", "lobe_perimeter_lambda", lobe_perimeter_lambda)
    alpha_deg = _pos_finite("build_cloverleaf", "alpha_deg", alpha_deg)
    gap_lam = _pos_finite("build_cloverleaf", "gap_lambda", gap_lambda)
    tilt_f = float(tilt_deg)
    if not math.isfinite(tilt_f) or not (-75.0 <= tilt_f <= 75.0):
        raise ValueError(f"build_cloverleaf: tilt_deg must lie in [-75, 75], got {tilt_deg!r}")
    if isinstance(n_lobes, bool) or n_lobes < 3 or n_lobes > 6:
        raise ValueError(f"build_cloverleaf: n_lobes must be in [3, 6], got {n_lobes!r}")
    if isinstance(segs_arc, bool) or segs_arc < 3:
        raise ValueError(f"build_cloverleaf: segs_arc must be >= 3, got {segs_arc!r}")
    lam = C_M_PER_S / freq_hz
    gap = max(gap_lam * lam, 26.0 * radius_mm * 1e-3)
    delta_f = gap / 3.0
    p_bot = (0.0, 0.0, 0.0)
    p_top = (0.0, 0.0, gap)
    wires: list[dict] = [_wire(1, p_bot, p_top, radius_mm, 3)]
    wid = 2
    alpha = math.radians(alpha_deg)
    l_rad = (lp_lam * lam) / (2.0 + alpha)
    tilt = math.radians(tilt_f)
    chord_seg = max(2, int(seg))
    for k in range(n_lobes):
        phi_c = 2.0 * math.pi * k / n_lobes
        u = (math.cos(phi_c), math.sin(phi_c), 0.0)
        v = (-math.sin(phi_c), math.cos(phi_c), 0.0)
        vt = (math.cos(tilt) * v[0], math.cos(tilt) * v[1], math.sin(tilt))
        arc_pts: list[tuple[float, float, float]] = []
        for i in range(segs_arc + 1):
            a = -0.5 * alpha + alpha * i / segs_arc
            ca, sa = math.cos(a), math.sin(a)
            arc_pts.append((
                l_rad * (ca * u[0] + sa * vt[0]),
                l_rad * (ca * u[1] + sa * vt[1]),
                0.5 * gap + l_rad * sa * vt[2],
            ))
        l_leg = _dist3(p_top, arc_pts[-1])
        ns_leg = _safe_wire_seg(
            l_leg, radius_mm, lam, max(3, int(round(l_leg / (1.8 * delta_f))))
        )
        wires.append(_wire(wid, p_top, arc_pts[-1], radius_mm, ns_leg))
        wid += 1
        for i in range(segs_arc, 0, -1):
            lc = _dist3(arc_pts[i], arc_pts[i - 1])
            n_arc = _safe_wire_seg(lc, radius_mm, lam, chord_seg)
            wires.append(_wire(wid, arc_pts[i], arc_pts[i - 1], radius_mm, n_arc))
            wid += 1
        wires.append(_wire(wid, arc_pts[0], p_bot, radius_mm, ns_leg))
        wid += 1
    doc = _template(
        "cloverleaf",
        freq_hz,
        zref_ohm,
        _free_ground(),
        wires,
        [{"wire": 1, "pulse": "C0", "voltage_v": 1.0, "phase_deg": 0.0}],
    )
    return _with_parametric(doc, "cloverleaf", freq_hz, dict(
        n_lobes=n_lobes, lobe_perimeter_lambda=lp_lam, tilt_deg=tilt_f,
        alpha_deg=alpha_deg, gap_lambda=gap_lam, segs_arc=segs_arc,
        radius_mm=radius_mm, seg=chord_seg, zref_ohm=zref_ohm))


def build_surface(
    freq_hz: float,
    *,
    kind: str = "patch_ground",
    params: dict[str, float] | None = None,
    ground_mode: str = "free",
    zref_ohm: float = 50.0,
    wire_conductivity_s_per_m: float | None = None,
    offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    limits: list[dict[str, Any]] | None = None,
    substrate: dict[str, Any] | None = None,
) -> AntennaDocument:
    """Build a guard-valid solid 3D metallic surface antenna document (RWG MoM)."""
    from ..formulation.rwg_meshes import (
        SURFACE_TEMPLATES,
        default_surface_params,
        validate_surface_params,
    )

    freq_hz = _pos_finite("build_surface", "freq_hz", freq_hz)
    zref_ohm = _pos_finite("build_surface", "zref_ohm", zref_ohm)
    tpl = str(kind).strip()
    if tpl not in SURFACE_TEMPLATES:
        raise ValueError(
            f"build_surface: kind must be one of {SURFACE_TEMPLATES}, got {kind!r}"
        )
    if ground_mode not in ("free", "perfect", "real"):
        raise ValueError(
            f"build_surface: ground_mode must be free|perfect|real, got {ground_mode!r}"
        )
    merged = default_surface_params(tpl, freq_hz)
    if params:
        for k, v in params.items():
            sk = str(k)
            if isinstance(v, str):
                try:
                    merged[sk] = float(v)
                except ValueError:
                    merged[sk] = v
            else:
                merged[sk] = float(v)
    errs = validate_surface_params(tpl, merged)
    if errs:
        raise ValueError(f"build_surface({tpl!r}): {'; '.join(errs)}")

    if ground_mode == "free":
        gnd: dict[str, Any] = _free_ground()
    elif ground_mode == "perfect":
        gnd = {
            "mode": "perfect",
            "layers": [],
            "add_height_m": 0.0,
            "virtual_ground": False,
        }
    else:
        gnd = {
            "mode": "real",
            "layers": [{"eps": 13.0, "sigma_ms_per_m": 5.0}],
            "add_height_m": 0.0,
            "virtual_ground": False,
        }

    surf_dict: dict[str, Any] = {
        "template": tpl,
        "params": merged,
    }
    if any(abs(float(x)) > 0.0 for x in offset_m):
        surf_dict["offset_m"] = [float(x) for x in offset_m]
    if any(abs(float(x)) > 0.0 for x in rotation_deg):
        surf_dict["rotation_deg"] = [float(x) for x in rotation_deg]
    if substrate is not None:
        surf_dict["substrate"] = dict(substrate)

    setup: dict[str, Any] = {
        "zref_ohm": float(zref_ohm),
        "fb_rear_sector_deg": 120.0,
        "seg_defaults": {"mode": "taper"},
        "ground_impedance_mode": "pec",
    }
    if wire_conductivity_s_per_m is not None:
        setup["wire_conductivity_s_per_m"] = float(wire_conductivity_s_per_m)
    if limits:
        setup["limits"] = [dict(r) for r in limits]

    dd = {
        "schema": "emfieldbench/project@0.1",
        "meta": {
            "name": f"builder-surface-{tpl}",
            "unit_mode": "m",
            "freq_hz": float(freq_hz),
            "created": "",
            "emfieldbench_version": "",
        },
        "ground": gnd,
        "setup": setup,
        "antennas": [
            {
                "name": "S1",
                "wires": [],
                "sources": [],
                "loads": [],
                "surface": surf_dict,
            }
        ],
    }
    return AntennaDocument.from_dict(dd)


def build_custom_aesa(
    freq_hz: float,
    *,
    lattice: str = "hex",
    rings: int = 4,
    pitch_m: float | None = None,
    patch_size_m: float | None = None,
    height_m: float | None = None,
    element_type: str = "dual_feed_patch",
    taper_type: str = "taylor",
    taylor_sll_db: float = 28.0,
    taylor_nbar: int = 4,
    scan_theta_deg: float = 0.0,
    scan_phi_deg: float = 0.0,
    pol: str = "rhcp",
    port_mode: str = "superposed_single",
    mesh_subdiv: int = 1,
    zref_ohm: float = 50.0,
    ground_mode: str = "free",
    name: str | None = None,
) -> AntennaDocument:
    """Build a parametric arbitrary-ring (1..12) custom AESA document (AFB-11)."""
    from ..analysis.array_taper import (
        AESA_ELEMENT_TYPES,
        AESA_LATTICES,
        AESA_PORT_MODES,
        TAPER_TYPES,
        normalize_sll_db,
    )

    freq_hz = _pos_finite("build_custom_aesa", "freq_hz", freq_hz)
    lat = str(lattice).strip().lower()
    if lat not in AESA_LATTICES:
        raise ValueError(f"lattice must be one of {AESA_LATTICES}, got {lattice!r}")
    et = str(element_type).strip().lower()
    if et not in AESA_ELEMENT_TYPES:
        raise ValueError(
            f"element_type must be one of {AESA_ELEMENT_TYPES}, got {element_type!r}"
        )
    tt = str(taper_type).strip().lower()
    if tt not in TAPER_TYPES:
        raise ValueError(f"taper_type must be one of {TAPER_TYPES}, got {taper_type!r}")
    pm = str(port_mode).strip().lower()
    if pm not in AESA_PORT_MODES:
        raise ValueError(f"port_mode must be one of {AESA_PORT_MODES}, got {port_mode!r}")

    pol_map = {"rhcp": 1, "lhcp": -1, "lp": 0, "linear": 0}
    pol_s = str(pol).strip().lower()
    if pol_s not in pol_map:
        raise ValueError(f"pol must be rhcp|lhcp|lp, got {pol!r}")

    nr = int(rings)
    if not (1 <= nr <= 12):
        raise ValueError(f"rings must be in [1, 12], got {rings!r}")
    sub = int(mesh_subdiv)
    if not (1 <= sub <= 4):
        raise ValueError(f"mesh_subdiv must be in [1, 4], got {mesh_subdiv!r}")

    params: dict[str, float] = {
        "n_rings": float(nr),
        "steer_theta_deg": float(scan_theta_deg),
        "steer_phi_deg": float(scan_phi_deg),
        "pol_sense": float(pol_map[pol_s]),
        "taylor_sll_db": (
            normalize_sll_db(taylor_sll_db, lo=15.0, hi=50.0)
            if tt != "uniform"
            else 0.0
        ),
        "taylor_nbar": float(max(2, min(10, int(taylor_nbar)))),
        "mesh_subdiv": float(sub),
    }
    if pitch_m is not None:
        params["pitch_m"] = _pos_finite("build_custom_aesa", "pitch_m", pitch_m)
    if patch_size_m is not None:
        params["patch_size_m"] = _pos_finite(
            "build_custom_aesa", "patch_size_m", patch_size_m
        )
    if height_m is not None:
        params["height_m"] = _pos_finite("build_custom_aesa", "height_m", height_m)
    lat_idx = AESA_LATTICES.index(lat)
    if lat_idx != 0:
        params["lattice_mode"] = float(lat_idx)
    tt_idx = TAPER_TYPES.index(tt)
    if tt_idx != 0:
        params["taper_mode"] = float(tt_idx)
    et_idx = AESA_ELEMENT_TYPES.index(et)
    if et_idx != 0:
        params["element_mode"] = float(et_idx)
    pm_idx = AESA_PORT_MODES.index(pm)
    if pm_idx != 0:
        params["port_mode"] = float(pm_idx)

    doc = build_surface(
        freq_hz,
        kind="hex_patch_aesa",
        params=params,
        ground_mode=ground_mode,
        zref_ohm=zref_ohm,
    )
    if name:
        doc.meta.name = str(name)
    else:
        doc.meta.name = f"builder-aesa-{lat}-{nr}r"
    return doc


def build_imported_mesh_document(
    mesh_data: Any,
    *,
    freq_hz: float,
    feeds: list[dict[str, Any]],
    name: str = "imported-mesh",
    zref_ohm: float = 50.0,
    ground_mode: str = "free",
    compress_threshold_tris: int = 5000,
) -> AntennaDocument:
    """Validate and package a :class:`CadMeshData` into an ``AntennaDocument``."""
    from ..io.cad_mesh import encode_mesh_arrays_b64, validate_rwg_mesh
    from ..model.errors import MeshValidationError

    freq_hz = _pos_finite("build_imported_mesh_document", "freq_hz", freq_hz)
    zref_ohm = _pos_finite("build_imported_mesh_document", "zref_ohm", zref_ohm)
    if not feeds:
        raise MeshValidationError(
            "imported_mesh requires at least one excitation feed edge"
        )
    edges, _report = validate_rwg_mesh(
        mesh_data.vertices_m, mesh_data.triangles, freq_hz=freq_hz
    )
    norm_feeds: list[dict[str, Any]] = []
    for fi, f in enumerate(feeds):
        ei = int(f["edge_idx"])
        if not (0 <= ei < len(edges)):
            raise MeshValidationError(
                f"feed[{fi}].edge_idx={ei} outside [0, {len(edges) - 1}]"
            )
        norm_feeds.append(
            {
                "edge_idx": ei,
                "voltage_v": float(f.get("voltage_v", 1.0)),
                "phase_deg": float(f.get("phase_deg", 0.0)),
            }
        )

    surf_dict: dict[str, Any] = {
        "template": "imported_mesh",
        "source_format": str(mesh_data.source_format),
        "unit_scale_m": float(mesh_data.unit_scale_m),
        "feeds": norm_feeds,
    }
    if int(mesh_data.triangles.shape[0]) > int(compress_threshold_tris):
        vb64, tb64 = encode_mesh_arrays_b64(
            mesh_data.vertices_m, mesh_data.triangles
        )
        surf_dict["vertices_b64"] = vb64
        surf_dict["triangles_b64"] = tb64
    else:
        surf_dict["vertices_m"] = [
            [float(c) for c in row] for row in mesh_data.vertices_m.tolist()
        ]
        surf_dict["triangles"] = [
            [int(i) for i in row] for row in mesh_data.triangles.tolist()
        ]

    if ground_mode == "free":
        gnd: dict[str, Any] = _free_ground()
    elif ground_mode == "perfect":
        gnd = {
            "mode": "perfect",
            "layers": [],
            "add_height_m": 0.0,
            "virtual_ground": False,
        }
    else:
        gnd = {
            "mode": "real",
            "layers": [{"eps": 13.0, "sigma_ms_per_m": 5.0}],
            "add_height_m": 0.0,
            "virtual_ground": False,
        }

    dd = {
        "schema": "emfieldbench/project@0.1",
        "meta": {
            "name": str(name or "imported-mesh"),
            "unit_mode": "m",
            "freq_hz": float(freq_hz),
            "created": "",
            "emfieldbench_version": "",
        },
        "ground": gnd,
        "setup": {
            "zref_ohm": float(zref_ohm),
            "fb_rear_sector_deg": 120.0,
            "seg_defaults": {"mode": "taper"},
            "ground_impedance_mode": "pec",
        },
        "antennas": [
            {
                "name": "S1",
                "wires": [],
                "sources": [],
                "loads": [],
                "surface": surf_dict,
            }
        ],
    }
    return AntennaDocument.from_dict(dd)


def _array_taper_weights(n: int, taper: str) -> list[float]:
    """Return normalized real amplitude weights in (0, 1] for ``n`` elements."""
    if n <= 1 or taper == "uniform":
        return [1.0] * max(n, 0)
    out: list[float] = []
    for i in range(n):
        u = 2.0 * i / (n - 1) - 1.0  # [-1, +1]
        if taper == "cosine":
            w = 0.35 + 0.65 * math.cos(0.5 * math.pi * u)
        elif taper == "taylor":
            w = 0.25 + 0.75 * (math.cos(0.5 * math.pi * u) ** 2)
        else:
            raise ValueError(
                f"taper must be 'uniform', 'cosine', or 'taylor', got {taper!r}"
            )
        out.append(float(w))
    return out


def _wrap_deg(deg: float) -> float:
    return ((float(deg) + 180.0) % 360.0) - 180.0


def build_phased_array(
    freq_hz: float,
    *,
    architecture: str = "linear",
    nx: int = 8,
    ny: int = 1,
    dx_lambda: float = 0.5,
    dy_lambda: float = 0.5,
    steer_az_deg: float = 0.0,
    steer_el_deg: float = 0.0,
    null_az_deg: float | None = None,
    taper: str = "uniform",
    reflector: bool = True,
    plane: str = "YZ",
    element_length_lambda: float | None = None,
    ground_mode: str | None = None,
    radius_mm: float = 1.0,
    seg: int = 5,
    zref_ohm: float = 50.0,
) -> AntennaDocument:
    """Parametric multi-architecture antenna array builder.

    Supported ``architecture`` values:
    - ``"linear"``: 1D phased array (PESA / ADAS radar) along Y, optional screen
    - ``"planar"``: 2D ``nx × ny`` planar AESA (``plane="YZ"`` or ``"XY"``)
    - ``"hybrid"``: 2D ``nx × ny`` analog-column / digital-row hybrid subarray
    - ``"dbf_dual"``: Digital beamforming simultaneous dual-beam (±steer_az_deg)
    - ``"adaptive_null"``: Smart/adaptive array with deep null at ``null_az_deg``
    - ``"butler"``: Switched-beam 4-element Butler matrix discrete phase steps
    - ``"conformal_ring"``: 3D conformal circular ring array in XY (360° scan)
    - ``"sparse"``: Sparse / thinned aperiodic linear array
    - ``"curtain"``: Driven fixed-phase broadside curtain array (HR nx/ny)
    - ``"endfire"``: Driven fixed-phase end-fire array (Hansen-Woodyard)
    - ``"tcda"``: Tightly coupled dipole array (ultra-wideband capacitive gap)
    - ``"phased_yagi"``: Hybrid driven-parasitic phased stacked Yagi-Uda bays
    - ``"cross_yagi"``: Quadrature-fed crossed-Yagi (RHCP satellite beam)
    - ``"phased_verticals"``: 2-el Christman cardioid vertical array over ground
    - ``"four_square"``: 4-square phased vertical array over ground
    - ``"collinear"``: Vertically stacked co-phased half-wave dipole collinear
    """
    what = "build_phased_array"
    freq_hz = _pos_finite(what, "freq_hz", freq_hz)
    radius_mm = _pos_finite(what, "radius_mm", radius_mm)
    dx_lambda = _pos_finite(what, "dx_lambda", dx_lambda)
    dy_lambda = _pos_finite(what, "dy_lambda", dy_lambda)
    arch = str(architecture or "linear").strip().lower()
    valid_archs = (
        "linear", "planar", "hybrid", "dbf_dual", "adaptive_null", "butler",
        "conformal_ring", "sparse", "curtain", "endfire", "tcda",
        "phased_yagi", "cross_yagi", "phased_verticals", "four_square",
        "collinear",
    )
    if arch not in valid_archs:
        raise ValueError(
            f"{what}: unknown architecture {architecture!r} — expected one of {valid_archs}"
        )
    tap = str(taper or "uniform").strip().lower()
    if tap not in ("uniform", "cosine", "taylor"):
        raise ValueError(f"{what}: taper must be uniform/cosine/taylor, got {taper!r}")
    pl = str(plane or "YZ").strip().upper()
    if pl not in ("XY", "YZ"):
        raise ValueError(f"{what}: plane must be 'YZ' or 'XY', got {plane!r}")
    nx_i = int(nx)
    ny_i = int(ny)
    if nx_i < 1 or nx_i > 32:
        raise ValueError(f"{what}: nx must be in [1, 32], got {nx!r}")
    if ny_i < 1 or ny_i > 16:
        raise ValueError(f"{what}: ny must be in [1, 16], got {ny!r}")
    for nm, val in (
        ("steer_az_deg", steer_az_deg),
        ("steer_el_deg", steer_el_deg),
    ):
        if not math.isfinite(float(val)):
            raise ValueError(f"{what}: {nm} must be finite, got {val!r}")
    if null_az_deg is not None and not math.isfinite(float(null_az_deg)):
        raise ValueError(f"{what}: null_az_deg must be finite, got {null_az_deg!r}")
    _require_odd_centre(what, seg)

    lam = C_M_PER_S / freq_hz
    k = 2.0 * math.pi / lam
    eff_gnd_mode = (
        str(ground_mode).strip().lower()
        if ground_mode is not None
        else ("perfect" if arch in ("phased_verticals", "four_square") else "free")
    )
    if eff_gnd_mode not in ("free", "perfect", "real"):
        raise ValueError(
            f"{what}: ground_mode must be 'free', 'perfect', or 'real', got {ground_mode!r}"
        )
    if arch == "tcda":
        el_lam_default = 0.42
    elif arch in ("phased_verticals", "four_square"):
        el_lam_default = 0.242
    elif arch == "collinear":
        el_lam_default = 0.474
    else:
        el_lam_default = 0.47
    el_lam = (
        _pos_finite(what, "element_length_lambda", element_length_lambda)
        if element_length_lambda is not None
        else el_lam_default
    )
    el_len = el_lam * lam
    half_el = 0.5 * el_len
    el_seg = _safe_wire_seg(el_len, radius_mm, lam, max(int(seg), 3), force_odd=True)
    if el_seg < 3 and (el_len / (8.5 * radius_mm * 1e-3)) >= 3.0:
        el_seg = 3

    wires: list[dict] = []
    sources: list[dict] = []
    loads: list[dict] = []
    wid = 1

    def _add_dipole_z(cx: float, cy: float, cz: float, length: float, s: int) -> int:
        nonlocal wid
        h = 0.5 * length
        wires.append(_wire(wid, (cx, cy, cz - h), (cx, cy, cz + h), radius_mm, s))
        cur = wid
        wid += 1
        return cur

    def _add_dipole_y(cx: float, cy: float, cz: float, length: float, s: int) -> int:
        nonlocal wid
        h = 0.5 * length
        wires.append(_wire(wid, (cx, cy - h, cz), (cx, cy + h, cz), radius_mm, s))
        cur = wid
        wid += 1
        return cur

    def _add_source(wire_id: int, amp: float, phase_deg: float) -> None:
        if abs(amp) < 0.02:
            return
        v = float(amp)
        ph = float(phase_deg)
        if v < 0.0:
            v = -v
            ph += 180.0
        sources.append({
            "wire": wire_id,
            "pulse": "C0",
            "voltage_v": round(v, 6),
            "phase_deg": round(_wrap_deg(ph), 4),
        })

    def _add_screen_yz(
        x_pos: float,
        y_min: float,
        y_max: float,
        z_min: float,
        z_max: float,
        *,
        horiz: bool = False,
        spacing_lam: float = 0.35,
    ) -> None:
        if horiz:
            span = max(z_max - z_min, 0.2 * lam)
            n_w = max(3, int(round(span / (spacing_lam * lam))) + 1)
            ys_l = y_min - 0.15 * lam
            ys_r = y_max + 0.15 * lam
            w_seg = _safe_wire_seg(
                ys_r - ys_l, radius_mm, lam, max(3, int(round((ys_r - ys_l) / (0.14 * lam))))
            )
            for i in range(n_w):
                z_w = z_min + span * i / (n_w - 1) if n_w > 1 else 0.5 * (z_min + z_max)
                _add_dipole_y(x_pos, 0.5 * (ys_l + ys_r), z_w, ys_r - ys_l, w_seg)
        else:
            span = max(y_max - y_min, 0.2 * lam)
            n_w = max(3, int(round(span / (spacing_lam * lam))) + 1)
            zs_b = z_min - 0.15 * lam
            zs_t = z_max + 0.15 * lam
            w_seg = _safe_wire_seg(
                zs_t - zs_b, radius_mm, lam, max(3, int(round((zs_t - zs_b) / (0.14 * lam))))
            )
            for i in range(n_w):
                y_w = y_min + span * i / (n_w - 1) if n_w > 1 else 0.5 * (y_min + y_max)
                _add_dipole_z(x_pos, y_w, 0.5 * (zs_b + zs_t), zs_t - zs_b, w_seg)

    def _add_screen_xy(
        z_pos: float,
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float,
        *,
        spacing_lam: float = 0.35,
    ) -> None:
        span = max(x_max - x_min, 0.2 * lam)
        n_w = max(3, int(round(span / (spacing_lam * lam))) + 1)
        ys_l = y_min - 0.15 * lam
        ys_r = y_max + 0.15 * lam
        w_seg = _safe_wire_seg(
            ys_r - ys_l, radius_mm, lam, max(3, int(round((ys_r - ys_l) / (0.14 * lam))))
        )
        for i in range(n_w):
            x_w = x_min + span * i / (n_w - 1) if n_w > 1 else 0.5 * (x_min + x_max)
            _add_dipole_y(x_w, 0.5 * (ys_l + ys_r), z_pos, ys_r - ys_l, w_seg)

    az_rad = math.radians(float(steer_az_deg))
    el_rad = math.radians(float(steer_el_deg))
    u_x = math.cos(el_rad) * math.cos(az_rad)
    u_y = math.cos(el_rad) * math.sin(az_rad)
    u_z = math.sin(el_rad)

    if arch in ("linear", "dbf_dual", "adaptive_null", "butler", "sparse"):
        if arch == "butler":
            nx_use = 4
            ys = [(i - 1.5) * dx_lambda * lam for i in range(nx_use)]
        elif arch == "sparse":
            nx_use = nx_i
            if nx_use == 8:
                pos_lam = [-3.25, -2.55, -1.65, -0.55, 0.35, 1.45, 2.30, 3.25]
            else:
                half_ap = 0.45 * max(nx_use - 1, 1)
                pos_lam = []
                for i in range(nx_use):
                    u = 2.0 * i / max(nx_use - 1, 1) - 1.0
                    # Aperiodic S-curve spacing spanning [-half_ap, +half_ap]
                    jitter = 0.18 * math.sin(2.3 * (i + 0.5)) if 0 < i < nx_use - 1 else 0.0
                    pos_lam.append(half_ap * u + jitter)
            ys = [p * lam for p in pos_lam]
        else:
            nx_use = nx_i
            ys = [(i - 0.5 * (nx_use - 1)) * dx_lambda * lam for i in range(nx_use)]

        if arch == "linear":
            t_w = _array_taper_weights(nx_use, tap)
            weights = [
                complex(t_w[i] * math.cos(-k * ys[i] * u_y),
                        t_w[i] * math.sin(-k * ys[i] * u_y))
                for i in range(nx_use)
            ]
        elif arch == "dbf_dual":
            phi0 = math.radians(
                abs(float(steer_az_deg)) if abs(float(steer_az_deg)) > 1e-6 else 25.0
            )
            s0 = math.sin(phi0)
            weights = [
                complex(math.cos(-k * y * s0), math.sin(-k * y * s0))
                + complex(math.cos(+k * y * s0), math.sin(+k * y * s0))
                for y in ys
            ]
        elif arch == "adaptive_null":
            n_az = 35.0 if null_az_deg is None else float(null_az_deg)
            s_s = math.sin(az_rad)
            s_i = math.sin(math.radians(n_az))
            a_s = np.array([np.exp(-1j * k * y * s_s) for y in ys], dtype=complex)
            a_i = np.array([np.exp(-1j * k * y * s_i) for y in ys], dtype=complex)
            denom = np.vdot(a_i, a_i)
            w_vec = a_s - (np.vdot(a_i, a_s) / denom) * a_i if abs(denom) > 1e-12 else a_s
            weights = [complex(v) for v in w_vec]
        elif arch == "butler":
            az_s = float(steer_az_deg)
            if az_s < -25.0:
                dphi = 135.0
            elif az_s < 0.0:
                dphi = 45.0
            elif az_s <= 25.0:
                dphi = -45.0
            else:
                dphi = -135.0
            weights = [
                complex(math.cos(math.radians(i * dphi)), math.sin(math.radians(i * dphi)))
                for i in range(nx_use)
            ]
        else:  # sparse
            t_w = _array_taper_weights(nx_use, tap)
            weights = [
                complex(t_w[i] * math.cos(-k * ys[i] * u_y),
                        t_w[i] * math.sin(-k * ys[i] * u_y))
                for i in range(nx_use)
            ]

        wmax = max((abs(w) for w in weights), default=1.0) or 1.0
        for i, y in enumerate(ys):
            w_id = _add_dipole_z(0.0, y, 0.0, el_len, el_seg)
            wn = weights[i] / wmax
            _add_source(w_id, abs(wn), math.degrees(math.atan2(wn.imag, wn.real)))

        if reflector:
            y_lo, y_hi = min(ys) - 0.35 * lam, max(ys) + 0.35 * lam
            _add_screen_yz(-0.25 * lam, y_lo, y_hi, -half_el - 0.1 * lam, half_el + 0.1 * lam)

    elif arch in ("planar", "hybrid"):
        nx_use = max(nx_i, 1)
        ny_use = max(ny_i, 1)
        tx = _array_taper_weights(nx_use, tap)
        ty = _array_taper_weights(ny_use, "cosine" if arch == "hybrid" else tap)
        if pl == "XY":
            xs = [(i - 0.5 * (nx_use - 1)) * dx_lambda * lam for i in range(nx_use)]
            ys = [(j - 0.5 * (ny_use - 1)) * dy_lambda * lam for j in range(ny_use)]
            z_el = 0.25 * lam
            for i, x in enumerate(xs):
                for j, y in enumerate(ys):
                    w_id = _add_dipole_y(x, y, z_el, el_len, el_seg)
                    amp = tx[i] * ty[j]
                    ph_deg = -math.degrees(k * (x * u_x + y * u_y))
                    _add_source(w_id, amp, ph_deg)
            if reflector:
                _add_screen_xy(
                    0.0,
                    min(xs) - 0.35 * lam,
                    max(xs) + 0.35 * lam,
                    min(ys) - half_el,
                    max(ys) + half_el,
                    spacing_lam=0.35,
                )
        else:
            ys = [(i - 0.5 * (nx_use - 1)) * dx_lambda * lam for i in range(nx_use)]
            zs = [(j - 0.5 * (ny_use - 1)) * dy_lambda * lam for j in range(ny_use)]
            for i, y in enumerate(ys):
                for j, z in enumerate(zs):
                    w_id = _add_dipole_z(0.0, y, z, el_len, el_seg)
                    amp = tx[i] * ty[j]
                    ph_deg = -math.degrees(k * (y * u_y + z * u_z))
                    _add_source(w_id, amp, ph_deg)
            if reflector:
                _add_screen_yz(
                    -0.25 * lam,
                    min(ys) - 0.35 * lam,
                    max(ys) + 0.35 * lam,
                    min(zs) - half_el,
                    max(zs) + half_el,
                    spacing_lam=0.35,
                )

    elif arch == "conformal_ring":
        n_el = max(nx_i, 4)
        r_ring = dx_lambda * lam
        for i in range(n_el):
            ang = 2.0 * math.pi * i / n_el
            xc = r_ring * math.cos(ang)
            yc = r_ring * math.sin(ang)
            w_id = _add_dipole_z(xc, yc, 0.0, el_len, el_seg)
            ph_deg = -math.degrees(k * (xc * u_x + yc * u_y))
            _add_source(w_id, 1.0, ph_deg)

    elif arch == "curtain":
        nx_use = max(nx_i, 1)
        ny_use = max(ny_i, 1)
        dx_use = max(dx_lambda, el_lam + 0.04)
        ys = [(i - 0.5 * (nx_use - 1)) * dx_use * lam for i in range(nx_use)]
        zs = [(j - 0.5 * (ny_use - 1)) * dy_lambda * lam for j in range(ny_use)]
        tx = _array_taper_weights(nx_use, tap)
        ty = _array_taper_weights(ny_use, tap)
        for i, y in enumerate(ys):
            for j, z in enumerate(zs):
                w_id = _add_dipole_y(0.0, y, z, el_len, el_seg)
                ph_deg = -math.degrees(k * (y * u_y + z * u_z))
                _add_source(w_id, tx[i] * ty[j], ph_deg)
        if reflector:
            _add_screen_yz(
                -0.25 * lam,
                min(ys) - half_el,
                max(ys) + half_el,
                min(zs) - 0.35 * lam,
                max(zs) + 0.35 * lam,
                horiz=True,
                spacing_lam=0.22,
            )

    elif arch == "endfire":
        n_el = max(nx_i, 2)
        xs = [(i - 0.5 * (n_el - 1)) * dx_lambda * lam for i in range(n_el)]
        t_w = _array_taper_weights(n_el, tap)
        # Hansen-Woodyard end-fire phase progression firing along +X
        step_rad = k * dx_lambda * lam + math.pi / n_el
        for i, x in enumerate(xs):
            w_id = _add_dipole_z(x, 0.0, 0.0, el_len, el_seg)
            _add_source(w_id, t_w[i], -math.degrees(i * step_rad))

    elif arch == "tcda":
        n_el = max(nx_i, 2)
        # Tight tip-to-tip capacitive coupling along Y without touching
        pitch_lam = max(dx_lambda, el_lam + 0.02)
        ys = [(i - 0.5 * (n_el - 1)) * pitch_lam * lam for i in range(n_el)]
        t_w = _array_taper_weights(n_el, tap)
        for i, y in enumerate(ys):
            w_id = _add_dipole_y(0.0, y, 0.0, el_len, el_seg)
            ph_deg = -math.degrees(k * y * u_y)
            _add_source(w_id, t_w[i], ph_deg)
        if reflector:
            _add_screen_yz(
                -0.25 * lam,
                min(ys) - half_el - 0.1 * lam,
                max(ys) + half_el + 0.1 * lam,
                -0.35 * lam,
                0.35 * lam,
                horiz=True,
                spacing_lam=0.25,
            )

    elif arch == "phased_yagi":
        n_bays = max(ny_i, 2)
        ys = [(m - 0.5 * (n_bays - 1)) * dy_lambda * lam for m in range(n_bays)]
        yagi_spec = (
            (-0.20 * lam, 0.495 * lam),
            (0.0, 0.465 * lam),
            (0.16 * lam, 0.440 * lam),
            (0.38 * lam, 0.425 * lam),
        )
        t_w = _array_taper_weights(n_bays, tap)
        for m, y in enumerate(ys):
            ph_deg = -math.degrees(k * y * u_y)
            for idx, (x_off, l_m) in enumerate(yagi_spec):
                s_use = _safe_wire_seg(l_m, radius_mm, lam, el_seg, force_odd=True)
                w_id = _add_dipole_z(x_off, y, 0.0, l_m, s_use)
                if idx == 1:
                    _add_source(w_id, t_w[m], ph_deg)

    elif arch == "cross_yagi":
        yagi_spec = (
            (-0.20 * lam, 0.495 * lam),
            (0.0, 0.465 * lam),
            (0.18 * lam, 0.435 * lam),
        )
        # Horizontal Yagi (elements parallel to Y)
        for idx, (x_off, l_m) in enumerate(yagi_spec):
            s_use = _safe_wire_seg(l_m, radius_mm, lam, el_seg, force_odd=True)
            w_id = _add_dipole_y(x_off, 0.0, 0.0, l_m, s_use)
            if idx == 1:
                _add_source(w_id, 1.0, 0.0)
        # Vertical Yagi (elements parallel to Z, offset +0.025λ in X to avoid touch)
        x_shift = 0.025 * lam
        for idx, (x_off, l_m) in enumerate(yagi_spec):
            s_use = _safe_wire_seg(l_m, radius_mm, lam, el_seg, force_odd=True)
            w_id = _add_dipole_z(x_off + x_shift, 0.0, 0.0, l_m, s_use)
            if idx == 1:
                # Quadrature phase shift for IEEE RHCP (e^{+jωt}) along +X
                _add_source(w_id, 1.0, -90.0)

    elif arch == "phased_verticals":
        # Two quarter-wave vertical monopoles spaced dx_lambda along X over PEC/real
        # ground with Christman mutual-coupling voltage compensation for cardioid I=[−j, +1]
        d_m = dx_lambda * lam
        z0 = max(0.05, 0.005 * lam) if eff_gnd_mode == "real" else 0.0
        pulse_id = "B0" if eff_gnd_mode == "perfect" else "B1"
        c_az, s_az = math.cos(az_rad), math.sin(az_rad)
        # Wire 1 = front (+d/2, leads current by -90° -> positive ~52 Ω active Z)
        # Wire 2 = rear (-d/2, Christman compensated voltage for deep cardioid null)
        v_specs = (
            (+0.5 * d_m, 0.0, 1.0, 0.0),
            (-0.5 * d_m, 0.0, 0.4249, 29.91),
        )
        m_seg = _safe_wire_seg(el_len, radius_mm, lam, max(int(seg), 7))
        for x0, y0, v_amp, v_ph in v_specs:
            xr = x0 * c_az - y0 * s_az
            yr = x0 * s_az + y0 * c_az
            wires.append(
                _wire(wid, (xr, yr, z0), (xr, yr, z0 + el_len), radius_mm, m_seg)
            )
            sources.append({
                "wire": wid,
                "pulse": pulse_id,
                "voltage_v": round(float(v_amp), 6),
                "phase_deg": round(_wrap_deg(v_ph), 4),
            })
            wid += 1

    elif arch == "four_square":
        # Classic ON4UN / Comtek 4-Square: 4 quarter-wave verticals at corners of a
        # dx_lambda × dx_lambda square rotated 45° to fire along +X (or steer_az_deg).
        # Voltage weights solve Z·I for textbook hybrid currents I=[−1, −j, −j, +1]
        # (Front=−180°, Sides=−90°, Rear=0°), yielding F/B > 30 dB and negative Re(Z_act)
        # on the rear port (Port 4) in Multi-Port / MIMO analysis.
        r_diag = (dx_lambda * lam) / math.sqrt(2.0)
        z0 = max(0.05, 0.005 * lam) if eff_gnd_mode == "real" else 0.0
        pulse_id = "B0" if eff_gnd_mode == "perfect" else "B1"
        c_az, s_az = math.cos(az_rad), math.sin(az_rad)
        v_specs = (
            (+r_diag, 0.0, 1.0, 0.0),         # Port 1: Front (+X)
            (0.0, +r_diag, 0.4785, 26.62),    # Port 2: Left side (+Y)
            (0.0, -r_diag, 0.4785, 26.62),    # Port 3: Right side (−Y)
            (-r_diag, 0.0, 0.1004, 34.35),    # Port 4: Rear (−X, dump-load port)
        )
        m_seg = _safe_wire_seg(el_len, radius_mm, lam, max(int(seg), 7))
        for x0, y0, v_amp, v_ph in v_specs:
            xr = x0 * c_az - y0 * s_az
            yr = x0 * s_az + y0 * c_az
            wires.append(
                _wire(wid, (xr, yr, z0), (xr, yr, z0 + el_len), radius_mm, m_seg)
            )
            sources.append({
                "wire": wid,
                "pulse": pulse_id,
                "voltage_v": round(float(v_amp), 6),
                "phase_deg": round(_wrap_deg(v_ph), 4),
            })
            wid += 1

    elif arch == "collinear":
        # Vertically stacked co-phased half-wave dipoles along Z with center spacing
        # dy_lambda (default >= el_lam + 0.05 so adjacent tips stay clear).
        n_bays = max(ny_i, 2)
        pitch_lam = max(dy_lambda, el_lam + 0.05)
        zs = [(m - 0.5 * (n_bays - 1)) * pitch_lam * lam for m in range(n_bays)]
        t_w = _array_taper_weights(n_bays, tap)
        for m, zc in enumerate(zs):
            w_id = _add_dipole_z(0.0, 0.0, zc, el_len, el_seg)
            ph_deg = -math.degrees(k * zc * u_z)
            _add_source(w_id, t_w[m], ph_deg)

    if eff_gnd_mode == "perfect":
        gnd_dict = {
            "mode": "perfect",
            "layers": [],
            "add_height_m": 0.0,
            "virtual_ground": False,
        }
    elif eff_gnd_mode == "real":
        gnd_dict = {
            "mode": "real",
            "layers": [{"eps": 13.0, "sigma_ms_per_m": 5.0}],
            "add_height_m": 0.0,
            "virtual_ground": False,
        }
    else:
        gnd_dict = _free_ground()

    doc = _template(
        f"phased-{arch}",
        freq_hz,
        zref_ohm,
        gnd_dict,
        wires,
        sources,
        loads=loads,
    )
    return _with_parametric(
        doc,
        "phased_array",
        freq_hz,
        dict(
            architecture=arch,
            nx=nx_i,
            ny=ny_i,
            dx_lambda=dx_lambda,
            dy_lambda=dy_lambda,
            steer_az_deg=float(steer_az_deg),
            steer_el_deg=float(steer_el_deg),
            null_az_deg=null_az_deg,
            taper=tap,
            reflector=bool(reflector),
            plane=pl,
            element_length_lambda=element_length_lambda,
            ground_mode=ground_mode,
            radius_mm=radius_mm,
            seg=int(seg),
            zref_ohm=zref_ohm,
        ),
    )


def build_reflectarray(
    freq_hz: float,
    *,
    nx: int = 5,
    ny: int = 5,
    spacing_lambda: float = 0.5,
    focal_lambda: float = 1.1,
    steer_az_deg: float = 0.0,
    steer_el_deg: float = 0.0,
    radius_mm: float = 0.25,
    seg: int = 3,
    zref_ohm: float = 50.0,
) -> AntennaDocument:
    """Spatially fed planar reflectarray of phase-loaded dipole unit cells."""
    what = "build_reflectarray"
    freq_hz = _pos_finite(what, "freq_hz", freq_hz)
    radius_mm = _pos_finite(what, "radius_mm", radius_mm)
    spacing_lambda = _pos_finite(what, "spacing_lambda", spacing_lambda)
    focal_lambda = _pos_finite(what, "focal_lambda", focal_lambda)
    nx_i = int(nx)
    ny_i = int(ny)
    if nx_i < 2 or nx_i > 12 or ny_i < 2 or ny_i > 12:
        raise ValueError(f"{what}: nx, ny must be in [2, 12], got {nx!r}, {ny!r}")
    for nm, val in (
        ("steer_az_deg", steer_az_deg),
        ("steer_el_deg", steer_el_deg),
    ):
        if not math.isfinite(float(val)):
            raise ValueError(f"{what}: {nm} must be finite, got {val!r}")
    _require_odd_centre(what, seg)

    lam = C_M_PER_S / freq_hz
    k = 2.0 * math.pi / lam
    f_m = focal_lambda * lam
    cell_len = 0.45 * lam
    cell_seg = _safe_wire_seg(cell_len, radius_mm, lam, max(int(seg), 3), force_odd=True)
    if cell_seg < 3 and (cell_len / (8.5 * radius_mm * 1e-3)) >= 3.0:
        cell_seg = 3

    az_r = math.radians(float(steer_az_deg))
    el_r = math.radians(float(steer_el_deg))
    sin_az_cos_el = math.sin(az_r) * math.cos(el_r)
    sin_el = math.sin(el_r)

    ys = [(i - 0.5 * (nx_i - 1)) * spacing_lambda * lam for i in range(nx_i)]
    zs = [(j - 0.5 * (ny_i - 1)) * spacing_lambda * lam for j in range(ny_i)]

    wires: list[dict] = []
    sources: list[dict] = []
    loads: list[dict] = []
    wid = 1

    # Passive phase-compensated dipole unit cells on x = 0 plane
    for y in ys:
        for z in zs:
            h = 0.5 * cell_len
            wires.append(_wire(wid, (0.0, y, z - h), (0.0, y, z + h), radius_mm, cell_seg))
            r_mn = math.sqrt(f_m * f_m + y * y + z * z)
            dphi = k * (r_mn - f_m) - k * (y * sin_az_cos_el + z * sin_el)
            # Map wrapped phase compensation onto lossless reactive load X_mn
            t_val = math.tan(0.5 * dphi)
            x_ohm = max(-350.0, min(350.0, -80.0 * t_val))
            loads.append({
                "kind": "rjx",
                "wire": wid,
                "pulse": "C0",
                "params": {"r_ohm": 0.0, "x_ohm": round(x_ohm, 3)},
            })
            wid += 1

    # Backing ground wire screen at x = -0.25 λ
    y_lo, y_hi = min(ys) - 0.25 * lam, max(ys) + 0.25 * lam
    z_lo, z_hi = min(zs) - 0.35 * lam, max(zs) + 0.35 * lam
    n_scr = max(nx_i * 2 + 1, 9)
    scr_len = z_hi - z_lo
    scr_seg = _safe_wire_seg(
        scr_len, radius_mm, lam, max(3, int(round(scr_len / (0.16 * lam))))
    )
    for i in range(n_scr):
        yw = y_lo + (y_hi - y_lo) * i / max(n_scr - 1, 1)
        wires.append(
            _wire(wid, (-0.25 * lam, yw, z_lo), (-0.25 * lam, yw, z_hi), radius_mm, scr_seg)
        )
        wid += 1

    # Single focal feed dipole + small rear reflector to illuminate panel
    feed_len = 0.46 * lam
    feed_seg = _safe_wire_seg(feed_len, radius_mm, lam, 5, force_odd=True)
    wires.append(
        _wire(wid, (f_m, 0.0, -0.5 * feed_len), (f_m, 0.0, 0.5 * feed_len), radius_mm, feed_seg)
    )
    sources.append({"wire": wid, "pulse": "C0", "voltage_v": 1.0, "phase_deg": 0.0})
    wid += 1

    fref_len = 0.50 * lam
    fref_seg = _safe_wire_seg(fref_len, radius_mm, lam, 5, force_odd=True)
    wires.append(
        _wire(
            wid,
            (f_m + 0.18 * lam, 0.0, -0.5 * fref_len),
            (f_m + 0.18 * lam, 0.0, 0.5 * fref_len),
            radius_mm,
            fref_seg,
        )
    )

    doc = _template(
        "reflectarray",
        freq_hz,
        zref_ohm,
        _free_ground(),
        wires,
        sources,
        loads=loads,
    )
    return _with_parametric(
        doc,
        "reflectarray",
        freq_hz,
        dict(
            nx=nx_i,
            ny=ny_i,
            spacing_lambda=spacing_lambda,
            focal_lambda=focal_lambda,
            steer_az_deg=float(steer_az_deg),
            steer_el_deg=float(steer_el_deg),
            radius_mm=radius_mm,
            seg=int(seg),
            zref_ohm=zref_ohm,
        ),
    )
