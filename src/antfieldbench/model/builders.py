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
"""
from __future__ import annotations

from typing import Any

from .document import AntennaDocument

C_M_PER_S = 299_792_458.0  # frozen in NUMERICAL_CONVENTIONS §1
#: solver-measured thin-wire resonance (M8b anchor), fraction of λ
RESONANT_HALF_WAVE = 0.4745

__all__ = ["build_dipole", "build_loop", "build_vertical", "build_yagi"]


def _template(name: str, freq_hz: float, zref_ohm: float,
              ground: dict[str, Any], wires: list[dict],
              sources: list[dict]) -> AntennaDocument:
    dd = {
        "schema": "antfieldbench/project@0.1",
        "meta": {"name": f"builder-{name}", "unit_mode": "m",
                 "freq_hz": float(freq_hz), "created": "",
                 "antfieldbench_version": ""},
        "ground": ground,
        "setup": {"zref_ohm": float(zref_ohm),
                  "fb_rear_sector_deg": 120.0,
                  "seg_defaults": {"mode": "taper"},
                  "ground_impedance_mode": "pec"},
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
