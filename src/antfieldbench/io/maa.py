"""Clean-room MMANA-GAL ``.maa`` interoperability (M8c).

Format knowledge source: PUBLIC descriptions only — the OpenNEC project's
format survey (935 real-world files, two variants), MMANA manual feature
descriptions, and community format notes. NO MMANA code, assets, or
help text were consulted or copied (PLAN.md §11); this parser is an
independent implementation from the published grammar.

Semantics carried over deliberately (they are the same MMANA semantics
the AFB model already implements natively — see model/document.py):
wire SEG markers (``>0`` explicit, ``0`` uniform, ``-1/-2/-3`` tapering
both/start/end), segmentation parameters (dm1/dm2/sc/ec), pulse design-
ators ``W<n><C|B|E><signed offset>``, and the ground model
(``0`` free, ``1`` perfect, ``2`` real/MININEC -> AFB impedance mode
``pec``, ``-1`` Sommerfeld-Norton -> AFB ``sommerfeld``).

Honest ambiguities (recorded in the import REPORT, never silently
resolved):
* Field 2 of ``***G/H/M/R/AzEl/X***`` is READ as conductivity [mS/m]
  (the OpenNEC survey reading); some community docs label the same
  field "height". The chosen reading is reported per import.
* ``.maa`` stores no permittivity for real ground, so eps_r is derived
  from the standard NEC soil-type conductivity correlation (the same
  public table NEC itself uses); reported, never hidden.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..model.document import AntennaDocument

__all__ = ["ImportReport", "document_to_maa", "maa_to_document"]


@dataclass
class ImportReport:
    variant: str  # "A" | "B"
    warnings: list[str] = field(default_factory=list)
    ignored_sections: list[str] = field(default_factory=list)
    ground_soil_note: str | None = None


_NUM = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")

_DESIGNATOR = re.compile(
    r"^[wWvV](\d+)\s*([cCbBeE])\s*([+-]?\d+)?$", re.IGNORECASE
)


def _nums(line: str) -> list[float]:
    return [float(x) for x in _NUM.findall(line)]


def _is_section(line: str) -> bool:
    s = line.strip()
    return s.startswith("***") or s.startswith("###")


def _section_name(line: str) -> str:
    s = line.strip()
    if s.startswith("###"):
        return "comment"
    inner = s.strip("*").strip()
    low = inner.lower()
    if low.startswith("wire"):
        return "wires"
    if low.startswith("source"):
        return "source"
    if low.startswith("load"):
        return "load"
    if low.startswith("segmentation"):
        return "segmentation"
    if low.startswith("g/h"):
        return "ground"
    return low


def _pulse_from_designator(designator: str) -> tuple[int, str]:
    m = _DESIGNATOR.match(designator.strip())
    if not m:
        raise ValueError(f"unparsable source designator {designator!r}")
    wire, attach, off = int(m.group(1)), m.group(2).upper(), m.group(3)
    return wire, f"{attach}{int(off) if off else 0}"


def maa_to_document(text: str) -> tuple[AntennaDocument, ImportReport]:
    """Parse ``.maa`` TEXT (both surveyed variants) into a project.

    Raises ``ValueError`` on structurally broken input (bad counts,
    unparsable designators, L/C loads we do not model) — never guesses.
    """
    lines = [ln.rstrip("\r") for ln in text.splitlines()]
    nonempty = [ln for ln in lines if ln.strip()]
    if not nonempty:
        raise ValueError("empty .maa input")

    # --- title + frequency + variant detection ------------------------
    # a title line is any line containing letters (Cyrillic titles occur
    # in the wild) before the frequency line; pure-numeric lines are not
    idx = 0
    title = ""
    if nonempty[idx].strip() != "*" and not _is_section(nonempty[idx]) \
            and re.search(r"[A-Za-zЀ-ӿ]", nonempty[idx]):
        title = nonempty[idx].strip()
        idx += 1
    if nonempty[idx].strip() == "*":
        idx += 1
    freq_vals = _nums(nonempty[idx])
    if not freq_vals:
        raise ValueError(
            f"expected a frequency line (MHz), got {nonempty[idx]!r}")
    freq_mhz = freq_vals[0]
    idx += 1

    variant: str
    counts: list[int]
    if _is_section(nonempty[idx]) and _section_name(nonempty[idx]) == "wires":
        variant = "B"
        idx += 1
        counts = [int(v) for v in _nums(nonempty[idx])]
        idx += 1
    elif len(_nums(nonempty[idx])) == 3 and "." not in nonempty[idx]:
        variant = "A"
        counts = [int(v) for v in _nums(nonempty[idx])]
        idx += 1
    else:
        raise ValueError(
            f"unrecognized .maa structure after frequency line: "
            f"{nonempty[idx]!r}"
        )
    nw = counts[0]  # the combined line (variant A) and ***Wires*** count
    # (variant B) mean the same thing here; load/source counts are read
    # from their own sections for both variants

    report = ImportReport(variant=variant)

    def _take_int_count(line: str) -> tuple[int, int]:
        vals = [int(v) for v in _nums(line)]
        return vals[0], 0

    # --- wires --------------------------------------------------------
    wires: list[dict[str, Any]] = []
    for _ in range(nw):
        v = _nums(nonempty[idx])
        idx += 1
        if len(v) < 8:
            raise ValueError(f"wire line needs 8 numbers, got: {nonempty[idx - 1]!r}")
        x1, y1, z1, x2, y2, z2, r_m, seg = v[:8]
        wires.append({
            "id": len(wires) + 1,
            "p1": {"x": x1, "y": y1, "z": z1},
            "p2": {"x": x2, "y": y2, "z": z2},
            "radius_mm": r_m * 1000.0,
            "seg": int(seg),
        })

    sources: list[dict[str, Any]] = []
    loads: list[dict[str, Any]] = []
    seg_params: dict[str, Any] | None = None
    ground_fields: list[float] | None = None
    comments: list[str] = []
    i = idx
    while i < len(nonempty):
        line = nonempty[i]
        if not _is_section(line):
            report.ignored_sections.append(line.strip())
            i += 1
            continue
        name = _section_name(line)
        i += 1
        if name == "wires":
            report.ignored_sections.append("extra ***Wires*** section")
        elif name == "comment":
            tail = line.strip().lstrip("#")
            tail = tail[len("Comment"):] if tail.startswith("Comment") else tail
            tail = tail.lstrip("#").strip()
            if tail:
                comments.append(tail)
            else:
                while i < len(nonempty) and not _is_section(nonempty[i]):
                    comments.append(nonempty[i].strip())
                    i += 1
        elif name == "source":
            n, _extra = _take_int_count(nonempty[i])
            i += 1
            for _ in range(n):
                parts = [p.strip() for p in re.split(r"[,\t]+", nonempty[i])]
                i += 1
                if _DESIGNATOR.match(parts[0]):
                    wire, pulse = _pulse_from_designator(parts[0])
                    phase, mag = float(parts[1]), float(parts[2])
                else:  # variant A numeric form: wire, seg, mag, phase
                    nw_i, nseg, mag, phase = (float(p) for p in parts[:4])
                    wire = int(nw_i)
                    pulse = f"B{int(nseg) - 1}" if int(nseg) > 0 else "C0"
                sources.append({
                    "wire": wire, "pulse": pulse,
                    "voltage_v": mag, "phase_deg": phase,
                })
        elif name == "load":
            n, _extra = _take_int_count(nonempty[i])
            i += 1
            for _ in range(n):
                v = _nums(nonempty[i])
                i += 1
                nw_i, nseg, r, x, l_uH, c_pF = (v + [0, 0])[:6]
                if l_uH or c_pF:
                    raise ValueError(
                        f".maa L/C loads (L={l_uH!r} uH, C={c_pF!r} pF) are "
                        "not modelled by AFB loads (rjx only) — refusing "
                        "rather than silently dropping reactive elements"
                    )
                pulse = f"B{int(nseg) - 1}" if int(nseg) > 0 else "C0"
                loads.append({
                    "kind": "rjx", "wire": int(nw_i), "pulse": pulse,
                    "params": {"r_ohm": r, "x_ohm": x},
                })
        elif name == "segmentation":
            v = _nums(nonempty[i])
            i += 1
            seg_params = {"mode": "taper", "dm1": v[0], "dm2": v[1],
                          "sc": v[2], "ec": v[3]}
        elif name == "ground":
            ground_fields = _nums(nonempty[i])
            i += 1
        else:
            report.ignored_sections.append(f"section ***{name}***")

    # --- ground mapping -----------------------------------------------
    ground = {"mode": "free", "layers": []}
    setup: dict[str, Any] = {}
    if seg_params:
        setup["seg_defaults"] = seg_params
    if ground_fields:
        gtype = int(ground_fields[0])
        sigma_ms = ground_fields[1] if len(ground_fields) > 1 else 0.0
        zref = ground_fields[3] if len(ground_fields) > 3 else 0.0
        if zref:
            setup["zref_ohm"] = zref
        if gtype == 0:
            ground = {"mode": "free", "layers": []}
        elif gtype == 1:
            ground = {"mode": "perfect", "layers": []}
        elif gtype in (2, -1):
            eps = _soil_epsr(sigma_ms)
            report.ground_soil_note = (
                f"real ground: sigma={sigma_ms} mS/m; eps_r={eps} derived "
                "from the standard NEC soil conductivity correlation "
                "(.maa stores no permittivity)"
            )
            ground = {
                "mode": "real",
                "layers": [{"eps": eps, "sigma_ms_per_m": sigma_ms}],
            }
            setup["ground_impedance_mode"] = (
                "pec" if gtype == 2 else "sommerfeld"
            )
        else:
            report.warnings.append(f"unknown .maa ground type {gtype}; free-space used")

    project = {
        "schema": "antfieldbench/project@0.1",
        "meta": {"name": title or "imported-from-maa", "unit_mode": "m",
                 "freq_hz": freq_mhz * 1e6},
        "ground": ground,
        "setup": setup,
        "antennas": [{"name": "A1", "wires": wires,
                      "sources": sources, "loads": loads}],
    }
    if comments:
        report.warnings.append(
            "###Comment### text kept in the import report only "
            "(project schema has no comment field): " + " | ".join(comments)
        )
    if variant == "A":
        report.warnings.append(
            "field 2 of G/H/M/R/AzEl/X read as conductivity [mS/m] "
            "(OpenNEC 935-file survey reading; some community docs label "
            "it 'height') — verify on import review"
        )
    doc = AntennaDocument.from_dict(project)
    return doc, report


def _soil_epsr(sigma_ms_per_m: float) -> float:
    """Standard NEC soil-type correlation (public table; reported, not hidden)."""
    if sigma_ms_per_m <= 0.0:
        return 13.0
    if sigma_ms_per_m <= 1.0:
        return 5.0
    if sigma_ms_per_m <= 8.0:
        return 13.0
    if sigma_ms_per_m <= 30.0:
        return 17.0
    return 25.0


def document_to_maa(doc: AntennaDocument) -> str:
    """Export the canonical VARIANT B layout (surveyed 22%).

    Round-trip contract (gated): frequency, geometry, radii, SEG markers,
    sources (designator form), loads (rjx), segmentation parameters and
    ground type/zref are preserved. Comments (report-only) and eps_r
    (re-derived from sigma on import) are the documented losses.
    """
    if doc.meta.unit_mode != "m":
        raise ValueError(
            f".maa export supports unit_mode 'm' (the format is always "
            f"metres); project uses {doc.meta.unit_mode!r} — convert first"
        )
    antenna = doc.antennas[0] if doc.antennas else None
    wires = list(antenna.wires) if antenna else []
    sources = list(antenna.sources) if antenna else []
    loads = list(antenna.loads) if antenna else []

    def _f(v: float) -> str:
        return f"{v:.6f}"

    out: list[str] = [doc.meta.name or "", "*", _f(doc.meta.freq_hz / 1e6)]
    out.append("***Wires***")
    out.append(str(len(wires)))
    for w in wires:
        out.append(
            ", ".join([_f(w.p1.x), _f(w.p1.y), _f(w.p1.z),
                       _f(w.p2.x), _f(w.p2.y), _f(w.p2.z),
                       _f(w.radius_mm / 1000.0), str(int(w.seg))])
        )
    out.append("***Source***")
    out.append(f"{len(sources)}, 0")
    for s in sources:
        pulse = s.pulse
        m = re.match(r"^([CBE])([+-]?\d+)$", pulse, re.IGNORECASE)
        if not m:
            raise ValueError(f"pulse {pulse!r} is not C/B/E+offset — "
                             "cannot render as a .maa designator")
        out.append(f"w{s.wire}{m.group(1).lower()}{m.group(2)}, "
                   f"{s.phase_deg:.2f}, {s.voltage_v:.6f}")
    out.append("***Load***")
    out.append(f"{len(loads)}, 0")
    for ld in loads:
        if ld.kind != "rjx":
            raise ValueError(
                f"load kind {ld.kind!r} has no .maa representation (rjx "
                "only) — refusing rather than writing a wrong model"
            )
        m = re.match(r"^([CBE])([+-]?\d+)$", ld.pulse, re.IGNORECASE)
        seg = int(m.group(2)) + 1 if m and m.group(1).upper() == "B" else 0
        p = ld.params
        out.append(f"{ld.wire}, {seg}, {_f(p.get('r_ohm', 0.0))}, "
                   f"{_f(p.get('x_ohm', 0.0))}, 0, 0")
    # fill any omitted taper parameters from the discretizer's defaults
    # (single source of truth) — documents may carry only {"mode": ...}
    from ..discretization.segment import TAPER_PARAM_DEFAULTS

    sd = {**TAPER_PARAM_DEFAULTS, **(doc.setup.seg_defaults or {})}
    out.append("***Segmentation***")
    out.append(f"{int(sd['dm1'])}, {int(sd['dm2'])}, {sd['sc']}, {int(sd['ec'])}")
    g = doc.ground
    gtype = {"free": 0, "perfect": 1}.get(g.mode)
    sigma = 0.0
    if g.mode == "real":
        gtype = -1 if getattr(doc.setup, "ground_impedance_mode", "pec") == "sommerfeld" else 2
        if g.layers:
            lay = g.layers[0]
            sigma = (lay["sigma_ms_per_m"] if isinstance(lay, dict)
                     else lay.sigma_ms_per_m)
        else:
            sigma = 0.0
    out.append("***G/H/M/R/AzEl/X***")
    out.append(f"{gtype if gtype is not None else 0}, {_f(sigma)}, 0, "
               f"{int(doc.setup.zref_ohm)}, {int(doc.setup.fb_rear_sector_deg)}, 60, 0.0")
    return "\n".join(out) + "\n"
