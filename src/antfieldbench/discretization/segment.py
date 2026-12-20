"""Uniform segmentation + frozen validity guards (M1 core, M2b offsets/loads).

Port of the frozen prototype's discretization (AFB-EFIE-PULSE-1.0) with the
M1 guard set from docs/NUMERICAL_CONVENTIONS.md §7 and the M2b extensions:

- ``Wire.seg > 0``: explicit uniform segment count (the only implemented mode);
- ``seg == -1`` / ``seg_expr``: MMANA taper — honest refusal (M2c);
- radius ``0`` (insulated) / negative (taper marker): honest refusal (M2c);
- pulse codes ``C/B/E`` + **signed** offset (M2b, MMANA semantics — §5):
  base B = first segment, C = centre (odd per-wire N required), E = last;
  positive offset steps toward the wire end (p2), negative toward the
  beginning (p1); offsets resolving outside ``[0, N-1]`` are refused
  (MMANA clamps — documented deviation, honest-refusal principle);
- lumped loads (M2b): resolved to pulse segments like sources; impedance
  models in :mod:`antfieldbench.formulation.loads`, diagonal insertion in the
  solver backend (§6);
- hard guard: segment length / radius >= 8 (thin-wire kernel validity,
  NEC2 guideline); warnings: Δ < λ/1000 (fine) and Δ > λ/4 (coarse);
- ``perfect`` ground: no wire point below z = 0.

Unit handling (docs/NUMERICAL_CONVENTIONS.md §2): in ``"m"`` mode coordinates
are metres and ``radius_mm`` is millimetres (×1e-3); in ``"lambda"`` mode
every length — coordinates AND radius — is multiplied by λ₀(f) exactly once,
here, and units are never mixed afterwards.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from ..constants import lambda0
from ..model.document import AntennaDocument, Wire
from ..model.errors import ModelGuardError

#: thin-wire kernel validity: segment length / radius (NEC2 guideline, §7)
MIN_DELTA_OVER_A = 8.0
#: fine-segmentation warning threshold (warning only — v0 "reject" refuted, §11 #9)
FINE_SEGMENT_LAMBDA = 1.0e-3
#: coarse-segmentation warning threshold
COARSE_SEGMENT_LAMBDA = 0.25

_PULSE_RE = re.compile(r"^([CBE])(-?\d+)$")


@dataclass(frozen=True)
class WireSegments:
    """One wire's uniform discretization (project-SI metres)."""

    antenna: int  # index into document.antennas
    wire_id: int  # the wire's schema id (unique within its antenna)
    los: np.ndarray  # (n, 3) start points, p1 -> p2 order
    his: np.ndarray  # (n, 3) end points
    mids: np.ndarray  # (n, 3) midpoints
    tangent: np.ndarray  # (3,) unit vector p1 -> p2
    radius: float  # metres (> 0)
    length: float  # total wire length [m]
    seg_count: int

    @property
    def seg_length(self) -> float:
        return self.length / self.seg_count


@dataclass(frozen=True)
class ResolvedFeed:
    """A delta-gap source resolved to a global segment index."""

    source_index: int  # index within its antenna's sources
    antenna: int
    wire_id: int
    segment: int  # global flat segment index
    voltage: complex  # V * exp(j*phi), peak phasor [V]


@dataclass(frozen=True)
class ResolvedLoad:
    """A lumped load resolved to a global segment index (M2b).

    ``impedance`` is the load's complex impedance [ohm] evaluated at the
    solve frequency by :func:`antfieldbench.formulation.loads.load_impedance`.
    The solver adds it to the diagonal ``Z[segment, segment]`` (§6); several
    loads on one segment sum, and a load on a feed segment becomes part of
    the driven impedance (NEC2 GL+EX same-segment semantics).
    """

    load_index: int  # index within its antenna's loads
    antenna: int
    wire_id: int
    segment: int  # global flat segment index
    kind: str
    impedance: complex


@dataclass
class DiscretizedModel:
    """Flat segment arrays + feed resolution + guard warnings (M1, SI metres)."""

    freq_hz: float
    wavelength: float
    k: float  # free-space wavenumber [rad/m]
    omega: float  # 2*pi*f [rad/s]
    ground_mode: str
    wires: list[WireSegments]
    # flat global arrays (solve order = antenna order, then wire order)
    los: np.ndarray  # (N, 3)
    his: np.ndarray  # (N, 3)
    mids: np.ndarray  # (N, 3)
    tangents: np.ndarray  # (N, 3)
    radii: np.ndarray  # (N,)
    lengths: np.ndarray  # (N,)
    wire_of: np.ndarray  # (N,) int — global wire slot index
    feeds: list[ResolvedFeed]
    loads: list[ResolvedLoad] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def n_segments(self) -> int:
        return int(self.los.shape[0])


def _unit_scale(doc: AntennaDocument) -> tuple[float, float]:
    """(length scale, radius scale) — metres per project unit.

    ``"m"`` mode: coordinates are metres (x1.0); the ``radius_mm`` field is
    **millimetres** (x1e-3) — the M0 card rationale pins this ("radius 1 mm"
    for ``radius_mm: 1.0``, docs/NUMERICAL_CONVENTIONS.md §2). ``"lambda"``
    mode: every length — coordinates AND radius — is expressed in free-space
    wavelengths (x λ₀), the field name kept for .maa round-trip fidelity.
    """
    if doc.meta.unit_mode == "m":
        return 1.0, 1.0e-3
    lam = lambda0(doc.meta.freq_hz)
    return lam, lam


def _check_ground(doc: AntennaDocument) -> None:
    """M1 ground envelope: free/perfect only; no sub-plane wires for PEC."""
    mode = doc.ground.mode
    if mode == "real":
        raise NotImplementedError(
            "real ground (Sommerfeld half-space) is not implemented yet "
            "(planned: M2 — see PLAN.md §7); use ground.mode 'free' or 'perfect'"
        )
    if doc.ground.add_height_m != 0.0 or doc.ground.virtual_ground:
        raise NotImplementedError(
            "ground.add_height_m / ground.virtual_ground are not applied by the "
            "M1 reference solver (planned: M2 — see PLAN.md §7)"
        )
    if mode == "perfect":
        for antenna in doc.antennas:
            for wire in antenna.wires:
                for point in (wire.p1, wire.p2):
                    if point.z < -1e-12:
                        raise ModelGuardError(
                            f"antenna {antenna.name!r} wire {wire.id}: point z = "
                            f"{point.z} penetrates the PEC ground plane (z < 0) — "
                            "unphysical for 'perfect' ground"
                        )


def _pulse_local(code: str, offset: int, n: int, where: str, what: str) -> int:
    """Resolve a pulse code to a 0-based local segment index (M2b, §5).

    MMANA semantics (frozen M2b): base B = first segment (0), C = centre
    ((N-1)/2, odd N required), E = last (N-1); the **signed** offset steps
    toward the wire end (p2) when positive and toward the beginning (p1)
    when negative. MMANA clamps out-of-range resolutions to [1, N];
    AntFieldBench **refuses** them (honest-refusal principle — a clamped
    feed/load is a silent reinterpretation of user intent; the .maa importer
    lands in M8 and may clamp there with a recorded warning).
    """
    if code == "B":
        base = 0
    elif code == "E":
        base = n - 1
    else:  # "C"
        if n % 2 == 0:
            raise ModelGuardError(
                f"{where} {what}: pulse C{offset} requires an odd per-wire "
                f"segment count (the centre segment must exist unambiguously), "
                f"got N = {n} — MMANA resolves even-N centres with floor((N+1)/2); "
                "use B#/E# explicit offsets or an odd segment count (§5)"
            )
        base = n // 2
    local = base + offset
    if not (0 <= local < n):
        raise ModelGuardError(
            f"{where} {what}: pulse {code}{offset} resolves to segment {local} "
            f"outside the wire (N = {n}, valid 0..{n - 1}) — MMANA would clamp "
            "to the wire end, AntFieldBench refuses out-of-range pulse offsets "
            "(docs/NUMERICAL_CONVENTIONS.md §5)"
        )
    return local


def _resolve_loads(
    doc: AntennaDocument, wires: list[WireSegments], omega: float
) -> list[ResolvedLoad]:
    """Map every load to a global segment + impedance at ``omega`` (M2b, §6)."""
    from ..formulation.loads import load_impedance

    slot_of = {(w.antenna, w.wire_id): i for i, w in enumerate(wires)}
    loads: list[ResolvedLoad] = []
    for ai, antenna in enumerate(doc.antennas):
        for li, load in enumerate(antenna.loads):
            where = f"antenna {antenna.name!r}"
            match = _PULSE_RE.match(load.pulse)
            if match is None:  # schema already rejects; defensive
                raise ModelGuardError(f"{where} load {li}: bad pulse code {load.pulse!r}")
            code, offset_s = match.groups()
            if (ai, load.wire) not in slot_of:  # document validation covers; defensive
                raise ModelGuardError(
                    f"{where} load {li}: wire {load.wire} does not exist"
                )
            slot = slot_of[(ai, load.wire)]
            ws = wires[slot]
            local = _pulse_local(
                code, int(offset_s), ws.seg_count, where, f"load {li}"
            )
            segment = _global_segment(wires, slot) + local
            impedance = load_impedance(load.kind, load.params, omega)
            loads.append(
                ResolvedLoad(
                    load_index=li,
                    antenna=ai,
                    wire_id=load.wire,
                    segment=segment,
                    kind=load.kind,
                    impedance=impedance,
                )
            )
    return loads


def _segment_wire(
    wire: Wire,
    length_scale: float,
    radius_scale: float,
    wavelength: float,
    antenna: int,
    where: str,
) -> WireSegments:
    """Uniform segmentation of one wire with the frozen §7 guards."""
    if wire.seg_expr is not None:
        raise NotImplementedError(
            f"{where} wire {wire.id}: per-wire taper expression (seg_expr) is not "
            "implemented yet (planned: M2 — see PLAN.md §7)"
        )
    if wire.seg == -1:
        raise NotImplementedError(
            f"{where} wire {wire.id}: seg = -1 requests MMANA default tapering "
            "segmentation, not implemented yet (planned: M2 — see PLAN.md §7); "
            "set an explicit positive uniform segment count"
        )
    if wire.seg < 1:
        raise ModelGuardError(
            f"{where} wire {wire.id}: seg = {wire.seg} is malformed "
            "(positive = uniform count, -1 = taper default)"
        )
    if wire.radius_mm == 0.0:
        raise NotImplementedError(
            f"{where} wire {wire.id}: radius_mm = 0 (insulated link) is not "
            "implemented yet (planned: M2 — insulated-wire kernel)"
        )
    if wire.radius_mm < 0.0:
        raise NotImplementedError(
            f"{where} wire {wire.id}: radius_mm = {wire.radius_mm} (taper marker) "
            "is not implemented yet (planned: M2 — taper segmentation)"
        )

    p1 = np.array([wire.p1.x, wire.p1.y, wire.p1.z], float) * length_scale
    p2 = np.array([wire.p2.x, wire.p2.y, wire.p2.z], float) * length_scale
    d = p2 - p1
    length = float(np.linalg.norm(d))
    if length <= 0.0:
        raise ModelGuardError(f"{where} wire {wire.id}: zero-length wire (p1 == p2)")
    t = d / length
    radius = abs(wire.radius_mm) * radius_scale  # M1: sign guard rejects < 0 above

    n = wire.seg
    delta = length / n
    if delta / radius < MIN_DELTA_OVER_A:
        raise ModelGuardError(
            f"{where} wire {wire.id}: segment length / radius = {delta / radius:.3f} "
            f"< {MIN_DELTA_OVER_A:.0f} — outside the thin-wire kernel validity "
            "envelope (NEC2 guideline, docs/NUMERICAL_CONVENTIONS.md §7); "
            f"Δ = {delta:.6g} m, a = {radius:.6g} m"
        )
    ratio = delta / wavelength
    if ratio < FINE_SEGMENT_LAMBDA:
        pass  # warning collected by caller (needs per-wire context)
    los = p1 + np.arange(n)[:, None] * (delta * t)[None, :]
    his = p1 + np.arange(1, n + 1)[:, None] * (delta * t)[None, :]
    mids = 0.5 * (los + his)
    return WireSegments(
        antenna=antenna,
        wire_id=wire.id,
        los=los,
        his=his,
        mids=mids,
        tangent=t,
        radius=radius,
        length=length,
        seg_count=n,
    )


def _wire_warnings(ws: WireSegments, wavelength: float, where: str) -> list[str]:
    ratio = ws.seg_length / wavelength
    out: list[str] = []
    if ratio < FINE_SEGMENT_LAMBDA:
        out.append(
            f"{where} wire {ws.wire_id}: segment length {ws.seg_length:.6g} m = "
            f"λ/{1 / ratio:.0f} < λ/{int(1 / FINE_SEGMENT_LAMBDA)} — fine "
            "segmentation (cost/conditioning caveat, not invalid; §7)"
        )
    if ratio > COARSE_SEGMENT_LAMBDA:
        out.append(
            f"{where} wire {ws.wire_id}: segment length {ws.seg_length:.6g} m = "
            f"{ratio:.3g}λ > λ/4 — coarse segmentation, pulse-class accuracy "
            "degrades (§7)"
        )
    return out


def _resolve_feeds(doc: AntennaDocument, wires: list[WireSegments]) -> list[ResolvedFeed]:
    """Map every source pulse code to a global segment index (M2b semantics).

    Pulse codes ``C/B/E`` + signed offset (MMANA semantics, §5 — see
    :func:`_pulse_local`); M1's "offset must be 0 / E0 == B0" restriction and
    its mis-diagnosed end-reading refutation are corrected here (M2b —
    M1_VALIDATION §8 note 5, register NUMERICAL_CONVENTIONS §11 #17).
    """
    feeds: list[ResolvedFeed] = []
    used: set[tuple[int, int]] = set()  # (global wire slot, segment) conflicts
    slot_of = {(w.antenna, w.wire_id): i for i, w in enumerate(wires)}
    for ai, antenna in enumerate(doc.antennas):
        for si, src in enumerate(antenna.sources):
            where = f"antenna {antenna.name!r}"
            match = _PULSE_RE.match(src.pulse)
            if match is None:  # schema already rejects; defensive
                raise ModelGuardError(f"{where} source {si}: bad pulse code {src.pulse!r}")
            code, offset_s = match.groups()
            slot = slot_of[(ai, src.wire)]
            ws = wires[slot]
            local = _pulse_local(code, int(offset_s), ws.seg_count, where, f"source {si}")
            segment = _global_segment(wires, slot) + local
            key = (slot, segment)
            if key in used:
                raise ModelGuardError(
                    f"{where}: sources conflict — two feeds resolve to wire "
                    f"{src.wire} segment {local}"
                )
            used.add(key)
            phase = math.radians(src.phase_deg)
            feeds.append(
                ResolvedFeed(
                    source_index=si,
                    antenna=ai,
                    wire_id=src.wire,
                    segment=segment,
                    voltage=complex(src.voltage_v * math.cos(phase),
                                    src.voltage_v * math.sin(phase)),
                )
            )
    return feeds


def _global_segment(wires: list[WireSegments], slot: int) -> int:
    """Flat-index offset of wire slot's first segment (solve order)."""
    return int(sum(w.seg_count for w in wires[:slot]))


def discretize_document(doc: AntennaDocument, freq_hz: float) -> DiscretizedModel:
    """Full M1 discretization: guards, unit conversion, feeds, flat arrays.

    Raises :class:`~antfieldbench.model.errors.ModelGuardError` (rc 2) for
    ill-posed models and ``NotImplementedError`` (rc 3, milestone named) for
    features scheduled beyond M1.
    """
    if not math.isfinite(freq_hz) or freq_hz <= 0.0:
        raise ModelGuardError(f"frequency must be finite and > 0, got {freq_hz!r}")
    _check_ground(doc)

    length_scale, radius_scale = _unit_scale(doc)
    wavelength = lambda0(freq_hz)
    k = 2.0 * math.pi / wavelength
    omega = 2.0 * math.pi * freq_hz

    wires: list[WireSegments] = []
    warnings: list[str] = []
    for ai, antenna in enumerate(doc.antennas):
        for wire in antenna.wires:
            where = f"antenna {antenna.name!r}"
            ws = _segment_wire(wire, length_scale, radius_scale, wavelength, ai, where)
            warnings.extend(_wire_warnings(ws, wavelength, where))
            wires.append(ws)

    feeds = _resolve_feeds(doc, wires)
    if not feeds:
        raise ModelGuardError(
            "model defines no source — nothing to solve (add a delta-gap feed)"
        )
    loads = _resolve_loads(doc, wires, omega)

    los = np.vstack([w.los for w in wires])
    his = np.vstack([w.his for w in wires])
    mids = np.vstack([w.mids for w in wires])
    tangents = np.vstack([np.tile(w.tangent, (w.seg_count, 1)) for w in wires])
    radii = np.concatenate([np.full(w.seg_count, w.radius) for w in wires])
    lengths = np.concatenate([np.full(w.seg_count, w.seg_length) for w in wires])
    wire_of = np.concatenate(
        [np.full(w.seg_count, i, dtype=int) for i, w in enumerate(wires)]
    )
    return DiscretizedModel(
        freq_hz=float(freq_hz),
        wavelength=wavelength,
        k=k,
        omega=omega,
        ground_mode=doc.ground.mode,
        wires=wires,
        los=los,
        his=his,
        mids=mids,
        tangents=tangents,
        radii=radii,
        lengths=lengths,
        wire_of=wire_of,
        feeds=feeds,
        loads=loads,
        warnings=warnings,
    )


__all__ = [
    "DiscretizedModel",
    "ResolvedFeed",
    "ResolvedLoad",
    "WireSegments",
    "discretize_document",
    "MIN_DELTA_OVER_A",
]
