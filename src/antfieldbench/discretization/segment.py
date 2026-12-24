"""Segmentation + frozen validity guards (M1 core, M2b offsets/loads, M2c taper).

Port of the frozen prototype's discretization (AFB-EFIE-PULSE-1.0) with the
M1 guard set from docs/NUMERICAL_CONVENTIONS.md §7, the M2b extensions and
the M2c segmentation set:

- ``Wire.seg > 0``: explicit uniform segment count (manual MMANA code);
- ``seg == 0``: automatic uniform division, segments ≤ λ/DM2 (MMANA code 0);
- ``seg == -1/-2/-3``: MMANA tapering segmentation — both ends / start only /
  end only, via the frozen OK1M recipe (M2c, §7); ``seg < -3`` malformed;
- ``seg_expr`` (DM1/DM2/SC/EC): per-wire taper parameters overriding the
  project ``setup.seg_defaults`` (M2c, §7); rejected with manual counts;
- radius ``0`` (insulated): honest refusal (insulated-wire kernel, M2+);
  radius **negative** = MMANA taper marker — absolute value used (M2c);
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
- ``perfect`` ground: no wire point below z = 0; ``real`` ground (M2d-A,
  reflection-coefficient half-space): single homogeneous layer, PEC
  impedance mode, no contact and no sub-plane penetration (§4).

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

#: MMANA segmentation parameter fallbacks when ``setup.seg_defaults`` omits a
#: key (the SolveSetup dataclass defaults match; docs/NUMERICAL_CONVENTIONS.md §7)
TAPER_PARAM_DEFAULTS = {"dm1": 200.0, "dm2": 20.0, "sc": 2.0, "ec": 1}


def _seg_params(doc: AntennaDocument) -> dict[str, float]:
    """Project-level segmentation parameters (setup.seg_defaults over fallbacks).

    ``seg_defaults.mode`` is advisory (editor/GUI default for new wires); the
    solver's segmentation is fully determined by the per-wire SEG codes.
    Per-wire ``seg_expr`` overrides on top of this dict (§7).
    """
    defaults = doc.setup.seg_defaults
    out: dict[str, float] = {}
    for key, fallback in TAPER_PARAM_DEFAULTS.items():
        out[key] = float(defaults.get(key, fallback))
    out["ec"] = float(int(out["ec"]))
    return out


def _taper_sequence(s_min: float, s_max: float, sc: float, ec: int):
    """MMANA taper candidate sequence (lazy): ``EC × s_min``, then
    ``s_min·SC, s_min·SC², ...`` while ≤ ``s_max`` (frozen recipe, §7)."""
    for _ in range(ec):
        yield s_min
    s = s_min
    while True:
        s *= sc
        if s > s_max:
            return
        yield s


def _taper_lengths(
    length: float,
    radius: float,
    wavelength: float,
    dm1: float,
    dm2: float,
    sc: float,
    ec: int,
    sides: str,
) -> np.ndarray:
    """MMANA tapering segmentation for one wire piece (M2c, frozen §7 recipe).

    Reverse-engineered rule from MMANA-GAL pro current exports (OK1M-
    PyminiNEC3 ``docs/engine.md`` §2 — the only interpretation validated
    against MMANA: identical pulse positions at 14.2 / 21.25 / 28.5 MHz and
    pulse counts of two model versions; independent checks: 7-el Yagi 369
    pulses at 28.5 MHz, 40 m vertical 408 pulses at 7.15 MHz — both
    identical). For a piece of length ``L`` and radius ``a``:

    - ``s_min = max(λ/DM1, 2a)`` — shortest segment (never below the tube
      diameter); ``s_max = λ/DM2`` — longest taper segment;
    - candidate sequence ``EC × s_min``, then ``s_min·SC, s_min·SC², ...``
      while ≤ ``s_max``;
    - from the tapered end(s), add the next segment ``s`` only while the
      remaining wire stays ≥ 2.5·s (both ends: ``L − 2·(sum + s) ≥ 2.5·s``);
    - the middle gap ``G`` is divided into ``n`` equal segments with
      ``n = floor(G / min(1.25·s_last, s_max))`` rounded DOWN to even,
      ``n ≥ 2``.

    ``sides``: ``"both"`` (SEG −1), ``"start"`` (SEG −2, p1 end), ``"end"``
    (SEG −3, p2 end). The one-sided modes apply the same middle rule — an
    AFB-consistent extension (MMANA's one-sided behaviour is not publicly
    documented beyond the one-line help text; §11 register #18).

    Recipe consequence (frozen §5 interaction): SEG −1 always yields an EVEN
    segment count (end pairs + even middle), so ``C0`` centre feeds are
    refused on −1 tapers — use B/E offsets (MMANA resolves even-N centres
    with floor((N+1)/2), the convention bench-007 pins).
    """
    if not (sc > 1.0):
        raise ModelGuardError(
            f"taper SC = {sc} must be > 1 (geometric growth factor — SC ≤ 1 "
            "would run the segment-length sequence forever); "
            "docs/NUMERICAL_CONVENTIONS.md §7"
        )
    s_min = max(wavelength / dm1, 2.0 * radius)
    s_max = wavelength / dm2

    ends: list[float] = []  # generation order: s_min first (finest, at the end)
    total = 0.0  # per-end consumed length so far (both-ends total = 2*total)
    for s in _taper_sequence(s_min, s_max, sc, ec):
        if sides == "both":
            if length - 2.0 * (total + s) >= 2.5 * s:
                ends.append(s)
                total += s
            else:
                break
        else:
            if length - (total + s) >= 2.5 * s:
                ends.append(s)
                total += s
            else:
                break

    gap = length - (2.0 * total if sides == "both" else total)
    s_last = ends[-1] if ends else s_min
    n = math.floor(gap / min(1.25 * s_last, s_max))
    n -= n % 2
    if n < 2:
        n = 2
    middle = gap / n
    # wire order from p1: the p1-side taper block grows inward (s_min at p1),
    # the p2-side block grows inward too (s_min at p2) -> reversed(ends).
    if sides == "start":
        seq = ends + [middle] * n
    elif sides == "end":
        seq = [middle] * n + list(reversed(ends))
    else:
        seq = ends + [middle] * n + list(reversed(ends))
    return np.asarray(seq, dtype=np.float64)


@dataclass(frozen=True)
class WireSegments:
    """One wire's discretization (project-SI metres).

    Uniform (manual/auto SEG codes) or MMANA tapering (SEG −1/−2/−3, M2c):
    ``lengths`` is the per-segment length array; adjacent segments share
    end points exactly (cumulative tiling), so junction clustering and the
    pulse basis see a continuous wire in both modes.
    """

    antenna: int  # index into document.antennas
    wire_id: int  # the wire's schema id (unique within its antenna)
    los: np.ndarray  # (n, 3) start points, p1 -> p2 order
    his: np.ndarray  # (n, 3) end points
    mids: np.ndarray  # (n, 3) midpoints
    tangent: np.ndarray  # (3,) unit vector p1 -> p2
    radius: float  # metres (> 0; uniform along the wire — taper *sets* are M8+)
    length: float  # total wire length [m]
    seg_count: int
    lengths: np.ndarray  # (n,) per-segment lengths (uniform or tapered, M2c)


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
    # ground medium (M2d-A): impedance-mode selector + single homogeneous
    # half-space parameters (real mode only; None for free/perfect).
    # ground_z is the ground-plane height — 0.0 in M2d-A (the schema has no
    # plane-offset knob; add_height_m stays a refusal).
    ground_impedance_mode: str = "pec"
    ground_eps_r: float | None = None
    ground_sigma_s_per_m: float | None = None
    ground_z: float = 0.0
    wire_conductivity_s_per_m: float | None = None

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
    """Ground envelope: free/perfect (M1) + real (M2d-A, M2d-B).

    M2d-A ``real`` ground is the MININEC/MMANA model: the impedance matrix
    keeps the perfect-ground (PEC image) path and the half-space enters the
    FIELDS through Fresnel reflection coefficients of the direct + image ray
    system. Validity window: every wire stands clear of the plane (contact
    and sub-plane penetration are refused — the reflection-coefficient
    model has no valid specular ray at zero clearance; measured contact
    numbers in docs/NUMERICAL_CONVENTIONS.md §11). M2d-B adds the Sommerfeld
    compose impedance mode: CONTACT-CAPABLE (a single wire END may lie in
    the plane — the remainder quadrature nodes are strictly interior, so
    h = z + z′ > 0 holds for every pair), sub-plane penetration stays
    refused, and an EDGE lying in the plane (both ends at ground_z) is
    degenerate for the compose remainder (the R1 = 0 observer/source
    coincidence diverges) and refused.
    """
    mode = doc.ground.mode
    if doc.ground.add_height_m != 0.0 or doc.ground.virtual_ground:
        raise NotImplementedError(
            "ground.add_height_m / ground.virtual_ground are not applied by the "
            "M1 reference solver (planned: M2 — see PLAN.md §7)"
        )
    if mode == "real":
        gim = doc.setup.ground_impedance_mode
        if gim not in ("pec", "sommerfeld"):
            raise NotImplementedError(
                f"ground_impedance_mode {gim!r} is not implemented — real ground "
                "serves 'pec' (MININEC/MMANA semantics: PEC-image Z, Fresnel-"
                "weighted fields) and 'sommerfeld' (NEC compose ground, M2d-B)"
            )
        if not doc.ground.layers:
            raise ModelGuardError(
                "real-ground mode requires at least one layer (layers[0])"
            )
        if len(doc.ground.layers) > 1:
            raise NotImplementedError(
                "multi-layer ground is not implemented yet — M2d-A supports a "
                "single homogeneous half-space (layers[0]); layer stacking lands "
                "after M2d-B (PLAN.md §7)"
            )
        sommerfeld = gim == "sommerfeld"
        for antenna in doc.antennas:
            for wire in antenna.wires:
                length = math.sqrt(
                    (wire.p2.x - wire.p1.x) ** 2
                    + (wire.p2.y - wire.p1.y) ** 2
                    + (wire.p2.z - wire.p1.z) ** 2
                )
                # contact tolerance: 1e-6 of the wire's own length (the
                # momwire ground_touch_tol value — scale-free, loose enough
                # for deck-import float noise at z = 0, far tighter than any
                # deliberate clearance)
                touch_tol = 1e-6 * length
                for label, point in (("p1", wire.p1), ("p2", wire.p2)):
                    if point.z < -1e-12:
                        raise ModelGuardError(
                            f"antenna {antenna.name!r} wire {wire.id}: point {label} "
                            f"z = {point.z} penetrates the ground plane (z < 0) — "
                            "the reflection-coefficient image needs every source "
                            "above ground (raise the wire or use ground.mode "
                            "'perfect'/'free')"
                        )
                    if not sommerfeld and abs(point.z) <= touch_tol:
                        raise NotImplementedError(
                            f"antenna {antenna.name!r} wire {wire.id}: point {label} "
                            f"touches the ground plane (|z| = {abs(point.z)} <= "
                            f"{touch_tol}) — ground contact is outside the M2d-A "
                            "reflection-coefficient validity window (0.1–0.5 λ "
                            "standing clear; measured contact-monopole numbers in "
                            "docs/NUMERICAL_CONVENTIONS.md §11); raise the wire "
                            "clear or use the M2d-B Sommerfeld mode (contact-capable)"
                        )
                if (
                    sommerfeld
                    and abs(wire.p1.z) <= touch_tol
                    and abs(wire.p2.z) <= touch_tol
                ):
                    # M2d-B: contact is fine (one END in the plane — the
                    # remainder quadrature nodes are strictly interior to
                    # segments, so h = z + z' > 0 for every pair; momwire
                    # precedent: contact permitted since #151), but an EDGE
                    # LYING in the plane is degenerate for the compose
                    # remainder: the observer/source coincidence then sits
                    # at R1 = 0, where the projection's e^{-jkR1}/R1
                    # diverges (momwire refuses the same geometry as
                    # "degenerate over a conducting ground").
                    raise NotImplementedError(
                        f"antenna {antenna.name!r} wire {wire.id}: both "
                        f"endpoints lie in the ground plane (|z| <= "
                        f"{touch_tol}) — an edge lying in the plane is "
                        "degenerate for the Sommerfeld compose remainder "
                        "(the R1 = 0 observer/source coincidence diverges); "
                        "raise the wire or use ground_impedance_mode 'pec'"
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
    taper: dict[str, float],
) -> WireSegments:
    """One wire's segmentation with the frozen §7 guards (M2c SEG code set).

    Codes (MMANA semantics): ``> 0`` manual uniform count; ``0`` automatic
    uniform division with segments ≤ λ/DM2; ``-1`` tapering from both ends;
    ``-2`` tapering from the start (p1) end; ``-3`` tapering from the end
    (p2) end; ``< -3`` malformed (rc 2). Per-wire ``seg_expr`` (DM1/DM2/SC/EC)
    overrides the project defaults for the automatic and tapering codes; it
    is rejected with manual counts (no parameter space to override). Negative
    ``radius_mm`` is the MMANA taper marker — the absolute value is used;
    ``radius_mm == 0`` (insulated link) stays an honest named refusal.
    """
    if wire.radius_mm == 0.0:
        raise NotImplementedError(
            f"{where} wire {wire.id}: radius_mm = 0 (insulated link) is not "
            "implemented yet (planned: M2 — insulated-wire kernel; M2c taper "
            "segmentation does not change this)"
        )

    p1 = np.array([wire.p1.x, wire.p1.y, wire.p1.z], float) * length_scale
    p2 = np.array([wire.p2.x, wire.p2.y, wire.p2.z], float) * length_scale
    d = p2 - p1
    length = float(np.linalg.norm(d))
    if length <= 0.0:
        raise ModelGuardError(f"{where} wire {wire.id}: zero-length wire (p1 == p2)")
    t = d / length
    radius = abs(wire.radius_mm) * radius_scale  # negative = MMANA taper marker (M2c)

    seg = wire.seg
    if seg > 0:
        if wire.seg_expr is not None:
            raise ModelGuardError(
                f"{where} wire {wire.id}: seg_expr carries no meaning with manual "
                f"uniform segmentation (seg = {seg} fixes the count explicitly) — "
                "remove seg_expr or use an automatic/tapering SEG code (§7)"
            )
        lengths = np.full(seg, length / seg)
    elif seg == 0:
        # MMANA code 0: automatic uniform division, segments <= lambda/DM2
        # (per-wire seg_expr overrides apply here too — only DM2 matters
        # for a uniform division; the other taper keys are inert)
        params = dict(taper)
        if wire.seg_expr is not None:
            params.update(wire.seg_expr)
        s_max = wavelength / float(params["dm2"])
        n = max(1, math.ceil(length / s_max))
        lengths = np.full(n, length / n)
    elif seg in (-1, -2, -3):
        params = dict(taper)
        if wire.seg_expr is not None:
            params.update(wire.seg_expr)
        sides = {-1: "both", -2: "start", -3: "end"}[seg]
        lengths = _taper_lengths(
            length,
            radius,
            wavelength,
            float(params["dm1"]),
            float(params["dm2"]),
            float(params["sc"]),
            int(params["ec"]),
            sides,
        )
    else:
        raise ModelGuardError(
            f"{where} wire {wire.id}: seg = {seg} is malformed (MMANA SEG code "
            "set: > 0 manual uniform, 0 automatic uniform, -1 taper both ends, "
            "-2 taper start only, -3 taper end only; "
            "docs/NUMERICAL_CONVENTIONS.md §7)"
        )

    delta_min = float(lengths.min())
    if delta_min / radius < MIN_DELTA_OVER_A:
        raise ModelGuardError(
            f"{where} wire {wire.id}: shortest segment / radius = "
            f"{delta_min / radius:.3f} < {MIN_DELTA_OVER_A:.0f} — outside the "
            "thin-wire kernel validity envelope (NEC2 guideline, "
            "docs/NUMERICAL_CONVENTIONS.md §7); "
            f"Δ_min = {delta_min:.6g} m, a = {radius:.6g} m"
        )

    n = int(lengths.shape[0])
    if seg > 0 or seg == 0:
        # uniform: the frozen M1 arange formulation, bit-identical for
        # pre-M2c models (pinned cards gate at 1e-9 relative)
        delta = length / n
        los = p1 + np.arange(n)[:, None] * (delta * t)[None, :]
        his = p1 + np.arange(1, n + 1)[:, None] * (delta * t)[None, :]
    else:
        # taper: cumulative tiling — adjacent segments share end points
        # exactly (junction clustering and the pulse basis need continuity)
        cum = np.concatenate(([0.0], np.cumsum(lengths)))
        los = p1 + cum[:-1, None] * t[None, :]
        his = p1 + cum[1:, None] * t[None, :]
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
        lengths=lengths,
    )


def _wire_warnings(ws: WireSegments, wavelength: float, where: str) -> list[str]:
    """Fine/coarse segmentation warnings on the per-segment length extremes
    (uniform wires: min == max == Δ, the M1 behaviour; tapered wires: the
    finest segment drives the fine warning, the coarsest the coarse one)."""
    lo = float(ws.lengths.min())
    hi = float(ws.lengths.max())
    out: list[str] = []
    if lo / wavelength < FINE_SEGMENT_LAMBDA:
        out.append(
            f"{where} wire {ws.wire_id}: shortest segment {lo:.6g} m = "
            f"λ/{wavelength / lo:.0f} < λ/{int(1 / FINE_SEGMENT_LAMBDA)} — fine "
            "segmentation (cost/conditioning caveat, not invalid; §7)"
        )
    if hi / wavelength > COARSE_SEGMENT_LAMBDA:
        out.append(
            f"{where} wire {ws.wire_id}: longest segment {hi:.6g} m = "
            f"{hi / wavelength:.3g}λ > λ/4 — coarse segmentation, pulse-class "
            "accuracy degrades (§7)"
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
            slot = slot_of.get((ai, src.wire))
            if slot is None:
                raise ModelGuardError(
                    f"{where} source {si}: wire {src.wire} does not exist"
                )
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
    if doc.has_surface and not any(a.wires for a in doc.antennas):
        raise NotImplementedError(
            "solid 3D metallic surface models require the 'rwg_surface' "
            "(Full-Wave 3D Surface MoM — RWG) solver"
        )
    _check_ground(doc)

    length_scale, radius_scale = _unit_scale(doc)
    wavelength = lambda0(freq_hz)
    k = 2.0 * math.pi / wavelength
    omega = 2.0 * math.pi * freq_hz
    taper = _seg_params(doc)

    wires: list[WireSegments] = []
    warnings: list[str] = []
    for ai, antenna in enumerate(doc.antennas):
        for wire in antenna.wires:
            where = f"antenna {antenna.name!r}"
            ws = _segment_wire(
                wire, length_scale, radius_scale, wavelength, ai, where, taper
            )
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
    lengths = np.concatenate([w.lengths for w in wires])
    wire_of = np.concatenate(
        [np.full(w.seg_count, i, dtype=int) for i, w in enumerate(wires)]
    )
    # M2d-A ground medium: real mode carries the single homogeneous
    # half-space (layers[0], schema-guaranteed ≥ 1 layer); sigma converts
    # mS/m → S/m exactly once, here (docs/NUMERICAL_CONVENTIONS.md §2).
    ground_eps_r: float | None = None
    ground_sigma_s_per_m: float | None = None
    if doc.ground.mode == "real":
        layer = doc.ground.layers[0]
        ground_eps_r = float(layer["eps"])
        ground_sigma_s_per_m = float(layer["sigma_ms_per_m"]) * 1.0e-3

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
        ground_impedance_mode=doc.setup.ground_impedance_mode,
        ground_eps_r=ground_eps_r,
        ground_sigma_s_per_m=ground_sigma_s_per_m,
        ground_z=0.0,
        wire_conductivity_s_per_m=doc.setup.wire_conductivity_s_per_m,
    )


__all__ = [
    "DiscretizedModel",
    "ResolvedFeed",
    "ResolvedLoad",
    "WireSegments",
    "discretize_document",
    "MIN_DELTA_OVER_A",
]
