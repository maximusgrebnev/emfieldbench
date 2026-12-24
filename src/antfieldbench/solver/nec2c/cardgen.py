"""AntennaDocument -> NEC input cards in the nec2c free-format dialect.

The dialect is NOT the classic fixed-column NEC-2 card image. nec2c
(1.3.x, KJ7LNW fork 1.4) parses every card by scanning integers first,
then reals, and refuses a decimal point inside an integer slot. The
rules below were established empirically on this machine (2026-12-20)
and verified by reproducing momwire's nec2c golden matrix bit-for-bit
at printed precision (docs/M1_VALIDATION.md §12):

* comments start with ``#`` (the classic ``0`` comment prefix is parsed
  as a geometry card and aborts the run);
* ``GW`` takes 2 integers + 7 reals — the classic ``NDX`` taper index
  slot must be omitted: ``GW n nseg x1 y1 z1 x2 y2 z2 rad``;
* ``GM`` takes 2 integers + 7 reals and applies BOTH triples: a rotation
  triple followed by a translation triple — ``GM 0 0 0 0 0 0 0 tx ty tz``
  (one integer too few and the translation lands in the rotation slot;
  verified: wire z stayed at 0 and an early card variant rotated the
  structure instead of lifting it);
* command cards (``EX``/``GN``/``FR``) take 4 integers + 6 reals:
  ``EX 0 wire pulse 0 V_re V_im`` (the two reals are the REAL and
  IMAGINARY parts of the incident voltage — magnitude+phase belongs to
  the ``EZ`` card; verified empirically 2026-12-21: ``EX 0 1 11 0 1. 90.``
  behaves as V = 1+90j), ``GN iperf 0 0 0 eps sigma`` (``GN 0`` alone
  parses fine for perfect ground), ``FR 0 1 0 0 mhz``;
* geometry ends at ``GE``; source/ground/frequency cards come AFTER it;
* nec2c 1.3.x executes and prints only when it reads an ``RP`` (or
  ``XQ``) card — a minimal one-sample ``RP`` is always emitted (newer
  nec2c runs at EOF; we target the older dialect, which also runs on
  newer builds).

Segment ordering: a ``GW`` card runs p1 -> p2, and nec2c numbers its
segments 1..seg along that direction, so the pulse bookkeeping below
mirrors :mod:`antfieldbench.discretization.segment` on uniform grids.
"""
from __future__ import annotations

import math

from ...constants import C0
from ...formulation.loads import load_impedance
from ...model.document import AntennaDocument
from ...model.errors import ModelGuardError

#: MMANA pulse bases: C = centre (odd N required), B = first segment (1),
#: E = last segment (N) — matches discretization/segment.py §5.
_PULSE_LETTERS = ("C", "B", "E")

#: nec2c 1.3.x reads input lines into a fixed ~128-byte buffer; lines beyond
#: 120 chars wrap the trailing digits onto the next card ("GEOMETRY DATA CARD").
_GW_MAX_LINE_LEN = 120


def _num(x: float) -> str:
    """Round-trip float token (validated dialect: Python repr parses)."""
    return repr(float(x))


def _num_compact(x: float) -> str:
    """Compact 9-sig-fig float token used when full repr exceeds nec2c line len."""
    v = float(x)
    return "0.0" if v == 0.0 else f"{v:.9g}"


def _resolve_nec_pulse(pulse: str, n_seg: int, wire_id: int, what: str) -> int:
    letter, offset = parse_pulse(pulse)
    if letter == "C":
        if n_seg % 2 == 0:
            raise NotImplementedError(
                f"nec2c adapter: {what} wire {wire_id} has even seg = {n_seg} "
                "— the odd-N centre-pulse (C0) mapping is pinned; use odd seg "
                "or B#/E# offsets"
            )
        base = (n_seg + 1) // 2
    elif letter == "B":
        base = 1
    else:  # "E"
        base = n_seg
    pulse_idx = base + offset
    if not 1 <= pulse_idx <= n_seg:
        raise ModelGuardError(
            f"{what} pulse {pulse!r} maps outside wire {wire_id} "
            f"(seg = {n_seg}, NEC pulse index {pulse_idx})"
        )
    return pulse_idx


def parse_pulse(pulse: str) -> tuple[str, int]:
    """Split ``C/B/E`` + signed offset (same grammar as the project schema)."""
    if not pulse:
        raise ModelGuardError("pulse '': expected C/B/E + signed offset")
    letter = pulse[0]
    digits = pulse[1:]
    if letter not in _PULSE_LETTERS:
        raise ModelGuardError(f"pulse {pulse!r}: expected C/B/E + signed offset")
    try:
        offset = int(digits) if digits else 0
    except ValueError:
        raise ModelGuardError(f"pulse {pulse!r}: bad offset {digits!r}") from None
    return letter, offset


def nec_card(doc: AntennaDocument, freq_hz: float | None = None) -> str:
    """Translate ``doc`` into nec2c-dialect cards (metres, ground plane z = 0).

    ``freq_hz`` defaults to ``doc.meta.freq_hz`` (sweeps can override).
    In ``lambda`` unit mode, physical geometry is always scaled by the design
    wavelength ``c0 / doc.meta.freq_hz`` (matching discretization/segment.py),
    while the ``FR`` card carries the solve frequency ``freq_hz``.
    Spike-envelope gaps raise :class:`NotImplementedError` naming the
    milestone; malformed references raise :class:`ModelGuardError`.
    """
    freq = float(freq_hz if freq_hz is not None else doc.meta.freq_hz)
    if not math.isfinite(freq) or freq <= 0.0:
        raise ModelGuardError(f"freq_hz must be finite and > 0, got {freq!r}")
    design_freq = float(doc.meta.freq_hz)
    if not math.isfinite(design_freq) or design_freq <= 0.0:
        raise ModelGuardError(f"doc.meta.freq_hz must be finite and > 0, got {design_freq!r}")
    lam_design = C0 / design_freq
    lam_factor = lam_design if doc.meta.unit_mode == "lambda" else 1.0

    def to_m(v: float) -> float:
        return v * lam_factor

    def radius_m(radius_mm: float) -> float:
        # "m" mode: millimetres; "lambda" mode: free-space wavelengths
        # at doc.meta.freq_hz (docs/FILE_FORMATS.md §1) — both land on metres.
        return radius_mm * (lam_design if doc.meta.unit_mode == "lambda" else 1.0e-3)

    wires = [(ai, ant.name, wire) for ai, ant in enumerate(doc.antennas) for wire in ant.wires]
    sources = [(ai, ant.name, src) for ai, ant in enumerate(doc.antennas) for src in ant.sources]
    loads = [(ai, ant.name, ld) for ai, ant in enumerate(doc.antennas) for ld in ant.loads]

    if not sources:
        raise ModelGuardError("nec2c adapter: document has no sources")
    if doc.ground.virtual_ground:
        raise NotImplementedError(
            "nec2c adapter spike: virtual_ground=True has no NEC card equivalent "
            "(refused by the AFB reference solver as well)"
        )
    if doc.ground.add_height_m != 0.0:
        raise NotImplementedError(
            f"nec2c adapter spike: add_height_m = {doc.ground.add_height_m!r} "
            "(ground-plane offset mapping lands after the spike)"
        )

    cards: list[str] = []
    wire_numbers: dict[tuple[int, int], int] = {}
    wire_lookup: dict[tuple[int, int], object] = {}
    n_total = 0
    touches_ground = False
    for pos, (ant_idx, _ant_name, wire) in enumerate(wires, start=1):
        if wire.seg <= 0:
            raise NotImplementedError(
                f"nec2c adapter spike: wire {wire.id} has seg = {wire.seg} "
                "(auto/tapering segmentation) — explicit uniform seg > 0 required; "
                "tapered NEC decks (GX/GC) land after the spike"
            )
        if wire.radius_mm <= 0.0:
            raise NotImplementedError(
                f"nec2c adapter spike: wire {wire.id} radius_mm = "
                f"{wire.radius_mm!r} (insulated link / taper marker) is outside "
                "the NEC GW card model"
            )
        wire_numbers[(ant_idx, wire.id)] = pos
        wire_lookup[(ant_idx, wire.id)] = wire
        n_total += int(wire.seg)
        coords = (
            to_m(wire.p1.x), to_m(wire.p1.y), to_m(wire.p1.z),
            to_m(wire.p2.x), to_m(wire.p2.y), to_m(wire.p2.z),
            radius_m(wire.radius_mm),
        )
        if abs(coords[2]) <= 1.0e-9 or abs(coords[5]) <= 1.0e-9:
            touches_ground = True
        gw_line = (
            f"GW {pos} {int(wire.seg)} "
            + " ".join(_num(v) for v in coords)
        )
        if len(gw_line) > _GW_MAX_LINE_LEN:
            gw_line = (
                f"GW {pos} {int(wire.seg)} "
                + " ".join(_num_compact(v) for v in coords)
            )
        cards.append(gw_line)

    # Multi-source EX cards (real + imaginary incident voltage: V*cos(phi), V*sin(phi))
    ex_cards: list[str] = []
    for src_ant_idx, _ant_name, src in sources:
        src_key = (src_ant_idx, src.wire)
        if src_key not in wire_numbers:
            raise ModelGuardError(f"source wire id {src.wire!r} does not name a wire")
        seg_for_feed = wire_lookup[src_key]
        n_feed = int(seg_for_feed.seg)  # type: ignore[attr-defined]
        pulse_idx = _resolve_nec_pulse(src.pulse, n_feed, src.wire, "feed")
        phi = math.radians(src.phase_deg)
        v_re = src.voltage_v * math.cos(phi)
        v_im = src.voltage_v * math.sin(phi)
        ex_cards.append(
            f"EX 0 {wire_numbers[src_key]} {pulse_idx} 0 "
            f"{_num(v_re)} {_num(v_im)}"
        )

    # Lumped loads: evaluate exact complex impedance Z = R + jX at solve freq
    # (summed per segment) and emit NEC-2 LD type 4 (fixed R + jX in ohms).
    omega = 2.0 * math.pi * freq
    load_sum: dict[tuple[int, int], complex] = {}
    for ld_ant_idx, _ant_name, ld in loads:
        ld_key = (ld_ant_idx, ld.wire)
        if ld_key not in wire_numbers:
            raise ModelGuardError(f"load wire id {ld.wire!r} does not name a wire")
        seg_for_ld = wire_lookup[ld_key]
        n_ld = int(seg_for_ld.seg)  # type: ignore[attr-defined]
        p_idx = _resolve_nec_pulse(ld.pulse, n_ld, ld.wire, "load")
        z_ld = load_impedance(ld.kind, ld.params, omega)
        slot = (wire_numbers[ld_key], p_idx)
        load_sum[slot] = load_sum.get(slot, 0.0j) + z_ld
    load_cards = [
        f"LD 4 {tag} {seg_i} {seg_i} {_num_compact(z.real)} {_num_compact(z.imag)}"
        for (tag, seg_i), z in load_sum.items()
    ]
    wire_sig = doc.setup.wire_conductivity_s_per_m
    if wire_sig is not None and wire_sig > 0.0:
        # NEC-2 LD type 5: uniform finite wire conductivity [S/m] on all tags/segments
        load_cards.append(f"LD 5 0 0 0 {_num_compact(wire_sig)}")

    g = doc.ground
    ground_cards: list[str] = []
    if g.mode == "free":
        if g.layers:
            raise ModelGuardError("ground mode 'free' must carry no layers")
    elif g.mode == "perfect":
        # NEC-2 GN 1 = perfectly conducting ground plane (GN 0 is finite ground!)
        ground_cards.append("GN 1")
    elif g.mode == "real":
        if len(g.layers) != 1:
            raise NotImplementedError(
                f"nec2c adapter spike: {len(g.layers)} ground layers — multi-layer "
                "ground is also a refusal in the AFB reference solver (M2d+)"
            )
        eps = float(g.layers[0]["eps"])
        sigma_s_per_m = float(g.layers[0]["sigma_ms_per_m"]) * 1.0e-3
        if doc.setup.ground_impedance_mode == "pec":
            # MMANA/MININEC semantics (Z on the PEC image) = NEC perfect ground GN 1.
            ground_cards.append("GN 1")
        else:
            ground_cards.append(f"GN 2 0 0 0 {_num(eps)} {_num(sigma_s_per_m)}")
    else:  # pragma: no cover - schema-enum guard upstream
        raise ModelGuardError(f"unknown ground mode {g.mode!r}")

    ge_card = "GE 1" if (g.mode in ("perfect", "real") and touches_ground) else "GE"

    lines = [
        "# AntFieldBench nec2c card — external NEC-2 engine adapter (M2e spike)",
        "# dialect reference: src/antfieldbench/solver/nec2c/cardgen.py docstring",
        *cards,
        ge_card,
        # command cards MUST follow GE (geometry reader consumes everything
        # before it — verified empirically, see this module's docstring)
        *ground_cards,
        *load_cards,
        *ex_cards,
        f"FR 0 1 0 0 {_num(freq / 1.0e6)}",
        # one-sample far field: forces nec2c 1.3.x to execute and punch
        "RP 0 1 1 0 0 0 0 0",
        "EN",
    ]
    return "\n".join(lines) + "\n"
