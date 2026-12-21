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
from ...model.document import AntennaDocument
from ...model.errors import ModelGuardError

#: MMANA pulse bases: C = centre (odd N required), B = first segment (1),
#: E = last segment (N) — matches discretization/segment.py §5.
_PULSE_LETTERS = ("C", "B", "E")


def _num(x: float) -> str:
    """Round-trip float token (validated dialect: Python repr parses)."""
    return repr(float(x))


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

    if loads:
        raise NotImplementedError(
            f"nec2c adapter spike: {len(loads)} lumped load(s) — NEC LD/TL card "
            "mapping lands after the M2e spike (docs/NEC_ADAPTER.md)"
        )
    if len(sources) != 1:
        raise NotImplementedError(
            f"nec2c adapter spike: exactly 1 source required, document has "
            f"{len(sources)} (multi-source NEC deck mapping lands after the spike)"
        )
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
        cards.append(
            "GW"
            f" {pos} {int(wire.seg)}"
            f" {_num(to_m(wire.p1.x))} {_num(to_m(wire.p1.y))} {_num(to_m(wire.p1.z))}"
            f" {_num(to_m(wire.p2.x))} {_num(to_m(wire.p2.y))} {_num(to_m(wire.p2.z))}"
            f" {_num(radius_m(wire.radius_mm))}"
        )

    src_ant_idx, ant_name, src = sources[0]
    src_key = (src_ant_idx, src.wire)
    if src_key not in wire_numbers:
        raise ModelGuardError(f"source wire id {src.wire!r} does not name a wire")
    seg_for_feed = wire_lookup[src_key]
    n_feed = int(seg_for_feed.seg)  # type: ignore[attr-defined]
    letter, offset = parse_pulse(src.pulse)
    if letter == "C":
        if n_feed % 2 == 0:
            raise NotImplementedError(
                f"nec2c adapter spike: feed wire {src.wire} has even seg = {n_feed} "
                "— the odd-N centre-pulse (C0) mapping is pinned; even grids land later"
            )
        base = (n_feed + 1) // 2
    elif letter == "B":
        base = 1
    else:  # "E"
        base = n_feed
    pulse_idx = base + offset
    if not 1 <= pulse_idx <= n_feed:
        raise ModelGuardError(
            f"source pulse {src.pulse!r} maps outside wire {src.wire} "
            f"(seg = {n_feed}, NEC pulse index {pulse_idx})"
        )

    # NEC-2 EX card carries the REAL and IMAGINARY parts of the incident
    # voltage (magnitude+phase is the EZ card) — verified empirically on
    # nec2c 2026-12-21: `EX 0 1 11 0 1. 90.` behaves as V = 1+90j, NOT a
    # 90-degree phase rotation. AFB's phasor V*exp(j*phi) (§5) therefore
    # maps to V*cos(phi) V*sin(phi).
    phi = math.radians(src.phase_deg)
    v_re = src.voltage_v * math.cos(phi)
    v_im = src.voltage_v * math.sin(phi)

    g = doc.ground
    ground_cards: list[str] = []
    if g.mode == "free":
        if g.layers:
            raise ModelGuardError("ground mode 'free' must carry no layers")
    elif g.mode == "perfect":
        ground_cards.append("GN 0")
    elif g.mode == "real":
        if len(g.layers) != 1:
            raise NotImplementedError(
                f"nec2c adapter spike: {len(g.layers)} ground layers — multi-layer "
                "ground is also a refusal in the AFB reference solver (M2d+)"
            )
        eps = float(g.layers[0]["eps"])
        sigma_s_per_m = float(g.layers[0]["sigma_ms_per_m"]) * 1.0e-3
        if doc.setup.ground_impedance_mode == "pec":
            # MMANA/MININEC semantics (Z on the PEC image) = NEC perfect ground.
            ground_cards.append("GN 0")
        else:
            ground_cards.append(f"GN 2 0 0 0 {_num(eps)} {_num(sigma_s_per_m)}")
    else:  # pragma: no cover - schema-enum guard upstream
        raise ModelGuardError(f"unknown ground mode {g.mode!r}")

    lines = [
        "# AntFieldBench nec2c card — external NEC-2 engine adapter (M2e spike)",
        "# dialect reference: src/antfieldbench/solver/nec2c/cardgen.py docstring",
        *cards,
        "GE",
        # command cards MUST follow GE (geometry reader consumes everything
        # before it — verified empirically, see this module's docstring)
        *ground_cards,
        "EX 0"
        f" {wire_numbers[src_key]} {pulse_idx} 0"
        f" {_num(v_re)} {_num(v_im)}",
        f"FR 0 1 0 0 {_num(freq / 1.0e6)}",
        # one-sample far field: forces nec2c 1.3.x to execute and punch
        "RP 0 1 1 0 0 0 0 0",
        "EN",
    ]
    return "\n".join(lines) + "\n"
