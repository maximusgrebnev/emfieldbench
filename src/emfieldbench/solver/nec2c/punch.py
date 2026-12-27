"""Parse nec2c punch output into canonical quantities (Zin, segment currents).

Sections consumed (nec2c 1.3.x layout; verified against live output on
2026-12-20):

* ``ANTENNA INPUT PARAMETERS`` — one numeric row per source:
  ``tag seg V_r V_i I_r I_i Z_r Z_i Y_r Y_i P`` -> Zin = Z_r + j Z_i
  (delta-gap V/I semantics, same convention family as AFB M1 §5);
* ``CURRENTS AND LOCATION`` — rows ``seg tag x y z dl I_r I_i |I| phase``
  -> complex segment currents in NEC segment order (= GW card order,
  = AFB document wire order).

nec2c prints ``NAN`` rows when its banded solver meets a singular matrix
(observed for ``GN 0`` PEC images of very low horizontal wires, where
the image term nearly cancels the direct term — an engine limitation,
documented in docs/NEC_ADAPTER.md). Those become
:class:`Nec2cPunchError`, never a silent NaN ``Solution``.
"""
from __future__ import annotations

import math

import numpy as np


class Nec2cPunchError(RuntimeError):
    """Punch output is missing, malformed, or numerically broken."""


def _floats(line: str) -> list[float]:
    return [float(tok) for tok in line.split()]


def parse_punch_full(
    text: str, *, expected_segments: int | None = None
) -> tuple[complex, list[complex], np.ndarray]:
    """Return ``(zin, zin_per_source, currents)`` from nec2c punch ``text``."""
    lines = text.splitlines()

    zins: list[complex] = []
    for i, line in enumerate(lines):
        if "ANTENNA INPUT PARAMETERS" in line:
            for row in lines[i + 3 :]:
                if not row.strip():
                    if zins:
                        break
                    continue
                toks = row.split()
                if len(toks) >= 8 and toks[0].isdigit():
                    try:
                        z_row = complex(float(toks[6]), float(toks[7]))
                    except ValueError as exc:
                        raise Nec2cPunchError(
                            f"malformed impedance row in nec2c punch: {row!r}"
                        ) from exc
                    if not (math.isfinite(z_row.real) and math.isfinite(z_row.imag)):
                        raise Nec2cPunchError(
                            f"nec2c returned a non-finite Zin ({z_row!r}) — "
                            "singular matrix or invalid ground card; see docs/NEC_ADAPTER.md"
                        )
                    zins.append(z_row)
                elif zins:
                    break
            break
    if not zins:
        tail = "\n".join(lines[-6:]).strip()
        raise Nec2cPunchError(
            "no impedance row in nec2c punch output — the run aborted or the "
            f"card dialect drifted; output tail:\n{tail}"
        )
    zin = zins[0]

    currents: list[complex] = []
    start = None
    for i, line in enumerate(lines):
        if "CURRENTS AND LOCATION" in line:
            start = i
            break
    if start is not None:
        seen_rows = False
        for row in lines[start + 4 :]:
            stripped = row.strip()
            if not stripped:
                if seen_rows:
                    break
                continue
            toks = stripped.split()
            if len(toks) >= 9 and toks[0].isdigit():
                seen_rows = True
                try:
                    cur = complex(float(toks[6]), float(toks[7]))
                except ValueError as exc:
                    raise Nec2cPunchError(
                        f"malformed current row on segment {toks[0]}: {row!r}"
                    ) from exc
                if not (math.isfinite(cur.real) and math.isfinite(cur.imag)):
                    raise Nec2cPunchError(
                        f"non-finite current on segment {toks[0]} ({cur!r}) — "
                        "singular nec2c matrix, see docs/NEC_ADAPTER.md"
                    )
                currents.append(cur)
            elif seen_rows:
                break
    arr = np.asarray(currents, dtype=np.complex128)
    if expected_segments is not None and arr.size != expected_segments:
        raise Nec2cPunchError(
            f"current table has {arr.size} segments, card declared "
            f"{expected_segments} — punch/card mismatch"
        )
    return zin, zins, arr


def parse_punch(
    text: str, *, expected_segments: int | None = None
) -> tuple[complex, np.ndarray]:
    """Return ``(zin, currents)`` from nec2c punch ``text``."""
    zin, _zins, arr = parse_punch_full(text, expected_segments=expected_segments)
    return zin, arr
