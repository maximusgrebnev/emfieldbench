"""Current/charge hotspots via wire continuity — AFB-03 §5 (pure headless).

Relative charge density per segment from the finite-volume continuity
equation on each wire's own segment slice (never differentiate across a
wire boundary):

    q_n ∝ | (1/ω) · ΔĪ_n / Δl_n |

with interface currents ``I_half[i] = ½ (I[i] + I[i+1])`` and open-circuit
boundaries ``I_{-1/2} = I_{k-1/2} = 0`` at the wire ends. Consequences
(frozen sanity checks): a uniform current gives ``q == 0`` everywhere
interior and maxima at the ends; a cosine half-wave dipole gives ``q == 0``
at the centre and maxima at the two ends.

Values are **relative** (proportional to |q|) — never presented as absolute
C/m. Pure module: no PySide6/PyQt/pyvista/matplotlib imports.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..discretization.segment import DiscretizedModel


@dataclass(frozen=True)
class Hotspot:
    """One hotspot pin: wire (schema wire id), pulse label, segment, value."""

    wire: int
    pulse: str
    segment_index: int
    kind: str  # "current" | "charge"
    value: float
    location_m: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "wire": int(self.wire),
            "pulse": self.pulse,
            "segment_index": int(self.segment_index),
            "kind": self.kind,
            "value": float(self.value),
            "location_m": dict(self.location_m),
        }


@dataclass(frozen=True)
class HotspotReport:
    """Per-segment arrays plus the selected current/charge hotspots."""

    charge_density: np.ndarray
    current_mag: np.ndarray
    current_hotspots: tuple[Hotspot, ...]
    charge_hotspots: tuple[Hotspot, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "charge_density": [float(v) for v in self.charge_density],
            "current_mag": [float(v) for v in self.current_mag],
            "current_hotspots": [h.to_dict() for h in self.current_hotspots],
            "charge_hotspots": [h.to_dict() for h in self.charge_hotspots],
        }


def _pulse_label(local_idx: int, seg_count: int) -> str:
    """MMANA pulse label for a 0-based local segment index (§5 semantics)."""
    if seg_count == 1 or (seg_count % 2 == 1 and local_idx == seg_count // 2):
        return "C0"
    if local_idx == 0:
        return "B0"
    if local_idx == seg_count - 1:
        return "E0"
    if seg_count % 2 == 1:
        off = local_idx - (seg_count // 2)
        return f"C{off:+d}" if off > 0 else f"C{off}"
    return f"B{local_idx}"


def _validate_currents(model: DiscretizedModel, currents: np.ndarray) -> np.ndarray:
    """Shared validation: 1D (or ravelable), exact length, finite, omega > 0."""
    n = model.n_segments
    if n <= 0:
        raise ValueError("model has no segments — charge density undefined")
    arr = np.asarray(currents, dtype=np.complex128)
    if arr.ndim != 1:
        arr = arr.ravel()
    if arr.shape[0] != n:
        raise ValueError(
            f"currents length {arr.shape[0]} != model.n_segments {n}"
        )
    if not np.all(np.isfinite(arr.real)) or not np.all(np.isfinite(arr.imag)):
        raise ValueError("currents contain non-finite values")
    omega = float(model.omega)
    if not math.isfinite(omega) or omega <= 0.0:
        raise ValueError(f"model.omega must be finite and > 0, got {model.omega!r}")
    return arr


def complex_charge_density_per_wire(
    model: DiscretizedModel, currents: np.ndarray
) -> np.ndarray:
    """Complex relative linear charge phasor ``q_n = (j / ω) ΔI_n / Δl_n`` per
    segment from finite-volume continuity, strictly per wire (open boundaries
    ``I_{±1/2} = 0`` at wire ends)."""
    i_arr = _validate_currents(model, currents)
    omega = float(model.omega)
    q = np.zeros(model.n_segments, dtype=np.complex128)

    for slot in range(len(model.wires)):
        mask = model.wire_of == slot
        idx = np.flatnonzero(mask)
        i_w = i_arr[idx]
        dl_w = np.asarray(model.lengths[idx], dtype=np.float64)
        k = idx.shape[0]
        if k == 1:
            q[idx[0]] = (1j * i_w[0]) / (omega * dl_w[0])
            continue
        i_half = 0.5 * (i_w[:-1] + i_w[1:])  # complex interface currents, length k-1
        # segment 0: open start boundary I_{-1/2} = 0
        q[idx[0]] = (1j * i_half[0]) / (omega * dl_w[0])
        # interior segments
        if k > 2:
            interior = i_half[1:] - i_half[:-1]
            q[idx[1 : k - 1]] = (1j * interior) / (omega * dl_w[1 : k - 1])
        # segment k-1: open end boundary I_{k-1/2} = 0
        q[idx[k - 1]] = (-1j * i_half[k - 2]) / (omega * dl_w[k - 1])
    return q


def charge_density_per_wire(
    model: DiscretizedModel, currents: np.ndarray
) -> np.ndarray:
    """Relative |q| per segment from finite-volume continuity, per wire.

    Each wire's slice is differentiated strictly within the wire (open
    boundaries ``I_{±1/2} = 0`` at the wire ends); never across a wire
    boundary. Returns a float64 array of shape ``(model.n_segments,)``.
    """
    return np.abs(complex_charge_density_per_wire(model, currents)).astype(
        np.float64, copy=False
    )


def _local_maxima(vals: np.ndarray) -> list[int]:
    """Per-wire local maxima (positive values), flat plateaus deduplicated
    by taking the plateau centre."""
    k = vals.shape[0]
    out: list[int] = []
    if k == 1:
        if vals[0] > 0.0:
            out.append(0)
        return out
    i = 0
    while i < k:
        v = vals[i]
        # extend a flat plateau
        j = i
        while j + 1 < k and vals[j + 1] == v:
            j += 1
        left_ok = i == 0 or v >= vals[i - 1]
        right_ok = j == k - 1 or v >= vals[j + 1]
        if v > 0.0 and left_ok and right_ok:
            out.append((i + j) // 2)
        i = j + 1
    return out


def _make_hotspot(
    model: DiscretizedModel,
    slot: int,
    local_idx: int,
    global_idx: int,
    kind: str,
    value: float,
) -> Hotspot:
    ws = model.wires[slot]
    mid = model.mids[global_idx]
    return Hotspot(
        wire=int(ws.wire_id),
        pulse=_pulse_label(local_idx, ws.seg_count),
        segment_index=int(global_idx),
        kind=kind,
        value=float(value),
        location_m={"x": float(mid[0]), "y": float(mid[1]), "z": float(mid[2])},
    )


def _select_top(
    model: DiscretizedModel,
    vals: np.ndarray,
    kind: str,
    top_n: int,
) -> tuple[Hotspot, ...]:
    """Top-n local maxima (value desc, segment_index asc tie-break); fill
    remaining slots from top global segments not yet selected."""
    candidates: list[tuple[float, int, int, int]] = []  # (value, seg_idx, slot, local)
    offset = 0
    for slot, ws in enumerate(model.wires):
        k = ws.seg_count
        slice_vals = vals[offset : offset + k]
        for local_idx in _local_maxima(slice_vals):
            candidates.append((float(slice_vals[local_idx]), offset + local_idx, slot, local_idx))
        offset += k

    candidates.sort(key=lambda c: (-c[0], c[1]))
    selected: list[tuple[float, int, int, int]] = []
    chosen_idx: set[int] = set()
    for cand in candidates:
        if len(selected) >= top_n:
            break
        selected.append(cand)
        chosen_idx.add(cand[1])

    if len(selected) < top_n and vals.size > 0 and np.any(vals > 0.0):
        order = np.argsort(-vals, kind="stable")
        for gi in order:
            if len(selected) >= top_n:
                break
            gi = int(gi)
            if gi in chosen_idx or vals[gi] <= 0.0:
                continue
            slot = int(model.wire_of[gi])
            local = gi - sum(w.seg_count for w in model.wires[:slot])
            selected.append((float(vals[gi]), gi, slot, local))
            chosen_idx.add(gi)

    return tuple(
        _make_hotspot(model, slot, local, gi, kind, value)
        for value, gi, slot, local in selected
    )


def find_hotspots(
    model: DiscretizedModel, currents: np.ndarray, *, top_n: int = 3
) -> HotspotReport:
    """Locate current/charge hotspots: top-n |I| and top-n |q| local maxima."""
    if not isinstance(top_n, (int, np.integer)) or int(top_n) < 1:
        raise ValueError(f"top_n must be an integer >= 1, got {top_n!r}")
    i_arr = _validate_currents(model, currents)
    q = charge_density_per_wire(model, i_arr)
    mag = np.abs(i_arr)
    return HotspotReport(
        charge_density=q,
        current_mag=mag,
        current_hotspots=_select_top(model, mag, "current", int(top_n)),
        charge_hotspots=_select_top(model, q, "charge", int(top_n)),
    )


__all__ = [
    "Hotspot",
    "HotspotReport",
    "charge_density_per_wire",
    "find_hotspots",
]
