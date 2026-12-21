"""Derived observables — the NUMERICAL_CONVENTIONS §8 freeze (M2).

§8 (PROPOSED at M1) is frozen here with the field engine:

- **SWR** from Zin and ``setup.zref_ohm``: standard ``|Γ|`` formula,
  ``Γ = (Z − Z_ref)/(Z + Z_ref)`` (series convention, one-port feed).
  Passive systems guarantee ``|Γ| ≤ 1``; ``|Γ| ≥ 1`` (active feed or
  numerical edge) returns ``+inf`` — never a fabricated finite number.
- **Gain**: ``Ga`` in dBi referenced to **accepted power** with real-ground
  losses included (§8 rule). Peak-phasor far-field pattern amplitude ``F``
  [V] gives ``U = |F|²/(2 η₀)`` [W/sr] and
  ``Ga = 10 log10(4π U / P_acc)`` with ``P_acc = ½ |I_feed|² Re(Zin)`` —
  for lossless antennas ``P_acc`` equals the radiated power, so the number
  coincides with the directivity; with loads or real-ground loss it is the
  true gain (efficiency included). ``dBd = Ga − 2.15 dB`` (the MMANA rule;
  the *hiding* of dBd when ground is modeled is a presentation rule for the
  M8 reports, not a numeric one).
- **F/B**: max forward gain minus max gain within the configurable rear
  sector (default ``setup.fb_rear_sector_deg = 120``). Forward direction =
  the global gain maximum; the rear sector is the cone of
  ``sector/2`` around the opposite direction. An empty rear sector (sparse
  grids) yields ``None`` — honest, never approximated.
- **Polarization decomposition**: V = |F_θ| (meridional; vertical at the
  horizon), H = |F_φ| (azimuthal; horizontal everywhere) — the spherical
  basis decomposition, frozen with ``FieldDataset`` (PLAN.md §9). Per-
  component gains use the same accepted-power reference. The far-field CSV
  "V+H" column is the power sum ``sqrt(|F_θ|² + |F_φ|²)`` (total-pol gain),
  never the magnitude sum.

All functions are pure (arrays in → arrays/floats out); no solver imports.
"""
from __future__ import annotations

import math

import numpy as np

from ..constants import ETA0

#: dB between dBi and dBd (dipole reference) — §8 freeze
DBI_TO_DBD = 2.15

#: default rear sector for F/B [degrees] (schema setup.fb_rear_sector_deg)
DEFAULT_REAR_SECTOR_DEG = 120.0


def reflection_coefficient(zin: complex, zref_ohm: float) -> complex:
    """One-port reflection coefficient Γ = (Z − Z_ref)/(Z + Z_ref)."""
    z = complex(zin)
    zr = float(zref_ohm)
    if not math.isfinite(zr) or zr <= 0.0:
        raise ValueError(f"zref_ohm must be finite and > 0, got {zref_ohm!r}")
    if not (math.isfinite(z.real) and math.isfinite(z.imag)):
        raise ValueError(f"zin must be finite, got {zin!r}")
    denom = z + zr
    if denom == 0.0:
        raise ValueError(f"reflection coefficient singular at Z = -Z_ref ({z!r})")
    return (z - zr) / denom


def swr_from_zin(zin: complex, zref_ohm: float) -> float:
    """Voltage standing-wave ratio from Zin; ``+inf`` when ``|Γ| ≥ 1`` (§8)."""
    z = complex(zin)
    zr = float(zref_ohm)
    if not math.isfinite(zr) or zr <= 0.0:
        raise ValueError(f"zref_ohm must be finite and > 0, got {zref_ohm!r}")
    if not (math.isfinite(z.real) and math.isfinite(z.imag)):
        raise ValueError(f"zin must be finite, got {zin!r}")
    if z + zr == 0.0:
        return math.inf
    gamma = abs((z - zr) / (z + zr))
    if gamma >= 1.0:
        return math.inf
    return (1.0 + gamma) / (1.0 - gamma)


def dbd_from_ga(ga_dbi: float) -> float:
    """dBd = Ga − 2.15 dB (§8, MMANA rule)."""
    return float(ga_dbi) - DBI_TO_DBD


def gain_dbi(f_theta: np.ndarray, f_phi: np.ndarray, p_ref_w: float) -> np.ndarray:
    """Total-power gain ``Ga`` [dBi] per sample from pattern components.

    ``Ga = 10 log10(4π (|F_θ|² + |F_φ|²) / (2 η₀ P_ref))`` — peak-phasor
    convention (§3/§8). ``p_ref_w`` is the **accepted power** (§8 rule; for
    lossless antennas it equals the radiated power). Zero fields give
    ``-inf`` (logged, never clamped).
    """
    if not (math.isfinite(p_ref_w) and p_ref_w > 0.0):
        raise ValueError(f"p_ref_w must be finite and > 0, got {p_ref_w!r}")
    ft = np.asarray(f_theta, dtype=np.complex128)
    fp = np.asarray(f_phi, dtype=np.complex128)
    if ft.shape != fp.shape:
        raise ValueError(f"component shape mismatch: {ft.shape} vs {fp.shape}")
    total2 = np.abs(ft) ** 2 + np.abs(fp) ** 2
    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(4.0 * math.pi * total2 / (2.0 * ETA0 * p_ref_w))


def component_gain_dbi(f_component: np.ndarray, p_ref_w: float) -> np.ndarray:
    """Gain [dBi] of one polarization component (V = |F_θ| or H = |F_φ|).

    Same accepted-power reference as :func:`gain_dbi` (§8).
    """
    if not (math.isfinite(p_ref_w) and p_ref_w > 0.0):
        raise ValueError(f"p_ref_w must be finite and > 0, got {p_ref_w!r}")
    comp = np.asarray(f_component, dtype=np.complex128)
    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(4.0 * math.pi * np.abs(comp) ** 2 / (2.0 * ETA0 * p_ref_w))


def max_gain_and_direction(
    gain_dbi_values: np.ndarray, valid: np.ndarray
) -> tuple[float, int]:
    """Global maximum gain over valid samples; returns ``(value, flat index)``.

    All-invalid input raises ``ValueError`` (honest, never a fabricated
    maximum). A maximum of ``-inf`` (null pattern) is returned as-is with
    the index of the first valid sample.
    """
    g_arr = np.asarray(gain_dbi_values, dtype=float)
    v_arr = np.asarray(valid, dtype=bool)
    if g_arr.shape != v_arr.shape:
        raise ValueError(f"gain/valid shape mismatch: {g_arr.shape} vs {v_arr.shape}")
    g = g_arr.ravel()
    v = v_arr.ravel()
    if not v.any():
        raise ValueError("no valid samples — maximum gain undefined")
    valid_idx = np.flatnonzero(v)
    valid_vals = g[valid_idx]
    if np.isnan(valid_vals).any():
        raise ValueError("valid gain samples contain NaN")
    best_rel = int(np.argmax(valid_vals))
    idx = int(valid_idx[best_rel])
    return float(g[idx]), idx


def fb_ratio_db(
    gain_dbi_values: np.ndarray,
    valid: np.ndarray,
    rhats: np.ndarray,
    rear_sector_deg: float = DEFAULT_REAR_SECTOR_DEG,
    forward_index: int | None = None,
) -> float | None:
    """F/B [dB] = G(forward max) − max G(rear sector), §8.

    Forward direction = global gain maximum (or ``forward_index`` override).
    Rear sector = valid samples whose direction lies within
    ``rear_sector_deg / 2`` of the *opposite* direction. ``None`` when the
    sector contains no valid sample (sparse grids) — honest, documented.
    """
    g = np.asarray(gain_dbi_values, dtype=float)
    v = np.asarray(valid, dtype=bool)
    rh = np.asarray(rhats, dtype=float)
    if not (g.shape == v.shape == (rh.shape[0],) and rh.shape == (g.size, 3)):
        raise ValueError("gain/valid/rhats shape mismatch")
    sector = float(rear_sector_deg)
    if not math.isfinite(sector) or not (0.0 < sector <= 360.0):
        raise ValueError(f"rear_sector_deg must lie in (0, 360], got {rear_sector_deg!r}")
    if forward_index is None:
        _gmax, forward_index = max_gain_and_direction(g, v)
    else:
        forward_index = int(forward_index)
        if not (0 <= forward_index < g.size):
            raise ValueError("forward_index out of range")
        if not v[forward_index]:
            raise ValueError("forward_index points to an invalid sample")
    g_fwd = g[forward_index]
    if not math.isfinite(g_fwd):
        return None  # null everywhere: F/B undefined
    r_fwd = rh[forward_index]
    cos_limit = math.cos(math.radians(sector / 2.0))
    anti = -r_fwd
    in_sector = v & ((rh @ anti) >= cos_limit - 1e-12)
    if not in_sector.any():
        return None
    g_rear_max = float(np.max(np.where(in_sector, g, -np.inf)))
    if not math.isfinite(g_rear_max):
        return None
    return g_fwd - g_rear_max


__all__ = [
    "DBI_TO_DBD",
    "DEFAULT_REAR_SECTOR_DEG",
    "component_gain_dbi",
    "dbd_from_ga",
    "fb_ratio_db",
    "gain_dbi",
    "max_gain_and_direction",
    "reflection_coefficient",
    "swr_from_zin",
]
