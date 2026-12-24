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

#: supported polarization display / analysis modes
POLARIZATION_MODES: tuple[str, ...] = ("total", "v", "h", "rhcp", "lhcp", "ar")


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


def circular_components(
    f_theta: np.ndarray, f_phi: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """IEEE Std 145 circular polarization decomposition under ``e^{+jωt}``:

        F_RHCP = (F_θ + j F_φ) / √2,    F_LHCP = (F_θ − j F_φ) / √2

    Preserves total power identically: ``|F_RHCP|² + |F_LHCP|² == |F_θ|² + |F_φ|²``.
    """
    ft = np.asarray(f_theta, dtype=np.complex128)
    fp = np.asarray(f_phi, dtype=np.complex128)
    if ft.shape != fp.shape:
        raise ValueError(f"component shape mismatch: {ft.shape} vs {fp.shape}")
    inv_s2 = 1.0 / math.sqrt(2.0)
    f_rhcp = (ft + 1j * fp) * inv_s2
    f_lhcp = (ft - 1j * fp) * inv_s2
    return f_rhcp, f_lhcp


def axial_ratio_db(f_theta: np.ndarray, f_phi: np.ndarray) -> np.ndarray:
    """IEEE axial ratio ``AR [dB] = 20 log10((|F_R| + |F_L|) / ||F_R| − |F_L||)``.

    Returns values in ``[0, +inf]``: ``0 dB`` is pure circular polarization,
    ``<= 3 dB`` is standard CP quality, and ``+inf`` is pure linear (or null).
    """
    f_r, f_l = circular_components(f_theta, f_phi)
    a = np.abs(f_r)
    b = np.abs(f_l)
    num = a + b
    den = np.abs(a - b)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(den > 1e-15 * np.maximum(num, 1.0), num / den, np.inf)
        ar = np.where(num > 0.0, 20.0 * np.log10(np.maximum(ratio, 1.0)), np.inf)
    return ar


def polarization_gain_db(
    f_theta: np.ndarray,
    f_phi: np.ndarray,
    p_ref_w: float,
    pol: str = "total",
) -> np.ndarray:
    """Compute per-sample polarization pattern values for ``pol``:

    - ``"total"``: total gain [dBi]
    - ``"v"``: meridional / vertical ``E_θ`` gain [dBi]
    - ``"h"``: azimuthal / horizontal ``E_φ`` gain [dBi]
    - ``"rhcp"``: right-hand circular gain [dBic]
    - ``"lhcp"``: left-hand circular gain [dBic]
    - ``"ar"``: axial ratio [dB] in ``[0, +inf]``
    """
    mode = str(pol).strip().lower()
    if mode == "total":
        return gain_dbi(f_theta, f_phi, p_ref_w)
    if mode == "v":
        return component_gain_dbi(f_theta, p_ref_w)
    if mode == "h":
        return component_gain_dbi(f_phi, p_ref_w)
    if mode == "rhcp":
        f_r, _f_l = circular_components(f_theta, f_phi)
        return component_gain_dbi(f_r, p_ref_w)
    if mode == "lhcp":
        _f_r, f_l = circular_components(f_theta, f_phi)
        return component_gain_dbi(f_l, p_ref_w)
    if mode == "ar":
        return axial_ratio_db(f_theta, f_phi)
    raise ValueError(
        f"unknown polarization mode {pol!r}; expected one of {POLARIZATION_MODES}"
    )


def polarization_summary_at(
    f_theta: np.ndarray,
    f_phi: np.ndarray,
    p_ref_w: float,
    idx: int,
) -> dict[str, object]:
    """Polarization metrics & sense classification at sample index ``idx``."""
    ft = complex(np.asarray(f_theta, dtype=np.complex128).ravel()[idx])
    fp = complex(np.asarray(f_phi, dtype=np.complex128).ravel()[idx])
    ft_arr = np.array([ft], dtype=np.complex128)
    fp_arr = np.array([fp], dtype=np.complex128)
    f_r, f_l = circular_components(ft_arr, fp_arr)
    g_tot = float(gain_dbi(ft_arr, fp_arr, p_ref_w)[0])
    g_v = float(component_gain_dbi(ft_arr, p_ref_w)[0])
    g_h = float(component_gain_dbi(fp_arr, p_ref_w)[0])
    g_r = float(component_gain_dbi(f_r, p_ref_w)[0])
    g_l = float(component_gain_dbi(f_l, p_ref_w)[0])
    ar = float(axial_ratio_db(ft_arr, fp_arr)[0])
    mag_r = abs(complex(f_r[0]))
    mag_l = abs(complex(f_l[0]))
    mag_v = abs(ft)
    mag_h = abs(fp)

    if math.isfinite(ar) and ar <= 3.0:
        sense = "RHCP" if mag_r >= mag_l else "LHCP"
    elif math.isfinite(ar) and ar <= 15.0:
        sense = "Ellip (R)" if mag_r >= mag_l else "Ellip (L)"
    elif mag_v >= 2.0 * mag_h:
        sense = "Linear (V)"
    elif mag_h >= 2.0 * mag_v:
        sense = "Linear (H)"
    else:
        sense = "Linear (Slant)"

    xpd_cp = (
        abs(g_r - g_l)
        if (math.isfinite(g_r) and math.isfinite(g_l))
        else None
    )
    return {
        "g_total_dbi": g_tot if math.isfinite(g_tot) else None,
        "g_v_dbi": g_v if math.isfinite(g_v) else None,
        "g_h_dbi": g_h if math.isfinite(g_h) else None,
        "g_rhcp_dbic": g_r if math.isfinite(g_r) else None,
        "g_lhcp_dbic": g_l if math.isfinite(g_l) else None,
        "ar_db": ar if (math.isfinite(ar) and ar < 100.0) else None,
        "xpd_cp_db": xpd_cp,
        "sense": sense,
    }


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


def canonical_peak_index(
    gain_dbi_values: np.ndarray,
    valid: np.ndarray,
    zenith_deg: np.ndarray,
    azimuth_deg: np.ndarray,
    *,
    tol_db: float = 1e-4,
) -> tuple[float, int]:
    """Global maximum gain with deterministic tie-breaking for symmetric patterns.

    When multiple directions share the global peak within ``tol_db`` (e.g. a
    horizontal dipole's equatorial ring or a free-space Turnstile's ``±Z``
    poles):
    - If any tied peak lies away from the coordinate poles (``1° < θ < 179°``),
      prefer the direction closest to the horizon (``|θ − 90°|`` minimal, then
      ``φ`` minimal) so spherical ``V/H`` polarization avoids the pole
      coordinate singularity.
    - If all tied peaks are polar (``θ ≤ 1°`` or ``θ ≥ 179°``), prefer the
      ``+Z`` zenith (``θ`` minimal, then ``φ`` minimal).
    """
    gmax, raw_idx = max_gain_and_direction(gain_dbi_values, valid)
    if not math.isfinite(gmax):
        return gmax, raw_idx
    g = np.asarray(gain_dbi_values, dtype=float).ravel()
    v = np.asarray(valid, dtype=bool).ravel()
    zen = np.asarray(zenith_deg, dtype=float).ravel()
    az = np.asarray(azimuth_deg, dtype=float).ravel()
    tied = np.flatnonzero(v & (g >= gmax - tol_db))
    if tied.size <= 1:
        return gmax, raw_idx
    non_polar = tied[(zen[tied] > 1.0) & (zen[tied] < 179.0)]
    if non_polar.size > 0:
        best = int(
            min(
                non_polar,
                key=lambda k: (
                    round(abs(float(zen[k]) - 90.0), 6),
                    round(float(az[k]) % 360.0, 6),
                    -float(g[k]),
                ),
            )
        )
    else:
        best = int(
            min(
                tied,
                key=lambda k: (
                    round(float(zen[k]), 6),
                    round(float(az[k]) % 360.0, 6),
                    -float(g[k]),
                ),
            )
        )
    return float(g[best]), best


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
    "POLARIZATION_MODES",
    "axial_ratio_db",
    "canonical_peak_index",
    "circular_components",
    "component_gain_dbi",
    "dbd_from_ga",
    "fb_ratio_db",
    "gain_dbi",
    "max_gain_and_direction",
    "polarization_gain_db",
    "polarization_summary_at",
    "reflection_coefficient",
    "swr_from_zin",
]
