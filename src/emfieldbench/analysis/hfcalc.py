"""M8 HF component calculators (the Tools-menu parity surface).

Pure closed-form helpers — every formula is a public textbook identity
(transmission-line / lumped-element fundamentals), not MMANA-derived.
Inputs are guard-validated (finite, positive where physical) and the
results are plain floats the GUI shows and the tests pin against
hand-computed values.
"""
from __future__ import annotations

import math

__all__ = [
    "coax_z0_ohm",
    "dipole_halfwave_length_m",
    "electrical_length_deg",
    "frequency_hz",
    "lc_resonance_hz",
    "quarter_wave_z0_ohm",
    "wavelength_m",
]

C_M_S = 299_792_458.0


def _pos(name: str, v: float) -> float:
    v = float(v)
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {v!r}")
    return v


def wavelength_m(freq_hz: float) -> float:
    """Free-space wavelength [m] for f [Hz]."""
    return C_M_S / _pos("freq_hz", freq_hz)


def frequency_hz(wavelength_m_: float) -> float:
    """Frequency [Hz] for a free-space wavelength [m]."""
    return C_M_S / _pos("wavelength", wavelength_m_)


def electrical_length_deg(length_m: float, freq_hz: float,
                          velocity: float = 1.0) -> float:
    """Electrical length in degrees (guided wavelength λ_g = v·λ₀)."""
    v = _pos("velocity factor", velocity)
    if v > 1.0:
        raise ValueError(f"velocity factor must be <= 1, got {v!r}")
    return 360.0 * _pos("length", length_m) / (v * wavelength_m(freq_hz))


def lc_resonance_hz(l_uH: float, c_pF: float) -> float:
    """Series/parallel LC resonance [Hz] for L [µH], C [pF]."""
    l_h = _pos("l_uH", l_uH) * 1e-6
    c_f = _pos("c_pF", c_pF) * 1e-12
    return 1.0 / (2.0 * math.pi * math.sqrt(l_h * c_f))


def quarter_wave_z0_ohm(z_in_ohm: float, z_load_ohm: float) -> float:
    """QWT impedance: Z0 = sqrt(Z_in * Z_load) (both [ohm])."""
    return math.sqrt(_pos("z_in_ohm", z_in_ohm)
                     * _pos("z_load_ohm", z_load_ohm))


def coax_z0_ohm(d_inner_mm: float, d_outer_mm: float,
                eps_r: float = 2.3) -> float:
    """Coax characteristic impedance [ohm], public textbook form

        Z0 = 59.96 ln(D/d) / sqrt(eps_r)   (equivalently 138 log10(D/d))

    D = inner diameter of the outer conductor, d = outer diameter of the
    inner conductor [mm]. Valid only for D > d (annular geometry).
    """
    inner = _pos("d_inner_mm", d_inner_mm)
    outer = _pos("d_outer_mm", d_outer_mm)
    e = _pos("eps_r", eps_r)
    if outer <= inner:
        raise ValueError(
            f"coax needs outer > inner diameter, got D={outer!r} "
            f"<= d={inner!r}")
    return 59.96 * math.log(outer / inner) / math.sqrt(e)


def dipole_halfwave_length_m(freq_hz: float, k: float = 0.47) -> float:
    """Half-wave dipole length L = k·λ (shortening factor k, typical
    0.45–0.49 for wire dipoles; the honest default 0.47 — the exact k
    depends on wire radius and is what a real solve like AFB's
    optimizer finds, e.g. measured 0.4745 λ for r = 1 mm at 14.05 MHz,
    docs/CLI_REFERENCE.md optimize section)."""
    kk = float(k)
    if not math.isfinite(kk) or kk < 0.3 or kk > 0.5:
        raise ValueError(
            f"shortening factor k must be finite and in [0.3, 0.5], got {kk!r}")
    return kk * wavelength_m(freq_hz)
