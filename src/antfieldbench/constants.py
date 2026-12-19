"""Physical constants and unit helpers (SI).

See docs/NUMERICAL_CONVENTIONS.md §2 for the frozen conventions.
``C0`` is exact by SI definition; ``MU0``/``EPS0``/``ETA0`` follow the
post-2019 SI (``MU0 = 4e-7 * pi`` kept as the conventional value).
"""
from __future__ import annotations

import math

C0 = 299_792_458.0  # m/s, exact (SI definition of the metre)
MU0 = 4e-7 * math.pi  # H/m (conventional value)
EPS0 = 1.0 / (MU0 * C0 * C0)  # F/m
ETA0 = MU0 * C0  # vacuum impedance, ≈ 376.730313412 Ω


def _positive_freq(freq_hz: float) -> float:
    if not math.isfinite(freq_hz) or freq_hz <= 0.0:
        raise ValueError(f"frequency must be finite and > 0, got {freq_hz!r}")
    return float(freq_hz)


def lambda0(freq_hz: float) -> float:
    """Free-space wavelength [m] at ``freq_hz``."""
    return C0 / _positive_freq(freq_hz)


def k0(freq_hz: float) -> float:
    """Free-space wavenumber [rad/m] at ``freq_hz``."""
    return 2.0 * math.pi / lambda0(freq_hz)


def freq_from_lambda(length_m: float) -> float:
    """Frequency [Hz] of a free-space wavelength ``length_m`` [m]."""
    if not math.isfinite(length_m) or length_m <= 0.0:
        raise ValueError(f"length must be finite and > 0, got {length_m!r}")
    return C0 / float(length_m)
