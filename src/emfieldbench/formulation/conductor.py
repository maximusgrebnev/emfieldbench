"""Conductor skin-effect loss models for thin wires and 3D metallic surfaces.

Provides:
- :data:`WIRE_MATERIALS`: canonical conductor conductivity presets [S/m]
  (``None`` denotes lossless PEC).
- :func:`wire_internal_impedance_per_m`: exact solid round-wire internal
  impedance :math:`Z'_{\\text{int}}(\\omega)` [ohm/m] via Kelvin/Bessel
  :math:`I_0(\\gamma a) / I_1(\\gamma a)` (Schelkunoff / NEC-2 ``LD 5`` class),
  with a seamless high-frequency asymptotic for :math:`|\\gamma a| > 25`.
- :func:`surface_sheet_impedance`: plane-wave metallic surface impedance
  :math:`Z_s(\\omega) = (1 + j)\\sqrt{\\omega \\mu_0 / (2\\sigma)}` [ohm/sq]
  for full-wave 3D RWG metallic sheets.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import iv

from ..constants import MU0

#: Canonical material presets: code -> conductivity [S/m] (``None`` = PEC).
WIRE_MATERIALS: dict[str, float | None] = {
    "pec": None,
    "copper": 5.80e7,
    "aluminum": 3.50e7,
    "brass": 1.50e7,
    "steel": 1.40e6,
}

#: Ordered display sequence of built-in wire / surface conductor materials.
WIRE_MATERIAL_ORDER: tuple[str, ...] = (
    "pec",
    "copper",
    "aluminum",
    "brass",
    "steel",
)


def material_key_for_conductivity(sigma: float | None) -> str:
    """Return the closest named material key (or ``'custom'``)."""
    if sigma is None:
        return "pec"
    val = float(sigma)
    for key, ref in WIRE_MATERIALS.items():
        if ref is not None and abs(val - ref) / ref < 1.0e-3:
            return key
    return "custom"


def wire_internal_impedance_per_m(
    radii: np.ndarray, omega: float, sigma: float | None
) -> np.ndarray:
    """Exact solid cylindrical wire internal impedance ``Z'_int`` [ohm/m].

    Uses ``(gamma / (2 pi a sigma)) * I_0(gamma a) / I_1(gamma a)`` with
    ``gamma = sqrt(j omega mu_0 sigma)``. Smoothly bridges DC resistance
    ``1 / (pi a^2 sigma)`` and RF skin-effect impedance
    ``(1 + j) R_s / (2 pi a)`` without overflow at high ``|gamma a|``.
    """
    r = np.asarray(radii, dtype=np.float64)
    if sigma is None or sigma <= 0.0:
        return np.zeros(r.shape, dtype=np.complex128)
    gamma = complex(np.sqrt(1j * float(omega) * MU0 * float(sigma)))
    ga = gamma * r
    out = np.empty(r.shape, dtype=np.complex128)
    hi = np.abs(ga) > 25.0
    if np.any(hi):
        z = ga[hi]
        ratio = 1.0 + 0.5 / z + 0.375 / (z * z) + 0.375 / (z * z * z)
        out[hi] = (gamma / (2.0 * math.pi * r[hi] * float(sigma))) * ratio
    if np.any(~hi):
        z = ga[~hi]
        out[~hi] = (
            (gamma / (2.0 * math.pi * r[~hi] * float(sigma)))
            * (iv(0, z) / iv(1, z))
        )
    return out


def surface_sheet_impedance(omega: float, sigma: float | None) -> complex:
    """Metallic surface impedance ``Z_s = (1 + j) * sqrt(omega mu0 / (2 sigma))`` [ohm]."""
    if sigma is None or sigma <= 0.0:
        return 0.0j
    rs = math.sqrt(float(omega) * MU0 / (2.0 * float(sigma)))
    return complex(rs, rs)


__all__ = [
    "WIRE_MATERIALS",
    "WIRE_MATERIAL_ORDER",
    "material_key_for_conductivity",
    "surface_sheet_impedance",
    "wire_internal_impedance_per_m",
]
