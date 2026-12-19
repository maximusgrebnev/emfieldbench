"""Radiation-power integral — frozen validation recipe (NUMERICAL_CONVENTIONS §8).

Full-sphere integral of |N_perp|^2 for pulse-segment currents:

    P = (k^2 eta0 / 32 pi^2) * sum w * |N_perp|^2

Quadrature: 400-pt Gauss-Legendre in cos(theta) in [-1, 1] (**weights NOT
halved** — halving them was a real prototype bug, §11 #11) x 720-pt phi.
Validated: infinitesimal-dipole oracle 0.078897 vs 0.078957; power-balance
gate 2 P_rad = Re(Zin) closes to <= 6.6e-5 ohm (dipole N=641), <= 3.6e-8
(loop), <= 3.3e-5 ohm (monopole arm+image) — docs/M1_VALIDATION.md.

Gate semantics (frozen):
- free space: current vector normalized to I_feed = 1 A; gate
  ``2 P_rad == Re(Zin)``;
- PEC monopole: integrate over the **combined arm + z-mirrored image**
  segments (image parametrisation amplitude -I); gate
  ``P_full(arm+image) == Re(Zin_mono)``. The "upper hemisphere of the real
  arm only" variant is REFUTED (§11 #6) — do not reintroduce it.
"""
from __future__ import annotations

import math

import numpy as np

from ..constants import ETA0

#: Gauss-Legendre nodes/weights for cos(theta) in [-1, 1] (400 pt)
_COS_X, _COS_W = np.polynomial.legendre.leggauss(400)
#: azimuthal sample count and weight
_N_PHI = 720
_PHI = (np.arange(_N_PHI) + 0.5) * (2.0 * math.pi / _N_PHI)
_W_PHI = 2.0 * math.pi / _N_PHI

#: unit vectors on the sphere, flattened (400*720, 3), and quadrature weights
_RHAT = None
_WFLAT = None


def _sphere_grids() -> tuple[np.ndarray, np.ndarray]:
    """Lazy (rh, w) grids: rh (M, 3) unit vectors, w (M,) weights."""
    global _RHAT, _WFLAT
    if _RHAT is None:
        ct = _COS_X[:, None] * np.ones((1, _N_PHI))
        cp = np.ones((_COS_X.size, 1)) * np.cos(_PHI)[None, :]
        sp = np.ones((_COS_X.size, 1)) * np.sin(_PHI)[None, :]
        st = np.sqrt(np.clip(1.0 - ct * ct, 0.0, None))
        rhat = np.stack([st * cp, st * sp, ct], axis=-1)
        _RHAT = rhat.reshape(-1, 3)
        _WFLAT = np.outer(_COS_W, np.full(_N_PHI, _W_PHI)).reshape(-1)
    return _RHAT, _WFLAT


def radiation_power(
    seg_a: np.ndarray, seg_b: np.ndarray, currents: np.ndarray, k: float
) -> float:
    """Full-sphere radiated power [W] for segment currents (peak phasors).

    Parameters
    ----------
    seg_a, seg_b : (N, 3) — segment start/end points [m] (solve order).
    currents : (N,) complex128 — segment currents [A]; for the power gate
        normalize to I_feed = 1 A first (free space) or use the combined
        arm+image vector for PEC monopoles.
    k : float — free-space wavenumber [rad/m].

    Returns
    -------
    float — radiated power [W], always finite and >= 0 (explicit check).
    """
    rh, w = _sphere_grids()
    n = seg_a.shape[0]
    if currents.shape[0] != n:
        raise ValueError(f"currents length {currents.shape[0]} != segments {n}")

    nvec = np.zeros((rh.shape[0], 3), dtype=np.complex128)
    for i in range(n):
        pa = seg_a[i]
        d = seg_b[i] - pa
        seg_len = float(np.linalg.norm(d))
        t = d / seg_len
        ph_a = 1j * k * (rh @ pa)
        ph_b = 1j * k * (rh @ (pa + d))
        kd = rh @ t
        near_axial = np.abs(kd) > 1e-12
        # exact pulse-segment radiation integral; axial limit exp(ph_a)*L
        integ = np.where(
            near_axial,
            (np.exp(ph_b) - np.exp(ph_a))
            / (1j * k * np.where(near_axial, kd, 1.0)),
            seg_len * np.exp(ph_a),
        )
        nvec += currents[i] * integ[:, None] * t[None, :]

    n_dot = np.sum(nvec * rh, axis=1)
    n_perp2 = np.sum(np.abs(nvec) ** 2, axis=1) - np.abs(n_dot) ** 2
    power = (k * k * ETA0 / (32.0 * math.pi**2)) * float(np.real(np.dot(n_perp2, w)))
    if not math.isfinite(power) or power < 0.0:
        raise ValueError(f"radiation power invalid: {power!r}")
    return power


__all__ = ["radiation_power"]
