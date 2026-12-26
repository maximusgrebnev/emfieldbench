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
- M2d-A real ground (:func:`radiation_power_real_ground`): upper-hemisphere
  integral of the D-weighted pattern ``N_dir + D(r).N_img_pec`` — the
  physical radiated power; no closure gate against the PEC-image Zin
  (ground absorption is not in it), balance stays honestly > 0 (§8).
"""
from __future__ import annotations

import math
import threading
from collections.abc import Callable

import numpy as np

from ..constants import ETA0
from ..core.native_rust import rust_wire_far_field_nvec, rust_wire_radiation_power_sum
from ..core.parallel import parallel_for_ranges
from .ground import far_field_specular_weights, field_dyad_apply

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


def _pattern_vector(
    seg_a: np.ndarray,
    seg_b: np.ndarray,
    currents: np.ndarray,
    rh: np.ndarray,
    k: float,
    *,
    progress_cb: Callable[[float], None] | None = None,
) -> np.ndarray:
    """Pattern vector ``N(r)`` (M, 3) for segment currents — chunked BLAS
    vectorization of the frozen per-segment midpoint-factored radiation
    integral, shared by the full-sphere recipe and the M2d-A upper-hemisphere
    real-ground variant (machine-epsilon identical to the scalar loop).
    """
    n = seg_a.shape[0]
    if currents.shape[0] != n:
        raise ValueError(f"currents length {currents.shape[0]} != segments {n}")

    m = rh.shape[0]
    nvec = np.zeros((m, 3), dtype=np.complex128)
    if m == 0 or n == 0:
        if progress_cb is not None:
            progress_cb(1.0)
        return nvec

    d = seg_b - seg_a
    lengths = np.linalg.norm(d, axis=1)
    tans = d / lengths[:, None]
    mids = 0.5 * (seg_a + seg_b)
    inv_2pi = 1.0 / (2.0 * math.pi)
    kl_inv2pi = (k * inv_2pi) * lengths
    scaled_tans = (currents * lengths)[:, None] * tans

    nvec_rust = rust_wire_far_field_nvec(rh, mids, tans, kl_inv2pi, scaled_tans, k)
    if nvec_rust is not None:
        if progress_cb is not None:
            progress_cb(1.0)
        return nvec_rust

    chunk = max(256, min(4096, (1 << 19) // max(n, 1)))
    prog_lock = threading.Lock()
    done_dirs = 0

    def _run_chunk(start: int, stop: int) -> None:
        nonlocal done_dirs
        rh_c = rh[start:stop]
        kd = rh_c @ tans.T
        km = (k * rh_c) @ mids.T
        weights = np.exp(1j * km) * np.sinc(kd * kl_inv2pi[None, :])
        nvec[start:stop] = weights @ scaled_tans
        if progress_cb is not None:
            with prog_lock:
                done_dirs += stop - start
                progress_cb(done_dirs / m)

    parallel_for_ranges(m, chunk, _run_chunk, min_blocks=2)
    return nvec


def radiation_power(
    seg_a: np.ndarray,
    seg_b: np.ndarray,
    currents: np.ndarray,
    k: float,
    *,
    progress_cb: Callable[[float], None] | None = None,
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
    if n > 0 and rh.shape[0] > 0:
        d = seg_b - seg_a
        lengths = np.linalg.norm(d, axis=1)
        tans = d / lengths[:, None]
        mids = 0.5 * (seg_a + seg_b)
        inv_2pi = 1.0 / (2.0 * math.pi)
        kl_inv2pi = (k * inv_2pi) * lengths
        scaled_tans = (currents * lengths)[:, None] * tans
        p_sum = rust_wire_radiation_power_sum(
            rh, w, mids, tans, kl_inv2pi, scaled_tans, k
        )
        if p_sum is not None:
            if progress_cb is not None:
                progress_cb(1.0)
            power = (k * k * ETA0 / (32.0 * math.pi**2)) * p_sum
            if not math.isfinite(power) or power < 0.0:
                raise ValueError(f"radiation power invalid: {power!r}")
            return power

    nvec = _pattern_vector(seg_a, seg_b, currents, rh, k, progress_cb=progress_cb)

    n_dot = np.sum(nvec * rh, axis=1)
    n_perp2 = np.sum(np.abs(nvec) ** 2, axis=1) - np.abs(n_dot) ** 2
    power = (k * k * ETA0 / (32.0 * math.pi**2)) * float(np.real(np.dot(n_perp2, w)))
    if not math.isfinite(power) or power < 0.0:
        raise ValueError(f"radiation power invalid: {power!r}")
    return power


_RHAT_UPPER = None
_W_UPPER = None


def _upper_hemisphere_grids() -> tuple[np.ndarray, np.ndarray]:
    """Lazy (rh, w) grids for the upper hemisphere (cos theta in (0, 1)).

    Same 400x720 recipe as :func:`_sphere_grids`, restricted to the physical
    half-space: the Gauss-Legendre rule is mapped from [-1, 1] to [0, 1] in
    cos(theta) (weights halved — they integrate to 1 instead of 2), while the
    azimuthal rule is unchanged (full 2*pi ring, weight 2*pi/720 per sample —
    the hemisphere restriction is on the polar angle, not the azimuth).
    """
    global _RHAT_UPPER, _W_UPPER
    if _RHAT_UPPER is None:
        ct1 = 0.5 * (_COS_X + 1.0)  # cos(zenith) in (0, 1), (400,)
        wc = 0.5 * _COS_W  # d(cos) over [0, 1] integrates to 1
        ct = ct1[:, None] * np.ones((1, _N_PHI))
        cp = np.ones((ct1.size, 1)) * np.cos(_PHI)[None, :]
        sp = np.ones((ct1.size, 1)) * np.sin(_PHI)[None, :]
        st = np.sqrt(np.clip(1.0 - ct * ct, 0.0, None))
        rhat = np.stack([st * cp, st * sp, ct], axis=-1)
        _RHAT_UPPER = rhat.reshape(-1, 3)
        _W_UPPER = np.outer(wc, np.full(_N_PHI, _W_PHI)).reshape(-1)
    return _RHAT_UPPER, _W_UPPER


def radiation_power_real_ground(
    k: float,
    eps_t: complex,
    seg_a: np.ndarray,
    seg_b: np.ndarray,
    currents: np.ndarray,
    img_seg_a: np.ndarray,
    img_seg_b: np.ndarray,
    img_amplitudes: np.ndarray,
    *,
    progress_cb: Callable[[float], None] | None = None,
) -> float:
    """Upper-hemisphere D-weighted radiated power [W] for M2d-A real ground.

    Same 400x720 quadrature recipe as :func:`radiation_power` (the polar rule
    mapped to cos(theta) in [0, 1] — the physical half-space), evaluated on
    the D-weighted total pattern

        N_total(r) = N_dir(r) + D(r) . N_img_pec(r)

    — the far-field readout's own expression (fields/farfield.py) — with the
    frozen PEC image parametrisation for the image set (amplitude -I,
    mirrored tangent) and

        P = (k^2 eta0 / 32 pi^2) * sum w * |P_t . N_total|^2.

    In the PEC limit (eps_t -> inf) D -> I and this reduces to half the
    full-sphere combined-system integral — exactly the perfect-mode ``p_rad``
    (the combined pattern's proven horizon symmetry, farfield module doc).

    The PEC-image Zin is NOT the right-hand side of a balance gate here:
    ground absorption is absent from the PEC-image impedance, so
    ``power_balance_rel`` stays honestly positive — the absorbed fraction is
    exactly what the half-space takes out of the reflected rays.
    """
    rh, w = _upper_hemisphere_grids()
    cb_dir = (lambda f: progress_cb(0.5 * f)) if progress_cb is not None else None
    cb_img = (lambda f: progress_cb(0.5 + 0.5 * f)) if progress_cb is not None else None
    n_dir = _pattern_vector(seg_a, seg_b, currents, rh, k, progress_cb=cb_dir)
    n_img = _pattern_vector(
        img_seg_a, img_seg_b, img_amplitudes, rh, k, progress_cb=cb_img
    )
    rho_v, rho_h, p_hat = far_field_specular_weights(rh, eps_t)
    # D(r) commutes with the transverse projection (p_hat . r = 0), so the
    # weighting order (before/after P_t) cannot matter — spelled exactly as
    # the far-field readout applies it.
    n_total = n_dir + field_dyad_apply(n_img, rho_v, rho_h, p_hat)

    n_dot = np.sum(n_total * rh, axis=1)
    n_perp2 = np.sum(np.abs(n_total) ** 2, axis=1) - np.abs(n_dot) ** 2
    power = (k * k * ETA0 / (32.0 * math.pi**2)) * float(np.real(np.dot(n_perp2, w)))
    if not math.isfinite(power) or power < 0.0:
        raise ValueError(f"real-ground radiation power invalid: {power!r}")
    return power


__all__ = ["radiation_power", "radiation_power_real_ground"]
