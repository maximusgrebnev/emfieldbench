"""Thin-wire kernels — formulation AFB-EFIE-PULSE-1.0 (M1 frozen).

Scalar Green's kernel with the ONE unified analytic coincidence constant
(docs/NUMERICAL_CONVENTIONS.md §4, frozen):

    psi(R)      = exp(-j k R) / (4 pi R)                     (R > 0)
    coincidence R < min(L_a, L_b) * 1e-6:
    psi_self    = ln(ell / a_pair) / (2 pi ell) - j k / (4 pi)
    ell         = sqrt(L_a L_b),  a_pair = sqrt(a_a a_b)

One constant serves every coincident/near-coincident pair (self diagonal,
adjacent segments, junction neighbours) — generalized from uniform to
non-uniform segmentation without new codes. For uniform segmentation
ell = L and a_pair = a, recovering the validated toy constants bit-for-bit.

Port of the frozen prototype ``m1_frozen_v3.py::psi_mat`` (structural
fidelity gate ≤ 2e-9 ohm, docs/M1_VALIDATION.md §2).
"""
from __future__ import annotations

import math

import numpy as np

#: near-coincidence threshold as a fraction of min(L_a, L_b) (§4, frozen)
COINCIDENCE_REL_TOL = 1e-6


def psi(R: np.ndarray, k: float) -> np.ndarray:
    """Scalar Green's kernel exp(-j k R) / (4 pi R) for R > 0 [1/m].

    Zero-distance entries are replaced by 1.0 to keep the evaluation finite;
    callers must pass through :func:`psi_mat` (or otherwise handle coincidence)
    before using results at coincident pairs.
    """
    Rsafe = np.where(R > 0.0, R, 1.0)
    return np.exp(-1j * k * R) / (4.0 * math.pi * Rsafe)


def psi_coincident(ell: np.ndarray, a_pair: np.ndarray, k: float) -> np.ndarray:
    """Unified analytic coincidence constant ln(ell/a)/(2 pi ell) - j k/(4 pi)."""
    return np.log(ell / a_pair) / (2.0 * math.pi * ell) - 1j * k / (4.0 * math.pi)


def psi_mat(
    A: np.ndarray,
    B: np.ndarray,
    La: np.ndarray,
    Lb: np.ndarray,
    aa: np.ndarray,
    ab: np.ndarray,
    k: float,
) -> np.ndarray:
    """psi(|A - B|) with analytic thin-wire coincidence (frozen form).

    Parameters
    ----------
    A, B : (na, 3), (nb, 3) float arrays
        Point sets (segment endpoints or midpoints) in metres.
    La, Lb : (na,), (nb,) float arrays
        Owning segment lengths [m].
    aa, ab : (na,), (nb,) float arrays
        Owning wire radii [m]; the pair radius is ``sqrt(aa * ab)``.
    k : float
        Free-space wavenumber [rad/m].

    Returns
    -------
    (na, nb) complex128 array: ``psi(|A_i - B_j|)`` with entries below
    ``min(La_i, Lb_j) * 1e-6`` replaced by the coincidence constant.
    """
    R = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)
    out = psi(R, k)
    a_pair = np.sqrt(np.outer(aa, ab))
    ell = np.sqrt(np.outer(La, Lb))
    thresh = np.minimum(La[:, None], Lb[None, :]) * COINCIDENCE_REL_TOL
    same = thresh > R
    coinc = psi_coincident(ell, a_pair, k)
    return np.where(same, coinc, out)


def pairwise_distances(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """(na, nb) Euclidean distances between point sets (no coincidence logic)."""
    return np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)


__all__ = [
    "COINCIDENCE_REL_TOL",
    "pairwise_distances",
    "psi",
    "psi_coincident",
    "psi_mat",
]
