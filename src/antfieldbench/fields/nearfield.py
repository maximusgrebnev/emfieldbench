"""Near-field integrator — E/H at arbitrary sample points (M2).

Physics (frozen conventions, docs/NUMERICAL_CONVENTIONS.md §3–§4, §8;
Lorenz gauge, ``e^{+jωt}``, ψ(R) = e^{−jkR}/(4πR)):

    E(x) = −jω A(x) − ∇Φ(x)
    H(x) = ∇×A(x)

    A(x)  = (μ₀/4π) Σ_n amp_n · t_n · ∫_seg e^{−jkR'}/R' dl'
    Φ(x)  = (1/4πε₀) Σ_q Q_q · e^{−jkR_q}/R_q          (point charges)
    ∇Φ(x) = (1/4πε₀) Σ_q Q_q · (−(1+jkR_q)/R_q²) e^{−jkR_q} R̂_q
    H(x)  = (μ₀/4π) Σ_n amp_n · ∫_seg (1+jkR')/R'² e^{−jkR'} (t_n × R̂') dl'

Charge convention — exactly the continuity equation ρ = −(1/jω)∇·J of the
frozen scalar route (§4): a segment with parametrisation amplitude ``amp``
(current ``I = amp`` flowing lo→hi) carries

    Q_lo = −amp/(jω)   at lo,      Q_hi = +amp/(jω)   at hi.

For PEC image segments (fields/pec_image.py, frozen §4 rules) ``amp = −I``
with the mirrored parametrisation, so the same formula yields the image
charges automatically — the arm+image charge system is the exact free-space
full-wire distribution (M1-validated).

Consistency (proven analytically, gated numerically in tests/test_m2_fields.py):
the far-field limit of this integrator reproduces the frozen far-field
integrator (fields/farfield.py) and hence the frozen radiation-power recipe —
the endpoint-charge signs are the unique choice that makes
−jωA − ∇Φ → −jkη₀/(4π)·N_⊥·e^{−jkR}/R.

Numerics: the pulse basis carries constant current per segment, so segment
subdivision changes only the *quadrature* of the Green kernel, never the
current representation. Per sample point, segments are adaptively bisected
while ``dist(x, seg) < 2·h`` or ``h > λ/8`` (max depth 28), then integrated
with 10-point Gauss-Legendre per final sub-interval. Vectorised over segments
per point; samples below a PEC ground plane are zero-filled and masked
invalid (the physical field inside/below a PEC half-space is zero).

Ground handling: ``free`` physical segments; ``perfect`` combined arm+image;
``real`` honest refusal until the Sommerfeld field terms land (M2
real-ground step, PLAN.md §7 — same policy as fields/farfield.py).
"""
from __future__ import annotations

import math

import numpy as np

from ..constants import EPS0, MU0
from ..discretization.segment import DiscretizedModel
from ..model.errors import ModelGuardError
from .dataset import (
    AMPLITUDE_CONVENTION,
    FRAME_CARTESIAN,
    NEARFIELD_NORMALIZATION,
    NEARFIELD_UNITS,
    TIME_CONVENTION,
    FieldDataset,
    farfield_provenance_from,
)
from .pec_image import combined_arrays

#: adaptive-bisection depth cap (h shrinks by 2^28 — far below any radius)
_MAX_DEPTH = 28
#: Gauss-Legendre nodes per final sub-interval
_GL_X, _GL_W = np.polynomial.legendre.leggauss(10)
#: subdivide while h > λ/_LAMBDA_REFINE (phase resolution across an interval)
_LAMBDA_REFINE = 8.0

#: physical-domain tolerance: z >= -tol counts as above a PEC ground plane
_GROUND_TOL = 1e-12


def _point_segment_distances(x: np.ndarray, los: np.ndarray, his: np.ndarray) -> np.ndarray:
    """(N,) distance from point ``x`` (3,) to each segment (exact, closed form)."""
    d = his - los
    length = np.linalg.norm(d, axis=1)
    safe = np.where(length > 0.0, length, 1.0)
    t = d / safe[:, None]
    u = np.clip(np.sum((x - los) * t, axis=1), 0.0, None)  # (N,) projection parameter
    u = np.minimum(u, length)
    foot = los + u[:, None] * t
    return np.linalg.norm(x - foot, axis=1)


def _adaptive_intervals(
    x: np.ndarray,
    los: np.ndarray,
    his: np.ndarray,
    tans: np.ndarray,
    amps: np.ndarray,
    lam: float,
    ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Adaptive bisection around sample point ``x`` (vectorised over segments).

    Returns final sub-interval arrays ``(lo, hi, tan, amp, h, ids)``; every
    sub-interval inherits its parent segment's constant current amplitude,
    tangent and parent id (pulse basis — subdivision is pure quadrature
    refinement). The id channel feeds the real-ground per-segment Fresnel
    weighting (M2d-A): sub-intervals of one parent share that parent's
    specular-ray dyad.

    Bisection is two-sided: each active segment becomes ``[lo, mid]`` and
    ``[mid, hi]``, both halves kept. (The pre-M2d-A spelling kept a single
    ``[mid, hi]`` half per active segment and mis-paired the keep/active
    rows — it collapsed every active segment to zero length whenever all
    segments were active and produced garbage chords otherwise; caught by
    the coverage-conservation + fine-reference gates in
    tests/test_m2_fields.py. Refuted variants: §11.)
    """
    lo_a = los.copy()
    hi_a = his.copy()
    tan_a = tans.copy()
    amp_a = amps.copy()
    id_a = np.arange(los.shape[0]) if ids is None else np.asarray(ids).copy()
    h_limit = lam / _LAMBDA_REFINE
    for _ in range(_MAX_DEPTH):
        d = hi_a - lo_a
        h = np.linalg.norm(d, axis=1)
        tan_a = d / h[:, None]
        u = np.clip(np.sum((x - lo_a) * tan_a, axis=1), 0.0, h)
        dist = np.linalg.norm(x - (lo_a + u[:, None] * tan_a), axis=1)
        active = (dist < 2.0 * h) | (h > h_limit)
        if not active.any():
            break
        mids = 0.5 * (lo_a + hi_a)
        keep = ~active
        lo_a = np.vstack([lo_a[keep], lo_a[active], mids[active]])
        hi_a = np.vstack([hi_a[keep], mids[active], hi_a[active]])
        tan_a = np.vstack([tan_a[keep], tan_a[active], tan_a[active]])
        amp_a = np.concatenate([amp_a[keep], amp_a[active], amp_a[active]])
        id_a = np.concatenate([id_a[keep], id_a[active], id_a[active]])
    d = hi_a - lo_a
    h = np.linalg.norm(d, axis=1)
    tan_a = d / h[:, None]
    return lo_a, hi_a, tan_a, amp_a, h, id_a


def _greens_integrals(
    x: np.ndarray,
    lo_a: np.ndarray,
    hi_a: np.ndarray,
    tan_a: np.ndarray,
    amp_a: np.ndarray,
    h: np.ndarray,
    k: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vector-potential integral A and magnetic field H (10-pt GL).

    Returns ``(a_vec, h_vec)`` both (3,) complex, quadrature-weighted:
    ``A = (μ₀/4π) a_vec`` and ``H = (1/4π) h_vec`` — the integrand
    ``(1+jkr)/r² e^{−jkr} (t × r̂)`` is that of **B** = ∇×A, so H = B/μ₀
    carries no μ₀ (static limit reproduces Biot–Savart; verified against
    the far-field plane-wave identity H = r̂ × E / η₀).
    """
    # GL nodes/weights mapped onto each sub-interval: (n_sub, 10)
    mid = 0.5 * (lo_a + hi_a)
    half = 0.5 * h[:, None]
    pos = mid[:, None, :] + half[:, None, :] * _GL_X[None, :, None] * tan_a[:, None, :]
    wq = _GL_W[None, :] * half  # (m, 10)
    diff = x[None, None, :] - pos  # (m, 10, 3)
    r = np.linalg.norm(diff, axis=2)  # (m, 10)
    if not (r > 0.0).all():
        raise ModelGuardError(
            "near-field quadrature hit a source point (R = 0) — sample lies on "
            "a wire; move it outside the conductor radius"
        )
    phase = np.exp(-1j * k * r)
    green = phase / r  # (m, 10)
    # explicit accumulation (clear and fast enough at reference scale):
    a_vec = np.zeros(3, dtype=np.complex128)
    h_vec = np.zeros(3, dtype=np.complex128)
    awg = (amp_a[:, None] * wq * green)  # (m, 10)
    for ax in range(3):
        a_vec[ax] = np.sum(awg * tan_a[:, ax][:, None])
    # H integrand: (1 + jkr)/r^2 * e^{-jkr} * (tan × R̂)
    rh = diff / r[:, :, None]  # (m, 10, 3)
    hx = (1.0 + 1j * k * r) / (r * r) * phase  # (m, 10)
    wg = wq * hx  # (m, 10)
    cross = np.cross(tan_a[:, None, :], rh, axis=2)  # (m, 10, 3)
    aw = amp_a[:, None] * wg
    for ax in range(3):
        h_vec[ax] = np.sum(aw * cross[:, :, ax])
    return a_vec * MU0 / (4.0 * math.pi), h_vec / (4.0 * math.pi)


def _scalar_potential_gradient(
    x: np.ndarray,
    q_pos: np.ndarray,
    q_charges: np.ndarray,
    k: float,
) -> np.ndarray:
    """∇Φ at ``x`` from point charges (3,) complex128.

    e^{+jωt} outgoing convention: ∇Φ = −(1/4πε₀) Σ Q (1+jkr)/r² e^{−jkr} r̂
    (static limit k→0 reproduces the Coulomb gradient — verified); the
    caller assembles E = −jωA − ∇Φ.
    """
    diff = x[None, :] - q_pos  # (Q, 3)
    r = np.linalg.norm(diff, axis=1)  # (Q,)
    if not (r > 1e-12).all():
        idx = int(np.argmin(r))
        raise ModelGuardError(
            f"near-field sample {tuple(x)} coincides with charge point #{idx} "
            f"{tuple(q_pos[idx])} (R = {r[idx]:.3e}) — move the sample"
        )
    phase = np.exp(-1j * k * r)
    coef = -q_charges * (1.0 + 1j * k * r) / (r * r) * phase  # (Q,)
    grad = np.sum(coef[:, None] * (diff / r[:, None]), axis=0)
    return grad / (4.0 * math.pi * EPS0)


def compute_near_field(
    model: DiscretizedModel,
    currents: np.ndarray,
    provenance: object,
    *,
    points: np.ndarray,
) -> FieldDataset:
    """Near-field ``FieldDataset`` at the given sample points [m].

    Parameters
    ----------
    model : DiscretizedModel — SI-metre discretization at the solve frequency.
    currents : (N,) complex128 — solved segment currents [A] (column-0
        semantics: response to the first source alone, as ``Solution.currents``).
    provenance : solver ``Provenance`` — duck-typed (fields never imports solver).
    points : (M, 3) float array — sample points in metres (project frame).

    Raises
    ------
    ModelGuardError — malformed points, samples inside a conductor radius,
        samples coinciding with charge points.
    NotImplementedError — ``ground_mode == "real"`` (Sommerfeld field terms
        land with the M2 real-ground step; PLAN.md §7).
    """
    if model.ground_mode == "real":
        raise NotImplementedError(
            "near field over real (Sommerfeld) ground is not implemented yet — "
            "the reflected/lateral-wave field terms land with the M2 real-ground "
            "step (PLAN.md §7); use ground.mode 'free' or 'perfect'"
        )
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        raise ModelGuardError(
            f"near-field points must be a non-empty (M, 3) array, got shape {pts.shape}"
        )
    if not np.isfinite(pts).all():
        raise ModelGuardError("near-field points must be finite")

    currents = np.asarray(currents, dtype=np.complex128)
    if currents.shape != (model.n_segments,):
        raise ModelGuardError(
            f"currents shape {currents.shape} != segments ({model.n_segments},)"
        )

    # conductor-penetration guard (real wires only; image wires live in the
    # shielded half-space and are legitimate near-field sources above ground)
    d_real = np.empty((pts.shape[0], model.n_segments))
    for i in range(pts.shape[0]):
        d_real[i] = _point_segment_distances(pts[i], model.los, model.his)
    penetration = d_real < model.radii[None, :] * (1.0 - 1e-12)
    if penetration.any():
        pi, si = np.nonzero(penetration)
        first = (int(pi[0]), int(si[0]))
        raise ModelGuardError(
            f"near-field sample #{first[0]} {tuple(pts[first[0]])} is inside the "
            f"conductor radius of segment #{first[1]} (d = {d_real[first]:.3e} m < "
            f"a = {model.radii[first[1]]:.3e} m) — samples must sit outside the wire"
        )

    los, his, tans, lengths, amps, _radii = combined_arrays(model, currents)
    k, omega = model.k, model.omega
    lam = model.wavelength
    charge_q = 1.0 / (1j * omega)
    q_pos = np.vstack([los, his])  # (2N, 3)
    q_charges = np.concatenate([-amps * charge_q, amps * charge_q])

    m = pts.shape[0]
    e_xyz = np.zeros((m, 3), dtype=np.complex128)
    h_xyz = np.zeros((m, 3), dtype=np.complex128)
    valid = np.ones(m, dtype=bool)
    n_zeroed = 0

    for i in range(m):
        x = pts[i]
        if model.ground_mode == "perfect" and x[2] < -_GROUND_TOL:
            # PEC half-space shields: physical field is identically zero below
            # the ground plane. Zero-filled and masked invalid (never exported
            # as physical; docs/NUMERICAL_CONVENTIONS.md §8 / PLAN.md §9).
            valid[i] = False
            n_zeroed += 1
            continue
        lo_a, hi_a, tan_a, amp_a, h, _ids = _adaptive_intervals(
            x, los, his, tans, amps, lam
        )
        a_vec, h_vec = _greens_integrals(x, lo_a, hi_a, tan_a, amp_a, h, k)
        grad_phi = _scalar_potential_gradient(x, q_pos, q_charges, k)
        e_xyz[i] = -1j * omega * a_vec - grad_phi
        h_xyz[i] = h_vec

    extras: dict[str, object] = {
        "ground_mode": model.ground_mode,
        "n_samples_below_ground_zeroed": n_zeroed,
        "charge_convention": "Q_lo = -amp/(j*w), Q_hi = +amp/(j*w) (rho = -(1/jw) div J)",
    }
    return FieldDataset(
        kind="nearfield",
        frame=FRAME_CARTESIAN,
        freq_hz=model.freq_hz,
        time_convention=TIME_CONVENTION,
        amplitude_convention=AMPLITUDE_CONVENTION,
        normalization=NEARFIELD_NORMALIZATION,
        units=dict(NEARFIELD_UNITS),
        coords=pts,
        valid=valid,
        provenance=farfield_provenance_from(provenance, model.freq_hz),
        e_xyz=e_xyz,
        h_xyz=h_xyz,
        extras=extras,
    )


__all__ = ["compute_near_field"]
