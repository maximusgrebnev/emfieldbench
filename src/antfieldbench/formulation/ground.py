"""Real-ground reflection algebra — M2d-A (MININEC/MMANA "real" ground).

Semantics (frozen, docs/NUMERICAL_CONVENTIONS.md §4/§8): MMANA's ``real``
ground affects ONLY the fields. The impedance matrix always uses the perfect
ground (PEC image) path — unchanged from M1 — and the real half-space enters
through the Fresnel plane-wave reflection coefficients of the direct + image
ray system (NEC IPERF=0 "reflection coefficient approximation", the same
model MININEC3/MMANA ship). The NEC2 Norton surface-wave term is out of
scope for M2d-A (documented honestly; the Sommerfeld compose mode that
carries it is M2d-B).

Sign conventions (frozen §3): ``e^{+jωt}`` time dependence with the
``ψ(R) = e^{−jkR}/(4πR)`` kernel, so the lower medium's complex relative
permittivity is

    ε̃ = εr − j·σ/(ω·ε₀)      (σ in S/m; Im(ε̃) ≤ 0 for passive ground)

and the principal-branch ``root = sqrt(ε̃ − sin²θ)`` (Im ≤ 0) is the
decaying-transmitted-wave branch, matching NEC.

Field-weighting dyad (NEC EFLD form, NOT the transverse v̂v̂+ĥĥ form): with
p̂ the horizontal unit vector normal to the plane of incidence, the image
field components in the incidence plane are scaled by ρ_v (TM, in-plane) and
the horizontal out-of-plane (p̂) component by −ρ_h (TE):

    D = ρ_v (I − p̂p̂) − ρ_h p̂p̂
    D·v = ρ_v v − (ρ_v + ρ_h)(v·p̂) p̂

The PEC limit ε̃ → ∞ gives ρ_v → 1, ρ_h → −1, D → I: the weighted image
reduces exactly to the frozen PEC-image build (tolerance-gated in the tests
— ρ_v ≈ 1 − 2e-8·cosθ at ε̃ = 1e16, not bit-identical to 1).

Provenance: the algebra is ported value-for-value from the MIT-licensed
momwire reference (``_ground_refl.py``, v0.108.0) used as the M2d cross-check
oracle; clean-room in structure, identical in numbers (the oracle policy of
docs/FEATURE_PARITY.md). Specular ray: from the IMAGE source midpoint
r'_n = (x_n, y_n, 2·ground_z − z_n) to the observer point, built from the
REAL (unmirrored) source midpoint with ``dz = z_m + z_n − 2·ground_z``;
``|d| = sqrt((dx² + dy²) + dz²)`` accumulated left-to-right (the same
association Python gives that expression, so the same rounding).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..constants import EPS0

if TYPE_CHECKING:
    from ..discretization.segment import DiscretizedModel

#: guard for coincident observer/image points (a segment pair lying *in* the
#: ground plane). Real geometries sit above ground so |d| ≥ 2·min height;
#: this only prevents 0/0 from degenerate input (momwire value, ported).
_TINY = 1e-30

#: Φ-term (image charge) weighting modes. M2d-A consumes ONLY the frozen
#: default ("normal") internally — there is deliberately no schema knob
#: (docs/NUMERICAL_CONVENTIONS.md §4); the full mode set is ported as the
#: frozen algebra surface M2d-B will select from.
PHI_MODES = ("rho_v", "image", "normal", "blend")

#: M2d-A frozen default — the Phase 1 evaluation against the PyNEC gn 0
#: goldens measured, over the dipole 0.1–0.5λ acceptance window,
#: max |ΔZ| / mean |ΔZ|: normal 2.45/1.75 Ω, rho_v 6.97/2.87 Ω,
#: blend 7.13/3.27 Ω, image 11.70/4.82 Ω (PEC image: 41.2/19.4 Ω), with the
#: momwire-vs-NEC cross-solver floor itself ≈ 1.4 Ω. Per-pair specular ρ_v
#: loses because grazing-angle pairs push ρ_v → −1, which is unphysical for
#: the quasi-static-dominated charge interaction; the full quasi-static
#: coefficient overweights instead. The θ = 0 plane-wave value sits between
#: and tracks the oracle best.
DEFAULT_PHI_MODE = "normal"


def eps_tilde(eps_r: float, sigma_s_per_m: float, omega: float, eps0: float) -> complex:
    """Complex relative permittivity ε̃ = εr − j·σ/(ω·ε₀) of the half-space.

    ``sigma_s_per_m`` is the conductivity in S/m (the project schema stores
    ``sigma_ms_per_m``; the caller converts with ×1e-3). Same expression as
    the oracle's ``_eps_complex``/``eps_tilde`` — bit-identical values.
    """
    return complex(float(eps_r), -float(sigma_s_per_m) / (omega * eps0))


def ground_medium(model: DiscretizedModel) -> tuple[complex, float]:
    """``(ε̃, ground_z)`` of a real-ground discretization (M2d-A field engines).

    The single place both field modules read the half-space medium: ε̃ from
    the model's ``ground_eps_r`` / ``ground_sigma_s_per_m`` (S/m, converted
    from the schema's mS/m exactly once in discretization) at the model's
    ``omega``, and the ground-plane height (0.0 in M2d-A — the schema has no
    plane-offset knob; ``add_height_m`` stays a refusal).

    Raises
    ------
    ValueError — non-``"real"`` model, or a real model missing its
        half-space parameters (discretization guarantees both; the guard
        keeps a hand-built DiscretizedModel from reaching a silent NaN).
    """
    if model.ground_mode != "real":
        raise ValueError(
            f"ground_medium requires ground_mode 'real', got {model.ground_mode!r}"
        )
    eps_r = model.ground_eps_r
    sigma = model.ground_sigma_s_per_m
    if eps_r is None or sigma is None:
        raise ValueError(
            "real-ground model is missing its half-space parameters "
            "(ground_eps_r / ground_sigma_s_per_m) — discretize_document sets "
            "them from ground.layers[0]"
        )
    return (
        eps_tilde(float(eps_r), float(sigma), model.omega, EPS0),
        float(model.ground_z),
    )


def fresnel_rho(eps_t: complex, cos_th: np.ndarray):
    """Fresnel plane-wave reflection coefficients ρ_v (TM, in-plane) and
    ρ_h (TE, out-of-plane) at incidence angle θ from the vertical.

    Vectorized over ``cos_th`` (any shape). Principal-branch sqrt of
    ε̃ − sin²θ has Im ≤ 0 for Im(ε̃) ≤ 0 — the decaying-transmitted-wave
    branch, matching NEC. PEC limit ε̃ → ∞: ρ_v → +1, ρ_h → −1. Free-space
    limit ε̃ = 1 with cosθ > 0: ρ_v = ρ_h = 0 (the formula is singular at
    cosθ ≤ 0 for ε̃ = 1 exactly — outside the real-ground validity domain,
    zenith > 90°, where samples are computed-but-invalid anyway).
    """
    cos_th = np.asarray(cos_th)
    sin2 = 1.0 - cos_th * cos_th
    root = np.sqrt(eps_t - sin2)
    den_v = eps_t * cos_th + root
    den_h = cos_th + root
    with np.errstate(invalid="ignore", divide="ignore"):
        rho_v = np.where(den_v != 0.0, (eps_t * cos_th - root) / den_v, 0.0 + 0.0j)
        rho_h = np.where(den_h != 0.0, (cos_th - root) / den_h, 0.0 + 0.0j)
    return rho_v, rho_h


def specular_ray_tables(mids: np.ndarray, ground_z: float, src_mids: np.ndarray | None = None):
    """Per-pair specular-ray geometry: incidence-angle cosine and the
    horizontal unit vector p̂ normal to the plane of incidence.

    For observer point/segment ``m`` (midpoint r_m) and source ``n`` imaged
    across ``z = ground_z``: the specular ray runs from the image midpoint
    r'_n = (x_n, y_n, 2·ground_z − z_n) to r_m. Square by default
    (sources = observers); pass ``src_mids`` (REAL, unmirrored source
    midpoints) for a rectangular observer×source block.

    Returns ``(cos_th, px, py)``, each ``(N_obs, N_src)``:
      cos_th : cosine of the incidence angle (ray direction · ẑ);
      px, py : components of p̂_mn = ẑ × d̂_horizontal (p̂_z ≡ 0). For a
               near-vertical ray the incidence plane is undefined; p̂
               falls back to x̂, which is harmless because ρ_v = −ρ_h at
               θ = 0 makes the field dyad isotropic there.

    The plain (untiled) spelling is used: M2d-A never builds a full
    (N_obs, N_src) pair table — the near field observes from one point
    against N sources per sample — so the oracle's tile machinery (a memory
    optimization only; its values are bit-identical to this spelling) is
    not needed at reference scale.
    """
    c = np.asarray(mids, dtype=float)
    cs = c if src_mids is None else np.asarray(src_mids, dtype=float)

    dx = c[:, 0][:, None] - cs[:, 0][None, :]
    dy = c[:, 1][:, None] - cs[:, 1][None, :]
    dz = c[:, 2][:, None] + cs[:, 2][None, :] - 2.0 * ground_z

    # sqrt(dx*dx + dy*dy + dz*dz), accumulated left to right — the same
    # association Python gives that expression, so the same rounding. The
    # _TINY guard applies AFTER the sqrt (the oracle's order): a zero-length
    # pair yields dist = _TINY exactly, not sqrt(_TINY).
    w = dx * dx
    w = w + dy * dy
    w = w + dz * dz
    dist = np.maximum(np.sqrt(w), _TINY)
    cos_th = dz / dist

    # p̂ = (−dy, dx, 0)/hyp; degenerate (vertical ray) → x̂. np.hypot is the
    # oracle's spelling (scaled, overflow-safe) — kept for bit-identity.
    hyp = np.hypot(dx, dy)
    safe = hyp > _TINY
    inv_hyp = np.where(safe, 1.0 / np.where(safe, hyp, 1.0), 1.0)
    px = np.where(safe, -dy * inv_hyp, 1.0)
    py = np.where(safe, dx * inv_hyp, 0.0)
    return cos_th, px, py


def specular_pair_tables(
    mids: np.ndarray,
    tangents: np.ndarray,
    ground_z: float,
    src_mids: np.ndarray | None = None,
    src_tangents: np.ndarray | None = None,
):
    """Frequency-independent per-pair specular geometry (frozen algebra
    surface; M2d-A fields use :func:`specular_ray_tables` +
    :func:`field_dyad_apply`). The M2d-B Sommerfeld compose mode does NOT
    consume these tables — its image term is the PEC block scaled by the
    constant C2 = (eps~-1)/(eps~+1) (:mod:`.sommerfeld`), not a per-pair
    Fresnel weighting.

    Returns ``(cos_th, td_img, P)``, each ``(N_obs, N_src)``:
      cos_th : cosine of the incidence angle (ray direction · ẑ);
      td_img : t_m · M·t_n, M = diag(1, 1, −1) — the PEC mirror tangent-dot;
      P      : (t_m · p̂_mn)(t_n · p̂_mn), the out-of-plane horizontal dyad
               component, with p̂_mn = ẑ × d̂_horizontal (REAL source
               tangents; p̂ has no z, so M·t_n · p̂ = t_n · p̂).
    """
    t = np.asarray(tangents, dtype=float)
    ts = t if src_tangents is None else np.asarray(src_tangents, dtype=float)

    cos_th, px, py = specular_ray_tables(mids, ground_z, src_mids)

    tm_p = t[:, 0][:, None] * px + t[:, 1][:, None] * py
    tn_p = ts[:, 0][None, :] * px + ts[:, 1][None, :] * py
    P = tm_p * tn_p

    # M·t_n = (tx, ty, −tz): the z-flipped source tangent, dotted with t_m.
    td_img = t @ (ts * np.array([1.0, 1.0, -1.0])).T
    return cos_th, td_img, P


def a_term_weights(rho_v: np.ndarray, rho_h: np.ndarray, td_img: np.ndarray, P: np.ndarray):
    """A-term per-pair weight table replacing the PEC mirror tangent-dot:
    w_A = ρ_v·(td_img − P) − ρ_h·P (NEC field dyad applied to the image
    vector potential's direction, projected on the observer tangent).

    Frozen algebra surface for M2d-B (Z compose); M2d-A does not weight Z.
    """
    return rho_v * (td_img - P) - rho_h * P


def field_dyad_apply(v: np.ndarray, rho_v, rho_h, p_hat: np.ndarray) -> np.ndarray:
    """Apply the field dyad ``D = ρ_v (I − p̂p̂) − ρ_h p̂p̂`` to vector(s).

    ``v``: (..., 3) complex; ``p_hat``: (..., 3) or (3,) with p̂_z ≡ 0;
    ``rho_v``/``rho_h``: scalar or broadcastable to the leading axes.
    Returns (..., 3). The application form is the ported one:

        D·v = ρ_v·v − (ρ_v + ρ_h)·(v·p̂)·p̂

    which equals ρ_v·(in-plane components) − ρ_h·(out-of-plane component)
    because p̂ ⊥ v's in-plane span; PEC limit D → I (tested).
    """
    v = np.asarray(v)
    p_hat = np.asarray(p_hat)
    rho_v = np.asarray(rho_v)
    rho_h = np.asarray(rho_h)
    dot = np.sum(v * p_hat, axis=-1)
    return rho_v[..., None] * v - (rho_v + rho_h)[..., None] * dot[..., None] * p_hat


def far_field_specular_weights(rhats: np.ndarray, eps_t: complex):
    """Direction-only specular weights for the far field (R → ∞ limit of
    :func:`specular_ray_tables`: every ray parallel to r̂).

    Returns ``(rho_v, rho_h, p_hat)`` with ``p_hat`` (M, 3):
      cos_th = r̂·ẑ (clipped to [-1, 1] against float noise);
      p̂ = (−r̂_y, r̂_x, 0)/|r̂_h|, degenerate (vertical) → x̂ (harmless:
      ρ_v = −ρ_h at θ = 0 makes D isotropic there).

    p̂·r̂ = 0, so D commutes with the transverse projection P_t = I − r̂r̂
    (the far-field components only ever see P_t·N).
    """
    rh = np.asarray(rhats, dtype=float)
    cos_th = np.clip(rh[:, 2], -1.0, 1.0)
    upper = cos_th >= 0.0
    cos_eval = np.where(upper, cos_th, 1.0)
    rho_v_raw, rho_h_raw = fresnel_rho(eps_t, cos_eval)
    # Below the horizon (cos_th < 0) the reflection model has no physical
    # domain and lossless media hit the lower-hemisphere Brewster pole;
    # zero the image weight there so full-sphere grids stay finite while
    # keeping those samples masked invalid upstream.
    rho_v = np.where(upper, rho_v_raw, 0.0 + 0.0j)
    rho_h = np.where(upper, rho_h_raw, 0.0 + 0.0j)
    hyp = np.hypot(rh[:, 1], rh[:, 0])
    safe = hyp > _TINY
    inv_hyp = np.where(safe, 1.0 / np.where(safe, hyp, 1.0), 1.0)
    px = np.where(safe, -rh[:, 1] * inv_hyp, 1.0)
    py = np.where(safe, rh[:, 0] * inv_hyp, 0.0)
    p_hat = np.stack([px, py, np.zeros_like(px)], axis=-1)
    return rho_v, rho_h, p_hat


def phi_term_weights(mode: str, eps_t: complex, rho_v):
    """Per-pair (or scalar-broadcast) weight for the image charge term.

    "rho_v"  : ρ_v(θ_mn) at the pair's specular angle (plane-wave TM);
    "image"  : quasi-static half-space image coefficient (ε̃−1)/(ε̃+1);
    "normal" : ρ_v at normal incidence, (√ε̃−1)/(√ε̃+1) — the M2d-A default;
    "blend"  : mean of "rho_v" and "image".

    All → 1 in the PEC limit ε̃ → ∞. Measured oracle comparison in
    :data:`DEFAULT_PHI_MODE`'s docstring.
    """
    if mode == "rho_v":
        return rho_v
    if mode == "image":
        return (eps_t - 1.0) / (eps_t + 1.0)
    if mode == "normal":
        r = np.sqrt(eps_t)
        return (r - 1.0) / (r + 1.0)
    if mode == "blend":
        return 0.5 * (rho_v + (eps_t - 1.0) / (eps_t + 1.0))
    raise ValueError(f"unknown phi mode {mode!r}; expected one of {PHI_MODES}")


def phi_mode_coeffs(mode: str, eps_t: complex):
    """Every Φ mode as w_Φ = c0 + c1·ρ_v(θ) with complex constants (c0, c1).

    The fused-assembler form (ρ_v is computed per pair in-kernel anyway for
    the A-term dyad, so per-pair Φ modes cost nothing extra there). Must
    stay consistent with :func:`phi_term_weights` — guarded by a test.
    """
    if mode == "rho_v":
        return complex(0.0), complex(1.0)
    if mode == "image":
        return (eps_t - 1.0) / (eps_t + 1.0), complex(0.0)
    if mode == "normal":
        r = np.sqrt(eps_t)
        return (r - 1.0) / (r + 1.0), complex(0.0)
    if mode == "blend":
        return 0.5 * (eps_t - 1.0) / (eps_t + 1.0), complex(0.5)
    raise ValueError(f"unknown phi mode {mode!r}; expected one of {PHI_MODES}")


__all__ = [
    "PHI_MODES",
    "DEFAULT_PHI_MODE",
    "a_term_weights",
    "eps_tilde",
    "far_field_specular_weights",
    "field_dyad_apply",
    "fresnel_rho",
    "ground_medium",
    "phi_mode_coeffs",
    "phi_term_weights",
    "specular_pair_tables",
    "specular_ray_tables",
]
