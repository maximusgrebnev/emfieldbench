"""Sommerfeld-integral engine — NEC-style ground, compose mode (M2d-B).

Implements the ground-remainder Sommerfeld integrals of the NEC-2 theory
manual (NOSC TD-316 §IV.1–IV.2): the six λ-integrals of eqs 148–153 with
the D₁/D₂ kernels of eqs 154–155, evaluated on the deformed contours of
figs 13–14, assembled into the four interpolation surfaces I_ρ^V, I_z^V,
I_ρ^H, I_φ^H of eqs 156–159 (with the analytic R₁ → 0 limits of eqs
169–172), and projected into the Galerkin remainder block Q of the
Sommerfeld compose impedance (theory manual eqs 136–147).

Provenance: the math core is ported value-for-value from the MIT-licensed
momwire reference implementation (Steven Burns, © 2026 — see NOTICE and
DEPENDENCIES.md), whose own clean-room derivation is from the
public-domain theory-manual equations only (no GPL Sommerfeld code was
consulted there or here). AFB drops the reference's C++ accelerator
routes, disk/FIFO caches, frequency-ladder blending, lazy grids and
cancel-flag machinery — M2d-B scope is one eager grid per solve on pure
numpy/scipy. Every remaining number, contour waypoint and tolerance is
the reference's, measured and calibrated there.

Conventions (frozen, docs/NUMERICAL_CONVENTIONS.md §3–§4; identical to
momwire and to AFB's reflection-coefficient ground):

  e^{+jωt} time dependence; ε̃ = εr − jσ/(ωε₀) with Im(ε̃) ≤ 0 for a
  passive ground; k₂ = free-space wavenumber (real); k₁ = k₂√ε̃,
  conjugated when Im(k₁) > 0.

  γᵢ(λ) = (λ² − kᵢ²)^{1/2} with NEC's vertical branch cuts (fig 13:
  downward from +kᵢ, upward from −kᵢ), realized as
  γ = √(−j(λ−k))·√(j(λ+k)) with principal square roots. On the real axis
  this gives the radiation branch γ = +j√(k²−λ²) for |λ| < k, so
  e^{−γ(z+z′)} is the outgoing wave — pinned by the Sommerfeld-identity
  test (the same contours must reproduce e^{−jk₂R}/R exactly).

Geometry per pair: ρ = horizontal distance, h = z + z′ (both source and
observer above the interface, h ≥ 0), R₁ = √(ρ² + h²) = distance from the
image point, θ = atan2(h, ρ). The Bessel (J₀) form of the integrals is
used for ρ < 2h, the Hankel (½H₀⁽²⁾) form otherwise (a widened version
of NEC's ρ < h/2 rule). CONTACT is allowed in this mode: the quadrature
nodes are strictly interior to segments, so h > 0 holds even for a wire
ending in the plane (momwire precedent: contact permitted since #151);
only genuinely submerged geometry (z < −1e-12) is refused.

Compose algebra (frozen sign seam, NUMERICAL_CONVENTIONS §11): NEC's
decomposition ``Z = Z_free − (C₂·img + Q)`` with the constant
C₂ = (ε̃−1)/(ε̃+1) maps onto AFB's additive image path (``img_afb =
−img_mw``) as

    z = z_free + C₂·(zv_i + zs_i) − Q,

with C₂ applied to the existing image block in place (``np.multiply``)
and the correction composed BEFORE one global application (the
bit-identity contract). Limits, both unit-tested gates: ε̃ → ∞ ⇒
C₂ → 1, Q → 0 reproduces the PEC image; ε̃ → 1 ⇒ D₁/D₂ vanish
identically and both terms drop out, reproducing free space.

All distances are in the length unit implied by k₂ (SI meters when k₂ is
rad/m). The C₁ = −jωμ₀/(4πk₂²) unit-dipole normalization of eq 123 is
applied with ω = k₂c by default.
"""
from __future__ import annotations

import numpy as np
from scipy.special import hankel2, jv, wofz

from ..constants import C0 as _C_LIGHT
from ..constants import MU0 as _MU0
from ..core.native_rust import rust_sommerfeld_assemble_q
from ..core.parallel import parallel_for_ranges, resolved_cpu_workers

# --- lattice / quadrature constants (ported calibration, see the
# reference's inline notes for the full measurements) ----------------------

#: Far-pair grid-extent cap, wavelengths. Beyond it the smooth remainder
#: g·surf is a negligible ~1/R1 tail (the space wave, carried by the
#: C₂-scaled image term, dominates and decays no faster), so queries past
#: the cap are continued by the matched large-R₁ asymptotic
#: (:func:`far_surfaces`) instead of freezing the edge amplitude — which
#: overstated the ground wave near grazing by a factor growing like R1.
_SOMM_R1_CAP_LAMBDA = 15.0

#: Radius where the grid switches from the near tabulation (NEC fig-12
#: spacings, extent-keyed theta) to a coarse far zone: the fine
#: lateral-wave structure lives at moderate R1 (~0.5–3 λ) and decays
#: beyond; grids with r1_max ≤ the split build identically to the
#: near-keyed layout.
_SOMM_R1_NEAR_LAMBDA = 4.0

#: Far-zone lattice (wavelengths / degrees).
_SOMM_DR_FAR_LAMBDA = 0.2
_SOMM_DTH_FAR_DEG = 2.5

#: Steep-band R1 node-count cap for the boundary-layer keying: dr never
#: goes below r_break/(cap − 1), so eps~ → ∞ decks (layer ~1e-7 λ) cannot
#: explode the fill. 513 floors at ~3.9e-4 λ, resolving every physical
#: ground (sea water, the worst, needs 5e-4).
_SOMM_N0_CAP = 513

#: The grazing/steep theta split, degrees, all zones.
_SOMM_TH_SPLIT_DEG = 30.0

#: The near grazing band follows the soil where its fixed lattice
#: (0.01 λ, 10°) cannot follow the ground (sea water, any eps~ → ∞ deck,
#: lossless high-eps grounds) and nowhere else; every other ground keeps
#: the plain lattice.
_SOMM_NEAR_GRAZE_KEYED = True

#: The near grazing band's keyed dR1 floor, wavelengths (coarser than the
#: steep band's N0_CAP floor: every row here is paid for on a sea-water
#: fill). A lossless eps 80 ground (layer/4 = 0.0045 λ) is above it.
_SOMM_GRAZE_DR_FLOOR_LAMBDA = 0.01 / 16.0

#: The grazing band's theta node-count cap — the theta twin of
#: _SOMM_N0_CAP. 13 nodes is a 2.5° cell, which every lossless ground up
#: to eps_r ~ 330 resolves at its own bound.
_SOMM_NTH0_CAP = 13

#: Gauss–Legendre rule shared by all contour sections — numpy's own rule,
#: the same rule the reference's frozen `leggauss` table captures.
_GAUSS_N = 24
_GX, _GW = (np.array(a) for a in np.polynomial.legendre.leggauss(_GAUSS_N))

#: Recursion cap for the adaptive sections (branch-point neighborhoods).
_ADAPT_DEPTH = 14

#: Pole/lateral taper-out band for the large-R₁ asymptotic, degrees.
_FAR_TAPER_DEG = (50.0, 70.0)
#: |s_p| past which the pole bracket is summed from the asymptotic series
#: of w (it cancels 1/s_p to O(1/s_p³), which the direct form would lose).
_FAR_BRACKET_SERIES = 10.0

#: The four interpolation surfaces, eqs 156–159 (I_z^H needs no figure:
#: I_z^H = −cos φ · F_ρ^V, eq 147).
_SURF_KEYS = ("IrhoV", "IzV", "IrhoH", "IphiH")


def max_image_distance(seg_l, seg_r, ground_z, chunk_rows=None):
    """Grid-sizing radius: the largest obs-to-image-point distance over
    every pair of segment ENDPOINTS.

    The obs-to-image distance is convex in the two segment parameters, so
    its max over all pairs is attained at endpoint pairs, and
    ``ex = concat(seg_l, seg_r)`` is the 2N real+image endpoint set. This
    includes the ``* 1.001`` grid-oversize fudge the reference applied at
    every call site — the return value is exactly what the grid builder
    consumes.

    Row-chunks the endpoint axis instead of materializing the full
    (2N, 2N) distance matrix. This is exact, not an approximation: max is
    order- and grouping-insensitive over non-NaN reals (these distances
    are sums of squares under a sqrt, so never NaN), so accumulating
    ``r1 = max(r1, chunk.max())`` over row bands is identical to the
    single full-matrix max it replaces. ``chunk_rows`` bounds the
    transient: one row-chunk of ``rows`` rows allocates O(1) ``(rows, n)``
    float64 arrays at 8 bytes each.
    """
    ex = np.concatenate([seg_l, seg_r])
    if ex.shape[0] == 0:
        return 0.0
    # Three exact reductions of the same max: distinct endpoints (joined
    # wires share them and a max does not see repeats); a lower-triangular
    # scan (the pair value is bit-symmetric, so each row band scans only
    # the columns from its own first row on); and sqrt taken once at the
    # end (correctly rounded and monotone).
    ex = np.unique(ex, axis=0)
    n = ex.shape[0]
    x = ex[:, 0]
    y = ex[:, 1]
    z = ex[:, 2]
    if chunk_rows is None:
        chunk_rows = max(1, 4_000_000 // (16 * n))
    s2 = 0.0
    for i0 in range(0, n, chunk_rows):
        i1 = min(i0 + chunk_rows, n)
        dxe = x[i0:i1, None] - x[None, i0:]
        dye = y[i0:i1, None] - y[None, i0:]
        hze = (z[i0:i1, None] - ground_z) + (z[None, i0:] - ground_z)
        chunk_max = float((dxe * dxe + dye * dye + hze * hze).max())
        if chunk_max > s2:
            s2 = chunk_max
    return float(np.sqrt(s2)) * 1.001


def _gamma(lam, k):
    """(λ² − k²)^{1/2} with vertical cuts down from +k / up from −k."""
    return np.sqrt(-1j * (lam - k)) * np.sqrt(1j * (lam + k))


def _d12(lam, k1, k2):
    """NEC eqs 154–155 kernels (the 2s of eqs 141–142 are inside)."""
    g1 = _gamma(lam, k1)
    g2 = _gamma(lam, k2)
    k1s = k1 * k1
    k2s = k2 * k2
    d1 = 2.0 / (g1 + g2) - 2.0 * k2s / (g2 * (k1s + k2s))
    d2 = 2.0 / (k1s * g2 + k2s * g1) - 2.0 / (g2 * (k1s + k2s))
    return d1, d2, g2


def _bessel_j0_j1x(x):
    """(J₀(x), J₁(x)/x) with a series switch at small |x| (ρ → 0 safe)."""
    x = np.asarray(x, dtype=np.complex128)
    small = np.abs(x) < 1e-6
    xs = np.where(small, 1.0, x)
    j0 = np.where(small, 1.0 - 0.25 * x * x, jv(0, xs))
    j1x = np.where(small, 0.5 - x * x / 16.0, jv(1, xs) / xs)
    return j0, j1x


def _integrand_six(lam, rho, h, k1, k2, form):
    """The six λ-integrands of NEC eqs 148–153, stacked (6, n):

      0: ∂²V′₂₂/∂ρ²      [D₂ e^{−γ₂h} J₀″(λρ) λ³,  J₀″ = J₁/x − J₀]
      1: ∂²V′₂₂/∂z²      [D₂ γ₂² e^{−γ₂h} J₀ λ]
      2: ∂²V′₂₂/∂ρ∂z     [+D₂ γ₂ e^{−γ₂h} J₁ λ²,   J₀′ = −J₁]
      3: (1/ρ)∂V′₂₂/∂ρ   [−D₂ e^{−γ₂h} (J₁/x) λ³]
      4: V′₂₂            [D₂ e^{−γ₂h} J₀ λ]
      5: U′₂₂            [D₁ e^{−γ₂h} J₀ λ]

    ``form`` = "J" (Bessel, integrate 0→∞) or "H" (Hankel, ½H₀⁽²⁾ for J₀
    over the full fig-14 contour). Identity 0 + 3 + λ²·4 = 0 (Laplacian
    of J₀) holds pointwise and is unit-tested.
    """
    lam = np.asarray(lam, dtype=np.complex128)
    d1, d2, g2 = _d12(lam, k1, k2)
    e = np.exp(-g2 * h)
    x = lam * rho
    if form == "J":
        b0, b1x = _bessel_j0_j1x(x)
    else:
        b0 = 0.5 * hankel2(0, x)
        b1x = 0.5 * hankel2(1, x) / x
    l2 = lam * lam
    l3 = l2 * lam
    common = d2 * e
    return np.stack(
        [
            common * (b1x - b0) * l3,
            common * g2 * g2 * b0 * lam,
            common * g2 * (b1x * x) * l2,
            -common * b1x * l3,
            common * b0 * lam,
            d1 * e * b0 * lam,
        ]
    )


def _gauss_segment(f, z0, z1):
    """∫ f over the straight segment z0→z1, f returning (6, n)."""
    mid = 0.5 * (z0 + z1)
    half = 0.5 * (z1 - z0)
    nodes = mid + half * _GX
    return f(nodes) @ (_GW * half)


def _adaptive_segment(f, z0, z1, rtol, depth=_ADAPT_DEPTH, whole=None):
    """Recursive bisection Gauss quadrature on z0→z1 (vector-valued).

    The tolerance is RELATIVE to the local segment magnitude: near the
    small-|λρ| part of the Hankel contour the integrand reaches ~1/(k₂ρ)²
    (canceled by neighboring sections down to the ~C₃/R₁ answer), so an
    absolute target is unreachable there while a relative one keeps the
    post-cancellation error at ~rtol·(peak/answer) — set rtol accordingly
    small (1e−11 leaves ~1e−7 after a 1e4 cancellation).
    """
    if whole is None:
        whole = _gauss_segment(f, z0, z1)
    mid = 0.5 * (z0 + z1)
    left = _gauss_segment(f, z0, mid)
    right = _gauss_segment(f, mid, z1)
    better = left + right
    err = np.max(np.abs(better - whole))
    scale = np.max(np.abs(better))
    if depth <= 0 or err <= rtol * max(scale, 1e-300):
        return better
    return _adaptive_segment(f, z0, mid, rtol, depth - 1, left) + _adaptive_segment(
        f, mid, z1, rtol, depth - 1, right
    )


def _tail(f, z0, direction, panel, rtol, ref_scale, panel0=None, max_panels=800):
    """Panel-by-panel tail ∫ from z0 toward ``direction``·∞; stops when two
    consecutive panels are below rtol·scale.

    ``panel`` is the asymptotic panel length (0.2π/max(ρ,h) resolves the
    Bessel/exponential oscillation out there). At small R₁ that length is
    enormous compared to the k-scale structure near the tail's start, so
    the first panels ramp geometrically from ``panel0`` (≈ the k-scale) up
    to ``panel`` — a single Gauss rule leaping from |λ| ~ k to ~1/R₁ was
    the dominant Hankel-form error at R₁ ≲ 1e−3 wavelengths. Decay along
    NEC's tail directions is exponential (rate ≥ ~R₁ per unit |λ| relative
    to ``panel``), so plain summation converges without Shanks
    acceleration."""
    total = 0.0
    quiet = 0
    z = z0
    step = panel if panel0 is None else min(panel0, panel)
    for _ in range(max_panels):
        z_next = z + step * direction
        contrib = _gauss_segment(f, z, z_next)
        total = total + contrib
        z = z_next
        step = min(2.0 * step, panel)
        scale = max(np.max(np.abs(total)), ref_scale)
        contrib_max = np.max(np.abs(contrib))
        # ``== 0.0`` matters: at eps_t = 1 the integrands are identically
        # zero and ``0 < rtol * 0`` would never trip the quiet counter,
        # burning all max_panels on an exactly-zero tail.
        if contrib_max == 0.0 or contrib_max < rtol * scale:
            quiet += 1
            if quiet >= 2:
                break
        else:
            quiet = 0
    return total


def _six_integrals(eps_t, k2, rho, h, rtol=1e-9, form=None):
    """Evaluate the six integrals at one (ρ, h) pair; returns (6,) complex.

    Contour selection: Bessel form (fig 13) for ρ < 2h — a widened version
    of the manual's ρ < h/2 rule, see the inline comment — and the Hankel
    form (fig 14) otherwise. ``form`` ("J"/"H") overrides the rule where
    both converge — the cross-form agreement test uses it.
    """
    eps_t = complex(eps_t)
    if eps_t == 1.0:
        # Free space: D1 = D2 = 0 identically. Short-circuit rather than
        # integrate ulp noise (whose relative convergence test never trips
        # — the tails would burn max_panels on ~1e-16 values).
        return np.zeros(6, dtype=np.complex128)
    k2 = float(k2)
    k1 = k2 * np.sqrt(eps_t)
    if k1.imag > 0:
        k1 = np.conj(k1)
    rho = float(rho)
    h = float(h)
    if rho < 0 or h < 0 or (rho == 0.0 and h == 0.0):
        raise ValueError(f"need rho, h >= 0 and R1 > 0, got {(rho, h)!r}")

    scale = max(rho, h)
    panel = 0.2 * np.pi / scale
    kmax = max(abs(k1), k2)
    # Contour landmarks never need to chase branch points the integrand
    # can't reach: e^{-gamma_2 h} / the Hankel tail kill everything beyond
    # ~50/scale, so for enormous |k1| (PEC-limit eps ~ 1e16) the k1-shaped
    # waypoints cap there. Any cut crossing past the cap sits between two
    # numerical zeros. No-op for physical grounds (|k1| <~ 10 k2). The
    # fig-13 end-of-adaptive landmark takes this as-is; the fig-14
    # waypoint d needs a branch-point-aware version — see below.
    kcap = 1.2 * k2 + 50.0 / scale
    kmax_eff = min(kmax, kcap)
    qtol = min(rtol, 1e-11)  # per-segment relative tolerance

    # The Bessel form has no λρ → 0 pole; its horizontal tail decays like
    # e^{−λh} with |J₀| bounded by e^{Im λ·ρ} ≤ e^{ρ/h}, so it converges
    # for any ρ ≲ h at ~48·ρ/h panels. Widen NEC's ρ < h/2 rule to ρ < 2h
    # to shrink the Hankel region (whose small-|λρ| cancellation costs
    # accuracy at very small R₁); both forms are unit-tested to agree in
    # the overlap band.
    use_bessel = rho < 2.0 * h if form is None else form == "J"
    if use_bessel:

        def f(lam):
            return _integrand_six(lam, rho, h, k1, k2, "J")

        # Fig 13: 0 → p(1+j) diagonal, then horizontal at Im λ = p. The
        # horizontal passes above the k₂/k₁ cuts (they run downward);
        # adaptive quadrature to past the branch points, then panel tail.
        p = min(1.0 / rho if rho > 0 else np.inf, 1.0 / h)
        brk = p * (1.0 + 1.0j)
        end_adapt = 1.3 * kmax_eff + 3.0 * p + 1.0j * p
        total = _adaptive_segment(f, 0.0 + 0.0j, brk, qtol)
        if end_adapt.real > brk.real:
            total = total + _adaptive_segment(f, brk, end_adapt, qtol)
            tail_start = end_adapt
        else:
            tail_start = brk
        total = total + _tail(
            f, tail_start, 1.0 + 0.0j, panel, rtol, np.max(np.abs(total))
        )
        return total

    def f(lam):
        return _integrand_six(lam, rho, h, k1, k2, "H")

    # Fig 14 contour. Tail slope matches the steepest-descent direction
    # λᵢ/λᵣ = ∓ρ/h; waypoints from the manual (p. 52–53).
    r1 = np.hypot(rho, h)
    dir_right = (h - 1.0j * rho) / r1
    dir_left = (-h - 1.0j * rho) / r1
    a = -0.4j * k2
    b = (0.6 + 0.2j) * k2
    c = (1.02 + 0.2j) * k2
    # Waypoint d, where the run turns into the descending tail. It has to
    # clear the k₁ branch point: γ₁'s cut runs straight DOWN from +k₁, so
    # a d left of k₁.real starts the tail on the far side of that cut and
    # γ₁ flips sign over the live part of the contour. The ``kcap`` cap is
    # keyed to max(ρ, h) and at grazing can fall below k₁ — the fix keys
    # d to 1.01·k₁.real once its neighborhood is numerically dead
    # (e^{−(k₁ᵣh − k₁ᵢρ)} below e^{-50}, or |k₁| > 200·k₂, past any
    # physical ground: sea water is |k₁| ≈ 95·k₂).
    k1_dead = k1.real * h - k1.imag * rho >= 50.0
    cap_d = kcap if k1_dead or abs(k1) > 200.0 * k2 else max(kcap, 1.01 * k1.real)
    d = (
        1.01 * k1.real + 0.99j * max(k1.imag, -cap_d)
        if 1.01 * k1.real <= cap_d
        else cap_d + 0.0j
    )
    if d.real < 1.1 * k2:
        d = 1.1 * k2 + 1.0j * d.imag

    total = _adaptive_segment(f, a, b, qtol)
    total = total + _adaptive_segment(f, b, c, qtol)
    total = total + _adaptive_segment(f, c, d, qtol)
    ref = np.max(np.abs(total))
    p0 = 0.5 * kmax
    total = total + _tail(f, d, dir_right, panel, rtol, ref, panel0=p0)
    # The left tail runs −∞ → a on the contour; _tail integrates outward
    # from a, so its contribution enters with a minus sign.
    total = total - _tail(f, a, dir_left, panel, rtol, ref, panel0=p0)
    return total


def _six_integrals_batch(eps_t, k2, rho, h, rtol=1e-9, form=None):
    """``_six_integrals`` over parallel (ρ, h) arrays; returns (n, 6) complex.

    Distributes independent contour evaluations across CPU worker threads
    (SciPy/AMOS Bessel & Hankel evaluations release the GIL), preserving
    exact per-point numerical identity with the sequential loop.
    """
    rho = np.asarray(rho, dtype=float).ravel()
    h = np.asarray(h, dtype=float).ravel()
    eps_t = complex(eps_t)
    n = int(rho.size)
    if eps_t == 1.0:
        return np.zeros((n, 6), dtype=np.complex128)
    out = np.empty((n, 6), dtype=np.complex128)
    if n == 0:
        return out

    workers = max(1, resolved_cpu_workers())
    chunk = max(1, min(16, n // (workers * 4)))

    def _run_chunk(i0: int, i1: int) -> None:
        for i in range(i0, i1):
            out[i] = _six_integrals(eps_t, k2, rho[i], h[i], rtol, form)

    parallel_for_ranges(n, chunk, _run_chunk, min_blocks=2)
    return out


def _c1(k2, omega, mu):
    """NEC eq 123 normalization for a unit current moment Iℓ = 1."""
    return -1j * omega * mu / (4.0 * np.pi * k2 * k2)


def _limits_r1_zero(eps_t, k2, theta, omega, mu):
    """Analytic R₁ → 0 surface limits, NEC eqs 169–172."""
    eps_t = complex(eps_t)
    theta = np.asarray(theta, dtype=float)
    k1s = k2 * k2 * eps_t
    k2s = k2 * k2
    c1 = _c1(k2, omega, mu)
    c2 = (k1s - k2s) / (k1s + k2s)
    c3 = k2s * (k1s - k2s) / (k1s + k2s) ** 2
    s = np.sin(theta)
    co = np.cos(theta)
    # (1 − sinθ)/cosθ and (1 − sinθ)/cos²θ, θ → π/2 limits 0 and 1/2.
    near = np.abs(co) < 1e-8
    co_safe = np.where(near, 1.0, co)
    q1 = np.where(near, 0.0, (1.0 - s) / co_safe)
    q2 = np.where(near, 0.5, (1.0 - s) / (co_safe * co_safe))
    return {
        "IrhoV": c1 * c3 * k1s * q1,
        "IzV": np.full_like(q1, c1 * c3 * k1s, dtype=np.complex128),
        "IrhoH": c1 * k2s * (c2 - c3 + c3 * q2),
        "IphiH": -c1 * k2s * (c2 - c3 * q2),
    }


def iv_surfaces_direct(
    eps_t, k2, R1, theta, rtol=1e-9, omega=None, mu=_MU0
):
    """Direct (no-grid) evaluation of the four NEC interpolation surfaces
    I_ρ^V, I_z^V, I_ρ^H, I_φ^H (eqs 156–159) at points (R₁, θ).

    R₁ in the length unit of 1/k₂; θ = atan2(z+z′, ρ) in radians,
    0 ≤ θ ≤ π/2. Returns a dict of complex arrays shaped like R₁. Unit
    dipole moment; ω defaults to k₂·c (SI).

    This is the grid's fill function and the tests' oracle hook — O(ms)
    per point, not for per-pair use in assembly.
    """
    if omega is None:
        omega = k2 * _C_LIGHT
    R1 = np.asarray(R1, dtype=float)
    theta = np.asarray(theta, dtype=float)
    R1b, thb = np.broadcast_arrays(R1, theta)
    out_shape = R1b.shape
    R1f = R1b.ravel()
    thf = thb.ravel()

    eps_t = complex(eps_t)
    k1s = k2 * k2 * eps_t
    k2s = k2 * k2
    c1 = _c1(k2, omega, mu)

    keys = _SURF_KEYS
    out = {kk: np.zeros(R1f.shape, dtype=np.complex128) for kk in keys}

    zero = R1f == 0.0
    if np.any(zero):
        lim = _limits_r1_zero(eps_t, k2, thf[zero], omega, mu)
        for kk in keys:
            out[kk][zero] = lim[kk]

    nz = np.nonzero(~zero)[0]
    if nz.size:
        r1 = R1f[nz]
        rho = np.maximum(r1 * np.cos(thf[nz]), 0.0)
        h = np.maximum(r1 * np.sin(thf[nz]), 0.0)
        six = _six_integrals_batch(eps_t, k2, rho, h, rtol)
        v_rr, v_zz, v_rz, v_r1, v, u = six.T
        phase = r1 * np.exp(1j * k2 * r1)
        out["IrhoV"][nz] = c1 * phase * k1s * v_rz
        out["IzV"][nz] = c1 * phase * k1s * (v_zz + k2s * v)
        out["IrhoH"][nz] = c1 * phase * k2s * (v_rr + u)
        out["IphiH"][nz] = -c1 * phase * k2s * (v_r1 + u)

    return {kk: out[kk].reshape(out_shape) for kk in keys}


def greens_free_space_check(k2, rho, h, form, rtol=1e-9):
    """Contour/branch self-test: ∫₀^∞ (λ/γ₂) e^{−γ₂h} J₀(λρ) dλ over the
    module's own contours must equal the Sommerfeld identity value
    e^{−jk₂R}/R. ``form`` picks the fig-13 ("J") or fig-14 ("H") path
    regardless of the ρ < 2h production rule, so both machines are
    testable on overlapping points. Returns (numeric, exact)."""
    k2 = float(k2)
    rho = float(rho)
    h = float(h)
    r = np.hypot(rho, h)

    def f6(lam):
        lam = np.asarray(lam, dtype=np.complex128)
        g2 = _gamma(lam, k2)
        x = lam * rho
        if form == "J":
            b0, _ = _bessel_j0_j1x(x)
        else:
            b0 = 0.5 * hankel2(0, x)
        val = (lam / g2) * np.exp(-g2 * h) * b0
        return np.stack([val] * 6)

    scale = max(rho, h)
    panel = 0.2 * np.pi / scale
    if form == "J":
        p = min(1.0 / rho if rho > 0 else np.inf, 1.0 / h, 10.0 * k2)
        brk = p * (1.0 + 1.0j)
        end_adapt = 1.3 * k2 + 3.0 * p + 1.0j * p
        total = _adaptive_segment(f6, 0.0 + 0.0j, brk, rtol)
        if end_adapt.real > brk.real:
            total = total + _adaptive_segment(f6, brk, end_adapt, rtol)
            start = end_adapt
        else:
            start = brk
        total = total + _tail(f6, start, 1.0 + 0.0j, panel, rtol, np.max(np.abs(total)))
    else:
        dir_right = (h - 1.0j * rho) / r
        dir_left = (-h - 1.0j * rho) / r
        a = -0.4j * k2
        b = (0.6 + 0.2j) * k2
        c = (1.02 + 0.2j) * k2
        d = 1.3 * k2 + 0.0j
        total = _adaptive_segment(f6, a, b, rtol)
        total = total + _adaptive_segment(f6, b, c, rtol)
        total = total + _adaptive_segment(f6, c, d, rtol)
        ref = np.max(np.abs(total))
        total = total + _tail(f6, d, dir_right, panel, rtol, ref, panel0=0.5 * k2)
        total = total - _tail(f6, a, dir_left, panel, rtol, ref, panel0=0.5 * k2)

    exact = np.exp(-1j * k2 * r) / r
    return complex(total[0]), complex(exact)


# ---------------------------------------------------------------------------
# Past the grid: the large-R1 ground remainder
# ---------------------------------------------------------------------------
#
# The grid stops at `r1_max` (at most _SOMM_R1_CAP_LAMBDA wavelengths), and
# freezing the edge amplitude there is harmless at steep angles (each
# surface has settled to its geometric-optics value by 15 λ) and wrong near
# grazing, where the reflected space wave cancels the direct one and the
# ground wave is what is left — the frozen edge overstates it by a factor
# growing like R1. Raising the cap does not help (fill cost grows like the
# radius squared, and the Hankel-form contour loses the answer to
# cancellation past ~20 λ), so past the edge the surfaces are evaluated
# asymptotically from the same integrals by the modified saddle-point
# method (Felsen & Marcuvitz, "Radiation and Scattering of Waves", 1973,
# sec. 4.4; Banos, "Dipole Radiation in the Presence of a Conducting
# Half-Space", 1966, ch. 3). Write the six eqs 148-153 integrands' spectral
# factors through the plane-wave Fresnel coefficients:
#
#     D1 * gamma2 = R_TE + C2,        R_TE = (g2 - g1) / (g2 + g1)
#     D2 * gamma2 = (R_TM - C2) / k1^2,
#                   R_TM = (k1^2 g2 - k2^2 g1) / (k1^2 g2 + k2^2 g1)
#
# and change variable to the complex angle alpha, lambda = k2 cos(alpha),
# gamma2 = j k2 sin(alpha): one saddle, at alpha = theta. Three pieces:
#
#  1. The saddle (geometric optics): each integral -> f(theta)
#     e^{-jkR1}/R1. Exact to O(1/(k2 R1)).
#  2. The pole of R_TM (the Sommerfeld/Zenneck pole), subtracted before
#     the saddle-point step and integrated exactly — the uniform (Banos)
#     form of Norton's surface wave, carrying the 1/R1² ground wave at
#     grazing (the Faddeeva bracket `_pole_bracket`).
#  3. The branch point of gamma1 at lambda = k1: the lateral wave through
#     the ground, dead for a lossy soil or any appreciable height.
#
# The asymptotic form is MATCHED to the interpolated edge value, and the
# mismatch is carried forward decaying like the term it stands for:
#
#     S(R1, theta) = S_asym(R1, theta)
#                    + [S_grid(r1_max, theta) - S_asym(r1_max, theta)] r1_max/R1
#
# so the remainder is continuous at the edge by construction and tends to
# the exact geometric-optics limit as R1 -> inf. The pole and lateral
# terms lean on the Hankel asymptotic and are tapered out between
# _FAR_TAPER_DEG = 50 and 70 degrees. Measured against an independent
# evaluation of the same integrals over eight grounds, R1 = 16..1000 λ,
# theta = 0.05..89°: at most 7e-4 of the image-field scale, and 1e-4 on
# every lossy ground, where the frozen edge was off by up to 0.83 of it.

def _pole_bracket(s):
    """1/s + j sqrt(pi) w(s), w the Faddeeva function (vectorized)."""
    s = np.asarray(s, dtype=np.complex128)
    out = np.empty_like(s)
    big = np.abs(s) > _FAR_BRACKET_SERIES
    small = ~big
    if np.any(small):
        ss = s[small]
        out[small] = 1.0 / ss + 1j * np.sqrt(np.pi) * wofz(ss)
    if np.any(big):
        # w(s) ~ (j/sqrt(pi)) sum_n (2n-1)!!/(2^n s^{2n+1}) for Im s >= 0:
        # the bracket is minus that sum from n = 1.
        sb = s[big]
        inv2 = 1.0 / (sb * sb)
        term = 0.5 * inv2 / sb
        acc = term.copy()
        for n in range(2, 10):
            term = term * (2 * n - 1) * 0.5 * inv2
            acc = acc + term
        # Below the real axis w picks up 2 e^{-s^2} (never reached for a
        # passive ground, whose pole image sits in the closed upper half).
        lower = sb.imag < 0.0
        corr = np.where(lower, 2j * np.sqrt(np.pi) * np.exp(-sb * sb), 0.0)
        out[big] = -acc + corr
    return out


def _far_taper(theta):
    lo, hi = np.radians(_FAR_TAPER_DEG[0]), np.radians(_FAR_TAPER_DEG[1])
    x = np.clip((theta - lo) / (hi - lo), 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * x))


def _far_constants(eps_t, k2, omega, mu):
    """The per-grid constants of :func:`far_surfaces`, or None for free
    space (whose surfaces are identically zero)."""
    eps = complex(eps_t)
    if eps == 1.0:
        return None
    k = float(k2)
    ks = k * k
    k1 = k * np.sqrt(eps)
    if k1.imag > 0:
        k1 = np.conj(k1)
    k1s = k1 * k1
    # The pole of R_TM, sin(alpha_p) = -1/sqrt(eps+1), and the residue of
    # f_V = (R_TM - C2)/k1^2 there, in alpha.
    sap = -1.0 / np.sqrt(eps + 1.0)
    ap = np.arcsin(sap)
    cap_ = np.cos(ap)
    g1p = np.sqrt(ks * cap_ * cap_ - k1s + 0j)
    dden = k1s * 1j * k * cap_ - ks * ks * cap_ * sap / g1p
    res_fv = 2.0 * (1j * k * sap) / dden
    g2k1 = np.sqrt(k1s - ks + 0j)  # gamma2 at the k1 branch point
    if g2k1.real < 0:
        g2k1 = -g2k1
    return {
        "eps": eps,
        "k1": complex(k1),
        "c2": (eps - 1.0) / (eps + 1.0),
        "c1k": -1j * float(omega) * float(mu) / (4.0 * np.pi),  # C1 * k2^2
        "ap": complex(ap),
        "res_fv": complex(res_fv),
        "g2k1": complex(g2k1),
        "k2": k,
    }


def far_surfaces(eps_t, k2, R1, theta, omega=None, mu=_MU0):
    """The four surfaces I_rho^V, I_z^V, I_rho^H, I_phi^H at large R1 from
    the saddle, pole and lateral-wave asymptotics (the block comment above)
    — WITHOUT the edge matching, which :meth:`SommerfeldGrid.eval` applies.
    Same normalization as :func:`iv_surfaces_direct`: the surfaces multiply
    g = e^{-jkR1}/R1. R1 and theta broadcast; theta in [0, pi/2]."""
    if omega is None:
        omega = k2 * _C_LIGHT
    R1 = np.asarray(R1, dtype=float)
    theta = np.asarray(theta, dtype=float)
    R1b, thb = np.broadcast_arrays(R1, theta)
    shape = R1b.shape
    r1 = R1b.ravel()
    th = thb.ravel()
    keys = _SURF_KEYS
    fc = _far_constants(eps_t, k2, omega, mu)
    if fc is None:
        return {kk: np.zeros(shape, dtype=np.complex128) for kk in keys}
    k = fc["k2"]
    ks = k * k
    k1 = fc["k1"]
    k1s = k1 * k1
    c2 = fc["c2"]

    c = np.cos(th)
    s = np.sin(th)
    # 1. the saddle (geometric optics), as normalized integrals n_* =
    # (integral) * R1 e^{jkR1} of eqs 148-153 at the saddle.
    g2 = 1j * k * s
    g1 = np.sqrt(ks * c * c - k1s + 0j)
    rtm = (k1s * g2 - ks * g1) / (k1s * g2 + ks * g1)
    rte = (g2 - g1) / (g2 + g1)
    fv = (rtm - c2) / k1s
    n_rz = -ks * c * s * fv
    n_zzv = ks * c * c * fv  # (d2/dz2 + k2^2) V
    n_rr = -ks * c * c * fv
    n_r1 = -1j * k / r1 * fv
    n_u = rte + c2

    wt = _far_taper(th)
    live = wt > 0.0
    if np.any(live):
        idx = np.nonzero(live)[0]
        rl, tl, cl, sl, wl = r1[idx], th[idx], c[idx], s[idx], wt[idx]
        om = k * rl
        # 2. the pole of R_TM.
        ap = fc["ap"]
        sap = np.sin(ap)
        cap_ = np.cos(ap)
        res_fv = fc["res_fv"]
        sp = np.sqrt(2.0 * om) * np.exp(-0.25j * np.pi) * np.sin(0.5 * (ap - tl))
        inv_a0 = np.sqrt(0.5 * om) * np.exp(-0.25j * np.pi)  # 1/alpha'(0)
        amp = wl * res_fv * np.sqrt(cap_ / cl + 0j) * inv_a0 * _pole_bracket(sp)
        n_rz[idx] += -ks * cap_ * sap * amp
        n_zzv[idx] += ks * cap_ * cap_ * amp
        n_rr[idx] += -ks * cap_ * cap_ * amp
        n_r1[idx] += -1j * k * cap_ / (rl * cl) * amp

        # 3. the lateral wave (gamma1's branch point at k1).
        g2k1 = fc["g2k1"]
        rho = rl * cl
        h = rl * sl
        # |e^{-j k1 rho - gamma2(k1) h}| below e^{-50}: nothing to add.
        lat = (g2k1.real * h - k1.imag * rho < 50.0) & (rho > 0.0)
        if np.any(lat):
            j2 = np.nonzero(lat)[0]
            rho, h, rr_, w2 = rho[j2], h[j2], rl[j2], wl[j2]
            rp = rho - 1j * h * k1 / g2k1
            base = (
                -1j
                * w2
                * np.exp(-1j * k1 * rho - g2k1 * h + 1j * k * rr_)
                * rr_
                / (np.sqrt(rho) * (rp * np.sqrt(rp)))
            )
            dd2 = -2.0 * ks / (k1s * g2k1) ** 2
            dd1 = -2.0 / (g2k1 * g2k1)
            sel = idx[j2]
            n_rr[sel] += dd2 * (-k1 * k1s) * base
            n_rz[sel] += dd2 * (1j * g2k1 * k1s) * base
            n_zzv[sel] += dd2 * (g2k1 * g2k1 * k1 + ks * k1) * base
            n_r1[sel] += dd2 * (-1j * k1s / rho) * base
            n_u[sel] += dd1 * k1 * base

    c1 = fc["c1k"] / ks
    out = {
        "IrhoV": c1 * k1s * n_rz,
        "IzV": c1 * k1s * n_zzv,
        "IrhoH": c1 * ks * (n_rr + n_u),
        "IphiH": -c1 * ks * (n_r1 + n_u),
    }
    return {kk: out[kk].reshape(shape) for kk in keys}


# ---------------------------------------------------------------------------
# Interpolation grid
# ---------------------------------------------------------------------------


class SommerfeldGrid:
    """NEC-style bivariate interpolation grid over
    :func:`iv_surfaces_direct` — EAGER ONLY (M2d-B scope: one grid per
    solve, no lazy fill / frequency ladder / disk cache; the reference's
    caching machinery is deliberately not ported).

    Uniform (R₁, θ) near regions per theory-manual fig 12, spacings in
    wavelengths of k₂ (Δθ in degrees), with ``r_near`` = min(r1_max,
    _SOMM_R1_NEAR_LAMBDA·λ) and every zone split at
    _SOMM_TH_SPLIT_DEG = 30° so the inner zone's two bands can carry
    different R₁ lattices:

      1: R₁ ∈ [0, 0.2λ],      θ ∈ [0°, 30°],  ΔR₁ = 0.01λ‡, Δθ = 10°
      2: R₁ ∈ [0, 0.2λ],      θ ∈ [30°, 90°], ΔR₁ = 0.01λ‡, Δθ = 10°
      3: R₁ ∈ [0.2λ, r_near], θ ∈ [0°, 30°],  ΔR₁ = 0.05λ†, Δθ = 5°
      4: R₁ ∈ [0.2λ, r_near], θ ∈ [30°, 90°], ΔR₁ = 0.1λ†,  Δθ = 10°

    († capped at one sixth of the lateral-wave beat length
    2π/|k₁ − k₂| — the manual's own caveat that grid 2 needs finer ΔR₁
    for high-εr low-loss grounds, applied to both outer near regions.)
    (‡ keyed down to the near-interface boundary layer width 1/(4|k₁|),
    floored at 0.2λ/(_SOMM_N0_CAP − 1); region 1 takes the same keyed
    spacing on a layer thinner than 0.01λ or an undamped ground wave,
    floored at 0.01λ/16, with Δθ following the undamped wave — see
    _SOMM_NEAR_GRAZE_KEYED.)

    When the geometry extends past ``r_near``, two coarse far regions
    cover the rest (the surfaces' fine lateral-wave structure has decayed
    out there):

      5: R₁ ∈ [r_near, r1_max], θ ∈ [0°, 30°],  ΔR₁ = 0.2λ, Δθ = 2.5°
      6: R₁ ∈ [r_near, r1_max], θ ∈ [30°, 90°], ΔR₁ = 0.2λ, Δθ = 10°

    Two modernizations vs NEC: ``r1_max`` is sized to the geometry that
    will query the grid (instead of a hard 1λ plus Norton asymptotics
    beyond), and the spacing keying above. Values at R₁ = 0 come from the
    analytic eqs 169–172 limits via :func:`iv_surfaces_direct`.

    :meth:`eval` interpolates all four surfaces with a 4×4 Lagrange
    (bivariate cubic) stencil, vectorized over query batches; measured
    accuracy vs direct evaluation is ~1e−4 (gated at 1e−3, NEC's own
    bar). Queries need R₁ ≥ 0 and 0 ≤ θ ≤ π/2; past r1_max the table is
    continued by the matched large-R₁ asymptotic (:func:`far_surfaces`),
    which is continuous with it at the edge.
    """

    def __init__(
        self,
        eps_t,
        k2,
        r1_max,
        rtol=1e-6,
        omega=None,
        mu=_MU0,
    ):
        self.eps_t = complex(eps_t)
        self.k2 = float(k2)
        self.omega = k2 * _C_LIGHT if omega is None else float(omega)
        self.mu = float(mu)
        lam = 2.0 * np.pi / self.k2
        # Clamp to [0.35 lambda, cap]: never smaller than the near grid,
        # never larger than the far-pair cap that bounds fill cost.
        self.r1_max = min(max(float(r1_max), 0.35 * lam), _SOMM_R1_CAP_LAMBDA * lam)

        k1 = self.k2 * np.sqrt(self.eps_t)
        if k1.imag > 0:
            k1 = np.conj(k1)
        # Lateral-wave beat keying only matters while the interface wave
        # is a visible feature: for |k1|/k2 beyond any physical ground
        # (PEC-limit tests, |eps| ~ 1e16) the surfaces are ~1/sqrt(eps)
        # small and the keying would explode the node count — skip it.
        beat = (
            2.0 * np.pi / max(abs(k1 - self.k2), 1e-30)
            if abs(k1) <= 12.0 * self.k2
            else np.inf
        )

        # The near/far split: the fine tabulation stops at r_near; for
        # grids that small it equals r1_max and the layout is identical
        # to the near-only one.
        self.r_near = min(self.r1_max, _SOMM_R1_NEAR_LAMBDA * lam)

        # Region 2's θ spacing is keyed to the NEAR extent: near grazing
        # the surfaces vary on the height scale h = R₁·sinθ, so a fixed
        # Δθ grows ever coarser in h as R₁ grows. Keep r_near·Δθ ≲ 0.07λ.
        dth2_target = min(5.0, np.degrees(0.07 * lam / self.r_near))
        n_th2 = int(np.ceil(_SOMM_TH_SPLIT_DEG / dth2_target)) + 1
        dth2 = _SOMM_TH_SPLIT_DEG / (n_th2 - 1)

        self.r_break = 0.2 * lam

        # The near zone is split at th_split like the outer zones, because
        # its two bands need different R1 lattices. Ground contact queries
        # the surfaces at R1 = z + z' << lambda and theta near 90 deg,
        # where they carry a boundary layer of width ~1/|k1|: on sea water
        # that is 2e-3 λ — entirely inside the first 0.01-λ cell — and
        # interpolating across it cost 0.13 ohm on every shipped contact
        # answer (the reference's #443/#2298 measurements). The steep band
        # (region 2) resolves it at ~4 nodes per layer width, capped so
        # the eps~ → ∞ decks cannot explode the node count. The grazing
        # band (region 1) keys only where the fixed lattice cannot follow
        # the ground (thin layer or undamped ground wave); the split sits
        # at 30 deg because the evaluator's slow contours reach past 20:
        # at 30 the steep band's keyed rows are all on the fast path.
        layer = 1.0 / max(abs(k1), 1e-300)
        dr0 = min(0.01 * lam, max(layer / 4.0, self.r_break / (_SOMM_N0_CAP - 1)))
        # When the layer is unresolvable even at the cap, the R1 = 0 node
        # (the analytic eqs 169-172 limit, O(1)) poisons the first cells,
        # whose true values are the smooth small tail the layer decays to.
        # Fill that node at half a cell instead.
        self._r0_fill = 0.5 * dr0 if layer < 0.25 * dr0 else 0.0

        split = _SOMM_TH_SPLIT_DEG
        # The grazing band keyed to the soil where its fixed lattice
        # cannot follow the ground (the _SOMM_NEAR_GRAZE_KEYED note has
        # which grounds): wires a few cm up (surface radials) DO query
        # small R1 at grazing, so a thin layer is keyed in both bands.
        undamped = abs(k1.imag) * self.r_break < 1.0
        thin = layer < 0.01 * lam
        keyed = _SOMM_NEAR_GRAZE_KEYED and (thin or undamped)
        dr_graze = max(dr0, _SOMM_GRAZE_DR_FLOOR_LAMBDA * lam) if keyed else 0.01 * lam
        dth_graze = 10.0
        if _SOMM_NEAR_GRAZE_KEYED and undamped:
            target = min(10.0, np.degrees(1.0 / (self.r_break * k1.real)))
            n_th0 = min(int(np.ceil(_SOMM_TH_SPLIT_DEG / target)) + 1, _SOMM_NTH0_CAP)
            dth_graze = _SOMM_TH_SPLIT_DEG / (n_th0 - 1)
        layout = [
            (0.0, self.r_break, dr_graze, 0.0, split, dth_graze),
            (0.0, self.r_break, dr0, split, 90.0, 10.0),
            (self.r_break, self.r_near, min(0.05 * lam, beat / 6.0), 0.0, split, dth2),
            (self.r_break, self.r_near, min(0.1 * lam, beat / 6.0), split, 90.0, 10.0),
        ]
        if self.r1_max > self.r_near * (1.0 + 1e-9):
            dr_far = _SOMM_DR_FAR_LAMBDA * lam
            layout += [
                (self.r_near, self.r1_max, dr_far, 0.0, split, _SOMM_DTH_FAR_DEG),
                (self.r_near, self.r1_max, dr_far, split, 90.0, 10.0),
            ]

        def _build_region(
            reg_idx: int, spec: tuple[float, float, float, float, float, float]
        ) -> dict:
            r0, r1, dr, th0, th1, dth = spec
            n_r = max(int(np.ceil((r1 - r0) / dr)) + 1, 4)
            n_th = int(round((th1 - th0) / dth)) + 1
            r_nodes = r0 + dr * np.arange(n_r)  # last row may pad past r1
            th_nodes = np.radians(th0 + dth * np.arange(n_th))
            rr, tt = np.meshgrid(r_nodes, th_nodes, indexing="ij")
            if reg_idx == 1 and self._r0_fill > 0.0:
                # The unresolvable-layer case: node 0 keeps lattice
                # position R1 = 0 but is FILLED at half a cell.
                rr = rr.copy()
                rr[0, :] = self._r0_fill
            surf = iv_surfaces_direct(
                self.eps_t,
                self.k2,
                rr,
                tt,
                rtol=rtol,
                omega=self.omega,
                mu=self.mu,
            )
            vals = np.stack([surf[key] for key in _SURF_KEYS])
            return {
                "r0": r0,
                "dr": dr,
                "n_r": n_r,
                "th0": np.radians(th0),
                "dth": np.radians(dth),
                "n_th": n_th,
                "vals": vals,
            }

        # Evaluate regions sequentially at the top level so `_six_integrals_batch`
        # distributes all grid points evenly across every CPU core (avoiding the
        # single-region Region-2 bottleneck where 60% of points sit in one region).
        self._regions = [
            _build_region(reg_idx, spec) for reg_idx, spec in enumerate(layout)
        ]

    @staticmethod
    def _lagrange4(u):
        """Cubic Lagrange weights for nodes at 0, 1, 2, 3 evaluated at u."""
        u0 = u
        u1 = u - 1.0
        u2 = u - 2.0
        u3 = u - 3.0
        return np.stack(
            [
                -u1 * u2 * u3 / 6.0,
                u0 * u2 * u3 / 2.0,
                -u0 * u1 * u3 / 2.0,
                u0 * u1 * u2 / 6.0,
            ],
            axis=-1,
        )

    def eval(self, R1, theta):
        """Interpolate the four surfaces at (R1, theta); returns a dict of
        complex arrays shaped like the broadcast inputs."""
        R1 = np.asarray(R1, dtype=float)
        theta = np.asarray(theta, dtype=float)
        r_b, th_b = np.broadcast_arrays(R1, theta)
        shape = r_b.shape
        r_f = r_b.ravel()
        th_f = np.clip(th_b.ravel(), 0.0, 0.5 * np.pi)

        # A negative R1 is a genuine bug; an R1 past r1_max is expected —
        # a far pair beyond the grid cap. The table is read at the edge
        # and continued past it by the matched large-R1 asymptotic
        # (:meth:`_continue_past_edge`).
        if np.any(r_f < 0.0):
            raise ValueError("query R1 must be non-negative")
        past = np.nonzero(r_f > self.r1_max)[0]
        r_true = r_f[past]
        r_f = np.minimum(r_f, self.r1_max)

        th_split = np.radians(_SOMM_TH_SPLIT_DEG)
        # Near/far select: for 4-region grids r_near == r1_max, so the
        # clamped queries all land near and this reduces to the plain
        # routing.
        grazing = th_f <= th_split
        inner = np.where(grazing, 0, 1)
        near = np.where(grazing, 2, 3)
        far = np.where(grazing, 4, 5)
        region_of = np.where(
            r_f <= self.r_break, inner, np.where(r_f <= self.r_near, near, far)
        )

        out = np.empty((len(_SURF_KEYS), r_f.size), dtype=np.complex128)
        for idx, reg in enumerate(self._regions):
            sel = np.nonzero(region_of == idx)[0]
            if sel.size == 0:
                continue
            fr = (r_f[sel] - reg["r0"]) / reg["dr"]
            ft = (th_f[sel] - reg["th0"]) / reg["dth"]
            i0 = np.clip(np.floor(fr).astype(int) - 1, 0, reg["n_r"] - 4)
            j0 = np.clip(np.floor(ft).astype(int) - 1, 0, reg["n_th"] - 4)
            wr = self._lagrange4(fr - i0)  # (n, 4)
            wt = self._lagrange4(ft - j0)
            # gather the 4x4 stencils: vals (4, nR, nTh)
            ii = i0[:, None] + np.arange(4)[None, :]  # (n, 4)
            jj = j0[:, None] + np.arange(4)[None, :]
            block = reg["vals"][:, ii[:, :, None], jj[:, None, :]]  # (4, n, 4, 4)
            out[:, sel] = np.einsum("snij,ni,nj->sn", block, wr, wt)

        if past.size:
            out[:, past] = self._continue_past_edge(out[:, past], r_true, th_f[past])

        return {key: out[s].reshape(shape) for s, key in enumerate(_SURF_KEYS)}

    def _continue_past_edge(self, edge, r1, theta):
        """(4, n) surfaces at R1 = ``r1`` > r1_max from their interpolated
        ``edge`` values at r1_max: the asymptotic form plus the edge
        mismatch carried forward as r1_max/R1."""
        kw = dict(omega=self.omega, mu=self.mu)
        far = far_surfaces(self.eps_t, self.k2, r1, theta, **kw)
        at_edge = far_surfaces(self.eps_t, self.k2, self.r1_max, theta, **kw)
        w = self.r1_max / r1
        return np.stack(
            [
                far[key] + (edge[s] - at_edge[key]) * w
                for s, key in enumerate(_SURF_KEYS)
            ]
        )


def remainder_field_proj(obs, t_obs, src, t_src, ground_z, k2, grid):
    """Projected smooth-remainder field table t_m · F(r_m, r_n) · t_n.

    The theory-manual eqs 143–147 azimuth combination of the four grid
    surfaces: per (observer point m, source point n), decompose the source
    tangent into vertical + horizontal parts, combine the interpolated
    surfaces with the incidence-azimuth factors, and project the resulting
    E-field on the observer tangent. F is the field of a unit current
    MOMENT (Il = 1, eq 123 normalization), so quadrature callers weight
    rows/columns by their own basis shapes and dz measures. Ported
    value-for-value from the reference's vectorized numpy body (its C++
    accelerator and cancel-flag routes are not ported — AFB assembles in
    pure numpy).

    obs (M, 3) / t_obs (M, 3), src (S, 3) / t_src (S, 3); returns
    (M, S) complex. Callers chunk the observer axis to bound the working
    set (four surfaces x M x S complexes live at once).

    Precondition: R1 > 0 for EVERY (obs, src) pair — the ``1/R1`` factor
    is unguarded, and an edge LYING in the ground plane puts the
    observer/source coincidence at R1 = 0, where the product diverges.
    The geometry gate enforces this upstream (``discretization.segment``
    refuses in-plane edges in Sommerfeld mode); contact wires are safe
    because the quadrature nodes are strictly interior, h > 0.
    """
    th_src = np.hypot(t_src[:, 0], t_src[:, 1])
    safe_t = th_src > 1e-12
    ux = np.where(safe_t, t_src[:, 0] / np.where(safe_t, th_src, 1.0), 1.0)
    uy = np.where(safe_t, t_src[:, 1] / np.where(safe_t, th_src, 1.0), 0.0)
    tz_src = t_src[:, 2]

    dx = obs[:, 0][:, None] - src[:, 0][None, :]
    dy = obs[:, 1][:, None] - src[:, 1][None, :]
    rho = np.hypot(dx, dy)
    hh = (obs[:, 2] - ground_z)[:, None] + (src[:, 2] - ground_z)[None, :]
    r1 = np.sqrt(rho * rho + hh * hh)
    surf = grid.eval(r1, np.arctan2(hh, rho))
    g = np.exp(-1j * k2 * r1) / r1

    tiny = 1e-12 * grid.r1_max
    safe_r = rho > tiny
    inv_rho = np.where(safe_r, 1.0 / np.where(safe_r, rho, 1.0), 0.0)
    # rho -> 0: the incidence azimuth degenerates; I_rho^H(90 deg)
    # = -I_phi^H there (unit-tested in the engine suite), so any
    # d-hat works — use the source horizontal direction.
    dhx = np.where(safe_r, dx * inv_rho, ux[None, :])
    dhy = np.where(safe_r, dy * inv_rho, uy[None, :])
    cphi = ux[None, :] * dhx + uy[None, :] * dhy
    sphi = ux[None, :] * dhy - uy[None, :] * dhx

    e_rho = g * (
        tz_src[None, :] * surf["IrhoV"] + th_src[None, :] * cphi * surf["IrhoH"]
    )
    e_phi = g * th_src[None, :] * sphi * surf["IphiH"]
    e_z = g * (tz_src[None, :] * surf["IzV"] - th_src[None, :] * cphi * surf["IrhoV"])
    return (
        t_obs[:, 0][:, None] * (dhx * e_rho - dhy * e_phi)
        + t_obs[:, 1][:, None] * (dhy * e_rho + dhx * e_phi)
        + t_obs[:, 2][:, None] * e_z
    )


def assemble_sommerfeld_remainder(
    seg_l,
    seg_r,
    tang,
    ground_z,
    eps_t,
    k2,
    omega=None,
    mu=_MU0,
    q=8,
    grid=None,
    grid_rtol=1e-6,
):
    """Pulse-basis Galerkin remainder block Q, (N, N) complex (M2d-B).

    NEC's decomposition (theory manual eqs 136–147) writes the ground
    impedance as ``Z = Z_free − (C2·img + Q)``: the constant-coefficient
    image term with C2 = (eps~−1)/(eps~+1), plus the field-form remainder
    ``Q[m,n] = ∫∫ t_m · F_rem(r, r') · t_n dl dl'``. This assembles Q for
    AFB's pulse basis: a ``q``-node Gauss–Legendre rule per segment on
    BOTH axes (the integrand is smooth — that is the point of the
    decomposition), physical weights ``w_i = (L/2)·gw_i`` and nodes
    ``los + t·(his − los)`` (strictly interior, so contact geometry is
    safe), with F_rem the projected remainder field
    (:func:`remainder_field_proj`, unit-moment normalization) read through
    an eager :class:`SommerfeldGrid`.

    The caller composes the correction ``C2·img − Q`` and applies it once
    (bit-identity contract, docs/NUMERICAL_CONVENTIONS.md §11); Q is
    returned with the reference's SUBTRACT sign.

    Limits, both unit-tested gates: eps~ → ∞ ⇒ C2 → 1 and Q → O(1/eps~)
    reproduces the PEC image; eps~ == 1 ⇒ D1/D2 vanish identically and
    this returns EXACT zeros (short-circuit — no grid is built),
    reproducing free space.

    Precondition (enforced upstream by the geometry gate): no edge lies
    in the ground plane and no point is below it. Contact — a single wire
    END in the plane — is fine.

    Parameters
    ----------
    seg_l, seg_r : (N, 3) float — segment start/end points (p1 → p2 order).
    tang : (N, 3) float — unit segment tangents.
    ground_z : float — ground-plane height.
    eps_t : complex — half-space relative permittivity ε̃.
    k2 : float — free-space wavenumber [rad per length unit].
    omega : float | None — angular frequency; None ⇒ k2·c (SI default).
    mu : float — permeability (vacuum :data:`constants.MU0` default).
    q : int — Gauss nodes per segment per axis (measured start 8;
        convergence gated at q = 6/8/10).
    grid : SommerfeldGrid | None — prebuilt interpolation grid; None
        builds one sized by :func:`max_image_distance` (once per solve).
    grid_rtol : float — contour tolerance for the grid fill.
    """
    seg_l = np.asarray(seg_l, dtype=np.float64)
    seg_r = np.asarray(seg_r, dtype=np.float64)
    tang = np.asarray(tang, dtype=np.float64)
    n_seg = seg_l.shape[0]
    eps_t = complex(eps_t)
    if eps_t == 1.0:
        # Free space: D1 = D2 = 0 identically (the no-ground limit), so Q
        # is exactly zero — short-circuit before any grid work.
        return np.zeros((n_seg, n_seg), dtype=np.complex128)
    if grid is None:
        r1_max = max_image_distance(seg_l, seg_r, ground_z)
        grid = SommerfeldGrid(eps_t, k2, r1_max, rtol=grid_rtol, omega=omega, mu=mu)

    # Gauss nodes + physical weights, mapped to [0, 1] along each segment.
    gx, gw = np.polynomial.legendre.leggauss(q)
    t_nodes = 0.5 * (1.0 + gx)
    seg_len = np.sqrt(np.sum((seg_r - seg_l) ** 2, axis=1))
    weights = 0.5 * seg_len[:, None] * gw[None, :]  # (N, q)
    nodes = seg_l[:, None, :] + t_nodes[None, :, None] * (seg_r - seg_l)[:, None, :]

    q_rust = rust_sommerfeld_assemble_q(
        nodes, tang, weights[:, None, :], ground_z, k2, grid
    )
    if q_rust is not None:
        return q_rust

    n_nodes = n_seg * q
    src = nodes.reshape(n_nodes, 3)
    t_src = np.repeat(tang, q, axis=0)

    # Observer-axis chunking bounds the projection table — the reference's
    # working-set cap, ported verbatim (four surfaces x chunk x nodes
    # complexes live at once, ~2^19 entries).
    chunk = max(1, (1 << 19) // max(n_nodes * q, 1))
    Q = np.zeros((n_seg, n_seg), dtype=np.complex128)
    for i0 in range(0, n_seg, chunk):
        i1 = min(i0 + chunk, n_seg)
        obs = nodes[i0:i1].reshape(-1, 3)
        t_obs = np.repeat(tang[i0:i1], q, axis=0)
        proj = remainder_field_proj(obs, t_obs, src, t_src, ground_z, k2, grid)
        fq = proj.reshape(i1 - i0, q, n_seg, q)
        # Pulse basis: each row's "basis shape" IS its own segment (d = 0,
        # no polynomial wings), so the reference's two-stage weight x
        # polynomial contraction collapses to this single two-weight one:
        # contract the Gauss nodes (a, b), keep both segment axes (o, s).
        Q[i0:i1] = np.einsum(
            "oa,oasb,sb->os", weights[i0:i1], fq, weights, optimize=True
        )
    return Q


def assemble_sommerfeld_remainder_galerkin(
    seg_l,
    seg_r,
    tang,
    ground_z,
    eps_t,
    k2,
    omega=None,
    mu=_MU0,
    q=8,
    grid=None,
    grid_rtol=1e-6,
):
    """Linear-rooftop Galerkin Sommerfeld remainder block ``Q2``, (2N, 2N) complex.

    Evaluates ``Q2[2m+a, 2n+b] = ∫∫ phi_m^a(s) phi_n^b(s') [t_m · F_rem(r, r') · t_n] ds ds'``
    for the piecewise-linear half-segment basis ``phi^-(t) = 1 - t`` (index ``2s``)
    and ``phi^+(t) = t`` (index ``2s+1``), using the exact same NEC-2 contour
    engine (:class:`SommerfeldGrid` + :func:`remainder_field_proj`) as
    :func:`assemble_sommerfeld_remainder`.

    Limits: ``eps_t == 1.0`` returns exact zeros (free space);
    ``eps_t -> inf`` vanishes as ``O(1/eps_t)`` (PEC image limit).
    """
    seg_l = np.asarray(seg_l, dtype=np.float64)
    seg_r = np.asarray(seg_r, dtype=np.float64)
    tang = np.asarray(tang, dtype=np.float64)
    n_seg = seg_l.shape[0]
    eps_t = complex(eps_t)
    if eps_t == 1.0:
        return np.zeros((2 * n_seg, 2 * n_seg), dtype=np.complex128)
    if grid is None:
        r1_max = max_image_distance(seg_l, seg_r, ground_z)
        grid = SommerfeldGrid(eps_t, k2, r1_max, rtol=grid_rtol, omega=omega, mu=mu)

    gx, gw = np.polynomial.legendre.leggauss(q)
    t_nodes = 0.5 * (1.0 + gx)
    seg_len = np.sqrt(np.sum((seg_r - seg_l) ** 2, axis=1))
    weights = 0.5 * seg_len[:, None] * gw[None, :]  # (N, q)
    w_basis = np.stack(
        [weights * (1.0 - t_nodes)[None, :], weights * t_nodes[None, :]],
        axis=1,
    )  # (N, 2, q)
    nodes = seg_l[:, None, :] + t_nodes[None, :, None] * (seg_r - seg_l)[:, None, :]

    q_rust = rust_sommerfeld_assemble_q(nodes, tang, w_basis, ground_z, k2, grid)
    if q_rust is not None:
        return q_rust

    n_nodes = n_seg * q
    src = nodes.reshape(n_nodes, 3)
    t_src = np.repeat(tang, q, axis=0)

    chunk = max(1, (1 << 19) // max(n_nodes * q, 1))
    q2 = np.zeros((2 * n_seg, 2 * n_seg), dtype=np.complex128)
    for i0 in range(0, n_seg, chunk):
        i1 = min(i0 + chunk, n_seg)
        obs = nodes[i0:i1].reshape(-1, 3)
        t_obs = np.repeat(tang[i0:i1], q, axis=0)
        proj = remainder_field_proj(obs, t_obs, src, t_src, ground_z, k2, grid)
        fq = proj.reshape(i1 - i0, q, n_seg, q)
        block = np.einsum(
            "oia,oasb,sjb->oisj", w_basis[i0:i1], fq, w_basis, optimize=True
        )
        q2[2 * i0 : 2 * i1, :] = block.reshape(2 * (i1 - i0), 2 * n_seg)
    return q2


def assemble_sommerfeld_remainder_pws(
    seg_l,
    seg_r,
    tang,
    ground_z,
    eps_t,
    k2,
    omega=None,
    mu=_MU0,
    q=8,
    grid=None,
    grid_rtol=1e-6,
):
    """Piecewise-sinusoidal (PWS) Galerkin Sommerfeld remainder block ``Q2``, (2N, 2N)."""
    seg_l = np.asarray(seg_l, dtype=np.float64)
    seg_r = np.asarray(seg_r, dtype=np.float64)
    tang = np.asarray(tang, dtype=np.float64)
    n_seg = seg_l.shape[0]
    eps_t = complex(eps_t)
    if eps_t == 1.0:
        return np.zeros((2 * n_seg, 2 * n_seg), dtype=np.complex128)
    if grid is None:
        r1_max = max_image_distance(seg_l, seg_r, ground_z)
        grid = SommerfeldGrid(eps_t, k2, r1_max, rtol=grid_rtol, omega=omega, mu=mu)

    gx, gw = np.polynomial.legendre.leggauss(q)
    t_nodes = 0.5 * (1.0 + gx)
    seg_len = np.sqrt(np.sum((seg_r - seg_l) ** 2, axis=1))
    weights = 0.5 * seg_len[:, None] * gw[None, :]  # (N, q)

    k_len = (float(k2) * seg_len)[:, None]
    small = np.abs(k_len) < 1.0e-3
    k_safe = np.where(small, 1.0, k_len)
    sin_kl = np.sin(k_safe)
    phi_m = np.where(
        small, 1.0 - t_nodes[None, :], np.sin(k_safe * (1.0 - t_nodes[None, :])) / sin_kl
    )
    phi_p = np.where(small, t_nodes[None, :], np.sin(k_safe * t_nodes[None, :]) / sin_kl)
    w_basis = np.stack([weights * phi_m, weights * phi_p], axis=1)  # (N, 2, q)

    nodes = seg_l[:, None, :] + t_nodes[None, :, None] * (seg_r - seg_l)[:, None, :]

    q_rust = rust_sommerfeld_assemble_q(nodes, tang, w_basis, ground_z, k2, grid)
    if q_rust is not None:
        return q_rust

    n_nodes = n_seg * q
    src = nodes.reshape(n_nodes, 3)
    t_src = np.repeat(tang, q, axis=0)

    chunk = max(1, (1 << 19) // max(n_nodes * q, 1))
    q2 = np.zeros((2 * n_seg, 2 * n_seg), dtype=np.complex128)
    for i0 in range(0, n_seg, chunk):
        i1 = min(i0 + chunk, n_seg)
        obs = nodes[i0:i1].reshape(-1, 3)
        t_obs = np.repeat(tang[i0:i1], q, axis=0)
        proj = remainder_field_proj(obs, t_obs, src, t_src, ground_z, k2, grid)
        fq = proj.reshape(i1 - i0, q, n_seg, q)
        block = np.einsum(
            "oia,oasb,sjb->oisj", w_basis[i0:i1], fq, w_basis, optimize=True
        )
        q2[2 * i0 : 2 * i1, :] = block.reshape(2 * (i1 - i0), 2 * n_seg)
    return q2


__all__ = [
    "SommerfeldGrid",
    "assemble_sommerfeld_remainder",
    "assemble_sommerfeld_remainder_galerkin",
    "assemble_sommerfeld_remainder_pws",
    "far_surfaces",
    "greens_free_space_check",
    "iv_surfaces_direct",
    "max_image_distance",
    "remainder_field_proj",
]
