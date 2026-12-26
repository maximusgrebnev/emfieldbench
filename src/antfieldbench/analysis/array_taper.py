"""Consolidated aperture illumination tapers & AESA array synthesis math (AFB-11).

Pure headless NumPy/SciPy module (zero GUI/VTK imports). Consolidates the
existing 2D circular Taylor (:func:`circular_taylor_weights`, Mailloux §3.1.4 /
Hansen) and 1D line-source Taylor (:func:`taylor_line_weights`, Balanis §7.6)
implementations alongside Dolph–Chebyshev, cosine-on-pedestal, progressive
phase steering, grating-lobe bounds, and AESA complexity/RAM estimation.

All SLL parameters accept both positive magnitudes (e.g. ``28.0``) and signed
dB values (e.g. ``-28.0``) via ``abs(float(sll_db))`` while preserving exact
legacy preset hashes.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import j0, jn_zeros

from ..constants import C0

TAPER_TYPES: tuple[str, ...] = (
    "uniform",
    "taylor",
    "chebyshev",
    "cosine_pedestal",
)

AESA_LATTICES: tuple[str, ...] = (
    "hex",
    "rect",
    "circular_rings",
)

AESA_ELEMENT_TYPES: tuple[str, ...] = (
    "dual_feed_patch",
    "truncated_patch",
    "stacked_patch",
)

AESA_PORT_MODES: tuple[str, ...] = (
    "superposed_single",
    "multiport_per_element",
)

__all__ = [
    "AESA_ELEMENT_TYPES",
    "AESA_LATTICES",
    "AESA_PORT_MODES",
    "TAPER_TYPES",
    "chebyshev_weights",
    "circular_taylor_weights",
    "cosine_pedestal_weights",
    "estimate_aesa_footprint",
    "generate_array_lattice",
    "grating_lobe_limit_m",
    "normalize_sll_db",
    "steering_weights",
    "synthesize_aperture_weights",
    "taylor_line_weights",
]


def normalize_sll_db(
    sll_db: float,
    *,
    lo: float = 15.0,
    hi: float = 50.0,
) -> float:
    """Normalize signed (``-28``) or positive (``28``) SLL magnitude in dB."""
    return max(float(lo), min(float(hi), abs(float(sll_db))))


def circular_taylor_weights(
    radii: np.ndarray,
    r_max: float,
    *,
    sll_db: float = 32.0,
    n_bar: int = 5,
) -> np.ndarray:
    """Exact 2D circular Taylor aperture illumination weights normalized to max=1.

    Follows Mailloux §3.1.4 / Hansen circular Taylor distribution using exact
    roots ``mu_m = pi * u_m`` of ``J_1(mu) = 0`` with ``J_0(pi * u_m)`` in the
    denominator. Accepts signed or positive ``sll_db``.
    """
    r_arr = np.asarray(radii, dtype=np.float64)
    if r_arr.size == 0:
        return np.empty(0, dtype=np.float64)
    a = max(float(r_max), 1e-12)
    p = np.clip(r_arr / a, 0.0, 1.0)

    sll = normalize_sll_db(sll_db, lo=18.0, hi=48.0)
    r_lin = 10.0 ** (sll / 20.0)
    a_param = math.acosh(r_lin) / math.pi
    nb = max(2, min(10, int(round(n_bar))))

    mu = jn_zeros(1, nb)  # first nb positive roots of J_1(x) = 0
    u = mu / math.pi
    sigma = float(u[nb - 1]) / math.sqrt(a_param * a_param + (nb - 0.5) ** 2)
    z = np.array(
        [sigma * math.sqrt(a_param * a_param + (k - 0.5) ** 2) for k in range(1, nb)],
        dtype=np.float64,
    )

    g = np.ones_like(p)
    for m in range(nb - 1):
        um2 = float(u[m] * u[m])
        num = 1.0
        den = 1.0
        for n in range(nb - 1):
            num *= 1.0 - um2 / float(z[n] * z[n])
            if n != m:
                den *= 1.0 - um2 / float(u[n] * u[n])
        j0_m = float(j0(float(mu[m])))
        f_m = -num / (j0_m * den)
        g = g + f_m * j0(float(mu[m]) * p)

    g = np.maximum(g, 0.04)
    return g / float(np.max(g))


def taylor_line_weights(
    n: int,
    sll_db: float = 28.0,
    n_bar: int = 4,
) -> np.ndarray:
    """Balanis §7.6 1D Taylor line-source amplitude weights normalized to max=1."""
    if n <= 1:
        return np.ones(max(n, 1), dtype=np.float64)
    sll = normalize_sll_db(sll_db, lo=13.26, hi=45.0)
    r = 10.0 ** (sll / 20.0)
    a_val = math.acosh(r) / math.pi
    nb = max(2, min(int(n_bar), n))
    sigma = nb / math.sqrt(a_val * a_val + (nb - 0.5) ** 2)
    z_zeros = [sigma * math.sqrt(a_val * a_val + (k - 0.5) ** 2) for k in range(1, nb)]
    f_m: list[float] = []
    for m in range(1, nb):
        num = 1.0
        den = 1.0
        for k in range(1, nb):
            num *= 1.0 - (m * m) / (z_zeros[k - 1] ** 2)
            if k != m:
                den *= 1.0 - (m * m) / (k * k)
        val = ((-1.0) ** (m + 1)) * 0.5 * num / den
        f_m.append(val)
    idx = np.arange(n, dtype=np.float64)
    u = (idx - 0.5 * (n - 1)) / float(n)
    w = np.ones(n, dtype=np.float64)
    for m, fm in enumerate(f_m, start=1):
        w += 2.0 * fm * np.cos(2.0 * math.pi * m * u)
    w = np.maximum(w, 0.05)
    return w / float(np.max(w))


def _chebyshev_poly_eval(order: int, x: np.ndarray) -> np.ndarray:
    """Evaluate Chebyshev polynomial T_M(x) for real |x| <= 1 or |x| > 1."""
    out = np.empty_like(x, dtype=np.float64)
    inside = np.abs(x) <= 1.0
    if np.any(inside):
        out[inside] = np.cos(order * np.arccos(np.clip(x[inside], -1.0, 1.0)))
    if np.any(~inside):
        ax = np.abs(x[~inside])
        val = np.cosh(order * np.arccosh(np.maximum(ax, 1.0)))
        if order % 2 == 1:
            val = np.where(x[~inside] < 0.0, -val, val)
        out[~inside] = val
    return out


def chebyshev_weights(
    n_or_radii: int | np.ndarray,
    *,
    sll_db: float = 28.0,
    r_max: float | None = None,
    n_equiv: int = 11,
) -> np.ndarray:
    """Dolph–Chebyshev amplitude illumination weights normalized to max=1.

    Supports both:
    - **Discrete 1D array** (``int`` element count ``N``): exact IDFT synthesis
      of the degree ``M = N - 1`` Chebyshev array factor (Balanis §6.8.3).
    - **Radial-sampled 2D aperture** (``np.ndarray`` of radii + ``r_max``):
      interpolates the symmetric ``n_equiv``-element Chebyshev envelope along
      normalized radius ``r / r_max``.
    """
    sll = normalize_sll_db(sll_db, lo=15.0, hi=50.0)
    r_lin = 10.0 ** (sll / 20.0)

    def _discrete_1d(n_el: int) -> np.ndarray:
        if n_el <= 2:
            return np.ones(max(n_el, 1), dtype=np.float64)
        order = n_el - 1
        x0 = math.cosh(math.acosh(r_lin) / float(order))
        k = np.arange(n_el, dtype=np.float64)
        af_samples = _chebyshev_poly_eval(order, x0 * np.cos(math.pi * k / float(n_el)))
        m_idx = np.arange(n_el, dtype=np.float64)
        # Centered inverse DFT of the symmetric real Chebyshev spectrum
        phase = 2.0 * math.pi * np.outer(m_idx - 0.5 * order, k) / float(n_el)
        w = np.real(np.exp(1j * phase) @ af_samples) / float(n_el)
        w = np.maximum(w, 0.0)
        peak = float(np.max(w))
        return w / peak if peak > 1e-15 else np.ones(n_el, dtype=np.float64)

    if isinstance(n_or_radii, (int, np.integer)):
        return _discrete_1d(int(n_or_radii))

    r_arr = np.asarray(n_or_radii, dtype=np.float64)
    if r_arr.size == 0:
        return np.empty(0, dtype=np.float64)
    a = max(float(r_max if r_max is not None else np.max(r_arr)), 1e-12)
    p = np.clip(r_arr / a, 0.0, 1.0)
    n_odd = max(5, int(n_equiv) | 1)
    w1d = _discrete_1d(n_odd)
    half = n_odd // 2
    r_grid = np.linspace(0.0, 1.0, half + 1)
    env = w1d[half:]
    w_rad = np.interp(p, r_grid, env)
    w_rad = np.maximum(w_rad, 0.04)
    return w_rad / float(np.max(w_rad))


def cosine_pedestal_weights(
    radii: np.ndarray,
    r_max: float,
    *,
    edge_db: float = 12.0,
    power: float = 1.0,
) -> np.ndarray:
    """Cosine-on-pedestal radial illumination ``C + (1 - C) cos^p(pi r / 2)``."""
    r_arr = np.asarray(radii, dtype=np.float64)
    if r_arr.size == 0:
        return np.empty(0, dtype=np.float64)
    a = max(float(r_max), 1e-12)
    p = np.clip(r_arr / a, 0.0, 1.0)
    edge = max(0.0, min(40.0, abs(float(edge_db))))
    ped = 10.0 ** (-edge / 20.0)
    exp_p = max(0.25, float(power))
    c_term = np.power(np.maximum(np.cos(0.5 * math.pi * p), 0.0), exp_p)
    w = ped + (1.0 - ped) * c_term
    return w / float(np.max(w))


def synthesize_aperture_weights(
    radii: np.ndarray,
    r_max: float,
    *,
    taper_type: str = "uniform",
    sll_db: float = 28.0,
    n_bar: int = 4,
    pedestal_db: float = 12.0,
) -> np.ndarray:
    """Dispatch aperture amplitude illumination weights for any ``TAPER_TYPES``."""
    r_arr = np.asarray(radii, dtype=np.float64)
    if r_arr.size == 0:
        return np.empty(0, dtype=np.float64)
    kind = str(taper_type or "uniform").strip().lower()
    if kind == "uniform":
        return np.ones_like(r_arr, dtype=np.float64)
    if kind == "taylor":
        return circular_taylor_weights(
            r_arr, max(float(r_max), 1e-12) * 1.08, sll_db=sll_db, n_bar=n_bar
        )
    if kind == "chebyshev":
        return chebyshev_weights(
            r_arr, r_max=max(float(r_max), 1e-12) * 1.05, sll_db=sll_db
        )
    if kind == "cosine_pedestal":
        # When called from SLL controls, scale edge pedestal sensibly
        eff_edge = pedestal_db if pedestal_db > 0 else min(30.0, 0.5 * abs(float(sll_db)))
        return cosine_pedestal_weights(r_arr, r_max, edge_db=eff_edge, power=1.0)
    raise ValueError(f"Unknown taper_type {taper_type!r}; expected one of {TAPER_TYPES}")


def steering_weights(
    positions_m: np.ndarray,
    freq_hz: float,
    *,
    amplitudes: np.ndarray | None = None,
    scan_theta_deg: float = 0.0,
    scan_phi_deg: float = 0.0,
    pol_sense: int = 1,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute progressive steering weights under frozen ``e^{+j omega t}`` convention.

    Returns ``(w1, w2)`` where ``w1 = A_k exp(j psi_k)`` and, for dual-feed CP
    (``pol_sense != 0``), ``w2 = A_k exp(j (psi_k + p * pi / 2))`` with
    ``p = -1`` for RHCP (``pol_sense > 0``) and ``p = +1`` for LHCP.
    """
    pos = np.asarray(positions_m, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] not in (2, 3):
        raise ValueError("positions_m must have shape (N, 2) or (N, 3)")
    n = pos.shape[0]
    if n == 0:
        empty = np.empty(0, dtype=np.complex128)
        return empty, (empty if pol_sense != 0 else None)
    pos3 = (
        np.column_stack([pos, np.zeros(n, dtype=np.float64)])
        if pos.shape[1] == 2
        else pos
    )
    amps = (
        np.ones(n, dtype=np.float64)
        if amplitudes is None
        else np.asarray(amplitudes, dtype=np.float64)
    )
    k0 = 2.0 * math.pi * float(freq_hz) / C0
    th = math.radians(float(scan_theta_deg))
    ph = math.radians(float(scan_phi_deg))
    u = np.array(
        [math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)],
        dtype=np.float64,
    )
    psi = -k0 * (pos3 @ u)
    w1 = amps * np.exp(1j * psi)
    if int(round(pol_sense)) == 0:
        return w1, None
    p_sign = -1.0 if int(round(pol_sense)) > 0 else 1.0
    w2 = amps * np.exp(1j * (psi + p_sign * 0.5 * math.pi))
    return w1, w2


def grating_lobe_limit_m(
    freq_hz: float,
    max_scan_theta_deg: float,
    *,
    lattice: str = "hex",
) -> float:
    """Maximum grating-lobe-free inter-element spacing ``d_max`` [m].

    For rectangular/circular lattices: ``d_max = lambda / (1 + sin|theta_max|)``.
    For equilateral triangular (hexagonal) lattices, the first grating lobe
    moves out by ``2 / sqrt(3)`` along the principal plane.
    """
    lam = C0 / float(freq_hz)
    denom = 1.0 + math.sin(math.radians(min(89.0, abs(float(max_scan_theta_deg)))))
    base = lam / denom
    if str(lattice).strip().lower() == "hex":
        return base * (2.0 / math.sqrt(3.0))
    return base


def generate_array_lattice(
    lattice: str,
    rings: int,
    pitch_m: float,
) -> list[tuple[float, float]]:
    """Generate deterministic element centers ``[(x, y), ...]`` sorted radially.

    - ``hex``: ``1 + 3 * R * (R + 1)`` elements on an equilateral triangular grid
      (``7, 19, 37, 61, 91, 127, ...``).
    - ``rect``: ``(2R + 1)^2`` square lattice centered at the origin.
    - ``circular_rings``: center element + concentric rings ``k = 1..R`` of
      ``6 * k`` azimuthally uniform elements at radius ``k * pitch_m``.
    """
    lat = str(lattice or "hex").strip().lower()
    nr = max(1, min(12, int(round(rings))))
    pitch = float(pitch_m)
    centers: list[tuple[float, float]] = []
    if lat == "hex":
        for q in range(-nr, nr + 1):
            for r in range(-nr, nr + 1):
                if max(abs(q), abs(r), abs(q + r)) <= nr:
                    cx = pitch * (q + 0.5 * r)
                    cy = pitch * (0.5 * math.sqrt(3.0)) * r
                    centers.append((cx, cy))
    elif lat == "rect":
        for ix in range(-nr, nr + 1):
            for iy in range(-nr, nr + 1):
                centers.append((ix * pitch, iy * pitch))
    elif lat == "circular_rings":
        centers.append((0.0, 0.0))
        for k in range(1, nr + 1):
            n_ring = 6 * k
            rad = k * pitch
            for j in range(n_ring):
                ang = 2.0 * math.pi * j / float(n_ring)
                centers.append((rad * math.cos(ang), rad * math.sin(ang)))
    else:
        raise ValueError(f"Unknown lattice {lattice!r}; expected one of {AESA_LATTICES}")
    centers.sort(key=lambda pt: (pt[0] * pt[0] + pt[1] * pt[1], pt[0], pt[1]))
    return centers


def estimate_aesa_footprint(
    *,
    lattice: str = "hex",
    rings: int = 2,
    pitch_m: float = 0.014,
    freq_hz: float = 11.7e9,
    scan_theta_deg: float = 0.0,
    mesh_subdiv: int = 2,
    element_type: str = "dual_feed_patch",
) -> dict[str, Any]:
    """Fast analytical estimate of AESA element count, RWG edges, FP64 dense RAM,
    and grating-lobe status for live UI / CLI preflight feedback."""
    nr = max(1, min(12, int(round(rings))))
    centers = generate_array_lattice(lattice, nr, max(float(pitch_m), 1e-6))
    n_el = len(centers)
    sub = max(1, min(4, int(round(mesh_subdiv))))
    et = str(element_type or "dual_feed_patch").strip().lower()
    if et == "stacked_patch":
        tris_per_el = 62 if sub <= 2 else 112
        edges_per_el = 92 if sub <= 2 else 166
    elif sub <= 1:
        tris_per_el = 38
        edges_per_el = 54
    elif sub == 2:
        tris_per_el = 64 if nr >= 3 else 56
        edges_per_el = 88 if nr >= 3 else 78
    elif sub == 3:
        tris_per_el = 110
        edges_per_el = 158
    else:
        tris_per_el = 160
        edges_per_el = 232
    est_tris = n_el * tris_per_el
    est_edges = n_el * edges_per_el
    ram_bytes = 16 * est_edges * est_edges
    ram_mb = ram_bytes / (1024.0 * 1024.0)
    lam = C0 / float(freq_hz)
    d_max = grating_lobe_limit_m(freq_hz, scan_theta_deg, lattice=lattice)
    grating_warning = float(pitch_m) > d_max
    return {
        "n_elements": n_el,
        "est_triangles": est_tris,
        "est_rwg_edges": est_edges,
        "est_ram_bytes": ram_bytes,
        "est_ram_mb": ram_mb,
        "pitch_over_lambda": float(pitch_m) / lam,
        "grating_lobe_limit_m": d_max,
        "grating_lobe_warning": grating_warning,
        "recommend_gpu": est_edges >= 2500,
    }
