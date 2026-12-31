"""Full-Wave 3D Homogeneous Dielectric PMCHWT RWG MoM & Mie Oracle (AFB-15 Track A).

Pure headless NumPy/SciPy module (zero Qt/VTK/PyVista imports). Implements
Poggio–Miller–Chang–Harrington–Wu–Tsai (PMCHWT) coupled surface integral
equations for homogeneous dielectric bodies (``ε_r``, ``tan δ``, ``μ_r``)
discretized with Rao–Wilton–Glisson (RWG) triangular surface basis functions,
plus optional coupled metallic PEC feeds/radiators over free space or an
infinite PEC ground plane (``z = 0`` image theory).

Conventions (frozen ``docs/NUMERICAL_CONVENTIONS.md``):
- Time dependence: ``e^{+jωt}``
- Complex permittivity: ``ε̃ = ε₀ ε_r (1 - j tan δ)`` (passive ``Im(ε̃) ≤ 0``)
- Complex wavenumber: ``k_i = ω sqrt(μ_i ε̃_i)`` with ``Re(k_i) > 0, Im(k_i) ≤ 0``
- Outward unit normal ``n̂`` points from interior dielectric (Region 2) into
  exterior medium (Region 1, free space).
- Equivalent exterior currents: ``J_s = n̂ × H|_{S+}``, ``M_s = -n̂ × E|_{S+}``,
  scaled as ``M̃_s = M_s / η₀`` so all PMCHWT blocks have impedance units [Ω].
- Scaled Galerkin PMCHWT system (exact residue cancellation across S±):

      [ Z^{EJ}    Z^{EM} ] [ I^J ]   [ V^E ]
      [ -Z^{EM}   Z^{HM} ] [ I^M ] = [ V^H ]

  with exact complex symmetry ``(Z^{EJ})^T = Z^{EJ}``, ``(Z^{HM})^T = Z^{HM}``,
  and ``(Z^{EM})^T = Z^{EM}``.

Singularity extraction on near triangle pairs:
- ``L_i`` operator: exact Wilton (1984) ``1/R`` scalar/vector triangle integrals
  combined with 7-point Dunavant quadrature on smooth ``(e^{-jkR} - 1)/(4πR)``.
- ``K̃_i`` operator: analytically zero on coplanar/self triangle pairs; exact
  Graglia (1993) closed-form ``∇(1/R)`` solid-angle + edge-logarithm extraction
  combined with 7-point Dunavant quadrature on the bounded smooth remainder
  ``(1 - (1 + jkR)e^{-jkR})(r - r')/(4πR³)``.

Independent analytical oracle:
- :func:`mie_sphere_rcs`: exact closed-form Mie (1908) / Harrington Ch. 6
  series for a homogeneous dielectric sphere (arbitrary complex ``ε_r, μ_r``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.special import spherical_jn, spherical_yn

from ..constants import C0, ETA0
from ..core.parallel import parallel_for_ranges, resolved_cpu_workers
from ..model.errors import ModelGuardError
from .materials import complex_medium_params
from .rwg import (
    _BARY7,
    _NEAR_DIAM_FACTOR,
    _W7,
    RwgEdge,
    _accumulate_rwg_from_moments,
    build_rwg_basis,
    wilton_1_over_r_triangle,
)

FORMULATION_PMCHWT_ID = "AFB-PMCHWT-RWG-3D-1.0"

# 13-point degree-7 Dunavant quadrature on the reference triangle (for near non-coplanar K pairs)
_BARY13 = np.array(
    [
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [0.479308067841923, 0.260345966079038, 0.260345966079038],
        [0.260345966079038, 0.479308067841923, 0.260345966079038],
        [0.260345966079038, 0.260345966079038, 0.479308067841923],
        [0.869739794195568, 0.065130102902216, 0.065130102902216],
        [0.065130102902216, 0.869739794195568, 0.065130102902216],
        [0.065130102902216, 0.065130102902216, 0.869739794195568],
        [0.638444188569809, 0.312865496004875, 0.048690315425316],
        [0.638444188569809, 0.048690315425316, 0.312865496004875],
        [0.312865496004875, 0.638444188569809, 0.048690315425316],
        [0.312865496004875, 0.048690315425316, 0.638444188569809],
        [0.048690315425316, 0.638444188569809, 0.312865496004875],
        [0.048690315425316, 0.312865496004875, 0.638444188569809],
    ],
    dtype=np.float64,
)
_W13 = np.array(
    [
        -0.149570044467670,
        0.175615257433204,
        0.175615257433204,
        0.175615257433204,
        0.053347235608839,
        0.053347235608839,
        0.053347235608839,
        0.077113760890257,
        0.077113760890257,
        0.077113760890257,
        0.077113760890257,
        0.077113760890257,
        0.077113760890257,
    ],
    dtype=np.float64,
)

__all__ = [
    "FORMULATION_PMCHWT_ID",
    "MieSphereResult",
    "PmchwtScatteringResult",
    "assemble_pmchwt_blocks",
    "assemble_pmchwt_pec_coupled",
    "build_dielectric_box_mesh",
    "build_dielectric_cylinder_mesh",
    "build_dra_over_ground_mesh",
    "build_icosphere_mesh",
    "ensure_outward_normals",
    "mie_sphere_rcs",
    "pmchwt_absorbed_power",
    "pmchwt_far_field",
    "solve_pmchwt_scattering",
    "wilton_grad_1_over_r_triangle",
]


# ---------------------------------------------------------------------------
# 1. Exact Closed-Form Mie (1908) Series Oracle for Homogeneous Sphere
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MieSphereResult:
    """Exact analytical Mie (1908) scattering solution for a dielectric sphere."""

    freq_hz: float
    radius_m: float
    eps_r: float
    tan_delta: float
    mu_r: float
    ka: float
    monostatic_rcs_m2: float
    monostatic_rcs_dbsm: float
    forward_rcs_m2: float
    forward_rcs_dbsm: float
    scattering_cs_m2: float
    extinction_cs_m2: float
    absorption_cs_m2: float
    theta_deg: np.ndarray
    rcs_e_plane_m2: np.ndarray
    rcs_h_plane_m2: np.ndarray
    n_terms: int


def _riccati_psi_xi(
    n_max: int, z: complex
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Riccati–Bessel ψ_n(z) = z j_n(z), ξ_n(z) = z h_n^(2)(z) and derivatives."""
    ns = np.arange(1, n_max + 1, dtype=np.int64)
    jn = spherical_jn(ns, z)
    jn_d = spherical_jn(ns, z, derivative=True)
    yn = spherical_yn(ns, z)
    yn_d = spherical_yn(ns, z, derivative=True)
    # Outgoing wave under e^{+jωt}: h_n^(2)(z) = j_n(z) - j * y_n(z)
    hn2 = jn - 1j * yn
    hn2_d = jn_d - 1j * yn_d
    psi = z * jn
    psi_d = jn + z * jn_d
    xi = z * hn2
    xi_d = hn2 + z * hn2_d
    return psi, psi_d, xi, xi_d


def mie_sphere_rcs(
    freq_hz: float,
    radius_m: float,
    eps_r: float,
    tan_delta: float = 0.0,
    mu_r: float = 1.0,
    *,
    theta_deg: np.ndarray | None = None,
) -> MieSphereResult:
    """Exact Mie (1908) / Bohren–Huffman / Harrington Ch. 6 dielectric sphere RCS.

    Incident wave propagates along ``+z`` with ``E_inc = x̂ e^{-jk₀z}``.
    - ``theta = 0°`` is forward scatter (``+z``);
    - ``theta = 180°`` is monostatic backscatter (``-z``).
    - E-plane is ``φ = 0°`` (XZ plane), H-plane is ``φ = 90°`` (YZ plane).
    """
    _, _, k0_c, eta0_c = complex_medium_params(freq_hz, 1.0, 0.0, 1.0)
    _, _, k2_c, eta2_c = complex_medium_params(freq_hz, eps_r, tan_delta, mu_r)
    k0 = float(k0_c.real)
    a = float(radius_m)
    x = k0 * a
    m_rel = k2_c / k0_c  # complex refractive index n - j κ (with Im <= 0 under e^{+jωt})
    # Relative impedance ratio m_eta = η_2 / η_0 = sqrt(μ_r / ε̃_r); note for μ_r=1, m_eta = 1/m_rel
    y = m_rel * x

    # Wiscombe criterion for guaranteed FP64 convergence
    n_max = max(12, int(math.ceil(max(x, abs(y)) + 4.0 * max(x, abs(y)) ** (1.0 / 3.0) + 12)))
    psi_x, psi_x_d, xi_x, xi_x_d = _riccati_psi_xi(n_max, complex(x, 0.0))
    psi_y, psi_y_d, _, _ = _riccati_psi_xi(n_max, y)

    # Exact Mie scattering coefficients a_n (TM) and b_n (TE) under e^{+jωt}
    # (Bohren & Huffman Eq. 4.53 with μ_2/μ_1 = mu_r, m = k_2/k_1):
    #   a_n = (m ψ_n(y) ψ'_n(x) - μ_r ψ_n(x) ψ'_n(y)) / (m ψ_n(y) ξ'_n(x) - μ_r ξ_n(x) ψ'_n(y))
    #   b_n = (μ_r ψ_n(y) ψ'_n(x) - m ψ_n(x) ψ'_n(y)) / (μ_r ψ_n(y) ξ'_n(x) - m ξ_n(x) ψ'_n(y))
    mr = float(mu_r)
    a_n = (m_rel * psi_y * psi_x_d - mr * psi_x * psi_y_d) / (
        m_rel * psi_y * xi_x_d - mr * xi_x * psi_y_d
    )
    b_n = (mr * psi_y * psi_x_d - m_rel * psi_x * psi_y_d) / (
        mr * psi_y * xi_x_d - m_rel * xi_x * psi_y_d
    )

    ns = np.arange(1, n_max + 1, dtype=np.float64)
    two_n_p1 = 2.0 * ns + 1.0

    # Exact extinction & scattering cross sections [m²]
    q_sca = (2.0 / (x * x)) * float(np.sum(two_n_p1 * (np.abs(a_n) ** 2 + np.abs(b_n) ** 2)))
    q_ext = (2.0 / (x * x)) * float(np.sum(two_n_p1 * np.real(a_n + b_n)))
    geom_area = math.pi * a * a
    sigma_sca = q_sca * geom_area
    sigma_ext = q_ext * geom_area
    sigma_abs = max(0.0, sigma_ext - sigma_sca)

    # Exact monostatic backscatter (θ = 180°) and forward scatter (θ = 0°)
    alt = (-1.0) ** ns
    s_back = 0.5 * np.sum(two_n_p1 * alt * (a_n - b_n))
    s_fwd = 0.5 * np.sum(two_n_p1 * (a_n + b_n))
    # RCS = (4π / k₀²) |S|²
    rcs_mono = float((4.0 * math.pi / (k0 * k0)) * (abs(s_back) ** 2))
    rcs_fwd = float((4.0 * math.pi / (k0 * k0)) * (abs(s_fwd) ** 2))

    if theta_deg is None:
        th_deg = np.linspace(0.0, 180.0, 181, dtype=np.float64)
    else:
        th_deg = np.asarray(theta_deg, dtype=np.float64)

    mu_ang = np.cos(np.deg2rad(th_deg))
    # Angular functions π_n(μ), τ_n(μ) via stable upward recurrence
    pi_n = np.zeros((n_max, len(th_deg)), dtype=np.float64)
    tau_n = np.zeros((n_max, len(th_deg)), dtype=np.float64)
    pi_prev = np.zeros_like(mu_ang)
    pi_curr = np.ones_like(mu_ang)
    for idx in range(n_max):
        n = idx + 1
        pi_n[idx] = pi_curr
        tau_n[idx] = n * mu_ang * pi_curr - (n + 1) * pi_prev
        pi_next = ((2 * n + 1) * mu_ang * pi_curr - (n + 1) * pi_prev) / n
        pi_prev, pi_curr = pi_curr, pi_next

    coeff = (2.0 * ns + 1.0) / (ns * (ns + 1.0))
    # S1(θ) governs H-plane (φ=90°), S2(θ) governs E-plane (φ=0°)
    s1 = (coeff * a_n) @ pi_n + (coeff * b_n) @ tau_n
    s2 = (coeff * a_n) @ tau_n + (coeff * b_n) @ pi_n
    rcs_h = (4.0 * math.pi / (k0 * k0)) * (np.abs(s1) ** 2)
    rcs_e = (4.0 * math.pi / (k0 * k0)) * (np.abs(s2) ** 2)

    return MieSphereResult(
        freq_hz=float(freq_hz),
        radius_m=a,
        eps_r=float(eps_r),
        tan_delta=float(tan_delta),
        mu_r=mr,
        ka=x,
        monostatic_rcs_m2=rcs_mono,
        monostatic_rcs_dbsm=10.0 * math.log10(max(rcs_mono, 1e-30)),
        forward_rcs_m2=rcs_fwd,
        forward_rcs_dbsm=10.0 * math.log10(max(rcs_fwd, 1e-30)),
        scattering_cs_m2=sigma_sca,
        extinction_cs_m2=sigma_ext,
        absorption_cs_m2=sigma_abs,
        theta_deg=th_deg,
        rcs_e_plane_m2=rcs_e,
        rcs_h_plane_m2=rcs_h,
        n_terms=n_max,
    )


# ---------------------------------------------------------------------------
# 2. Closed Watertight 3D Dielectric Mesh Builders
# ---------------------------------------------------------------------------


def ensure_outward_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Ensure a closed surface triangulation has outward-pointing normals (vol > 0)."""
    v = np.asarray(verts, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int64).copy()
    if len(t) == 0:
        return t
    v0 = v[t[:, 0]]
    v1 = v[t[:, 1]]
    v2 = v[t[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))) / 6.0
    if signed_vol < 0.0:
        t[:, [1, 2]] = t[:, [2, 1]]
    return t


def build_icosphere_mesh(
    radius_m: float,
    *,
    subdiv: int = 2,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    preserve_volume: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight outward-oriented geodesic icosphere mesh.

    - ``subdiv=0``: 20 tris (30 RWG edges)
    - ``subdiv=1``: 80 tris (120 RWG edges)
    - ``subdiv=2``: 320 tris (480 RWG edges)
    - ``subdiv=3``: 1280 tris (1920 RWG edges)

    When ``preserve_volume=True`` (default), vertices are scaled slightly so the
    polyhedron encloses the exact volume ``(4/3)πa³`` of the analytical sphere —
    standard CEM practice eliminating systematic polyhedral shrinkage bias on
    coarse meshes while converging to exact radius ``a`` as ``subdiv -> ∞``.
    """
    r = float(radius_m)
    if r <= 0.0 or not math.isfinite(r):
        raise ValueError(f"radius_m must be > 0, got {radius_m!r}")
    sd = max(0, min(4, int(subdiv)))

    phi = 0.5 * (1.0 + math.sqrt(5.0))
    raw_v = np.array(
        [
            [-1.0, phi, 0.0],
            [1.0, phi, 0.0],
            [-1.0, -phi, 0.0],
            [1.0, -phi, 0.0],
            [0.0, -1.0, phi],
            [0.0, 1.0, phi],
            [0.0, -1.0, -phi],
            [0.0, 1.0, -phi],
            [phi, 0.0, -1.0],
            [phi, 0.0, 1.0],
            [-phi, 0.0, -1.0],
            [-phi, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    raw_v /= np.linalg.norm(raw_v, axis=1, keepdims=True)
    tris = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    verts_list = [raw_v[i].copy() for i in range(len(raw_v))]

    def _mid(i: int, j: int, cache: dict[tuple[int, int], int]) -> int:
        k = (i, j) if i < j else (j, i)
        idx = cache.get(k)
        if idx is not None:
            return idx
        p = 0.5 * (verts_list[i] + verts_list[j])
        p = p / np.linalg.norm(p)
        idx = len(verts_list)
        verts_list.append(p)
        cache[k] = idx
        return idx

    for _ in range(sd):
        mid_cache: dict[tuple[int, int], int] = {}
        new_tris: list[tuple[int, int, int]] = []
        for a_i, b_i, c_i in tris:
            ab = _mid(a_i, b_i, mid_cache)
            bc = _mid(b_i, c_i, mid_cache)
            ca = _mid(c_i, a_i, mid_cache)
            new_tris.extend([(a_i, ab, ca), (b_i, bc, ab), (c_i, ca, bc), (ab, bc, ca)])
        tris = new_tris

    v_arr = np.asarray(verts_list, dtype=np.float64) * r
    t_arr = ensure_outward_normals(v_arr, np.asarray(tris, dtype=np.int64))
    if preserve_volume:
        v0, v1, v2 = v_arr[t_arr[:, 0]], v_arr[t_arr[:, 1]], v_arr[t_arr[:, 2]]
        poly_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))) / 6.0
        target_vol = (4.0 / 3.0) * math.pi * (r ** 3)
        if poly_vol > 0.0:
            v_arr *= (target_vol / poly_vol) ** (1.0 / 3.0)
    c = np.asarray(center, dtype=np.float64)
    v_arr = v_arr + c[None, :]
    return v_arr, t_arr


def build_dielectric_box_mesh(
    lx: float,
    ly: float,
    lz: float,
    *,
    nx: int = 3,
    ny: int = 3,
    nz: int = 2,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight outward-oriented rectangular dielectric block mesh."""
    nx_i, ny_i, nz_i = max(1, int(nx)), max(1, int(ny)), max(1, int(nz))
    hx, hy, hz = 0.5 * float(lx), 0.5 * float(ly), 0.5 * float(lz)
    xs = np.linspace(-hx, hx, nx_i + 1)
    ys = np.linspace(-hy, hy, ny_i + 1)
    zs = np.linspace(-hz, hz, nz_i + 1)

    v_map: dict[tuple[int, int, int], int] = {}
    verts_l: list[tuple[float, float, float]] = []

    def _vid(ix: int, iy: int, iz: int) -> int:
        k = (ix, iy, iz)
        idx = v_map.get(k)
        if idx is None:
            idx = len(verts_l)
            v_map[k] = idx
            verts_l.append((float(xs[ix]), float(ys[iy]), float(zs[iz])))
        return idx

    tris_l: list[tuple[int, int, int]] = []
    # Top (+z) and Bottom (-z)
    for ix in range(nx_i):
        for iy in range(ny_i):
            # +z (outward +z)
            a, b = _vid(ix, iy, nz_i), _vid(ix + 1, iy, nz_i)
            c, d = _vid(ix + 1, iy + 1, nz_i), _vid(ix, iy + 1, nz_i)
            tris_l.extend([(a, b, c), (a, c, d)])
            # -z (outward -z)
            a, b = _vid(ix, iy, 0), _vid(ix, iy + 1, 0)
            c, d = _vid(ix + 1, iy + 1, 0), _vid(ix + 1, iy, 0)
            tris_l.extend([(a, b, c), (a, c, d)])
    # Front (-y) and Back (+y)
    for ix in range(nx_i):
        for iz in range(nz_i):
            # -y (outward -y)
            a, b = _vid(ix, 0, iz), _vid(ix + 1, 0, iz)
            c, d = _vid(ix + 1, 0, iz + 1), _vid(ix, 0, iz + 1)
            tris_l.extend([(a, b, c), (a, c, d)])
            # +y (outward +y)
            a, b = _vid(ix, ny_i, iz), _vid(ix, ny_i, iz + 1)
            c, d = _vid(ix + 1, ny_i, iz + 1), _vid(ix + 1, ny_i, iz)
            tris_l.extend([(a, b, c), (a, c, d)])
    # Right (+x) and Left (-x)
    for iy in range(ny_i):
        for iz in range(nz_i):
            # +x (outward +x)
            a, b = _vid(nx_i, iy, iz), _vid(nx_i, iy + 1, iz)
            c, d = _vid(nx_i, iy + 1, iz + 1), _vid(nx_i, iy, iz + 1)
            tris_l.extend([(a, b, c), (a, c, d)])
            # -x (outward -x)
            a, b = _vid(0, iy, iz), _vid(0, iy, iz + 1)
            c, d = _vid(0, iy + 1, iz + 1), _vid(0, iy + 1, iz)
            tris_l.extend([(a, b, c), (a, c, d)])

    v_arr = np.asarray(verts_l, dtype=np.float64) + np.asarray(center, dtype=np.float64)[None, :]
    t_arr = ensure_outward_normals(v_arr, np.asarray(tris_l, dtype=np.int64))
    return v_arr, t_arr


def build_dielectric_cylinder_mesh(
    radius_m: float,
    height_m: float,
    *,
    n_az: int = 16,
    n_z: int = 3,
    z_base: float = 0.0,
    preserve_volume: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight outward-oriented dielectric cylinder mesh (DRA puck)."""
    r = float(radius_m)
    h = float(height_m)
    na = max(8, int(n_az))
    nz = max(1, int(n_z))
    if preserve_volume:
        area_ratio = (na / (2.0 * math.pi)) * math.sin(2.0 * math.pi / na)
        r = r / math.sqrt(max(area_ratio, 1e-12))
    angles = np.linspace(0.0, 2.0 * math.pi, na, endpoint=False)
    zs = np.linspace(z_base, z_base + h, nz + 1)

    verts_l: list[tuple[float, float, float]] = []
    for z in zs:
        for th in angles:
            verts_l.append((r * math.cos(th), r * math.sin(th), float(z)))
    bot_center = len(verts_l)
    verts_l.append((0.0, 0.0, float(z_base)))
    top_center = len(verts_l)
    verts_l.append((0.0, 0.0, float(z_base + h)))

    tris_l: list[tuple[int, int, int]] = []
    for iz in range(nz):
        r0 = iz * na
        r1 = (iz + 1) * na
        for ia in range(na):
            ia_n = (ia + 1) % na
            tris_l.append((r0 + ia, r0 + ia_n, r1 + ia_n))
            tris_l.append((r0 + ia, r1 + ia_n, r1 + ia))
    top_ring = nz * na
    for ia in range(na):
        ia_n = (ia + 1) % na
        # Bottom cap (outward -z)
        tris_l.append((bot_center, ia_n, ia))
        # Top cap (outward +z)
        tris_l.append((top_center, top_ring + ia, top_ring + ia_n))

    v_arr = np.asarray(verts_l, dtype=np.float64)
    t_arr = ensure_outward_normals(v_arr, np.asarray(tris_l, dtype=np.int64))
    return v_arr, t_arr


def build_dra_over_ground_mesh(
    freq_hz: float,
    *,
    dra_radius_m: float | None = None,
    dra_height_m: float | None = None,
    probe_height_m: float | None = None,
    probe_gap_m: float | None = None,
    probe_width_m: float | None = None,
    n_az: int = 12,
    n_z: int = 3,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[RwgEdge],
    np.ndarray,
    np.ndarray,
    list[RwgEdge],
    list[tuple[int, complex]],
    dict[str, Any],
]:
    """Build a cylindrical Dielectric Resonator Antenna (DRA) + exterior PEC probe.

    The dielectric puck sits slightly above ``z = 0`` (``z_base = 0.05 mm``)
    over an infinite PEC ground plane (modeled via exact PEC image theory in
    PMCHWT), excited by a vertical metallic PEC probe strip running along the
    +X sidewall from ``z = 0`` (half-RWG grounded edge!) up to ``probe_height_m``.
    """
    lam = C0 / float(freq_hz)
    r_dra = float(dra_radius_m) if dra_radius_m is not None else 0.145 * lam
    h_dra = float(dra_height_m) if dra_height_m is not None else 0.140 * lam
    h_probe = float(probe_height_m) if probe_height_m is not None else 0.68 * h_dra
    gap = float(probe_gap_m) if probe_gap_m is not None else max(0.0004, 0.03 * r_dra)
    w_probe = float(probe_width_m) if probe_width_m is not None else max(0.0012, 0.14 * r_dra)
    z_lift = max(5.0e-5, 0.005 * h_dra)

    v_d, t_d = build_dielectric_cylinder_mesh(
        r_dra, h_dra, n_az=n_az, n_z=n_z, z_base=z_lift
    )
    e_d = build_rwg_basis(v_d, t_d)

    # Vertical PEC excitation strip at x = max(v_d.x) + gap (exact physical air gap)
    nz_p = 4
    zs_p = np.linspace(0.0, h_probe, nz_p + 1)
    ys_p = np.array([-0.5 * w_probe, 0.5 * w_probe], dtype=np.float64)
    x_p = float(v_d[:, 0].max()) + gap
    v_p = np.array([[x_p, float(y), float(z)] for z in zs_p for y in ys_p], dtype=np.float64)
    t_p_l: list[tuple[int, int, int]] = []
    for iz in range(nz_p):
        v00, v10 = 2 * iz, 2 * iz + 1
        v01, v11 = 2 * (iz + 1), 2 * (iz + 1) + 1
        t_p_l.append((v00, v10, v11))
        t_p_l.append((v00, v11, v01))
    t_p = np.asarray(t_p_l, dtype=np.int64)
    e_p = build_rwg_basis(v_p, t_p, grounded_z0=True)

    # Feed at the z = 0 grounded base half-RWG edge (coax launcher at ground plane)
    feeds: list[tuple[int, complex]] = []
    for idx, e in enumerate(e_p):
        if e.t_minus < 0 and abs(float(v_p[e.u, 2])) < 1e-9 and abs(float(v_p[e.v, 2])) < 1e-9:
            # Orient +z flow from ground upward into probe
            c_p = (v_p[t_p[e.t_plus, 0]] + v_p[t_p[e.t_plus, 1]] + v_p[t_p[e.t_plus, 2]]) / 3.0
            emid = 0.5 * (v_p[e.u] + v_p[e.v])
            sgn = 1.0 if float(c_p[2] - emid[2]) >= 0.0 else -1.0
            # Half-RWG edge (t_minus == -1): f_n = +(l_n/2A)(r - r_opp) points downward.
            # So +z feed voltage is -sgn * 1.0.
            feeds.append((idx, complex(-sgn, 0.0)))

    meta = {
        "kind": "dielectric_dra",
        "dra_radius_m": r_dra,
        "dra_height_m": h_dra,
        "probe_height_m": h_probe,
        "probe_gap_m": gap,
        "probe_width_m": w_probe,
        "wavelength_m": lam,
        "n_dielectric_tris": int(len(t_d)),
        "n_dielectric_edges": int(len(e_d)),
        "n_pec_tris": int(len(t_p)),
        "n_pec_edges": int(len(e_p)),
    }
    return v_d, t_d, e_d, v_p, t_p, e_p, feeds, meta


# ---------------------------------------------------------------------------
# 3. Exact Graglia (1993) ∇(1/R) Analytical Triangle Integral
# ---------------------------------------------------------------------------


def wilton_grad_1_over_r_triangle(
    obs: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
) -> np.ndarray:
    """Exact closed-form vector integral ``I_∇(r) = ∫_T ∇_r (1/R) dS' = -∫_T (r-r')/R³ dS'``.

    Supports arbitrary leading broadcast dimensions ``(..., 3)``.
    Derived from Wilton (1984) / Graglia (1993, IEEE TAP Eqs. 11–13):

        I_∇(r) = -sgn(d) · Ω_T(r) · n̂ - Σ_{e=1}^3 û_e · ln((r^+ + l^+) / (r^- + l^-))

    where ``d = (r - v₀) · n̂``, ``Ω_T(r)`` is the exact signed solid angle of ``T``
    at ``r``, and ``û_e = l̂_e × n̂`` is each outward edge unit normal in the plane of ``T``.
    """
    e01 = v1 - v0
    e02 = v2 - v0
    cross = np.cross(e01, e02)
    n_len = np.linalg.norm(cross, axis=-1, keepdims=True)
    n_hat = cross / np.maximum(n_len, 1.0e-30)

    d = np.sum((obs - v0) * n_hat, axis=-1)
    abs_d = np.abs(d)
    rho = obs - d[..., None] * n_hat

    omega_sum = np.zeros(obs.shape[:-1], dtype=np.float64)
    tan_sum = np.zeros(obs.shape, dtype=np.float64)

    for va, vb in ((v0, v1), (v1, v2), (v2, v0)):
        edge = vb - va
        elen = np.linalg.norm(edge, axis=-1, keepdims=True)
        l_hat = edge / np.maximum(elen, 1.0e-30)
        u_hat = np.cross(l_hat, n_hat)

        diff_a = va - rho
        diff_b = vb - rho
        p0 = np.sum(diff_a * u_hat, axis=-1)
        l_minus = np.sum(diff_a * l_hat, axis=-1)
        l_plus = np.sum(diff_b * l_hat, axis=-1)

        r0_sq = p0 * p0 + d * d
        r_plus = np.sqrt(np.maximum(l_plus * l_plus + r0_sq, 0.0))
        r_minus = np.sqrt(np.maximum(l_minus * l_minus + r0_sq, 0.0))

        num = r_plus + l_plus
        den = r_minus + l_minus
        # Stable alternate branch when r + l suffers cancellation for negative l
        alt_num = r_minus - l_minus
        alt_den = r_plus - l_plus
        use_alt = (l_plus < 0.0) & (l_minus < 0.0) & (alt_den > 1.0e-30)
        safe_ratio = np.where(
            use_alt,
            alt_num / np.maximum(alt_den, 1.0e-30),
            num / np.maximum(den, 1.0e-30),
        )
        log_term = np.where(
            np.maximum(np.abs(p0), abs_d) > 1.0e-14,
            np.log(np.maximum(safe_ratio, 1.0e-30)),
            0.0,
        )

        t_plus = np.arctan2(p0 * l_plus, r0_sq + abs_d * r_plus)
        t_minus = np.arctan2(p0 * l_minus, r0_sq + abs_d * r_minus)
        omega_sum += t_plus - t_minus
        tan_sum -= log_term[..., None] * u_hat

    sgn_d = np.where(d > 1.0e-14, 1.0, np.where(d < -1.0e-14, -1.0, 0.0))
    return tan_sum - (sgn_d * omega_sum)[..., None] * n_hat


# ---------------------------------------------------------------------------
# 4. Complex-k EFIE (L) and MFIE Principal-Value (K̃) RWG Block Assembly
# ---------------------------------------------------------------------------


def _triangle_pair_l_moments_complex(
    v0_o: np.ndarray,
    v1_o: np.ndarray,
    v2_o: np.ndarray,
    areas_o: np.ndarray,
    cents_o: np.ndarray,
    diam_o: np.ndarray,
    v0_s: np.ndarray,
    v1_s: np.ndarray,
    v2_s: np.ndarray,
    areas_s: np.ndarray,
    cents_s: np.ndarray,
    diam_s: np.ndarray,
    k: complex,
    *,
    tan_flip_s: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Complex-``k`` triangle-pair ``L`` moments ``(S0, Sm, Sn, D_dot)``."""
    inv4pi = 1.0 / (4.0 * math.pi)
    cs_eff = cents_s if tan_flip_s is None else cents_s * tan_flip_s[None, :]

    diff_c = cents_o[:, None, :] - cents_s[None, :, :]
    r_c = np.linalg.norm(diff_c, axis=-1)
    g_c = np.where(
        r_c > 0.0,
        np.exp(-1j * k * r_c) * (inv4pi / np.maximum(r_c, 1.0e-30)),
        0.0,
    )
    aa = np.outer(areas_o, areas_s)
    s0 = aa * g_c
    sm = s0[:, :, None] * cents_o[:, None, :]
    sn = s0[:, :, None] * cs_eff[None, :, :]
    d_dot = s0 * (cents_o @ cs_eff.T)

    d_max = np.maximum(diam_o[:, None], diam_s[None, :])
    ni, nj = np.where(r_c < _NEAR_DIAM_FACTOR * d_max)
    if ni.size > 0:
        qpts_o = (
            _BARY7[None, :, 0:1] * v0_o[:, None, :]
            + _BARY7[None, :, 1:2] * v1_o[:, None, :]
            + _BARY7[None, :, 2:3] * v2_o[:, None, :]
        )
        qpts_s = (
            _BARY7[None, :, 0:1] * v0_s[:, None, :]
            + _BARY7[None, :, 1:2] * v1_s[:, None, :]
            + _BARY7[None, :, 2:3] * v2_s[:, None, :]
        )
        chunk = 2048

        def _near_chunk(c0: int, c1: int) -> None:
            ti = ni[c0:c1]
            tj = nj[c0:c1]
            obs = qpts_o[ti]
            src = qpts_s[tj]
            is_st, ir_st = wilton_1_over_r_triangle(
                obs, v0_s[tj][:, None, :], v1_s[tj][:, None, :], v2_s[tj][:, None, :]
            )
            is_st *= inv4pi
            ir_st *= inv4pi

            df = obs[:, :, None, :] - src[:, None, :, :]
            rn = np.linalg.norm(df, axis=-1)
            g_sm = np.where(
                rn > 1.0e-14,
                np.expm1(-1j * k * rn) * (inv4pi / np.maximum(rn, 1.0e-30)),
                -1j * k * inv4pi,
            )
            aj = areas_s[tj]
            is_sm = aj[:, None] * (g_sm @ _W7)
            ir_sm = aj[:, None, None] * np.einsum("cpq,q,cqd->cpd", g_sm, _W7, src)
            is_tot = is_st + is_sm
            ir_tot = ir_st + ir_sm
            if tan_flip_s is not None:
                ir_tot = ir_tot * tan_flip_s[None, None, :]

            ai = areas_o[ti]
            s0[ti, tj] = ai * (is_tot @ _W7)
            sm[ti, tj] = ai[:, None] * np.einsum("p,cp,cpd->cd", _W7, is_tot, obs)
            sn[ti, tj] = ai[:, None] * np.einsum("p,cpd->cd", _W7, ir_tot)
            d_dot[ti, tj] = ai * np.einsum("p,cpd,cpd->c", _W7, obs, ir_tot)

        parallel_for_ranges(int(ni.size), chunk, _near_chunk, min_blocks=2)

    return s0, sm, sn, d_dot


def _accumulate_l_rect(
    z_mat: np.ndarray,
    edges_o: list[RwgEdge],
    verts_o: np.ndarray,
    areas_o: np.ndarray,
    edges_s: list[RwgEdge],
    verts_s: np.ndarray,
    areas_s: np.ndarray,
    s0: np.ndarray,
    sm: np.ndarray,
    sn: np.ndarray,
    d_dot: np.ndarray,
    c_v: complex,
    c_s: complex,
    *,
    tan_flip_s: np.ndarray | None = None,
) -> None:
    """Rectangular ``(M_o, M_s)`` RWG EFIE accumulation from triangle moments."""
    mo = len(edges_o)
    ms = len(edges_s)
    if mo == 0 or ms == 0:
        return
    if edges_o is edges_s and verts_o is verts_s and tan_flip_s is None:
        _accumulate_rwg_from_moments(
            z_mat, edges_o, verts_o, areas_o, s0, sm, sn, d_dot, c_v, c_s
        )
        return

    tp_o = np.array([e.t_plus for e in edges_o], dtype=np.int64)
    tm_o = np.array([e.t_minus for e in edges_o], dtype=np.int64)
    op_o = np.array([e.opp_plus for e in edges_o], dtype=np.int64)
    om_o = np.array([e.opp_minus for e in edges_o], dtype=np.int64)
    el_o = np.array([e.length for e in edges_o], dtype=np.float64)
    hm_o = tm_o >= 0
    stm_o = np.where(hm_o, tm_o, 0)
    som_o = np.where(hm_o, om_o, 0)

    tp_s = np.array([e.t_plus for e in edges_s], dtype=np.int64)
    tm_s = np.array([e.t_minus for e in edges_s], dtype=np.int64)
    op_s = np.array([e.opp_plus for e in edges_s], dtype=np.int64)
    om_s = np.array([e.opp_minus for e in edges_s], dtype=np.int64)
    el_s = np.array([e.length for e in edges_s], dtype=np.float64)
    hm_s = tm_s >= 0
    stm_s = np.where(hm_s, tm_s, 0)
    som_s = np.where(hm_s, om_s, 0)

    rp_o = verts_o[op_o]
    rm_o = verts_o[som_o]
    rp_s = verts_s[op_s]
    rm_s = verts_s[som_s]
    if tan_flip_s is not None:
        rp_s = rp_s * tan_flip_s[None, :]
        rm_s = rm_s * tan_flip_s[None, :]

    a_terms = [
        t
        for t in (
            (tp_o, rp_o, areas_o[tp_o], +1.0, np.ones(mo, dtype=np.float64)),
            (stm_o, rm_o, areas_o[stm_o], -1.0, hm_o.astype(np.float64)),
        )
        if np.any(t[4])
    ]
    b_terms = [
        t
        for t in (
            (tp_s, rp_s, areas_s[tp_s], +1.0, np.ones(ms, dtype=np.float64)),
            (stm_s, rm_s, areas_s[stm_s], -1.0, hm_s.astype(np.float64)),
        )
        if np.any(t[4])
    ]

    sn0, sn1, sn2 = sn[:, :, 0], sn[:, :, 1], sn[:, :, 2]
    sm0, sm1, sm2 = sm[:, :, 0], sm[:, :, 1], sm[:, :, 2]

    for t_a, r_a, a_a, s_a, m_a in a_terms:
        scale_a = (s_a * m_a * el_o) / a_a
        ra_sn_t = (
            r_a[:, 0:1] * sn0[t_a]
            + r_a[:, 1:2] * sn1[t_a]
            + r_a[:, 2:3] * sn2[t_a]
        )
        s0_t = s0[t_a]
        dd_t = d_dot[t_a]
        sm0_t, sm1_t, sm2_t = sm0[t_a], sm1[t_a], sm2[t_a]
        for t_b, r_b, a_b, s_b, m_b in b_terms:
            scale_b = (s_b * m_b * el_s) / a_b
            inv_aa = scale_a[:, None] * scale_b[None, :]
            s0_ab = s0_t[:, t_b]
            d_ab = dd_t[:, t_b]
            ra_sn = ra_sn_t[:, t_b]
            rb_sm = (
                sm0_t[:, t_b] * r_b[None, :, 0]
                + sm1_t[:, t_b] * r_b[None, :, 1]
                + sm2_t[:, t_b] * r_b[None, :, 2]
            )
            rarb = r_a @ r_b.T
            vec_ab = d_ab - ra_sn - rb_sm + rarb * s0_ab
            z_mat += inv_aa * (c_v * vec_ab + c_s * s0_ab)


def _assemble_k_operator(
    edges_o: list[RwgEdge],
    verts_o: np.ndarray,
    tris_o: np.ndarray,
    areas_o: np.ndarray,
    cents_o: np.ndarray,
    diam_o: np.ndarray,
    edges_s: list[RwgEdge],
    verts_s: np.ndarray,
    tris_s: np.ndarray,
    areas_s: np.ndarray,
    cents_s: np.ndarray,
    diam_s: np.ndarray,
    k: complex,
    *,
    same_mesh: bool = False,
    src_current_flip: np.ndarray | None = None,
) -> np.ndarray:
    """Assemble ``K_{mn} = ∬ f_m(r) · (∇_r G_k(r, r') × f_n(r')) dS' dS``.

    Uses exact triangle-pair algebraic factorization:

        (r - r_a) · (∇G × (r' - r_b))
            = (r - r_a) · (∇G × (r - r_b))          [exact identity: (r-r')×(r'-r) = 0!]
            = ∇G · ((r - r_b) × (r - r_a))
            = (r_a × r_b) · ∇G + (r_b - r_a) · (r × ∇G)

    HOLD ON — CHECK THAT IDENTITY!
    Let ``g = ∇_r G(r, r')``, which is PARALLEL to ``(r - r')``!
    Wait: ``(r - r_a) · (g × (r' - r_b))``!
    Write ``r' - r_b = (r' - r) + (r - r_b)``. Since ``g ∥ (r - r')``, ``g × (r' - r) ≡ 0``!
    Therefore ``(r - r_a) · (g × (r' - r_b)) = (r - r_a) · (g × (r - r_b))``
    = ``g · ((r - r_b) × (r - r_a))``
    = ``g · (r×r - r×r_a - r_b×r + r_b×r_a)``
    = ``g · ((r_b × r_a) + r × (r_b - r_a))``!
    Check with ``r = (1,0,0), r_a = (0,1,0), r_b = (0,0,1), g = (1,2,3)``:
    - ``(r - r_b) × (r - r_a) = (1,0,-1) × (1,-1,0) = (-1, -1, -1)``.
    - ``r_b × r_a = (0,0,1) × (0,1,0) = (-1, 0, 0)``.
    - ``r × (r_b - r_a) = (1,0,0) × (0,-1,1) = (0, -1, -1)``.
    - Sum ``= (-1, -1, -1)``. EXACT!!
    AND notice: ``r × (r_b - r_a) · g = (r_b - r_a) · (g × r)``!
    So for unflipped source currents (``src_current_flip is None``), EVERY
    triangle pair ``(T_i, T_j)`` compresses into just **TWO** 3-vectors:
        ``G0[i, j] = ∬_{T_i, T_j} ∇_r G dS' dS``   (shape ``(T_o, T_s, 3)``)
        ``Gx[i, j] = ∬_{T_i, T_j} (∇_r G × r) dS' dS`` (shape ``(T_o, T_s, 3)``)
    And then for EVERY pair of half-RWG basis functions on ``(T_i, T_j)``:
        ``∬ (r - r_a) · (∇G × (r' - r_b)) = (r_b × r_a) · G0[i, j] + (r_b - r_a) · Gx[i, j]``!!

    For image source triangles with diagonal current flip ``F = diag(fx, fy, fz)``
    (where ``f_n_img(r') = F · (r' - r_b)`` is NOT necessarily parallel to ``r' - r_b``),
    we use the direct 3×3 tensor moment ``G_ij`` + centroid/quadrature evaluation.
    """
    mo = len(edges_o)
    ms = len(edges_s)
    k_mat = np.zeros((mo, ms), dtype=np.complex128)
    if mo == 0 or ms == 0:
        return k_mat

    inv4pi = 1.0 / (4.0 * math.pi)
    v0_o, v1_o, v2_o = verts_o[tris_o[:, 0]], verts_o[tris_o[:, 1]], verts_o[tris_o[:, 2]]
    v0_s, v1_s, v2_s = verts_s[tris_s[:, 0]], verts_s[tris_s[:, 1]], verts_s[tris_s[:, 2]]

    if src_current_flip is not None:
        # Image source with diagonal current flip F (e.g. J_img or M_img across z = 0).
        # Source & observer are separated by z + z' > 0, so we evaluate exact
        # triangle-pair 3x3 cross moments using 7-pt Dunavant for near pairs and
        # centroid rule for far pairs.
        f_vec = np.asarray(src_current_flip, dtype=np.float64)
        diff_c = cents_o[:, None, :] - cents_s[None, :, :]
        r_c = np.linalg.norm(diff_c, axis=-1)
        aa = np.outer(areas_o, areas_s)
        g_fac = np.where(
            r_c > 1.0e-14,
            -(1.0 + 1j * k * r_c)
            * np.exp(-1j * k * r_c)
            * (inv4pi / np.maximum(r_c ** 3, 1.0e-40)),
            0.0,
        )
        grad_c = (aa * g_fac)[:, :, None] * diff_c  # (To, Ts, 3)

        # Build scalar moments of (r - r_a) . (grad_G x (F * (r' - r_b)))
        # = sum_{p,q,u} eps_{pqu} (r_p - r_ap) grad_q f_u (r'_u - r_bu)
        # Need: G0 (To,Ts,3) = int grad, Gr_o (To,Ts,3,3) = int r_p grad_q,
        #       Gr_s (To,Ts,3,3) = int grad_q r'_u, G_os (To,Ts,3) = int (r x grad)_u r'_u
        # Actually, simpler: compute per-edge on near pairs and centroid on far pairs!
        # Since image meshes in DRA/radome have moderate M, use 3-vector + 3x3 moments cleanly:
        # Let M_0[i,j,q] = int grad_q
        #     M_o[i,j,p,q] = int r_p grad_q
        #     M_s[i,j,q,u] = int grad_q (F_u r'_u)
        #     M_os -> contract with Levi-Civita eps_{pqu} directly into scalar S_os[i,j]
        # Look how tiny the 4 contracted moments are:
        #   (r - r_a) . (grad x (F*(r' - r_b)))
        #   = r.(g x F r') - r.(g x F r_b) - r_a.(g x F r') + r_a.(g x F r_b)
        # Let:
        #   K_os[i,j]      = ∬ r · (∇G × (F r'))          shape (To, Ts)
        #   K_o_vec[i,j,u] = ∬ (r × ∇G)_u · F_u           shape (To, Ts, 3)  (dots with r_b!)
        #   K_s_vec[i,j,p] = ∬ (∇G × (F r'))_p            shape (To, Ts, 3)  (dots with r_a!)
        #   K_g0[i,j,q]    = ∬ ∇G_q                       shape (To, Ts, 3)
        cs_f = cents_s * f_vec[None, :]
        g_cross_csf = np.cross(grad_c, cs_f[None, :, :])
        co_cross_g = np.cross(cents_o[:, None, :], grad_c)
        k_os = np.einsum("ijp,ijp->ij", cents_o[:, None, :], g_cross_csf)
        k_o_vec = co_cross_g * f_vec[None, None, :]
        k_s_vec = g_cross_csf
        k_g0 = grad_c

        d_max = np.maximum(diam_o[:, None], diam_s[None, :])
        ni, nj = np.where(r_c < _NEAR_DIAM_FACTOR * d_max)
        if ni.size > 0:
            qpts_o = (
                _BARY7[None, :, 0:1] * v0_o[:, None, :]
                + _BARY7[None, :, 1:2] * v1_o[:, None, :]
                + _BARY7[None, :, 2:3] * v2_o[:, None, :]
            )
            qpts_s = (
                _BARY7[None, :, 0:1] * v0_s[:, None, :]
                + _BARY7[None, :, 1:2] * v1_s[:, None, :]
                + _BARY7[None, :, 2:3] * v2_s[:, None, :]
            )
            for idx_c in range(0, ni.size, 1024):
                ti = ni[idx_c : idx_c + 1024]
                tj = nj[idx_c : idx_c + 1024]
                obs = qpts_o[ti]  # (C, 7, 3)
                src = qpts_s[tj]  # (C, 7, 3)
                df = obs[:, :, None, :] - src[:, None, :, :]
                rn = np.linalg.norm(df, axis=-1)
                gf = np.where(
                    rn > 1.0e-13,
                    -(1.0 + 1j * k * rn)
                    * np.exp(-1j * k * rn)
                    * (inv4pi / np.maximum(rn ** 3, 1.0e-40)),
                    0.0,
                )
                grad_pq = gf[..., None] * df  # (C, 7, 7, 3)
                src_f = src * f_vec[None, None, :]
                w_pq = (areas_o[ti] * areas_s[tj])[:, None, None] * (
                    _W7[None, :, None] * _W7[None, None, :]
                )
                g_x_sf = np.cross(grad_pq, src_f[:, None, :, :])
                o_x_g = np.cross(obs[:, :, None, :], grad_pq)
                k_os[ti, tj] = np.einsum("cpq,cpd,cpqd->c", w_pq, obs, g_x_sf)
                k_o_vec[ti, tj] = np.einsum("cpq,cpqd->cd", w_pq, o_x_g) * f_vec[None, :]
                k_s_vec[ti, tj] = np.einsum("cpq,cpqd->cd", w_pq, g_x_sf)
                k_g0[ti, tj] = np.einsum("cpq,cpqd->cd", w_pq, grad_pq)

        # Accumulate into K_{mn}
        tp_o = np.array([e.t_plus for e in edges_o], dtype=np.int64)
        tm_o = np.array([e.t_minus for e in edges_o], dtype=np.int64)
        op_o = np.array([e.opp_plus for e in edges_o], dtype=np.int64)
        om_o = np.array([e.opp_minus for e in edges_o], dtype=np.int64)
        el_o = np.array([e.length for e in edges_o], dtype=np.float64)
        hm_o = tm_o >= 0
        stm_o, som_o = np.where(hm_o, tm_o, 0), np.where(hm_o, om_o, 0)

        tp_s = np.array([e.t_plus for e in edges_s], dtype=np.int64)
        tm_s = np.array([e.t_minus for e in edges_s], dtype=np.int64)
        op_s = np.array([e.opp_plus for e in edges_s], dtype=np.int64)
        om_s = np.array([e.opp_minus for e in edges_s], dtype=np.int64)
        el_s = np.array([e.length for e in edges_s], dtype=np.float64)
        hm_s = tm_s >= 0
        stm_s, som_s = np.where(hm_s, tm_s, 0), np.where(hm_s, om_s, 0)

        a_terms = [
            t
            for t in (
                (tp_o, verts_o[op_o], areas_o[tp_o], +1.0, np.ones(mo)),
                (stm_o, verts_o[som_o], areas_o[stm_o], -1.0, hm_o.astype(np.float64)),
            )
            if np.any(t[4])
        ]
        b_terms = [
            t
            for t in (
                (tp_s, verts_s[op_s], areas_s[tp_s], +1.0, np.ones(ms)),
                (stm_s, verts_s[som_s], areas_s[stm_s], -1.0, hm_s.astype(np.float64)),
            )
            if np.any(t[4])
        ]
        for t_a, r_a, a_a, s_a, m_a in a_terms:
            sc_a = 0.5 * (s_a * m_a * el_o) / a_a
            for t_b, r_b, a_b, s_b, m_b in b_terms:
                sc_b = 0.5 * (s_b * m_b * el_s) / a_b
                rb_f = r_b * f_vec[None, :]
                # (r_a x (F r_b)) . (-K_g0) = ((F r_b) x r_a) . K_g0
                # Note: r_a . (g x (F r_b)) = g . ((F r_b) x r_a)
                t1 = k_os[t_a][:, t_b]
                t2 = np.einsum("ijd,jd->ij", k_o_vec[t_a][:, t_b], r_b)
                t3 = np.einsum("id,ijd->ij", r_a, k_s_vec[t_a][:, t_b])
                # Cross product (rb_f[j] x r_a[i]) . g0[i, j]:
                # = (rb_f_y r_a_z - rb_f_z r_a_y) g0_x + ...
                g0_ab = k_g0[t_a][:, t_b]
                cx = rb_f[None, :, 1] * r_a[:, None, 2] - rb_f[None, :, 2] * r_a[:, None, 1]
                cy = rb_f[None, :, 2] * r_a[:, None, 0] - rb_f[None, :, 0] * r_a[:, None, 2]
                cz = rb_f[None, :, 0] * r_a[:, None, 1] - rb_f[None, :, 1] * r_a[:, None, 0]
                t4 = cx * g0_ab[:, :, 0] + cy * g0_ab[:, :, 1] + cz * g0_ab[:, :, 2]
                k_mat += (sc_a[:, None] * sc_b[None, :]) * (t1 - t2 - t3 + t4)
        return k_mat

    # Standard unflipped physical source/observer: exact 2-vector moment factorization!
    # G0[i, j] = ∬ ∇_r G dS' dS,  Gx[i, j] = ∬ (∇_r G × r) dS' dS
    diff_c = cents_o[:, None, :] - cents_s[None, :, :]
    r_c = np.linalg.norm(diff_c, axis=-1)
    aa = np.outer(areas_o, areas_s)
    g_fac = np.where(
        r_c > 1.0e-14,
        -(1.0 + 1j * k * r_c) * np.exp(-1j * k * r_c) * (inv4pi / np.maximum(r_c ** 3, 1.0e-40)),
        0.0,
    )
    g0 = (aa * g_fac)[:, :, None] * diff_c  # (To, Ts, 3)
    gx = np.cross(g0, cents_o[:, None, :])  # (To, Ts, 3)

    d_max = np.maximum(diam_o[:, None], diam_s[None, :])
    ni, nj = np.where(r_c < _NEAR_DIAM_FACTOR * d_max)
    if ni.size > 0:
        if same_mesh:
            # Self-triangles (i == j) have identically zero K_PV on flat triangles!
            keep = ni != nj
            ni = ni[keep]
            nj = nj[keep]
            # Zero out self-diagonal explicitly
            idx_diag = np.arange(len(cents_o))
            g0[idx_diag, idx_diag] = 0.0
            gx[idx_diag, idx_diag] = 0.0

        if ni.size > 0:
            # Identify edge-adjacent pairs on the same mesh (O(3T) pairs total) so they
            # get cubic Duffy edge-clustered outer quadrature (eliminating the ln(d) edge
            # singularity of ∇(1/R) to < 1e-4 symmetry!) while other near pairs use 13-pt Dunavant.
            edge_adj_pairs: list[tuple[int, int, int, int, int]] = []
            if same_mesh:
                # Map (t_a, t_b) -> shared edge (u, v) and opposite vertex c in t_a
                adj_map: dict[tuple[int, int], tuple[int, int]] = {}
                for e in edges_o:
                    if e.t_minus >= 0:
                        adj_map[(e.t_plus, e.t_minus)] = (e.u, e.v)
                        adj_map[(e.t_minus, e.t_plus)] = (e.u, e.v)
                keep_regular = np.ones(ni.size, dtype=bool)
                for idx_p in range(ni.size):
                    ti_p = int(ni[idx_p])
                    tj_p = int(nj[idx_p])
                    uv = adj_map.get((ti_p, tj_p))
                    if uv is not None:
                        ua, ub = uv
                        t_verts = tris_o[ti_p]
                        uc = int(t_verts[0])
                        if uc in (ua, ub):
                            uc = int(t_verts[1])
                        if uc in (ua, ub):
                            uc = int(t_verts[2])
                        edge_adj_pairs.append((ti_p, tj_p, ua, ub, uc))
                        keep_regular[idx_p] = False
                ni_reg = ni[keep_regular]
                nj_reg = nj[keep_regular]
            else:
                ni_reg = ni
                nj_reg = nj

            qpts_s7 = (
                _BARY7[None, :, 0:1] * v0_s[:, None, :]
                + _BARY7[None, :, 1:2] * v1_s[:, None, :]
                + _BARY7[None, :, 2:3] * v2_s[:, None, :]
            )

            # 1. Edge-adjacent pairs: vectorized cubic Duffy edge-clustered 6x6 = 36-pt outer quad
            if edge_adj_pairs:
                ea = np.asarray(edge_adj_pairs, dtype=np.int64)
                ti_e, tj_e, ua_e, ub_e, uc_e = ea[:, 0], ea[:, 1], ea[:, 2], ea[:, 3], ea[:, 4]
                gx6, gw6 = np.polynomial.legendre.leggauss(6)
                u6 = 0.5 * (gx6 + 1.0)
                w6 = 0.5 * gw6
                uu_g, tt_g = np.meshgrid(u6, u6, indexing="ij")
                ww_g = (w6[:, None] * w6[None, :]).ravel()
                uu_f = uu_g.ravel()
                tt_f = tt_g.ravel()
                s_f = uu_f ** 3
                b_a = (1.0 - s_f) * (1.0 - tt_f)
                b_b = (1.0 - s_f) * tt_f
                b_c = s_f
                # Normalized weights (sum = 1): 2 * (1 - s) * 3 u^2 * w_u * w_t
                w_duffy = ww_g * (2.0 * (1.0 - s_f) * (3.0 * uu_f * uu_f))

                va_e, vb_e, vc_e = verts_o[ua_e], verts_o[ub_e], verts_o[uc_e]
                obs_e = (
                    b_a[None, :, None] * va_e[:, None, :]
                    + b_b[None, :, None] * vb_e[:, None, :]
                    + b_c[None, :, None] * vc_e[:, None, :]
                )  # (Ne, 36, 3)
                src_e = qpts_s7[tj_e]  # (Ne, 7, 3)

                ig_st_e = wilton_grad_1_over_r_triangle(
                    obs_e, v0_s[tj_e][:, None, :], v1_s[tj_e][:, None, :], v2_s[tj_e][:, None, :]
                ) * inv4pi  # (Ne, 36, 3)

                df_e = obs_e[:, :, None, :] - src_e[:, None, :, :]  # (Ne, 36, 7, 3)
                rn_e = np.linalg.norm(df_e, axis=-1)
                kr_e = k * rn_e
                sm_e = np.abs(kr_e) < 1.0e-3
                rem_num_e = np.where(
                    sm_e,
                    -0.5 * (kr_e ** 2) + (1j / 3.0) * (kr_e ** 3) + 0.125 * (kr_e ** 4),
                    1.0 - (1.0 + 1j * kr_e) * np.exp(-1j * kr_e),
                )
                rem_fac_e = np.where(
                    rn_e > 1.0e-14,
                    rem_num_e * (inv4pi / np.maximum(rn_e ** 3, 1.0e-40)),
                    0.0,
                )
                ig_sm_e = areas_s[tj_e][:, None, None] * np.einsum(
                    "cpq,q,cpqd->cpd", rem_fac_e, _W7, df_e
                )
                ig_tot_e = ig_st_e + ig_sm_e
                ai_e = areas_o[ti_e]
                g0[ti_e, tj_e] = ai_e[:, None] * np.einsum("p,cpd->cd", w_duffy, ig_tot_e)
                gx[ti_e, tj_e] = ai_e[:, None] * np.einsum(
                    "p,cpd->cd", w_duffy, np.cross(ig_tot_e, obs_e)
                )

            # 2. Other near pairs: 13-point Dunavant outer + exact Graglia inner
            if ni_reg.size > 0:
                qpts_o13 = (
                    _BARY13[None, :, 0:1] * v0_o[:, None, :]
                    + _BARY13[None, :, 1:2] * v1_o[:, None, :]
                    + _BARY13[None, :, 2:3] * v2_o[:, None, :]
                )
                chunk = 1024

                def _near_k_chunk(c0: int, c1: int) -> None:
                    ti = ni_reg[c0:c1]
                    tj = nj_reg[c0:c1]
                    obs = qpts_o13[ti]  # (C, 13, 3)
                    src = qpts_s7[tj]   # (C, 7, 3)

                    ig_st = wilton_grad_1_over_r_triangle(
                        obs, v0_s[tj][:, None, :], v1_s[tj][:, None, :], v2_s[tj][:, None, :]
                    ) * inv4pi  # (C, 13, 3)

                    df = obs[:, :, None, :] - src[:, None, :, :]  # (C, 13, 7, 3)
                    rn = np.linalg.norm(df, axis=-1)              # (C, 13, 7)
                    kr = k * rn
                    small = np.abs(kr) < 1.0e-3
                    rem_num = np.where(
                        small,
                        -0.5 * (kr ** 2) + (1j / 3.0) * (kr ** 3) + 0.125 * (kr ** 4),
                        1.0 - (1.0 + 1j * kr) * np.exp(-1j * kr),
                    )
                    rem_fac = np.where(
                        rn > 1.0e-14,
                        rem_num * (inv4pi / np.maximum(rn ** 3, 1.0e-40)),
                        0.0,
                    )
                    aj = areas_s[tj]
                    ig_sm = aj[:, None, None] * np.einsum("cpq,q,cpqd->cpd", rem_fac, _W7, df)
                    ig_tot = ig_st + ig_sm  # (C, 13, 3)

                    ai = areas_o[ti]
                    g0[ti, tj] = ai[:, None] * np.einsum("p,cpd->cd", _W13, ig_tot)
                    gx[ti, tj] = ai[:, None] * np.einsum("p,cpd->cd", _W13, np.cross(ig_tot, obs))

                parallel_for_ranges(int(ni_reg.size), chunk, _near_k_chunk, min_blocks=2)

    # Accumulate K_{mn} from (G0, Gx):
    #   ∬ (r - r_a) · (∇G × (r' - r_b)) = (r_b × r_a) · G0 + (r_b - r_a) · Gx
    tp_o = np.array([e.t_plus for e in edges_o], dtype=np.int64)
    tm_o = np.array([e.t_minus for e in edges_o], dtype=np.int64)
    op_o = np.array([e.opp_plus for e in edges_o], dtype=np.int64)
    om_o = np.array([e.opp_minus for e in edges_o], dtype=np.int64)
    el_o = np.array([e.length for e in edges_o], dtype=np.float64)
    hm_o = tm_o >= 0
    stm_o, som_o = np.where(hm_o, tm_o, 0), np.where(hm_o, om_o, 0)

    tp_s = np.array([e.t_plus for e in edges_s], dtype=np.int64)
    tm_s = np.array([e.t_minus for e in edges_s], dtype=np.int64)
    op_s = np.array([e.opp_plus for e in edges_s], dtype=np.int64)
    om_s = np.array([e.opp_minus for e in edges_s], dtype=np.int64)
    el_s = np.array([e.length for e in edges_s], dtype=np.float64)
    hm_s = tm_s >= 0
    stm_s, som_s = np.where(hm_s, tm_s, 0), np.where(hm_s, om_s, 0)

    a_terms = [
        t
        for t in (
            (tp_o, verts_o[op_o], areas_o[tp_o], +1.0, np.ones(mo)),
            (stm_o, verts_o[som_o], areas_o[stm_o], -1.0, hm_o.astype(np.float64)),
        )
        if np.any(t[4])
    ]
    b_terms = [
        t
        for t in (
            (tp_s, verts_s[op_s], areas_s[tp_s], +1.0, np.ones(ms)),
            (stm_s, verts_s[som_s], areas_s[stm_s], -1.0, hm_s.astype(np.float64)),
        )
        if np.any(t[4])
    ]

    g0x = np.ascontiguousarray(g0[:, :, 0])
    g0y = np.ascontiguousarray(g0[:, :, 1])
    g0z = np.ascontiguousarray(g0[:, :, 2])
    gxx = np.ascontiguousarray(gx[:, :, 0])
    gxy = np.ascontiguousarray(gx[:, :, 1])
    gxz = np.ascontiguousarray(gx[:, :, 2])

    w_cnt = resolved_cpu_workers()
    row_blk = max(32, min(192, (mo + 2 * w_cnt - 1) // (2 * w_cnt)))

    def _accum_k_rows(r0: int, r1: int) -> None:
        k_sl = k_mat[r0:r1, :]
        el_r = el_o[r0:r1]
        for t_a, r_a, a_a, s_a, m_a in a_terms:
            ta_sub = t_a[r0:r1]
            ra_sub = r_a[r0:r1]
            sc_a = 0.5 * (s_a * m_a[r0:r1] * el_r) / a_a[r0:r1]
            g0x_t, g0y_t, g0z_t = g0x[ta_sub], g0y[ta_sub], g0z[ta_sub]
            gxx_t, gxy_t, gxz_t = gxx[ta_sub], gxy[ta_sub], gxz[ta_sub]
            ra_dot_gx_t = (
                ra_sub[:, 0:1] * gxx_t + ra_sub[:, 1:2] * gxy_t + ra_sub[:, 2:3] * gxz_t
            )
            # (r_a × G0)_u for dot with r_b: (r_b × r_a) · G0 = r_b · (r_a × G0)
            ra_x_g0_0 = ra_sub[:, 1:2] * g0z_t - ra_sub[:, 2:3] * g0y_t
            ra_x_g0_1 = ra_sub[:, 2:3] * g0x_t - ra_sub[:, 0:1] * g0z_t
            ra_x_g0_2 = ra_sub[:, 0:1] * g0y_t - ra_sub[:, 1:2] * g0x_t
            for t_b, r_b, a_b, s_b, m_b in b_terms:
                sc_b = 0.5 * (s_b * m_b * el_s) / a_b
                term_cross = (
                    ra_x_g0_0[:, t_b] * r_b[None, :, 0]
                    + ra_x_g0_1[:, t_b] * r_b[None, :, 1]
                    + ra_x_g0_2[:, t_b] * r_b[None, :, 2]
                )
                term_gx = (
                    gxx_t[:, t_b] * r_b[None, :, 0]
                    + gxy_t[:, t_b] * r_b[None, :, 1]
                    + gxz_t[:, t_b] * r_b[None, :, 2]
                    - ra_dot_gx_t[:, t_b]
                )
                k_sl += (sc_a[:, None] * sc_b[None, :]) * (term_cross + term_gx)

    parallel_for_ranges(mo, row_blk, _accum_k_rows, min_blocks=2)
    return k_mat


def _tri_geom(
    verts: np.ndarray, tris: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=-1)
    cents = (v0 + v1 + v2) / 3.0
    diam = np.maximum(
        np.maximum(np.linalg.norm(v1 - v0, axis=-1), np.linalg.norm(v2 - v1, axis=-1)),
        np.linalg.norm(v0 - v2, axis=-1),
    )
    return v0, v1, v2, areas, cents, diam


def assemble_pmchwt_blocks(
    verts: np.ndarray,
    tris: np.ndarray,
    edges: list[RwgEdge],
    freq_hz: float,
    *,
    eps_r: float,
    tan_delta: float = 0.0,
    mu_r: float = 1.0,
    ground_mode: str = "free",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Assemble scaled PMCHWT blocks ``(Z_EJ, Z_EM, Z_HM, symmetry_diag)``.

    The full ``(2M, 2M)`` linear system for ``[I^J; I^{M̃}]`` (with ``M̃ = M/η₀``) is:

        Z_pmchwt = [[ Z_EJ,   Z_EM ],
                    [-Z_EM,   Z_HM ]]
    """
    m = len(edges)
    if m == 0:
        z0 = np.zeros((0, 0), dtype=np.complex128)
        return z0, z0, z0, {"sym_ej": 0.0, "sym_hm": 0.0, "sym_em": 0.0}

    omega = 2.0 * math.pi * float(freq_hz)
    eps1, mu1, k1, eta1 = complex_medium_params(freq_hz, 1.0, 0.0, 1.0)
    eps2, mu2, k2, eta2 = complex_medium_params(freq_hz, eps_r, tan_delta, mu_r)

    v0, v1, v2, areas, cents, diam = _tri_geom(verts, tris)

    # Region 1 (exterior) L1 and K1
    s0_1, sm_1, sn_1, dd_1 = _triangle_pair_l_moments_complex(
        v0, v1, v2, areas, cents, diam,
        v0, v1, v2, areas, cents, diam,
        k1,
    )
    k1_mat = _assemble_k_operator(
        edges, verts, tris, areas, cents, diam,
        edges, verts, tris, areas, cents, diam,
        k1,
        same_mesh=True,
    )

    # Region 2 (interior dielectric) L2 and K2
    if eps_r == 1.0 and tan_delta == 0.0 and mu_r == 1.0:
        s0_2, sm_2, sn_2, dd_2 = s0_1, sm_1, sn_1, dd_1
        k2_mat = k1_mat.copy()
    else:
        s0_2, sm_2, sn_2, dd_2 = _triangle_pair_l_moments_complex(
            v0, v1, v2, areas, cents, diam,
            v0, v1, v2, areas, cents, diam,
            k2,
        )
        k2_mat = _assemble_k_operator(
            edges, verts, tris, areas, cents, diam,
            edges, verts, tris, areas, cents, diam,
            k2,
            same_mesh=True,
        )

    # Z^{EJ} = <f_m, (η1 L1 + η2 L2) f_n>
    #   η_i L_i has c_v = j ω μ_i / 4, c_s = 1 / (j ω ε_i)
    z_ej = np.zeros((m, m), dtype=np.complex128)
    _accumulate_rwg_from_moments(
        z_ej, edges, verts, areas, s0_1, sm_1, sn_1, dd_1,
        1j * omega * mu1 / 4.0, 1.0 / (1j * omega * eps1),
    )
    _accumulate_rwg_from_moments(
        z_ej, edges, verts, areas, s0_2, sm_2, sn_2, dd_2,
        1j * omega * mu2 / 4.0, 1.0 / (1j * omega * eps2),
    )

    # Z^{HM} = η0^2 <f_m, (L1/η1 + L2/η2) f_n>
    #   (1/η_i) L_i has c_v = j ω ε_i / 4, c_s = 1 / (j ω μ_i)
    eta0_sq = ETA0 * ETA0
    z_hm = np.zeros((m, m), dtype=np.complex128)
    _accumulate_rwg_from_moments(
        z_hm, edges, verts, areas, s0_1, sm_1, sn_1, dd_1,
        eta0_sq * (1j * omega * eps1 / 4.0), eta0_sq / (1j * omega * mu1),
    )
    _accumulate_rwg_from_moments(
        z_hm, edges, verts, areas, s0_2, sm_2, sn_2, dd_2,
        eta0_sq * (1j * omega * eps2 / 4.0), eta0_sq / (1j * omega * mu2),
    )

    # Z^{EM} = η0 (K1 + K2)
    z_em = ETA0 * (k1_mat + k2_mat)

    # Optional infinite PEC ground plane at z = 0 (exterior Region 1 image ONLY!):
    # Mirror M = diag(1, 1, -1):
    # - J_img = -M J  => basis vector flip relative to r'-r'_opp is -I (negate c_v, c_s)
    # - M_img = +M M  => basis vector flip relative to r'-r'_opp is +I (keep +c_v, +c_s!)
    # Check magnetic charge image for M_img: div_s(M_img) = +div_s(M), so +c_s too!
    # Check K1_img for M_img (in Z_EM) and J_img (in Z_HJ = -Z_EM):
    # - In E_1(M_img): M_img has direction +(r'_img - r'_opp_img) (unflipped),
    #   so K1_img(M_img) uses src_current_flip = +[1, 1, 1] -> +η0 K1_img.
    # - In H_1(J_img): J_img has direction -(r'_img - r'_opp_img), so -K1_img(J_img) = +K1_img.
    # Check signs on Z_HJ with PEC image:
    # Exterior E-eq: +η1 L1(J_img) + K1(M_img) -> ΔZ_EJ = -η1 L1_img, ΔZ_EM = +η0 K1_img
    # Exterior H-eq: -K1(J_img) + (1/η1) L1(M_img) -> ΔZ_HJ = +η0 K1_img, ΔZ_HM = +η0^2/η1 L1_img
    # Because reflection reverses handedness (det(M) = -1), K1_img^T = -K1_img (skew-symmetric),
    # so ΔZ_HJ = +η0 K1_img = -η0 (K1_img)^T = -(ΔZ_EM)^T!
    # Reciprocity holds to machine precision; return Z_HJ = -Z_EM.T when ground_mode == "perfect"
    # (and for free space Z_EM is symmetric so -Z_EM.T == -Z_EM).
    if ground_mode == "perfect":
        img_flip = np.array([1.0, 1.0, -1.0], dtype=np.float64)
        verts_i = verts * img_flip[None, :]
        v0_i, v1_i, v2_i = v0 * img_flip[None, :], v1 * img_flip[None, :], v2 * img_flip[None, :]
        cents_i = cents * img_flip[None, :]
        s0_i, sm_i, sn_i, dd_i = _triangle_pair_l_moments_complex(
            v0, v1, v2, areas, cents, diam,
            v0_i, v1_i, v2_i, areas, cents_i, diam,
            k1,
        )
        # J_img = -(r'_img - r'_opp_img) => negate c_v, c_s
        _accumulate_rwg_from_moments(
            z_ej, edges, verts, areas, s0_i, sm_i, sn_i, dd_i,
            -(1j * omega * mu1 / 4.0), -(1.0 / (1j * omega * eps1)),
            src_verts=verts_i,
        )
        # M_img = +(r'_img - r'_opp_img) => positive c_v, c_s!
        _accumulate_rwg_from_moments(
            z_hm, edges, verts, areas, s0_i, sm_i, sn_i, dd_i,
            +(eta0_sq * 1j * omega * eps1 / 4.0), +(eta0_sq / (1j * omega * mu1)),
            src_verts=verts_i,
        )
        k1_img = _assemble_k_operator(
            edges, verts, tris, areas, cents, diam,
            edges, verts_i, tris, areas, cents_i, diam,
            k1,
            same_mesh=False,
        )
        z_em = z_em + ETA0 * k1_img

    if not (
        np.isfinite(z_ej.view(np.float64)).all()
        and np.isfinite(z_hm.view(np.float64)).all()
        and np.isfinite(z_em.view(np.float64)).all()
    ):
        raise ModelGuardError("PMCHWT impedance blocks contain non-finite entries")

    def _rel_sym(a: np.ndarray) -> float:
        mx = float(np.max(np.abs(a)))
        return float(np.max(np.abs(a - a.T))) / mx if mx > 0.0 else 0.0

    sym_ej = _rel_sym(z_ej)
    sym_hm = _rel_sym(z_hm)
    sym_em = _rel_sym(z_em) if ground_mode != "perfect" else 0.0

    z_ej = 0.5 * (z_ej + z_ej.T)
    z_hm = 0.5 * (z_hm + z_hm.T)
    if ground_mode != "perfect":
        z_em = 0.5 * (z_em + z_em.T)

    return z_ej, z_em, z_hm, {"sym_ej": sym_ej, "sym_hm": sym_hm, "sym_em": sym_em}


def assemble_pmchwt_pec_coupled(
    verts_d: np.ndarray,
    tris_d: np.ndarray,
    edges_d: list[RwgEdge],
    verts_p: np.ndarray,
    tris_p: np.ndarray,
    edges_p: list[RwgEdge],
    freq_hz: float,
    *,
    eps_r: float,
    tan_delta: float = 0.0,
    mu_r: float = 1.0,
    ground_mode: str = "free",
) -> tuple[np.ndarray, dict[str, float]]:
    """Assemble coupled ``(M_p + 2*M_d)`` PEC + Homogeneous Dielectric PMCHWT matrix.

    Unknown ordering: ``[I_PEC (M_p); I_J_d (M_d); I_M̃_d (M_d)]``.
    Equation blocks:
    1. PEC EFIE on ``S_p``: ``η1 L1(J_p) + η1 L1(J_d) + η0 K1(M̃_d) = V_gap``
    2. Dielectric PMCHWT E-eq: ``η1 L1(J_p) + Z_EJ(J_d) + Z_EM(M̃_d) = 0``
    3. Dielectric PMCHWT H-eq: ``-η0 K1(J_p) - (Z_EM)^T(J_d) + Z_HM(M̃_d) = 0``
    """
    mp = len(edges_p)
    md = len(edges_d)
    omega = 2.0 * math.pi * float(freq_hz)
    eps1, mu1, k1, _ = complex_medium_params(freq_hz, 1.0, 0.0, 1.0)
    cv1 = 1j * omega * mu1 / 4.0
    cs1 = 1.0 / (1j * omega * eps1)

    z_ej, z_em, z_hm, sym_diag = assemble_pmchwt_blocks(
        verts_d, tris_d, edges_d, freq_hz,
        eps_r=eps_r, tan_delta=tan_delta, mu_r=mu_r, ground_mode=ground_mode,
    )
    if mp == 0:
        z_full = np.block([[z_ej, z_em], [-z_em.T, z_hm]])
        return z_full, sym_diag

    v0_p, v1_p, v2_p, areas_p, cents_p, diam_p = _tri_geom(verts_p, tris_p)
    v0_d, v1_d, v2_d, areas_d, cents_d, diam_d = _tri_geom(verts_d, tris_d)

    # 1. PEC-PEC block Z_pp
    s0_pp, sm_pp, sn_pp, dd_pp = _triangle_pair_l_moments_complex(
        v0_p, v1_p, v2_p, areas_p, cents_p, diam_p,
        v0_p, v1_p, v2_p, areas_p, cents_p, diam_p,
        k1,
    )
    z_pp = np.zeros((mp, mp), dtype=np.complex128)
    _accumulate_rwg_from_moments(
        z_pp, edges_p, verts_p, areas_p, s0_pp, sm_pp, sn_pp, dd_pp, cv1, cs1
    )

    # 2. PEC-Dielectric coupling blocks: Z_pd = η1 L1(p, d), K_pd = η0 K1(p, d)
    s0_pd, sm_pd, sn_pd, dd_pd = _triangle_pair_l_moments_complex(
        v0_p, v1_p, v2_p, areas_p, cents_p, diam_p,
        v0_d, v1_d, v2_d, areas_d, cents_d, diam_d,
        k1,
    )
    z_pd = np.zeros((mp, md), dtype=np.complex128)
    _accumulate_l_rect(
        z_pd, edges_p, verts_p, areas_p, edges_d, verts_d, areas_d,
        s0_pd, sm_pd, sn_pd, dd_pd, cv1, cs1,
    )
    k_pd = ETA0 * _assemble_k_operator(
        edges_p, verts_p, tris_p, areas_p, cents_p, diam_p,
        edges_d, verts_d, tris_d, areas_d, cents_d, diam_d,
        k1,
        same_mesh=False,
    )
    k_dp = k_pd.T.copy()  # Exact reciprocity in free space: K1(d, p) = K1(p, d)^T

    if ground_mode == "perfect":
        img_flip = np.array([1.0, 1.0, -1.0], dtype=np.float64)
        vp_i = verts_p * img_flip[None, :]
        vd_i = verts_d * img_flip[None, :]
        v0p_i = v0_p * img_flip
        v1p_i = v1_p * img_flip
        v2p_i = v2_p * img_flip
        cp_i = cents_p * img_flip
        v0d_i = v0_d * img_flip
        v1d_i = v1_d * img_flip
        v2d_i = v2_d * img_flip
        cd_i = cents_d * img_flip

        s0_ppi, sm_ppi, sn_ppi, dd_ppi = _triangle_pair_l_moments_complex(
            v0_p, v1_p, v2_p, areas_p, cents_p, diam_p,
            v0p_i, v1p_i, v2p_i, areas_p, cp_i, diam_p,
            k1,
        )
        _accumulate_rwg_from_moments(
            z_pp, edges_p, verts_p, areas_p, s0_ppi, sm_ppi, sn_ppi, dd_ppi,
            -cv1, -cs1, src_verts=vp_i,
        )
        s0_pdi, sm_pdi, sn_pdi, dd_pdi = _triangle_pair_l_moments_complex(
            v0_p, v1_p, v2_p, areas_p, cents_p, diam_p,
            v0d_i, v1d_i, v2d_i, areas_d, cd_i, diam_d,
            k1,
        )
        _accumulate_l_rect(
            z_pd, edges_p, verts_p, areas_p, edges_d, vd_i, areas_d,
            s0_pdi, sm_pdi, sn_pdi, dd_pdi, -cv1, -cs1,
        )
        # M_d image has + sign => +η0 K1(p, d_img)
        k_pd_img = ETA0 * _assemble_k_operator(
            edges_p, verts_p, tris_p, areas_p, cents_p, diam_p,
            edges_d, vd_i, tris_d, areas_d, cd_i, diam_d,
            k1,
            same_mesh=False,
        )
        k_pd = k_pd + k_pd_img
        # In H-eq on dielectric: -η0 K1(J_p) - η0 K1(J_p_img) = -η0 K1(d, p) + η0 K1(d, p_img)
        # Since det(M) = -1, K1(d, p_img) = -K1(p, d_img)^T => -(K_pd_free + K_pd_img)^T = -K_pd.T!
        k_dp = k_pd.T.copy()

    z_pp = 0.5 * (z_pp + z_pp.T)
    z_full = np.block(
        [
            [z_pp, z_pd, k_pd],
            [z_pd.T, z_ej, z_em],
            [-k_dp, -z_em.T, z_hm],
        ]
    )
    return z_full, sym_diag


# ---------------------------------------------------------------------------
# 5. Plane-Wave Excitation, Stratton–Chu Far-Field & Optical Theorem
# ---------------------------------------------------------------------------


def assemble_plane_wave_rhs(
    verts: np.ndarray,
    tris: np.ndarray,
    edges: list[RwgEdge],
    freq_hz: float,
    *,
    k_hat: np.ndarray | None = None,
    e_pol: np.ndarray | None = None,
    e0: complex = 1.0 + 0.0j,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble ``(V^E, V^H)`` tested with RWG basis via 7-point Dunavant quadrature.

    ``E_inc(r) = E_0 e_pol exp(-j k_0 k_hat · r)``
    ``H_inc(r) = (1/η_0) (k_hat × E_inc(r))``
    ``V^E_m = ∫ f_m · E_inc dS``, ``V^H_m = η_0 ∫ f_m · H_inc dS``.
    """
    m = len(edges)
    ve = np.zeros(m, dtype=np.complex128)
    vh = np.zeros(m, dtype=np.complex128)
    if m == 0:
        return ve, vh

    k0 = 2.0 * math.pi * float(freq_hz) / C0
    kh = (
        np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if k_hat is None
        else np.asarray(k_hat, dtype=np.float64)
    )
    kh = kh / np.linalg.norm(kh)
    ep = (
        np.array([1.0, 0.0, 0.0], dtype=np.complex128)
        if e_pol is None
        else np.asarray(e_pol, dtype=np.complex128)
    )
    hp = np.cross(kh, ep)  # η0 * H_pol

    v0, v1, v2, areas, _, _ = _tri_geom(verts, tris)
    qpts = (
        _BARY7[None, :, 0:1] * v0[:, None, :]
        + _BARY7[None, :, 1:2] * v1[:, None, :]
        + _BARY7[None, :, 2:3] * v2[:, None, :]
    )  # (T, 7, 3)
    phase = complex(e0) * np.exp(-1j * k0 * np.einsum("tqd,d->tq", qpts, kh))  # (T, 7)

    # Precompute weighted integral of phase and phase * r per triangle
    w_ph = _W7[None, :] * phase  # (T, 7)
    int_ph = np.sum(w_ph, axis=1)  # (T,)  (missing area factor which cancels 1/2A!)
    int_r_ph = np.einsum("tq,tqd->td", w_ph, qpts)  # (T, 3)

    for idx, e in enumerate(edges):
        tp = e.t_plus
        # ∫_{T+} (l_m/2A+) (r - r_opp+) e^{-jk r.khat} dS = (l_m/2) (int_r_ph - r_opp+ int_ph)
        vec_p = int_r_ph[tp] - verts[e.opp_plus] * int_ph[tp]
        tot = vec_p
        if e.t_minus >= 0:
            tm = e.t_minus
            vec_m = int_r_ph[tm] - verts[e.opp_minus] * int_ph[tm]
            tot = tot - vec_m
        tot *= 0.5 * e.length
        ve[idx] = np.dot(tot, ep)
        vh[idx] = np.dot(tot, hp)

    return ve, vh


_BARY3 = np.array(
    [
        [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
        [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
        [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
    ],
    dtype=np.float64,
)
_W3 = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)


def _rwg_surface_quad_moments(
    verts: np.ndarray,
    tris: np.ndarray,
    edges: list[RwgEdge],
    i_edge: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return 3-point Dunavant ``(pts, j_times_w_area)`` of shapes ``(3*T, 3)``."""
    v0, v1, v2, areas, _, _ = _tri_geom(verts, tris)
    qpts = (
        _BARY3[None, :, 0:1] * v0[:, None, :]
        + _BARY3[None, :, 1:2] * v1[:, None, :]
        + _BARY3[None, :, 2:3] * v2[:, None, :]
    )  # (T, 3, 3)
    ja = np.zeros_like(qpts, dtype=np.complex128)
    for idx, e in enumerate(edges):
        cur = complex(i_edge[idx])
        if cur == 0.0:
            continue
        # w_q * A * (l_n / 2A) * (r_q - r_opp) = (w_q * l_n / 2) * (r_q - r_opp)
        ja[e.t_plus] += (
            cur * (0.5 * e.length) * _W3[:, None] * (qpts[e.t_plus] - verts[e.opp_plus][None, :])
        )
        if e.t_minus >= 0:
            ja[e.t_minus] -= (
                cur
                * (0.5 * e.length)
                * _W3[:, None]
                * (qpts[e.t_minus] - verts[e.opp_minus][None, :])
            )
    return qpts.reshape(-1, 3), ja.reshape(-1, 3)


def pmchwt_far_field(
    verts_d: np.ndarray,
    tris_d: np.ndarray,
    edges_d: list[RwgEdge],
    i_j: np.ndarray,
    i_m_scaled: np.ndarray,
    freq_hz: float,
    zenith_deg: np.ndarray,
    azimuth_deg: np.ndarray,
    *,
    verts_p: np.ndarray | None = None,
    tris_p: np.ndarray | None = None,
    edges_p: list[RwgEdge] | None = None,
    i_pec: np.ndarray | None = None,
    ground_mode: str = "free",
) -> tuple[np.ndarray, np.ndarray]:
    """Stratton–Chu far-field ``(E_theta_inf, E_phi_inf)`` [V] from ``(J_s, M_s)``.

    Uses 3-point degree-2 Dunavant quadrature on every triangle and exact
    convention ``E(r) ~ (e^{-jk₀r} / r) E_inf(r̂)``:
        ``E_inf(r̂) = -(j k₀ / 4π) [ η₀ N_tan(r̂) + L(r̂) × r̂ ]``
    where ``M_s = η₀ M̃_s`` (``i_m_scaled`` holds ``I^{M̃}``).
    Supports optional coupled PEC currents and infinite ``z = 0`` PEC image ground.
    """
    th = np.deg2rad(np.asarray(zenith_deg, dtype=np.float64))
    ph = np.deg2rad(np.asarray(azimuth_deg, dtype=np.float64))
    st, ct = np.sin(th), np.cos(th)
    sp, cp = np.sin(ph), np.cos(ph)
    rhats = np.stack([st * cp, st * sp, ct], axis=-1)
    th_hats = np.stack([ct * cp, ct * sp, -st], axis=-1)
    ph_hats = np.stack([-sp, cp, np.zeros_like(sp)], axis=-1)

    k0 = 2.0 * math.pi * float(freq_hz) / C0
    pts_d, ja_d = _rwg_surface_quad_moments(verts_d, tris_d, edges_d, i_j)
    _, ma_d = _rwg_surface_quad_moments(verts_d, tris_d, edges_d, i_m_scaled * ETA0)

    phase_d = np.exp(1j * k0 * (rhats @ pts_d.T))  # (N_dir, 3*T_d)
    n_vec = phase_d @ ja_d  # (N_dir, 3)
    l_vec = phase_d @ ma_d  # (N_dir, 3)

    pts_p: np.ndarray | None = None
    ja_p: np.ndarray | None = None
    if verts_p is not None and tris_p is not None and edges_p and i_pec is not None:
        pts_p, ja_p = _rwg_surface_quad_moments(verts_p, tris_p, edges_p, i_pec)
        phase_p = np.exp(1j * k0 * (rhats @ pts_p.T))
        n_vec = n_vec + (phase_p @ ja_p)

    if ground_mode == "perfect":
        # Image across z = 0: r_img = (x, y, -z), J_img = (-Jx, -Jy, +Jz), M_img = (+Mx, +My, -Mz)
        img_pos = np.array([1.0, 1.0, -1.0], dtype=np.float64)
        j_flip = np.array([-1.0, -1.0, 1.0], dtype=np.float64)
        m_flip = np.array([1.0, 1.0, -1.0], dtype=np.float64)

        phase_di = np.exp(1j * k0 * (rhats @ (pts_d * img_pos[None, :]).T))
        n_vec = n_vec + (phase_di @ (ja_d * j_flip[None, :]))
        l_vec = l_vec + (phase_di @ (ma_d * m_flip[None, :]))

        if pts_p is not None and ja_p is not None:
            phase_pi = np.exp(1j * k0 * (rhats @ (pts_p * img_pos[None, :]).T))
            n_vec = n_vec + (phase_pi @ (ja_p * j_flip[None, :]))

    # E_theta = -(j k0 / 4π) (η0 N_theta + L_phi)
    # E_phi   = -(j k0 / 4π) (η0 N_phi   - L_theta)
    n_th = np.einsum("nd,nd->n", n_vec, th_hats)
    n_ph = np.einsum("nd,nd->n", n_vec, ph_hats)
    l_th = np.einsum("nd,nd->n", l_vec, th_hats)
    l_ph = np.einsum("nd,nd->n", l_vec, ph_hats)

    pref = -1j * k0 / (4.0 * math.pi)
    e_th = pref * (ETA0 * n_th + l_ph)
    e_ph = pref * (ETA0 * n_ph - l_th)

    if ground_mode == "perfect":
        below = ct < -1.0e-12
        e_th = np.where(below, 0.0 + 0.0j, e_th)
        e_ph = np.where(below, 0.0 + 0.0j, e_ph)

    return e_th, e_ph


def pmchwt_absorbed_power(
    verts: np.ndarray,
    tris: np.ndarray,
    edges: list[RwgEdge],
    i_j: np.ndarray,
    i_m_scaled: np.ndarray,
) -> float:
    """Inward Poynting power absorbed inside the dielectric body [W].

    ``P_abs = 0.5 · Re ∫_S (M_s × J_s^*) · n̂ dS`` (exact via 7-pt Dunavant).
    """
    v0, v1, v2, areas, _, _ = _tri_geom(verts, tris)
    cross = np.cross(v1 - v0, v2 - v0)
    normals = cross / np.maximum(np.linalg.norm(cross, axis=-1, keepdims=True), 1e-30)

    qpts = (
        _BARY7[None, :, 0:1] * v0[:, None, :]
        + _BARY7[None, :, 1:2] * v1[:, None, :]
        + _BARY7[None, :, 2:3] * v2[:, None, :]
    )  # (T, 7, 3)
    j_q = np.zeros_like(qpts, dtype=np.complex128)
    m_q = np.zeros_like(qpts, dtype=np.complex128)
    for idx, e in enumerate(edges):
        cj = complex(i_j[idx])
        cm = complex(i_m_scaled[idx]) * ETA0
        tp = e.t_plus
        fp = (e.length / (2.0 * areas[tp])) * (qpts[tp] - verts[e.opp_plus][None, :])
        j_q[tp] += cj * fp
        m_q[tp] += cm * fp
        if e.t_minus >= 0:
            tm = e.t_minus
            fm = -(e.length / (2.0 * areas[tm])) * (qpts[tm] - verts[e.opp_minus][None, :])
            j_q[tm] += cj * fm
            m_q[tm] += cm * fm

    # (M × J^*) · n̂
    mxj = np.cross(m_q, np.conj(j_q))  # (T, 7, 3)
    flux_q = np.einsum("tqd,td->tq", mxj, normals)  # (T, 7)
    p_abs = 0.5 * float(np.real(np.sum(areas[:, None] * _W7[None, :] * flux_q)))
    return p_abs


@dataclass(frozen=True)
class PmchwtScatteringResult:
    """Full PMCHWT plane-wave scattering result with energy-conservation metrics."""

    freq_hz: float
    eps_r: float
    tan_delta: float
    mu_r: float
    n_triangles: int
    n_edges: int
    n_unknowns: int
    solve_residual_rel: float
    monostatic_rcs_m2: float
    monostatic_rcs_dbsm: float
    forward_rcs_m2: float
    forward_rcs_dbsm: float
    scattering_cs_m2: float
    extinction_cs_m2: float
    absorption_cs_m2: float
    optical_theorem_rel_err: float
    theta_deg: np.ndarray
    rcs_e_plane_m2: np.ndarray
    rcs_h_plane_m2: np.ndarray
    i_j: np.ndarray
    i_m_scaled: np.ndarray
    symmetry_diag: dict[str, float] = field(default_factory=dict)


def solve_pmchwt_scattering(
    verts: np.ndarray,
    tris: np.ndarray,
    freq_hz: float,
    *,
    eps_r: float,
    tan_delta: float = 0.0,
    mu_r: float = 1.0,
    k_hat: np.ndarray | None = None,
    e_pol: np.ndarray | None = None,
    theta_deg: np.ndarray | None = None,
) -> PmchwtScatteringResult:
    """Solve 3D homogeneous dielectric plane-wave scattering via PMCHWT RWG MoM."""
    tris_out = ensure_outward_normals(verts, tris)
    edges = build_rwg_basis(verts, tris_out)
    m = len(edges)
    if m == 0:
        raise ModelGuardError("PMCHWT mesh has 0 interior RWG edges")

    z_ej, z_em, z_hm, sym_diag = assemble_pmchwt_blocks(
        verts, tris_out, edges, freq_hz,
        eps_r=eps_r, tan_delta=tan_delta, mu_r=mu_r, ground_mode="free",
    )
    z_full = np.block([[z_ej, z_em], [-z_em.T, z_hm]])
    ve, vh = assemble_plane_wave_rhs(
        verts, tris_out, edges, freq_hz, k_hat=k_hat, e_pol=e_pol, e0=1.0 + 0.0j
    )
    rhs = np.concatenate([ve, vh])

    try:
        sol_vec = np.linalg.solve(z_full, rhs)
    except np.linalg.LinAlgError as exc:
        raise ModelGuardError(f"PMCHWT matrix singular or ill-conditioned: {exc}") from exc

    rhs_norm = float(np.max(np.abs(rhs)))
    res = float(np.max(np.abs(z_full @ sol_vec - rhs))) / rhs_norm if rhs_norm > 0.0 else 0.0
    i_j = sol_vec[:m]
    i_m_scaled = sol_vec[m:]

    th_arr = (
        np.linspace(0.0, 180.0, 181)
        if theta_deg is None
        else np.asarray(theta_deg, dtype=np.float64)
    )
    # E-plane (φ = 0°) and H-plane (φ = 90°)
    eth_e, eph_e = pmchwt_far_field(
        verts, tris_out, edges, i_j, i_m_scaled, freq_hz,
        th_arr, np.zeros_like(th_arr),
    )
    eth_h, eph_h = pmchwt_far_field(
        verts, tris_out, edges, i_j, i_m_scaled, freq_hz,
        th_arr, np.full_like(th_arr, 90.0),
    )
    rcs_e = 4.0 * math.pi * (np.abs(eth_e) ** 2 + np.abs(eph_e) ** 2)
    rcs_h = 4.0 * math.pi * (np.abs(eth_h) ** 2 + np.abs(eph_h) ** 2)

    # Exact monostatic (-z: θ=180°, φ=0°) and forward (+z: θ=0°, φ=0°)
    eth_mf, eph_mf = pmchwt_far_field(
        verts, tris_out, edges, i_j, i_m_scaled, freq_hz,
        np.array([0.0, 180.0]), np.array([0.0, 0.0]),
    )
    # At θ=0°, φ=0°: θ̂ = x̂ = e_pol, φ̂ = ŷ
    e_fwd_copol = complex(eth_mf[0])
    rcs_fwd = float(4.0 * math.pi * (abs(eth_mf[0]) ** 2 + abs(eph_mf[0]) ** 2))
    rcs_mono = float(4.0 * math.pi * (abs(eth_mf[1]) ** 2 + abs(eph_mf[1]) ** 2))

    # Optical theorem: σ_ext = -(4π / k₀) Im(e_pol^* · E_inf(k_hat))
    k0 = 2.0 * math.pi * float(freq_hz) / C0
    sigma_ext = float(-(4.0 * math.pi / k0) * e_fwd_copol.imag)

    # Total scattering cross section via Gauss–Legendre spherical quadrature (24 × 36)
    gl_mu, gl_w = np.polynomial.legendre.leggauss(24)
    th_q = np.rad2deg(np.arccos(gl_mu))
    n_ph = 36
    ph_q = np.linspace(0.0, 360.0, n_ph, endpoint=False)
    th_grid, ph_grid = np.meshgrid(th_q, ph_q, indexing="ij")
    eth_s, eph_s = pmchwt_far_field(
        verts, tris_out, edges, i_j, i_m_scaled, freq_hz,
        th_grid.ravel(), ph_grid.ravel(),
    )
    e_sq = (np.abs(eth_s) ** 2 + np.abs(eph_s) ** 2).reshape(len(th_q), n_ph)
    dphi = 2.0 * math.pi / n_ph
    sigma_sca = float(np.sum(gl_w[:, None] * e_sq) * dphi)

    # Absorbed cross section: P_abs / S_inc where S_inc = |E0|^2 / (2 η0)
    p_abs = pmchwt_absorbed_power(verts, tris_out, edges, i_j, i_m_scaled)
    sigma_abs = max(0.0, float(p_abs * 2.0 * ETA0))
    opt_err = (
        abs(sigma_ext - (sigma_sca + sigma_abs)) / max(abs(sigma_ext), 1e-18)
        if abs(sigma_ext) > 1e-12
        else abs(sigma_ext - (sigma_sca + sigma_abs))
    )

    return PmchwtScatteringResult(
        freq_hz=float(freq_hz),
        eps_r=float(eps_r),
        tan_delta=float(tan_delta),
        mu_r=float(mu_r),
        n_triangles=int(len(tris_out)),
        n_edges=m,
        n_unknowns=2 * m,
        solve_residual_rel=res,
        monostatic_rcs_m2=rcs_mono,
        monostatic_rcs_dbsm=10.0 * math.log10(max(rcs_mono, 1e-30)),
        forward_rcs_m2=rcs_fwd,
        forward_rcs_dbsm=10.0 * math.log10(max(rcs_fwd, 1e-30)),
        scattering_cs_m2=sigma_sca,
        extinction_cs_m2=sigma_ext,
        absorption_cs_m2=sigma_abs,
        optical_theorem_rel_err=opt_err,
        theta_deg=th_arr,
        rcs_e_plane_m2=rcs_e,
        rcs_h_plane_m2=rcs_h,
        i_j=i_j,
        i_m_scaled=i_m_scaled,
        symmetry_diag=sym_diag,
    )
