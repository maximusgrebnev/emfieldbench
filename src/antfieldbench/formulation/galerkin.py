"""High-accuracy thin-wire Galerkin EFIE formulation — ``AFB-EFIE-GALERKIN-2.0``.

Continuous piecewise-linear (rooftop / triangular) basis and Galerkin testing
over the discretized wire-segment graph, eliminating the ``O(1/N)`` open-end
electrical elongation inherent to flat pulse bases (``AFB-EFIE-PULSE-1.0``).

Key mathematical properties:

- **Zero open-end current by construction:** free wire tips carry no basis
  function (``I = 0`` identically at every open wire end), removing the
  ~``+1``-segment open-end elongation so coarse meshes (``seg = 19..41``)
  converge at ``O(1/N^2)`` to NEC-2-class accuracy.
- **Exact KCL at arbitrary junctions:** at every spatial node with degree
  ``d >= 2`` (collinear interior nodes, bends, T-junctions, 4-way crossings,
  abrupt segment-length jumps), ``d - 1`` independent rooftop basis functions
  enforce Kirchhoff current continuity identically without ill-conditioned
  constraint elimination.
- **Grounded PEC/real monopoles:** open tips on ``z = 0`` (within ``1e-9 m``)
  under ``perfect`` or ``real`` ground receive a half-rooftop basis function
  whose mirror image completes the symmetric rooftop across ``z = 0``.
- **Exact analytic near-singularity extraction:** segment-pair integrals split
  ``G(R) = 1/(4 pi R) + (exp(-jkR) - 1)/(4 pi R)``. For all self and near
  pairs (``D_mid < 4.5 max(L_m, L_n)``), the singular inner ``1/R`` integrals
  ``I_0`` and ``I_1`` are evaluated in closed form (``arcsinh``) with symmetric
  pair radius ``a_pair = sqrt(a_m a_n)``, paired with 8-point Gauss–Legendre
  integration for the outer axis and the smooth retarded kernel. Far pairs use
  fast vectorized 2x2 Gauss–Legendre quadrature.
- **Exact power conservation & reciprocity:** finite-gap segment excitation
  ``V_p = V * (1/L_f) int_{s_f} f_p(s) ds`` pairs with segment-average current
  ``I_avg = (1/L_f) int_{s_f} I(s) ds`` so ``Z_in = V / I_avg`` closes
  ``2 P_rad = Re(Z_in) |I_avg|^2`` and lumped loads ``Z_load * w w^T`` shift
  a loaded feed segment by ``+Z_load`` exactly.
- **Ground modes:** supports ``free``, ``perfect`` (PEC image with separate
  geometric segment axis ``(his_i - los_i)/L`` and image-current direction
  ``[-tx, -ty, +tz]``), ``real`` (`pec` impedance), and ``real`` (`sommerfeld`
  via :func:`~antfieldbench.formulation.sommerfeld.assemble_sommerfeld_remainder_galerkin`).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from ..constants import EPS0, MU0
from ..core.parallel import parallel_for_ranges, resolved_cpu_workers
from ..discretization.segment import DiscretizedModel
from .conductor import wire_internal_impedance_per_m
from .ground import ground_medium, phi_mode_coeffs
from .sommerfeld import assemble_sommerfeld_remainder_galerkin

#: Formulation identifier recorded in every Galerkin Solution's provenance.
FORMULATION_GALERKIN_ID = "AFB-EFIE-GALERKIN-2.0"

#: Spatial endpoint clustering tolerance [m] (matches operators/junction.py).
NODE_TOL_M = 1.0e-9

#: Near-field extraction threshold in units of ``max(L_m, L_n)``.
_NEAR_FACTOR = 4.5

#: Image coordinate flip (x, y, z) -> (x, y, -z) and physical image current flip.
_IMAGE_FLIP = np.array([1.0, 1.0, -1.0], dtype=np.float64)
_IMAGE_TANGENT_FLIP = np.array([-1.0, -1.0, 1.0], dtype=np.float64)


def _gauss_legendre_01(order: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(order)
    return 0.5 * (x + 1.0), 0.5 * w


_XI_FAR, _W_FAR = _gauss_legendre_01(2)
_XI_NEAR, _W_NEAR = _gauss_legendre_01(8)

# Precomputed quadrature rules for first-principles flat circular wire end caps:
# - 16-pt sinh-substituted axial rule z = a * sinh(u) (exact for all L/a in [1, 1e6])
# - 48-pt unit-disk rule (4 radial Gauss-Legendre rings x 12 azimuths)
_CAP_U01, _CAP_W01 = _gauss_legendre_01(16)
_CAP_RG, _CAP_WG = _gauss_legendre_01(4)
_CAP_UR = np.sqrt(_CAP_RG)
_CAP_ANG = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
_CAP_DU = np.outer(_CAP_UR, np.cos(_CAP_ANG)).ravel()
_CAP_DV = np.outer(_CAP_UR, np.sin(_CAP_ANG)).ravel()
_CAP_DW = np.repeat(_CAP_WG / 12.0, 12)


def _exact_self_cap_wall(
    a: float,
    seg_len: float,
    k: float,
    end_side: int,
    *,
    pws: bool = False,
) -> tuple[complex, complex]:
    """Exact scalar integral between a flat circular end cap and its own wire segment.

    Evaluates ``int_0^L [avg_disk G(r_wall(z) - r_disk)] * (dphi/ds) dz`` using
    the smooth hyperbolic substitution ``z = a * sinh(u)``, resolving the sharp
    ``1/z`` rim peak uniformly from thick UHF rods (``L/a ~ 8``) to thin HF
    wires (``L/a > 1000``).
    """
    umax = math.asinh(seg_len / a)
    u = umax * _CAP_U01
    z = a * np.sinh(u)
    dz_w = a * np.cosh(u) * umax * _CAP_W01
    rho2 = (a * a) * ((1.0 - _CAP_DU) ** 2 + _CAP_DV ** 2)
    dist = np.maximum(np.sqrt(z[:, None] ** 2 + rho2[None, :]), 1.0e-15)
    g_z = np.einsum("qp,p->q", np.exp(-1j * k * dist) / dist, _CAP_DW)

    kl = k * seg_len
    if pws and abs(kl) >= 1.0e-3:
        xi = (z / seg_len) if end_side == 0 else (1.0 - z / seg_len)
        s_kl = math.sin(kl)
        dpm_ds = -k * np.cos(kl * (1.0 - xi)) / s_kl
        dpp_ds = +k * np.cos(kl * xi) / s_kl
    else:
        inv_l = 1.0 / seg_len
        dpm_ds = np.full_like(z, -inv_l)
        dpp_ds = np.full_like(z, +inv_l)
    return (
        complex(np.sum(g_z * dpm_ds * dz_w)),
        complex(np.sum(g_z * dpp_ds * dz_w)),
    )


def add_wire_end_caps(
    model: DiscretizedModel,
    z2: np.ndarray,
    basis_b: np.ndarray,
    *,
    dpm_q: np.ndarray | None = None,
    dpp_q: np.ndarray | None = None,
    avg_w: np.ndarray | None = None,
    pws: bool = False,
    image_scale: complex | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extend a wire Galerkin basis with first-principles flat metallic end caps.

    For every ungrounded free wire tip (any half-segment row not covered by
    ``basis_b``), adds one charge-conserving half-basis mode whose axial wall
    current terminates on a flat circular end cap of radius ``a`` with uniform
    cap charge density (exact electrostatic self-energy ``16 / (3 pi a) - j k``
    and exact ``sinh``-substituted disk-to-cylinder scalar coupling).

    Vector-potential coupling between radial end-cap currents and axial wire
    currents vanishes identically by azimuthal symmetry.
    """
    n = model.n_segments
    m_orig = basis_b.shape[1]
    w_avg = np.full(n, 0.5, dtype=np.float64) if avg_w is None else avg_w
    if m_orig == 0:
        seg_avg_a = w_avg[:, None] * (basis_b[0::2, :] + basis_b[1::2, :])
        return basis_b.T @ z2 @ basis_b, basis_b, seg_avg_a

    row_nz = np.any(np.abs(basis_b) > 0.0, axis=1)
    free_rows = np.where(~row_nz)[0]
    n_caps = int(free_rows.size)
    if n_caps == 0:
        seg_avg_a = w_avg[:, None] * (basis_b[0::2, :] + basis_b[1::2, :])
        return basis_b.T @ z2 @ basis_b, basis_b, seg_avg_a

    b_ext = np.zeros((2 * n, m_orig + n_caps), dtype=np.float64)
    b_ext[:, :m_orig] = basis_b
    b_ext[free_rows, m_orig + np.arange(n_caps)] = 1.0
    z_dof = b_ext.T @ z2 @ b_ext

    los, his = model.los, model.his
    radii, lengths = model.radii, model.lengths
    k, omega = model.k, model.omega

    cap_segs = free_rows // 2
    cap_sides = free_rows % 2  # 0 = lo end (+1 cap div), 1 = hi end (-1 cap div)
    cap_rc = np.where(cap_sides[:, None] == 0, los[cap_segs], his[cap_segs])
    cap_a = radii[cap_segs]
    cap_qs = np.where(cap_sides == 0, 1.0, -1.0)

    pts_seg = los[:, None, :] + _XI_NEAR[None, :, None] * (his - los)[:, None, :]
    if dpm_q is None or dpp_q is None:
        dpm_w = np.broadcast_to(-_W_NEAR[None, :], (n, _W_NEAR.size))
        dpp_w = np.broadcast_to(+_W_NEAR[None, :], (n, _W_NEAR.size))
    else:
        dpm_w = dpm_q * _W_NEAR[None, :]
        dpp_w = dpp_q * _W_NEAR[None, :]

    c_sca = 1.0 / (1j * omega * 4.0 * math.pi * EPS0)

    def _cap_blocks(
        rc_src: np.ndarray,
        qs_src: np.ndarray,
        scale_c: complex,
        *,
        is_image: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        z_cs = np.zeros((n_caps, 2 * n), dtype=np.complex128)
        diff_c = pts_seg[None, :, :, :] - rc_src[:, None, None, :]
        dist_c = np.sqrt(np.sum(diff_c * diff_c, axis=-1) + radii[None, :, None] ** 2)
        g_c = np.exp(-1j * k * dist_c) / np.maximum(dist_c, 1.0e-12)
        z_cs[:, 0::2] = (c_sca * scale_c) * cap_qs[:, None] * np.sum(
            g_c * dpm_w[None, :, :], axis=-1
        )
        z_cs[:, 1::2] = (c_sca * scale_c) * cap_qs[:, None] * np.sum(
            g_c * dpp_w[None, :, :], axis=-1
        )
        if not is_image:
            for ci in range(n_caps):
                s = int(cap_segs[ci])
                im_val, ip_val = _exact_self_cap_wall(
                    float(cap_a[ci]),
                    float(lengths[s]),
                    k,
                    int(cap_sides[ci]),
                    pws=pws,
                )
                z_cs[ci, 2 * s] = (c_sca * scale_c) * cap_qs[ci] * im_val
                z_cs[ci, 2 * s + 1] = (c_sca * scale_c) * cap_qs[ci] * ip_val
        z_cw_l = z_cs @ b_ext

        dcc = np.linalg.norm(cap_rc[:, None, :] - rc_src[None, :, :], axis=-1)
        a_pair = 0.5 * (cap_a[:, None] + cap_a[None, :])
        g_cc = np.exp(-1j * k * dcc) / np.maximum(dcc, a_pair)
        if not is_image:
            diag = np.arange(n_caps)
            g_cc[diag, diag] = (16.0 / (3.0 * math.pi * cap_a)) - 1j * k
        z_cc_l = (c_sca * scale_c) * np.outer(cap_qs, qs_src) * g_cc
        return z_cw_l, z_cc_l

    z_cw, z_cc = _cap_blocks(cap_rc, cap_qs, 1.0, is_image=False)
    z_dof[m_orig:, :] += z_cw
    z_dof[:, m_orig:] += z_cw.T
    z_dof[m_orig:, m_orig:] += z_cc

    if image_scale is not None and abs(image_scale) > 0.0:
        z_cw_i, z_cc_i = _cap_blocks(
            cap_rc * _IMAGE_FLIP, cap_qs, image_scale, is_image=True
        )
        z_dof[m_orig:, :] += z_cw_i
        z_dof[:, m_orig:] += z_cw_i.T
        z_dof[m_orig:, m_orig:] += z_cc_i

    seg_avg_a = w_avg[:, None] * (b_ext[0::2, :] + b_ext[1::2, :])
    return z_dof, b_ext, seg_avg_a


def analytic_inner_static(
    obs: np.ndarray,
    p1_n: np.ndarray,
    geom_tan_n: np.ndarray,
    seg_len_n: np.ndarray,
    a_pair: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form inner static thin-wire integrals over straight segment ``n``.

    Returns ``(I0, I1)`` (without the ``1/(4 pi)`` factor):

    - ``I0 = int_0^{L_n} 1 / sqrt(|obs - r_n(s)|^2 + a_pair^2) ds``
    - ``I1 = int_0^{L_n} (s / L_n) / sqrt(|obs - r_n(s)|^2 + a_pair^2) ds``

    ``geom_tan_n`` MUST be the geometric unit vector ``(p2_n - p1_n) / L_n``
    along the integration path (distinct from the physical image-current vector
    for PEC image segments).
    """
    d = obs - p1_n
    u = np.sum(d * geom_tan_n, axis=-1)
    d2 = np.sum(d * d, axis=-1)
    d_perp2 = np.maximum(d2 - u * u, 0.0) + a_pair * a_pair
    d_perp = np.sqrt(d_perp2)
    s1 = -u
    s2 = seg_len_n - u
    r1 = np.sqrt(s1 * s1 + d_perp2)
    r2 = np.sqrt(s2 * s2 + d_perp2)
    i0 = np.arcsinh(s2 / d_perp) - np.arcsinh(s1 / d_perp)
    i1 = ((r2 - r1) + u * i0) / seg_len_n
    return i0, i1


def assemble_galerkin_segment_blocks(
    los: np.ndarray,
    his: np.ndarray,
    mids: np.ndarray,
    tans: np.ndarray,
    lengths: np.ndarray,
    radii: np.ndarray,
    k: float,
    omega: float,
    *,
    los_s: np.ndarray | None = None,
    his_s: np.ndarray | None = None,
    mids_s: np.ndarray | None = None,
    cur_tans_s: np.ndarray | None = None,
    scalar_sign: float = 1.0,
) -> np.ndarray:
    """Assemble the ``(2N, 2N)`` segment-level half-rooftop Galerkin impedance.

    Row/column index layout: ``2*s + 0`` is the ``lo`` ramp ``phi^-(xi)=1-xi``
    (divergence ``+1/L_s``); ``2*s + 1`` is the ``hi`` ramp ``phi^+(xi)=xi``
    (divergence ``-1/L_s``).
    """
    n = int(lengths.shape[0])
    if los_s is None:
        los_s = los
        his_s = his
        mids_s = mids
        cur_tans_s = tans
    assert his_s is not None and mids_s is not None and cur_tans_s is not None

    d_m_all = his - los
    d_n_all = his_s - los_s
    geom_tans_s = d_n_all / lengths[:, None]
    a2_pair = np.outer(radii, radii)  # symmetric a_m * a_n = a_pair^2
    inv4pi = 1.0 / (4.0 * math.pi)

    # 1. Fast vectorized 2x2 Gauss-Legendre rule for all pairs (far accuracy < 1e-7)
    v00 = np.zeros((n, n), dtype=np.complex128)
    v01 = np.zeros((n, n), dtype=np.complex128)
    v10 = np.zeros((n, n), dtype=np.complex128)
    v11 = np.zeros((n, n), dtype=np.complex128)
    scal = np.zeros((n, n), dtype=np.complex128)

    pn_list = [los_s + float(_XI_FAR[q]) * d_n_all for q in range(_XI_FAR.size)]

    def _far_rows(r0: int, r1: int) -> None:
        los_r = los[r0:r1]
        dm_r = d_m_all[r0:r1]
        a2_r = a2_pair[r0:r1]
        v00_r = v00[r0:r1]
        v01_r = v01[r0:r1]
        v10_r = v10[r0:r1]
        v11_r = v11[r0:r1]
        scal_r = scal[r0:r1]
        for p in range(_XI_FAR.size):
            xi_p = float(_XI_FAR[p])
            w_p = float(_W_FAR[p])
            wm_p = w_p * (1.0 - xi_p)
            wp_p = w_p * xi_p
            pm = los_r + xi_p * dm_r
            for q in range(_XI_FAR.size):
                xi_q = float(_XI_FAR[q])
                w_q = float(_W_FAR[q])
                wm_q = w_q * (1.0 - xi_q)
                wp_q = w_q * xi_q
                pn = pn_list[q]
                dx = pm[:, 0:1] - pn[None, :, 0]
                dy = pm[:, 1:2] - pn[None, :, 1]
                dz = pm[:, 2:3] - pn[None, :, 2]
                r = np.sqrt(dx * dx + dy * dy + dz * dz + a2_r)
                g = np.exp(-1j * k * r) * (inv4pi / r)
                v00_r += (wm_p * wm_q) * g
                v01_r += (wm_p * wp_q) * g
                v10_r += (wp_p * wm_q) * g
                v11_r += (wp_p * wp_q) * g
                scal_r += (w_p * w_q) * g

    w_cnt = resolved_cpu_workers()
    row_blk = n if n < 96 else max(32, min(256, (n + 2 * w_cnt - 1) // (2 * w_cnt)))
    parallel_for_ranges(n, row_blk, _far_rows, min_blocks=2)

    # 2. Exact static singularity extraction + 8-pt retarded quadrature on near pairs
    dxm = mids[:, 0:1] - mids_s[None, :, 0]
    dym = mids[:, 1:2] - mids_s[None, :, 1]
    dzm = mids[:, 2:3] - mids_s[None, :, 2]
    d_mid2 = dxm * dxm + dym * dym + dzm * dzm
    l_max = np.maximum(lengths[:, None], lengths[None, :])
    near_i, near_j = np.where(d_mid2 < (_NEAR_FACTOR * l_max) ** 2)

    if near_i.size > 0:
        wm_near = _W_NEAR * (1.0 - _XI_NEAR)
        wp_near = _W_NEAR * _XI_NEAR
        chunk_sz = 4096

        def _near_chunk(c0: int, c1: int) -> None:
            ni = near_i[c0:c1]
            nj = near_j[c0:c1]
            p1_m = los[ni]
            dm = d_m_all[ni]
            p1_n = los_s[nj]
            dn = d_n_all[nj]
            gt_n = geom_tans_s[nj]
            ln = lengths[nj]
            ap = np.sqrt(radii[ni] * radii[nj])

            obs = p1_m[:, None, :] + _XI_NEAR[None, :, None] * dm[:, None, :]
            i0_st, i1_st = analytic_inner_static(
                obs, p1_n[:, None, :], gt_n[:, None, :], ln[:, None], ap[:, None]
            )
            i0_st *= inv4pi
            i1_st *= inv4pi

            src = p1_n[:, None, :] + _XI_NEAR[None, :, None] * dn[:, None, :]
            diff_n = obs[:, :, None, :] - src[:, None, :, :]
            r_n = np.sqrt(np.sum(diff_n * diff_n, axis=-1) + (ap[:, None, None] ** 2))
            g_sm = np.expm1(-1j * k * r_n) * (inv4pi / r_n)
            i0_sm = ln[:, None] * (g_sm @ _W_NEAR)
            i1_sm = ln[:, None] * (g_sm @ wp_near)

            inv_ln = 1.0 / ln[:, None]
            in_p = (i1_st + i1_sm) * inv_ln
            in_m = ((i0_st - i1_st) + (i0_sm - i1_sm)) * inv_ln
            in_t = (i0_st + i0_sm) * inv_ln

            v00[ni, nj] = in_m @ wm_near
            v01[ni, nj] = in_p @ wm_near
            v10[ni, nj] = in_m @ wp_near
            v11[ni, nj] = in_p @ wp_near
            scal[ni, nj] = in_t @ _W_NEAR

        parallel_for_ranges(int(near_i.size), chunk_sz, _near_chunk, min_blocks=2)

    tan_dot = tans @ cur_tans_s.T
    c_v = 1j * omega * MU0 * np.outer(lengths, lengths) * tan_dot
    c_s = scalar_sign / (1j * omega * EPS0)

    z2 = np.empty((2 * n, 2 * n), dtype=np.complex128)
    z2[0::2, 0::2] = c_v * v00 + c_s * scal
    z2[0::2, 1::2] = c_v * v01 - c_s * scal
    z2[1::2, 0::2] = c_v * v10 - c_s * scal
    z2[1::2, 1::2] = c_v * v11 + c_s * scal
    return z2


def build_rooftop_basis(model: DiscretizedModel) -> np.ndarray:
    """Build the ``(2N, M)`` KCL-exact piecewise-linear rooftop incidence matrix.

    - Open tips (degree 1, not grounded): zero basis functions (``I = 0``).
    - Grounded PEC/real tips (degree 1, ``|z| <= 1e-9``): 1 half-rooftop basis.
    - Interior nodes / junctions (degree ``d >= 2``): ``d - 1`` independent
      rooftops conserving charge identically at the node.
    """
    n = model.n_segments
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)

    pts = np.vstack([model.los, model.his])  # 0..N-1 = lo, N..2N-1 = hi
    parent = list(range(2 * n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree = cKDTree(pts)
    for i, j in tree.query_pairs(r=NODE_TOL_M):
        ri, rj = _find(i), _find(j)
        if ri != rj:
            if ri < rj:
                parent[rj] = ri
            else:
                parent[ri] = rj

    clusters: dict[int, list[int]] = {}
    for idx in range(2 * n):
        clusters.setdefault(_find(idx), []).append(idx)

    grounded_allowed = model.ground_mode in ("perfect", "real")
    cols: list[np.ndarray] = []
    for members in clusters.values():
        if len(members) == 1:
            m0 = members[0]
            if grounded_allowed and abs(float(pts[m0, 2])) <= NODE_TOL_M:
                col = np.zeros(2 * n, dtype=np.float64)
                s0, e0 = (m0, 0) if m0 < n else (m0 - n, 1)
                col[2 * s0 + e0] = 1.0
                cols.append(col)
            continue

        # Reference branch m_ref paired with every other branch m_k at this node.
        # KCL sign: +1 for hi end (current enters node), -1 for lo end (leaves node).
        m_ref = members[0]
        s_r, e_r = (m_ref, 0) if m_ref < n else (m_ref - n, 1)
        sgn_r = 1.0 if e_r == 1 else -1.0
        for m_k in members[1:]:
            s_k, e_k = (m_k, 0) if m_k < n else (m_k - n, 1)
            sgn_k = 1.0 if e_k == 1 else -1.0
            col = np.zeros(2 * n, dtype=np.float64)
            if sgn_r > 0.0:
                col[2 * s_r + e_r] = 1.0
                col[2 * s_k + e_k] = -sgn_r * sgn_k
            else:
                col[2 * s_r + e_r] = -sgn_r * sgn_k
                col[2 * s_k + e_k] = 1.0
            cols.append(col)

    if not cols:
        return np.zeros((2 * n, 0), dtype=np.float64)
    return np.column_stack(cols)


def assemble_galerkin_impedance(
    model: DiscretizedModel, *, end_caps: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Assemble the reduced Galerkin impedance ``Z_dof`` (M x M) plus incidence.

    Returns ``(z_dof, basis_b, seg_avg_a, z_symmetry_rel)`` where:

    - ``z_dof``: symmetric ``(M, M)`` complex128 Galerkin EFIE matrix (without
      lumped loads, which the backend inserts outside the kernel).
    - ``basis_b``: ``(2N, M)`` rooftop incidence matrix.
    - ``seg_avg_a``: ``(N, M)`` segment-average current projection matrix
      ``0.5 * (B[0::2] + B[1::2])``.
    - ``z_symmetry_rel``: raw relative asymmetry ``max|Z - Z^T| / max|Z|``
      measured BEFORE exact Lorentz-reciprocity symmetrization.
    """
    los, his, mids = model.los, model.his, model.mids
    tans, radii, lengths = model.tangents, model.radii, model.lengths
    k, omega = model.k, model.omega

    z2 = assemble_galerkin_segment_blocks(
        los, his, mids, tans, lengths, radii, k, omega
    )

    pec_image = model.ground_mode == "perfect" or (
        model.ground_mode == "real" and model.ground_impedance_mode == "pec"
    )
    sommerfeld = (
        model.ground_mode == "real"
        and model.ground_impedance_mode == "sommerfeld"
    )
    img_cap_scale: complex | None = None
    if pec_image or sommerfeld:
        los_i = los * _IMAGE_FLIP
        his_i = his * _IMAGE_FLIP
        mids_i = mids * _IMAGE_FLIP
        tans_i = tans * _IMAGE_TANGENT_FLIP
        z2_img = assemble_galerkin_segment_blocks(
            los, his, mids, tans, lengths, radii, k, omega,
            los_s=los_i,
            his_s=his_i,
            mids_s=mids_i,
            cur_tans_s=tans_i,
            scalar_sign=-1.0,
        )
        if pec_image:
            z2 = z2 + z2_img
            img_cap_scale = -1.0
        else:
            eps_t, ground_z = ground_medium(model)
            c2 = phi_mode_coeffs("image", eps_t)[0]
            q2 = assemble_sommerfeld_remainder_galerkin(
                los, his, tans, ground_z, eps_t, k, omega=omega
            )
            np.multiply(c2, z2_img, out=z2_img)
            z2_img -= q2
            z2 = z2 + z2_img
            img_cap_scale = -c2

    if not np.isfinite(z2.view(np.float64)).all():
        raise np.linalg.LinAlgError(
            "Galerkin impedance matrix contains non-finite entries — model or kernel failure"
        )

    # Distributed conductor skin-effect impedance (when wire_conductivity_s_per_m is set):
    # Linear rooftop mass matrix on segment s: L_s * [[1/3, 1/6], [1/6, 1/3]].
    sigma_w = getattr(model, "wire_conductivity_s_per_m", None)
    if sigma_w is not None and sigma_w > 0.0:
        z_pm = wire_internal_impedance_per_m(radii, omega, sigma_w) * lengths
        idx = np.arange(lengths.shape[0])
        z2[2 * idx, 2 * idx] += (1.0 / 3.0) * z_pm
        z2[2 * idx, 2 * idx + 1] += (1.0 / 6.0) * z_pm
        z2[2 * idx + 1, 2 * idx] += (1.0 / 6.0) * z_pm
        z2[2 * idx + 1, 2 * idx + 1] += (1.0 / 3.0) * z_pm

    basis_b = build_rooftop_basis(model)
    if end_caps:
        z_dof, basis_b, seg_avg_a = add_wire_end_caps(
            model, z2, basis_b, pws=False, image_scale=img_cap_scale
        )
    else:
        seg_avg_a = 0.5 * (basis_b[0::2, :] + basis_b[1::2, :])
        z_dof = basis_b.T @ z2 @ basis_b

    z_max = float(np.max(np.abs(z_dof))) if z_dof.size else 0.0
    z_sym = (
        float(np.max(np.abs(z_dof - z_dof.T))) / z_max if z_max > 0.0 else 0.0
    )
    # Exact Galerkin EFIE is strictly symmetric by Lorentz reciprocity;
    # symmetrizing removes sub-1e-6 near-quadrature asymmetry on skewed corners.
    if z_dof.size:
        z_dof = 0.5 * (z_dof + z_dof.T)
    return z_dof, basis_b, seg_avg_a, z_sym


__all__ = [
    "FORMULATION_GALERKIN_ID",
    "NODE_TOL_M",
    "add_wire_end_caps",
    "analytic_inner_static",
    "assemble_galerkin_impedance",
    "assemble_galerkin_segment_blocks",
    "build_rooftop_basis",
]
