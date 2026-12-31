"""Piecewise-Sinusoidal (PWS) Galerkin EFIE with exact cylindrical-surface kernel
— formulation ``AFB-EFIE-PWS-3.0``.

Upgrades ``AFB-EFIE-GALERKIN-2.0`` with three higher-accuracy physics models:

1. **Piecewise-Sinusoidal (PWS) basis & Galerkin testing:**
   ``phi^-(xi) = sin(k L (1 - xi)) / sin(k L)``,
   ``phi^+(xi) = sin(k L xi) / sin(k L)`` (smoothly limiting to linear ramps as
   ``k L -> 0``). Exact solutions of the 1D homogeneous wire wave equation,
   cutting phase dispersion by >10x on multi-wavelength wires (3.5λ dipoles,
   V-beams, rhombics, long-boom Yagis) even at coarse meshes.
2. **Exact cylindrical-surface static kernel on self & coaxial near pairs:**
   replaces the approximate reduced kernel ``1 / (4 pi sqrt(z^2 + a^2))`` with
   the exact circumferential surface-current integral
   ``K(4 a^2 / (z^2 + 4 a^2)) / (2 pi^2 sqrt(z^2 + 4 a^2))`` via
   :func:`scipy.special.ellipk` with closed-form logarithmic singularity
   extraction (``ln(8a/|z|) / (4 pi^2 a)``) and split Gauss–Legendre quadrature
   of the smooth remainder.
3. **Distributed finite-wire skin-effect loss:** integrates exact Kelvin/Bessel
   wire internal impedance :func:`wire_internal_impedance_per_m` against the
   PWS segment mass matrix whenever ``model.wire_conductivity_s_per_m`` is set.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.special import ellipk

from ..constants import EPS0, MU0
from ..core.native_rust import (
    rust_pws_near_pairs_overwrite,
    rust_pws_rect_blocks,
    rust_pws_segment_blocks,
)
from ..core.parallel import parallel_for_ranges, resolved_cpu_workers
from ..discretization.segment import DiscretizedModel
from .conductor import wire_internal_impedance_per_m
from .galerkin import (
    _IMAGE_FLIP,
    _IMAGE_TANGENT_FLIP,
    _exact_self_cap_wall,
    add_wire_end_caps,
    analytic_inner_static,
    build_rooftop_basis,
)
from .ground import ground_medium, phi_mode_coeffs
from .sommerfeld import assemble_sommerfeld_remainder_pws

#: Formulation identifier recorded in every PWS Solution's provenance.
FORMULATION_PWS_ID = "AFB-EFIE-PWS-3.0"

_NEAR_FACTOR = 4.5


def _gl01(order: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(order)
    return 0.5 * (x + 1.0), 0.5 * w


_XI_FAR, _W_FAR = _gl01(2)
_XI_NEAR, _W_NEAR = _gl01(8)


def pws_basis_eval(
    xi: np.ndarray, k_len: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate PWS half-basis functions, ``xi``-derivatives, and avg weights.

    Parameters
    ----------
    xi : (Q,) float in [0, 1]
    k_len : (N,) float — dimensionless segment electrical length ``k * L`` [rad].

    Returns
    -------
    phi_m, phi_p, dphi_m, dphi_p : (N, Q) float
        Half-basis values and ``d/dxi = L * d/ds`` charge densities.
    avg_w : (N,) float
        Exact segment-average weight ``int_0^1 phi^+(xi) dxi = tan(kL/2)/(kL)``.
    """
    kl2 = k_len[:, None]
    small = np.abs(kl2) < 1.0e-3
    kls = np.where(small, 1.0, kl2)
    s_all = np.sin(kls)
    phi_p = np.where(small, xi[None, :], np.sin(kls * xi[None, :]) / s_all)
    phi_m = np.where(
        small, 1.0 - xi[None, :], np.sin(kls * (1.0 - xi[None, :])) / s_all
    )
    dphi_p = np.where(small, 1.0, kls * np.cos(kls * xi[None, :]) / s_all)
    dphi_m = np.where(
        small, -1.0, -kls * np.cos(kls * (1.0 - xi[None, :])) / s_all
    )
    sm1 = np.abs(k_len) < 1.0e-3
    kl1s = np.where(sm1, 1.0, k_len)
    avg_w = np.where(sm1, 0.5, np.tan(0.5 * kl1s) / kl1s)
    return phi_m, phi_p, dphi_m, dphi_p, avg_w


def _int_ln_abs(a_lo: np.ndarray, b_hi: np.ndarray) -> np.ndarray:
    def _f(x: np.ndarray) -> np.ndarray:
        ax = np.abs(x)
        return np.where(ax > 0.0, x * np.log(np.maximum(ax, 1.0e-300)) - x, 0.0)

    return _f(b_hi) - _f(a_lo)


def _int_x_ln_abs(a_lo: np.ndarray, b_hi: np.ndarray) -> np.ndarray:
    def _f(x: np.ndarray) -> np.ndarray:
        ax = np.abs(x)
        return np.where(
            ax > 0.0,
            0.5 * x * x * np.log(np.maximum(ax, 1.0e-300)) - 0.25 * x * x,
            0.0,
        )

    return _f(b_hi) - _f(a_lo)


def _cyl_remainder(
    z_arr: np.ndarray, a_arr: np.ndarray, c0_arr: np.ndarray
) -> np.ndarray:
    """Smooth bounded remainder ``g_cyl(z, a) - ln(8a/|z|)/(4 pi^2 a)``."""
    az = np.abs(z_arr)
    m_val = (4.0 * a_arr * a_arr) / (z_arr * z_arr + 4.0 * a_arr * a_arr)
    ok = az > 1.0e-13 * a_arr
    g_c = np.where(
        ok,
        ellipk(np.minimum(m_val, 1.0 - 1.0e-16))
        / (2.0 * math.pi**2 * np.sqrt(z_arr * z_arr + 4.0 * a_arr * a_arr)),
        0.0,
    )
    g_s = np.where(
        ok, c0_arr * np.log(8.0 * a_arr / np.maximum(az, 1.0e-300)), 0.0
    )
    return np.where(ok, g_c - g_s, 0.0)


def assemble_pws_segment_blocks(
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
    exact_cylinder: bool = True,
    far_z2_fn: Callable[..., np.ndarray | None] | None = None,
) -> np.ndarray:
    """Assemble ``(2N, 2N)`` PWS half-segment Galerkin impedance blocks."""
    n = int(lengths.shape[0])
    if los_s is None:
        los_s = los
        his_s = his
        mids_s = mids
        cur_tans_s = tans
    assert his_s is not None and mids_s is not None and cur_tans_s is not None

    if far_z2_fn is None:
        z2_rust = rust_pws_segment_blocks(
            los,
            his,
            mids,
            tans,
            los_s,
            his_s,
            mids_s,
            cur_tans_s,
            lengths,
            radii,
            k,
            omega,
            scalar_sign,
            exact_cylinder,
            MU0,
            EPS0,
        )
        if z2_rust is not None:
            return z2_rust

    d_m_all = his - los
    d_n_all = his_s - los_s
    geom_tans_s = d_n_all / lengths[:, None]
    a2_pair = np.outer(radii, radii)
    inv4pi = 1.0 / (4.0 * math.pi)
    k_len = k * lengths

    pm_f, pp_f, dpm_f, dpp_f, _ = pws_basis_eval(_XI_FAR, k_len)

    z2_far: np.ndarray | None = None
    if far_z2_fn is not None:
        z2_far = far_z2_fn(
            los,
            his,
            los_s,
            his_s,
            tans,
            cur_tans_s,
            lengths,
            radii,
            k,
            omega,
            scalar_sign,
            pm_f,
            pp_f,
            dpm_f,
            dpp_f,
        )

    use_ext_far = z2_far is not None
    if use_ext_far:
        z2 = np.ascontiguousarray(z2_far, dtype=np.complex128)
        # Hybrid GPU + Rust path (AFB-13): overwrite exact 8x8 near pairs in
        # multi-threaded FP64 Rust instead of the Python near-pair loop.
        if rust_pws_near_pairs_overwrite(
            z2,
            los,
            his,
            mids,
            tans,
            los_s,
            his_s,
            mids_s,
            cur_tans_s,
            lengths,
            radii,
            k,
            omega,
            scalar_sign,
            exact_cylinder,
            MU0,
            EPS0,
        ):
            return z2
        v00 = v01 = v10 = v11 = s00 = s01 = s10 = s11 = None
    else:
        z2 = None
        v00 = np.zeros((n, n), dtype=np.complex128)
        v01 = np.zeros((n, n), dtype=np.complex128)
        v10 = np.zeros((n, n), dtype=np.complex128)
        v11 = np.zeros((n, n), dtype=np.complex128)
        s00 = np.zeros((n, n), dtype=np.complex128)
        s01 = np.zeros((n, n), dtype=np.complex128)
        s10 = np.zeros((n, n), dtype=np.complex128)
        s11 = np.zeros((n, n), dtype=np.complex128)

        xp_n_list = [los_s + float(_XI_FAR[q]) * d_n_all for q in range(_XI_FAR.size)]
        wm_q_list = [float(_W_FAR[q]) * pm_f[None, :, q] for q in range(_XI_FAR.size)]
        wp_q_list = [float(_W_FAR[q]) * pp_f[None, :, q] for q in range(_XI_FAR.size)]
        dm_q_list = [float(_W_FAR[q]) * dpm_f[None, :, q] for q in range(_XI_FAR.size)]
        dp_q_list = [float(_W_FAR[q]) * dpp_f[None, :, q] for q in range(_XI_FAR.size)]

        def _far_rows(r0: int, r1: int) -> None:
            los_r = los[r0:r1]
            dm_r = d_m_all[r0:r1]
            a2_r = a2_pair[r0:r1]
            v00_r = v00[r0:r1]
            v01_r = v01[r0:r1]
            v10_r = v10[r0:r1]
            v11_r = v11[r0:r1]
            s00_r = s00[r0:r1]
            s01_r = s01[r0:r1]
            s10_r = s10[r0:r1]
            s11_r = s11[r0:r1]
            for p in range(_XI_FAR.size):
                xp_m = los_r + float(_XI_FAR[p]) * dm_r
                wp = float(_W_FAR[p])
                wm_p = wp * pm_f[r0:r1, p : p + 1]
                wp_p = wp * pp_f[r0:r1, p : p + 1]
                dm_p = wp * dpm_f[r0:r1, p : p + 1]
                dp_p = wp * dpp_f[r0:r1, p : p + 1]
                for q in range(_XI_FAR.size):
                    xp_n = xp_n_list[q]
                    dx = xp_m[:, 0:1] - xp_n[None, :, 0]
                    dy = xp_m[:, 1:2] - xp_n[None, :, 1]
                    dz = xp_m[:, 2:3] - xp_n[None, :, 2]
                    r = np.sqrt(dx * dx + dy * dy + dz * dz + a2_r)
                    g = np.exp(-1j * k * r) * (inv4pi / r)
                    v00_r += (wm_p * wm_q_list[q]) * g
                    v01_r += (wm_p * wp_q_list[q]) * g
                    v10_r += (wp_p * wm_q_list[q]) * g
                    v11_r += (wp_p * wp_q_list[q]) * g
                    s00_r += (dm_p * dm_q_list[q]) * g
                    s01_r += (dm_p * dp_q_list[q]) * g
                    s10_r += (dp_p * dm_q_list[q]) * g
                    s11_r += (dp_p * dp_q_list[q]) * g

        w_cnt = resolved_cpu_workers()
        row_blk = n if n < 96 else max(32, min(256, (n + 2 * w_cnt - 1) // (2 * w_cnt)))
        parallel_for_ranges(n, row_blk, _far_rows, min_blocks=2)

    dxm = mids[:, 0:1] - mids_s[None, :, 0]
    dym = mids[:, 1:2] - mids_s[None, :, 1]
    dzm = mids[:, 2:3] - mids_s[None, :, 2]
    d_mid2 = dxm * dxm + dym * dym + dzm * dzm
    l_max = np.maximum(lengths[:, None], lengths[None, :])
    near_i, near_j = np.where(d_mid2 < (_NEAR_FACTOR * l_max) ** 2)

    pm_n, pp_n, dpm_n, dpp_n, _ = pws_basis_eval(_XI_NEAR, k_len)

    if near_i.size > 0:
        chunk = 2048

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
            src = p1_n[:, None, :] + _XI_NEAR[None, :, None] * dn[:, None, :]
            d_vec = obs - p1_n[:, None, :]
            u = np.sum(d_vec * gt_n[:, None, :], axis=-1)
            d2 = np.sum(d_vec * d_vec, axis=-1)
            rho_perp2 = np.maximum(d2 - u * u, 0.0)

            is_coax = exact_cylinder & (
                (np.abs(np.sum(tans[ni] * gt_n, axis=-1)) > 0.999)
                & (np.max(rho_perp2, axis=-1) < (0.05 * ap) ** 2)
            )

            i0_st, i1_st = analytic_inner_static(
                obs, p1_n[:, None, :], gt_n[:, None, :], ln[:, None], ap[:, None]
            )
            i0_st = (i0_st * inv4pi) / ln[:, None]
            i1_st = (i1_st * inv4pi) / ln[:, None]

            if np.any(is_coax):
                cx = np.where(is_coax)[0]
                u_c = u[cx]
                l_c = ln[cx, None]
                a_c = ap[cx, None]
                s1 = -u_c
                s2 = l_c - u_c
                c0_cyl = 1.0 / (4.0 * math.pi**2 * a_c)
                ln8a = np.log(8.0 * a_c)
                i0_sg = c0_cyl * (ln8a * l_c - _int_ln_abs(s1, s2))
                i1_sg = (
                    u_c * i0_sg
                    + c0_cyl
                    * (ln8a * 0.5 * (s2 * s2 - s1 * s1) - _int_x_ln_abs(s1, s2))
                ) / l_c
                u_sp = np.clip(u_c, 0.0, l_c)
                s_l = u_sp[:, :, None] * _XI_NEAR[None, None, :]
                s_r = (
                    u_sp[:, :, None]
                    + (l_c[:, :, None] - u_sp[:, :, None])
                    * _XI_NEAR[None, None, :]
                )
                rl = _cyl_remainder(
                    s_l - u_c[:, :, None],
                    a_c[:, :, None],
                    c0_cyl[:, :, None],
                )
                rr = _cyl_remainder(
                    s_r - u_c[:, :, None],
                    a_c[:, :, None],
                    c0_cyl[:, :, None],
                )
                i0_rm = u_sp * (rl @ _W_NEAR) + (l_c - u_sp) * (rr @ _W_NEAR)
                i1_rm = u_sp * np.sum(
                    _W_NEAR[None, None, :] * (s_l / l_c[:, :, None]) * rl,
                    axis=-1,
                ) + (l_c - u_sp) * np.sum(
                    _W_NEAR[None, None, :] * (s_r / l_c[:, :, None]) * rr,
                    axis=-1,
                )
                i0_st[cx] = (i0_sg + i0_rm) / l_c
                i1_st[cx] = (i1_sg + i1_rm) / l_c

            df = obs[:, :, None, :] - src[:, None, :, :]
            rn = np.sqrt(np.sum(df * df, axis=-1) + (ap[:, None, None] ** 2))
            g_sm = np.expm1(-1j * k * rn) * (inv4pi / rn)

            xi_c = np.clip(u / ln[:, None], 0.0, 1.0)
            kln = k_len[nj, None]
            sm_n = np.abs(kln) < 1.0e-3
            klns = np.where(sm_n, 1.0, kln)
            sn_all = np.sin(klns)

            g_st_pt = inv4pi / rn
            if np.any(is_coax):
                cx = np.where(is_coax)[0]
                zc = (_XI_NEAR[None, None, :] * ln[cx, None, None]) - u[cx, :, None]
                ac = ap[cx, None, None]
                az = np.abs(zc)
                ok = az > 1.0e-13 * ac
                mc = (4.0 * ac * ac) / (zc * zc + 4.0 * ac * ac)
                g_st_pt[cx] = np.where(
                    ok,
                    ellipk(np.minimum(mc, 1.0 - 1.0e-16))
                    / (2.0 * math.pi**2 * np.sqrt(zc * zc + 4.0 * ac * ac)),
                    0.0,
                )

            def _inner(
                fv: np.ndarray,
                fc: np.ndarray,
                dfc: np.ndarray,
                *,
                _xi_c: np.ndarray = xi_c,
                _i0: np.ndarray = i0_st,
                _i1: np.ndarray = i1_st,
                _g_st: np.ndarray = g_st_pt,
                _g_sm: np.ndarray = g_sm,
            ) -> np.ndarray:
                lin = (fc - dfc * _xi_c) * _i0 + dfc * _i1
                frem = fv[:, None, :] - (
                    fc[:, :, None]
                    + dfc[:, :, None]
                    * (_XI_NEAR[None, None, :] - _xi_c[:, :, None])
                )
                return (
                    lin
                    + np.einsum("q,cpq,cpq->cp", _W_NEAR, frem, _g_st)
                    + np.einsum("q,cq,cpq->cp", _W_NEAR, fv, _g_sm)
                )

            pm_c = np.where(
                sm_n, 1.0 - xi_c, np.sin(klns * (1.0 - xi_c)) / sn_all
            )
            pp_c = np.where(sm_n, xi_c, np.sin(klns * xi_c) / sn_all)
            dpm_c = np.where(
                sm_n, -1.0, -klns * np.cos(klns * (1.0 - xi_c)) / sn_all
            )
            dpp_c = np.where(
                sm_n, 1.0, klns * np.cos(klns * xi_c) / sn_all
            )
            ddpm_c = np.where(
                sm_n, 0.0, -(klns * klns) * np.sin(klns * (1.0 - xi_c)) / sn_all
            )
            ddpp_c = np.where(
                sm_n, 0.0, -(klns * klns) * np.sin(klns * xi_c) / sn_all
            )

            in_vm = _inner(pm_n[nj], pm_c, dpm_c)
            in_vp = _inner(pp_n[nj], pp_c, dpp_c)
            in_sm = _inner(dpm_n[nj], dpm_c, ddpm_c)
            in_sp = _inner(dpp_n[nj], dpp_c, ddpp_c)

            wm_o = _W_NEAR[None, :] * pm_n[ni]
            wp_o = _W_NEAR[None, :] * pp_n[ni]
            dm_o = _W_NEAR[None, :] * dpm_n[ni]
            dp_o = _W_NEAR[None, :] * dpp_n[ni]

            if use_ext_far:
                assert z2 is not None
                c_v_near = (
                    1j
                    * omega
                    * MU0
                    * lengths[ni]
                    * lengths[nj]
                    * np.sum(tans[ni] * cur_tans_s[nj], axis=-1)
                )
                c_s_val = scalar_sign / (1j * omega * EPS0)
                z2[2 * ni, 2 * nj] = (
                    c_v_near * np.sum(wm_o * in_vm, axis=-1)
                    + c_s_val * np.sum(dm_o * in_sm, axis=-1)
                )
                z2[2 * ni, 2 * nj + 1] = (
                    c_v_near * np.sum(wm_o * in_vp, axis=-1)
                    + c_s_val * np.sum(dm_o * in_sp, axis=-1)
                )
                z2[2 * ni + 1, 2 * nj] = (
                    c_v_near * np.sum(wp_o * in_vm, axis=-1)
                    + c_s_val * np.sum(dp_o * in_sm, axis=-1)
                )
                z2[2 * ni + 1, 2 * nj + 1] = (
                    c_v_near * np.sum(wp_o * in_vp, axis=-1)
                    + c_s_val * np.sum(dp_o * in_sp, axis=-1)
                )
            else:
                v00[ni, nj] = np.sum(wm_o * in_vm, axis=-1)
                v01[ni, nj] = np.sum(wm_o * in_vp, axis=-1)
                v10[ni, nj] = np.sum(wp_o * in_vm, axis=-1)
                v11[ni, nj] = np.sum(wp_o * in_vp, axis=-1)
                s00[ni, nj] = np.sum(dm_o * in_sm, axis=-1)
                s01[ni, nj] = np.sum(dm_o * in_sp, axis=-1)
                s10[ni, nj] = np.sum(dp_o * in_sm, axis=-1)
                s11[ni, nj] = np.sum(dp_o * in_sp, axis=-1)

        parallel_for_ranges(int(near_i.size), chunk, _near_chunk, min_blocks=2)

    if use_ext_far:
        assert z2 is not None
        return z2

    tan_dot = tans @ cur_tans_s.T
    c_v = 1j * omega * MU0 * np.outer(lengths, lengths) * tan_dot
    c_s = scalar_sign / (1j * omega * EPS0)

    z2 = np.empty((2 * n, 2 * n), dtype=np.complex128)
    z2[0::2, 0::2] = c_v * v00 + c_s * s00
    z2[0::2, 1::2] = c_v * v01 + c_s * s01
    z2[1::2, 0::2] = c_v * v10 + c_s * s10
    z2[1::2, 1::2] = c_v * v11 + c_s * s11
    return z2


def assemble_pws_impedance(
    model: DiscretizedModel,
    *,
    exact_cylinder: bool = True,
    end_caps: bool = True,
    far_z2_fn: Callable[..., np.ndarray | None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Assemble the reduced PWS Galerkin impedance ``Z_dof`` (M x M).

    Returns ``(z_dof, basis_b, seg_avg_a, z_symmetry_rel)``.
    """
    los, his, mids = model.los, model.his, model.mids
    tans, radii, lengths = model.tangents, model.radii, model.lengths
    k, omega = model.k, model.omega

    z2 = assemble_pws_segment_blocks(
        los, his, mids, tans, lengths, radii, k, omega,
        exact_cylinder=exact_cylinder,
        far_z2_fn=far_z2_fn,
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
        z2_img = assemble_pws_segment_blocks(
            los, his, mids, tans, lengths, radii, k, omega,
            los_s=los * _IMAGE_FLIP,
            his_s=his * _IMAGE_FLIP,
            mids_s=mids * _IMAGE_FLIP,
            cur_tans_s=tans * _IMAGE_TANGENT_FLIP,
            scalar_sign=-1.0,
            exact_cylinder=False,
            far_z2_fn=far_z2_fn,
        )
        if pec_image:
            z2 = z2 + z2_img
            img_cap_scale = -1.0
        else:
            eps_t, ground_z = ground_medium(model)
            c2 = phi_mode_coeffs("image", eps_t)[0]
            q2 = assemble_sommerfeld_remainder_pws(
                los, his, tans, ground_z, eps_t, k, omega=omega
            )
            np.multiply(c2, z2_img, out=z2_img)
            z2_img -= q2
            z2 = z2 + z2_img
            img_cap_scale = -c2

    if not np.isfinite(z2.view(np.float64)).all():
        raise np.linalg.LinAlgError(
            "PWS impedance matrix contains non-finite entries — model or kernel failure"
        )

    # Distributed finite-wire skin-effect impedance via PWS segment mass matrix
    sigma_w = getattr(model, "wire_conductivity_s_per_m", None)
    pm_q, pp_q, dpm_q, dpp_q, avg_w = pws_basis_eval(_XI_NEAR, k * lengths)
    if sigma_w is not None and sigma_w > 0.0:
        z_pm = wire_internal_impedance_per_m(radii, omega, sigma_w) * lengths
        m00 = np.sum(_W_NEAR[None, :] * pm_q * pm_q, axis=-1)
        m01 = np.sum(_W_NEAR[None, :] * pm_q * pp_q, axis=-1)
        m11 = np.sum(_W_NEAR[None, :] * pp_q * pp_q, axis=-1)
        idx = np.arange(lengths.shape[0])
        z2[2 * idx, 2 * idx] += z_pm * m00
        z2[2 * idx, 2 * idx + 1] += z_pm * m01
        z2[2 * idx + 1, 2 * idx] += z_pm * m01
        z2[2 * idx + 1, 2 * idx + 1] += z_pm * m11

    basis_b = build_rooftop_basis(model)
    if end_caps:
        z_dof, basis_b, seg_avg_a = add_wire_end_caps(
            model,
            z2,
            basis_b,
            dpm_q=dpm_q,
            dpp_q=dpp_q,
            avg_w=avg_w,
            pws=True,
            image_scale=img_cap_scale,
        )
    else:
        seg_avg_a = avg_w[:, None] * (basis_b[0::2, :] + basis_b[1::2, :])
        z_dof = basis_b.T @ z2 @ basis_b

    z_max = float(np.max(np.abs(z_dof))) if z_dof.size else 0.0
    z_sym = (
        float(np.max(np.abs(z_dof - z_dof.T))) / z_max if z_max > 0.0 else 0.0
    )
    if z_dof.size:
        z_dof = 0.5 * (z_dof + z_dof.T)
    return z_dof, basis_b, seg_avg_a, z_sym


def _pws_rect_segment_block(
    los_m: np.ndarray,
    his_m: np.ndarray,
    mids_m: np.ndarray,
    tans_m: np.ndarray,
    lengths_m: np.ndarray,
    radii_m: np.ndarray,
    los_s: np.ndarray,
    his_s: np.ndarray,
    mids_s: np.ndarray,
    cur_tans_s: np.ndarray,
    geom_tans_s: np.ndarray,
    lengths_s: np.ndarray,
    radii_s: np.ndarray,
    k: float,
    omega: float,
    *,
    scalar_sign: float = 1.0,
    exact_cylinder: bool = True,
) -> np.ndarray:
    """Assemble a rectangular ``(2 * M, 2 * S)`` PWS half-segment impedance block."""
    nm = int(lengths_m.shape[0])
    ns = int(lengths_s.shape[0])
    if nm == 0 or ns == 0:
        return np.zeros((2 * nm, 2 * ns), dtype=np.complex128)

    z2_rust = rust_pws_rect_blocks(
        los_m,
        his_m,
        mids_m,
        tans_m,
        lengths_m,
        radii_m,
        los_s,
        his_s,
        mids_s,
        cur_tans_s,
        lengths_s,
        radii_s,
        k,
        omega,
        scalar_sign,
        exact_cylinder,
        MU0,
        EPS0,
    )
    if z2_rust is not None:
        return z2_rust

    d_m_all = his_m - los_m
    d_n_all = his_s - los_s
    a2_pair = np.outer(radii_m, radii_s)
    inv4pi = 1.0 / (4.0 * math.pi)
    k_len_m = k * lengths_m
    k_len_s = k * lengths_s

    pm_fm, pp_fm, dpm_fm, dpp_fm, _ = pws_basis_eval(_XI_FAR, k_len_m)
    pm_fs, pp_fs, dpm_fs, dpp_fs, _ = pws_basis_eval(_XI_FAR, k_len_s)

    v00 = np.zeros((nm, ns), dtype=np.complex128)
    v01 = np.zeros((nm, ns), dtype=np.complex128)
    v10 = np.zeros((nm, ns), dtype=np.complex128)
    v11 = np.zeros((nm, ns), dtype=np.complex128)
    s00 = np.zeros((nm, ns), dtype=np.complex128)
    s01 = np.zeros((nm, ns), dtype=np.complex128)
    s10 = np.zeros((nm, ns), dtype=np.complex128)
    s11 = np.zeros((nm, ns), dtype=np.complex128)

    for p in range(_XI_FAR.size):
        xp_m = los_m + float(_XI_FAR[p]) * d_m_all
        wp = float(_W_FAR[p])
        wm_p = wp * pm_fm[:, p : p + 1]
        wp_p = wp * pp_fm[:, p : p + 1]
        dm_p = wp * dpm_fm[:, p : p + 1]
        dp_p = wp * dpp_fm[:, p : p + 1]
        for q in range(_XI_FAR.size):
            xp_n = los_s + float(_XI_FAR[q]) * d_n_all
            wq = float(_W_FAR[q])
            wm_q = wq * pm_fs[None, :, q]
            wp_q = wq * pp_fs[None, :, q]
            dm_q = wq * dpm_fs[None, :, q]
            dp_q = wq * dpp_fs[None, :, q]
            dx = xp_m[:, 0:1] - xp_n[None, :, 0]
            dy = xp_m[:, 1:2] - xp_n[None, :, 1]
            dz = xp_m[:, 2:3] - xp_n[None, :, 2]
            r = np.sqrt(dx * dx + dy * dy + dz * dz + a2_pair)
            g = np.exp(-1j * k * r) * (inv4pi / r)
            v00 += (wm_p * wm_q) * g
            v01 += (wm_p * wp_q) * g
            v10 += (wp_p * wm_q) * g
            v11 += (wp_p * wp_q) * g
            s00 += (dm_p * dm_q) * g
            s01 += (dm_p * dp_q) * g
            s10 += (dp_p * dm_q) * g
            s11 += (dp_p * dp_q) * g

    dxm = mids_m[:, 0:1] - mids_s[None, :, 0]
    dym = mids_m[:, 1:2] - mids_s[None, :, 1]
    dzm = mids_m[:, 2:3] - mids_s[None, :, 2]
    d_mid2 = dxm * dxm + dym * dym + dzm * dzm
    l_max = np.maximum(lengths_m[:, None], lengths_s[None, :])
    near_i, near_j = np.where(d_mid2 < (_NEAR_FACTOR * l_max) ** 2)

    if near_i.size > 0:
        pm_nm, pp_nm, dpm_nm, dpp_nm, _ = pws_basis_eval(_XI_NEAR, k_len_m)
        pm_ns, pp_ns, dpm_ns, dpp_ns, _ = pws_basis_eval(_XI_NEAR, k_len_s)
        chunk = 8192
        for c0 in range(0, near_i.size, chunk):
            c1 = min(c0 + chunk, near_i.size)
            ni = near_i[c0:c1]
            nj = near_j[c0:c1]
            p1_m = los_m[ni]
            dm = d_m_all[ni]
            p1_n = los_s[nj]
            dn = d_n_all[nj]
            gt_n = geom_tans_s[nj]
            ln = lengths_s[nj]
            ap = np.sqrt(radii_m[ni] * radii_s[nj])

            obs = p1_m[:, None, :] + _XI_NEAR[None, :, None] * dm[:, None, :]
            src = p1_n[:, None, :] + _XI_NEAR[None, :, None] * dn[:, None, :]
            d_vec = obs - p1_n[:, None, :]
            u = np.sum(d_vec * gt_n[:, None, :], axis=-1)
            d2 = np.sum(d_vec * d_vec, axis=-1)
            rho_perp2 = np.maximum(d2 - u * u, 0.0)

            is_coax = exact_cylinder & (
                (np.abs(np.sum(tans_m[ni] * gt_n, axis=-1)) > 0.999)
                & (np.max(rho_perp2, axis=-1) < (0.05 * ap) ** 2)
            )

            i0_st, i1_st = analytic_inner_static(
                obs, p1_n[:, None, :], gt_n[:, None, :], ln[:, None], ap[:, None]
            )
            i0_st = (i0_st * inv4pi) / ln[:, None]
            i1_st = (i1_st * inv4pi) / ln[:, None]

            if np.any(is_coax):
                cx = np.where(is_coax)[0]
                u_c = u[cx]
                l_c = ln[cx, None]
                a_c = ap[cx, None]
                s1 = -u_c
                s2 = l_c - u_c
                c0_cyl = 1.0 / (4.0 * math.pi**2 * a_c)
                ln8a = np.log(8.0 * a_c)
                i0_sg = c0_cyl * (ln8a * l_c - _int_ln_abs(s1, s2))
                i1_sg = (
                    u_c * i0_sg
                    + c0_cyl
                    * (ln8a * 0.5 * (s2 * s2 - s1 * s1) - _int_x_ln_abs(s1, s2))
                ) / l_c
                u_sp = np.clip(u_c, 0.0, l_c)
                s_l = u_sp[:, :, None] * _XI_NEAR[None, None, :]
                s_r = (
                    u_sp[:, :, None]
                    + (l_c[:, :, None] - u_sp[:, :, None])
                    * _XI_NEAR[None, None, :]
                )
                rl = _cyl_remainder(
                    s_l - u_c[:, :, None],
                    a_c[:, :, None],
                    c0_cyl[:, :, None],
                )
                rr = _cyl_remainder(
                    s_r - u_c[:, :, None],
                    a_c[:, :, None],
                    c0_cyl[:, :, None],
                )
                i0_rm = u_sp * (rl @ _W_NEAR) + (l_c - u_sp) * (rr @ _W_NEAR)
                i1_rm = u_sp * np.sum(
                    _W_NEAR[None, None, :] * (s_l / l_c[:, :, None]) * rl,
                    axis=-1,
                ) + (l_c - u_sp) * np.sum(
                    _W_NEAR[None, None, :] * (s_r / l_c[:, :, None]) * rr,
                    axis=-1,
                )
                i0_st[cx] = (i0_sg + i0_rm) / l_c
                i1_st[cx] = (i1_sg + i1_rm) / l_c

            df = obs[:, :, None, :] - src[:, None, :, :]
            rn = np.sqrt(np.sum(df * df, axis=-1) + (ap[:, None, None] ** 2))
            g_sm = np.expm1(-1j * k * rn) * (inv4pi / rn)

            xi_c = np.clip(u / ln[:, None], 0.0, 1.0)
            kln = k_len_s[nj, None]
            sm_n = np.abs(kln) < 1.0e-3
            klns = np.where(sm_n, 1.0, kln)
            sn_all = np.sin(klns)

            g_st_pt = inv4pi / rn
            if np.any(is_coax):
                cx = np.where(is_coax)[0]
                zc = (_XI_NEAR[None, None, :] * ln[cx, None, None]) - u[cx, :, None]
                ac = ap[cx, None, None]
                az = np.abs(zc)
                ok = az > 1.0e-13 * ac
                mc = (4.0 * ac * ac) / (zc * zc + 4.0 * ac * ac)
                g_st_pt[cx] = np.where(
                    ok,
                    ellipk(np.minimum(mc, 1.0 - 1.0e-16))
                    / (2.0 * math.pi**2 * np.sqrt(zc * zc + 4.0 * ac * ac)),
                    0.0,
                )

            def _inner(
                fv: np.ndarray,
                fc: np.ndarray,
                dfc: np.ndarray,
                *,
                _xi_c: np.ndarray = xi_c,
                _i0: np.ndarray = i0_st,
                _i1: np.ndarray = i1_st,
                _g_st: np.ndarray = g_st_pt,
                _g_sm: np.ndarray = g_sm,
            ) -> np.ndarray:
                lin = (fc - dfc * _xi_c) * _i0 + dfc * _i1
                frem = fv[:, None, :] - (
                    fc[:, :, None]
                    + dfc[:, :, None]
                    * (_XI_NEAR[None, None, :] - _xi_c[:, :, None])
                )
                return (
                    lin
                    + np.einsum("q,cpq,cpq->cp", _W_NEAR, frem, _g_st)
                    + np.einsum("q,cq,cpq->cp", _W_NEAR, fv, _g_sm)
                )

            pm_c = np.where(
                sm_n, 1.0 - xi_c, np.sin(klns * (1.0 - xi_c)) / sn_all
            )
            pp_c = np.where(sm_n, xi_c, np.sin(klns * xi_c) / sn_all)
            dpm_c = np.where(
                sm_n, -1.0, -klns * np.cos(klns * (1.0 - xi_c)) / sn_all
            )
            dpp_c = np.where(
                sm_n, 1.0, klns * np.cos(klns * xi_c) / sn_all
            )
            ddpm_c = np.where(
                sm_n, 0.0, -(klns * klns) * np.sin(klns * (1.0 - xi_c)) / sn_all
            )
            ddpp_c = np.where(
                sm_n, 0.0, -(klns * klns) * np.sin(klns * xi_c) / sn_all
            )

            in_vm = _inner(pm_ns[nj], pm_c, dpm_c)
            in_vp = _inner(pp_ns[nj], pp_c, dpp_c)
            in_sm = _inner(dpm_ns[nj], dpm_c, ddpm_c)
            in_sp = _inner(dpp_ns[nj], dpp_c, ddpp_c)

            wm_o = _W_NEAR[None, :] * pm_nm[ni]
            wp_o = _W_NEAR[None, :] * pp_nm[ni]
            dm_o = _W_NEAR[None, :] * dpm_nm[ni]
            dp_o = _W_NEAR[None, :] * dpp_nm[ni]

            v00[ni, nj] = np.sum(wm_o * in_vm, axis=-1)
            v01[ni, nj] = np.sum(wm_o * in_vp, axis=-1)
            v10[ni, nj] = np.sum(wp_o * in_vm, axis=-1)
            v11[ni, nj] = np.sum(wp_o * in_vp, axis=-1)
            s00[ni, nj] = np.sum(dm_o * in_sm, axis=-1)
            s01[ni, nj] = np.sum(dm_o * in_sp, axis=-1)
            s10[ni, nj] = np.sum(dp_o * in_sm, axis=-1)
            s11[ni, nj] = np.sum(dp_o * in_sp, axis=-1)

    tan_dot = tans_m @ cur_tans_s.T
    c_v = 1j * omega * MU0 * np.outer(lengths_m, lengths_s) * tan_dot
    c_s = scalar_sign / (1j * omega * EPS0)

    z2 = np.empty((2 * nm, 2 * ns), dtype=np.complex128)
    z2[0::2, 0::2] = c_v * v00 + c_s * s00
    z2[0::2, 1::2] = c_v * v01 + c_s * s01
    z2[1::2, 0::2] = c_v * v10 + c_s * s10
    z2[1::2, 1::2] = c_v * v11 + c_s * s11
    return z2


def _check_pws_no_sommerfeld(model: DiscretizedModel) -> None:
    if (
        model.ground_mode == "real"
        and model.ground_impedance_mode == "sommerfeld"
    ):
        raise NotImplementedError(
            "Sommerfeld real-ground remainder is a dense global surface integral "
            "and is not supported by matrix-free / H-matrix PWS evaluators; "
            "use 'galerkin_pws' or 'gpu_metal' instead."
        )


def assemble_pws_segment_subblock(
    model: DiscretizedModel,
    obs_segs: np.ndarray,
    src_segs: np.ndarray,
    *,
    exact_cylinder: bool = True,
    include_ground: bool = True,
    include_skin: bool = True,
) -> np.ndarray:
    """Evaluate an arbitrary ``(2*M, 2*S)`` PWS half-segment impedance block.

    Matches :func:`assemble_pws_impedance` entry-for-entry for ``free``,
    ``perfect``, and ``real`` (``pec`` impedance mode) grounds, including
    exact cylindrical-surface static kernels and distributed Bessel wire
    skin-effect loss. Refuses Sommerfeld ground by name.
    """
    _check_pws_no_sommerfeld(model)
    obs = np.asarray(obs_segs, dtype=np.intp)
    src = np.asarray(src_segs, dtype=np.intp)
    nm = int(obs.size)
    ns = int(src.size)
    if nm == 0 or ns == 0:
        return np.zeros((2 * nm, 2 * ns), dtype=np.complex128)

    los, his, mids = model.los, model.his, model.mids
    tans, radii, lengths = model.tangents, model.radii, model.lengths
    k, omega = model.k, model.omega

    los_m = los[obs]
    his_m = his[obs]
    mids_m = mids[obs]
    tans_m = tans[obs]
    len_m = lengths[obs]
    rad_m = radii[obs]

    los_s = los[src]
    his_s = his[src]
    mids_s = mids[src]
    tans_s = tans[src]
    len_s = lengths[src]
    rad_s = radii[src]
    geom_tans_s = (his_s - los_s) / len_s[:, None]

    z2 = _pws_rect_segment_block(
        los_m, his_m, mids_m, tans_m, len_m, rad_m,
        los_s, his_s, mids_s, tans_s, geom_tans_s, len_s, rad_s,
        k, omega,
        scalar_sign=1.0,
        exact_cylinder=exact_cylinder,
    )

    pec_image = include_ground and (
        model.ground_mode == "perfect"
        or (model.ground_mode == "real" and model.ground_impedance_mode == "pec")
    )
    if pec_image:
        los_si = los_s * _IMAGE_FLIP
        his_si = his_s * _IMAGE_FLIP
        mids_si = mids_s * _IMAGE_FLIP
        cur_tans_si = tans_s * _IMAGE_TANGENT_FLIP
        geom_tans_si = (his_si - los_si) / len_s[:, None]
        z2 += _pws_rect_segment_block(
            los_m, his_m, mids_m, tans_m, len_m, rad_m,
            los_si, his_si, mids_si, cur_tans_si, geom_tans_si, len_s, rad_s,
            k, omega,
            scalar_sign=-1.0,
            exact_cylinder=False,
        )

    sigma_w = getattr(model, "wire_conductivity_s_per_m", None)
    if include_skin and sigma_w is not None and sigma_w > 0.0:
        order = np.argsort(src, kind="stable")
        src_sorted = src[order]
        pos = np.searchsorted(src_sorted, obs)
        in_range = pos < ns
        matched = np.zeros(nm, dtype=bool)
        matched[in_range] = src_sorted[pos[in_range]] == obs[in_range]
        eq_i = np.where(matched)[0]
        if eq_i.size > 0:
            eq_j = order[pos[eq_i]]
            s_eq = obs[eq_i]
            len_eq = lengths[s_eq]
            pm_q, pp_q, _, _, _ = pws_basis_eval(_XI_NEAR, k * len_eq)
            z_pm = wire_internal_impedance_per_m(radii[s_eq], omega, sigma_w) * len_eq
            m00 = np.sum(_W_NEAR[None, :] * pm_q * pm_q, axis=-1)
            m01 = np.sum(_W_NEAR[None, :] * pm_q * pp_q, axis=-1)
            m11 = np.sum(_W_NEAR[None, :] * pp_q * pp_q, axis=-1)
            z2[2 * eq_i, 2 * eq_j] += z_pm * m00
            z2[2 * eq_i, 2 * eq_j + 1] += z_pm * m01
            z2[2 * eq_i + 1, 2 * eq_j] += z_pm * m01
            z2[2 * eq_i + 1, 2 * eq_j + 1] += z_pm * m11
    return z2


@dataclass
class PwsBasisData:
    """Sparse PWS rooftop basis, end-cap border, and DOF geometry metadata."""

    n_segments: int
    m_orig: int
    n_caps: int
    m_total: int
    b_ext_csr: sp.csr_matrix
    b_ext_csc: sp.csc_matrix
    seg_avg_csr: sp.csr_matrix
    avg_w: np.ndarray
    z_cw: np.ndarray  # (n_caps, m_total)
    z_cc: np.ndarray  # (n_caps, n_caps)
    dof_segs: list[np.ndarray]
    dof_midpoints: np.ndarray  # (m_total, 3)
    dof_lo: np.ndarray  # (m_total, 3)
    dof_hi: np.ndarray  # (m_total, 3)
    load_rows: list[tuple[np.ndarray, np.ndarray, complex]]
    seg_inc_csc: sp.csc_matrix  # (n_segments, m_total) bool/float incidence

    def prepare_dofs(
        self, dofs: np.ndarray
    ) -> tuple[np.ndarray, sp.csc_matrix]:
        """Extract unique segments and local sparse basis for a DOF index array."""
        arr = np.asarray(dofs, dtype=np.intp)
        k_dof = int(arr.size)
        if k_dof == 0:
            return (
                np.empty(0, dtype=np.intp),
                sp.csc_matrix((0, 0), dtype=np.float64),
            )
        sub = self.b_ext_csc[:, arr]
        sub_coo = sub.tocoo()
        if sub_coo.nnz == 0:
            return (
                np.empty(0, dtype=np.intp),
                sp.csc_matrix((0, k_dof), dtype=np.float64),
            )
        seg_raw = sub_coo.row // 2
        side = sub_coo.row % 2
        uniq_segs, inv = np.unique(seg_raw, return_inverse=True)
        local_rows = 2 * inv + side
        b_local = sp.csc_matrix(
            (sub_coo.data, (local_rows, sub_coo.col)),
            shape=(2 * int(uniq_segs.size), k_dof),
            dtype=np.float64,
        )
        return uniq_segs, b_local

    def eval_dof_block(
        self,
        model: DiscretizedModel,
        p_dofs: np.ndarray,
        q_dofs: np.ndarray,
        *,
        exact_cylinder: bool = True,
        p_prepared: tuple[np.ndarray, sp.csc_matrix] | None = None,
        q_prepared: tuple[np.ndarray, sp.csc_matrix] | None = None,
    ) -> np.ndarray:
        """Evaluate exact ``(len(p_dofs), len(q_dofs))`` PWS DOF impedance block."""
        p_arr = np.asarray(p_dofs, dtype=np.intp)
        q_arr = np.asarray(q_dofs, dtype=np.intp)
        np_d = int(p_arr.size)
        nq_d = int(q_arr.size)
        if np_d == 0 or nq_d == 0:
            return np.zeros((np_d, nq_d), dtype=np.complex128)

        p_segs, p_b = (
            self.prepare_dofs(p_arr) if p_prepared is None else p_prepared
        )
        q_segs, q_b = (
            self.prepare_dofs(q_arr) if q_prepared is None else q_prepared
        )

        if p_segs.size > 0 and q_segs.size > 0:
            z2_sub = assemble_pws_segment_subblock(
                model, p_segs, q_segs, exact_cylinder=exact_cylinder
            )
            # (2*Ps, np_d)^T @ (2*Ps, 2*Qs) @ (2*Qs, nq_d)
            right = (q_b.T @ z2_sub.T).T
            out = np.asarray(p_b.T @ right, dtype=np.complex128)
        else:
            out = np.zeros((np_d, nq_d), dtype=np.complex128)

        if self.n_caps > 0:
            m_orig = self.m_orig
            p_cap_pos = np.where(p_arr >= m_orig)[0]
            q_cap_pos = np.where(q_arr >= m_orig)[0]
            p_cidx = p_arr[p_cap_pos] - m_orig if p_cap_pos.size else None
            q_cidx = q_arr[q_cap_pos] - m_orig if q_cap_pos.size else None
            if p_cap_pos.size > 0 and p_cidx is not None:
                out[p_cap_pos, :] += self.z_cw[np.ix_(p_cidx, q_arr)]
            if q_cap_pos.size > 0 and q_cidx is not None:
                out[:, q_cap_pos] += self.z_cw[np.ix_(q_cidx, p_arr)].T
            if (
                p_cap_pos.size > 0
                and q_cap_pos.size > 0
                and p_cidx is not None
                and q_cidx is not None
            ):
                out[np.ix_(p_cap_pos, q_cap_pos)] += self.z_cc[
                    np.ix_(p_cidx, q_cidx)
                ]

        if self.load_rows:
            for l_cols, l_vals, z_l in self.load_rows:
                p_mask = np.isin(p_arr, l_cols)
                q_mask = np.isin(q_arr, l_cols)
                if np.any(p_mask) and np.any(q_mask):
                    cmap = {int(c): float(v) for c, v in zip(l_cols, l_vals, strict=True)}
                    p_idx = np.where(p_mask)[0]
                    q_idx = np.where(q_mask)[0]
                    wp = np.array([cmap[int(p_arr[i])] for i in p_idx], dtype=np.float64)
                    wq = np.array([cmap[int(q_arr[j])] for j in q_idx], dtype=np.float64)
                    out[np.ix_(p_idx, q_idx)] += z_l * np.outer(wp, wq)
        return out


def build_pws_basis_and_caps(
    model: DiscretizedModel, *, end_caps: bool = True
) -> PwsBasisData:
    """Build sparse PWS rooftop basis, compact end-cap border, and DOF metadata.

    Never materializes the ``(2N, 2N)`` or ``(M, M)`` impedance matrices.
    """
    _check_pws_no_sommerfeld(model)
    n = model.n_segments
    k, omega = model.k, model.omega
    los, his, mids = model.los, model.his, model.mids
    radii, lengths = model.radii, model.lengths

    basis_b0 = build_rooftop_basis(model)
    m_orig = int(basis_b0.shape[1])
    _, _, dpm_q, dpp_q, avg_w = pws_basis_eval(_XI_NEAR, k * lengths)

    if m_orig == 0:
        empty_f = sp.csc_matrix((2 * n, 0), dtype=np.float64)
        empty_s = sp.csr_matrix((n, 0), dtype=np.float64)
        return PwsBasisData(
            n_segments=n,
            m_orig=0,
            n_caps=0,
            m_total=0,
            b_ext_csr=empty_f.tocsr(),
            b_ext_csc=empty_f,
            seg_avg_csr=empty_s,
            avg_w=avg_w,
            z_cw=np.zeros((0, 0), dtype=np.complex128),
            z_cc=np.zeros((0, 0), dtype=np.complex128),
            dof_segs=[],
            dof_midpoints=np.zeros((0, 3), dtype=np.float64),
            dof_lo=np.zeros((0, 3), dtype=np.float64),
            dof_hi=np.zeros((0, 3), dtype=np.float64),
            load_rows=[],
            seg_inc_csc=empty_s.tocsc(),
        )

    if end_caps:
        row_nz = np.any(np.abs(basis_b0) > 0.0, axis=1)
        free_rows = np.where(~row_nz)[0]
    else:
        free_rows = np.empty(0, dtype=np.intp)
    n_caps = int(free_rows.size)
    m_total = m_orig + n_caps

    r0, c0 = np.nonzero(basis_b0)
    v0 = basis_b0[r0, c0]
    if n_caps > 0:
        rc = free_rows.astype(np.intp)
        cc = m_orig + np.arange(n_caps, dtype=np.intp)
        vc = np.ones(n_caps, dtype=np.float64)
        rows_all = np.concatenate([r0, rc])
        cols_all = np.concatenate([c0, cc])
        vals_all = np.concatenate([v0, vc])
    else:
        rows_all, cols_all, vals_all = r0, c0, v0

    b_ext_csc = sp.csc_matrix(
        (vals_all, (rows_all, cols_all)),
        shape=(2 * n, m_total),
        dtype=np.float64,
    )
    b_ext_csr = b_ext_csc.tocsr()

    seg_rows = rows_all // 2
    seg_vals = avg_w[seg_rows] * vals_all
    seg_avg_csr = sp.csr_matrix(
        (seg_vals, (seg_rows, cols_all)),
        shape=(n, m_total),
        dtype=np.float64,
    )

    # Incidence matrix (segment, dof) for RCM DOF reordering
    inc_pairs = np.unique(
        np.column_stack([seg_rows, cols_all]), axis=0
    )
    seg_inc_csc = sp.csc_matrix(
        (np.ones(inc_pairs.shape[0], dtype=np.float64),
         (inc_pairs[:, 0], inc_pairs[:, 1])),
        shape=(n, m_total),
        dtype=np.float64,
    )

    # Compact end-cap border matrices (z_cw: n_caps x m_total, z_cc: n_caps x n_caps)
    z_cw = np.zeros((n_caps, m_total), dtype=np.complex128)
    z_cc = np.zeros((n_caps, n_caps), dtype=np.complex128)
    if n_caps > 0:
        pec_image = model.ground_mode == "perfect" or (
            model.ground_mode == "real" and model.ground_impedance_mode == "pec"
        )
        img_cap_scale: complex | None = -1.0 if pec_image else None

        cap_segs = free_rows // 2
        cap_sides = free_rows % 2
        cap_rc = np.where(cap_sides[:, None] == 0, los[cap_segs], his[cap_segs])
        cap_a = radii[cap_segs]
        cap_qs = np.where(cap_sides == 0, 1.0, -1.0)

        pts_seg = los[:, None, :] + _XI_NEAR[None, :, None] * (his - los)[:, None, :]
        dpm_w = dpm_q * _W_NEAR[None, :]
        dpp_w = dpp_q * _W_NEAR[None, :]
        c_sca = 1.0 / (1j * omega * 4.0 * math.pi * EPS0)

        def _cap_accum(
            rc_src: np.ndarray,
            qs_src: np.ndarray,
            scale_c: complex,
            *,
            is_image: bool,
        ) -> None:
            chunk = 64
            for i0 in range(0, n_caps, chunk):
                i1 = min(i0 + chunk, n_caps)
                nc = i1 - i0
                z_cs = np.zeros((nc, 2 * n), dtype=np.complex128)
                diff_c = pts_seg[None, :, :, :] - rc_src[i0:i1, None, None, :]
                dist_c = np.sqrt(
                    np.sum(diff_c * diff_c, axis=-1) + radii[None, :, None] ** 2
                )
                g_c = np.exp(-1j * k * dist_c) / np.maximum(dist_c, 1.0e-12)
                z_cs[:, 0::2] = (
                    (c_sca * scale_c)
                    * cap_qs[i0:i1, None]
                    * np.sum(g_c * dpm_w[None, :, :], axis=-1)
                )
                z_cs[:, 1::2] = (
                    (c_sca * scale_c)
                    * cap_qs[i0:i1, None]
                    * np.sum(g_c * dpp_w[None, :, :], axis=-1)
                )
                if not is_image:
                    for ci_loc in range(nc):
                        ci = i0 + ci_loc
                        s = int(cap_segs[ci])
                        im_val, ip_val = _exact_self_cap_wall(
                            float(cap_a[ci]),
                            float(lengths[s]),
                            k,
                            int(cap_sides[ci]),
                            pws=True,
                        )
                        z_cs[ci_loc, 2 * s] = (
                            (c_sca * scale_c) * cap_qs[ci] * im_val
                        )
                        z_cs[ci_loc, 2 * s + 1] = (
                            (c_sca * scale_c) * cap_qs[ci] * ip_val
                        )
                z_cw[i0:i1, :] += z_cs @ b_ext_csc

            dcc = np.linalg.norm(
                cap_rc[:, None, :] - rc_src[None, :, :], axis=-1
            )
            a_pair = 0.5 * (cap_a[:, None] + cap_a[None, :])
            g_cc = np.exp(-1j * k * dcc) / np.maximum(dcc, a_pair)
            if not is_image:
                diag = np.arange(n_caps)
                g_cc[diag, diag] = (16.0 / (3.0 * math.pi * cap_a)) - 1j * k
            z_cc[:] += (c_sca * scale_c) * np.outer(cap_qs, qs_src) * g_cc

        _cap_accum(cap_rc, cap_qs, 1.0, is_image=False)
        if img_cap_scale is not None and abs(img_cap_scale) > 0.0:
            _cap_accum(
                cap_rc * _IMAGE_FLIP, cap_qs, img_cap_scale, is_image=True
            )

    # Per-DOF geometry metadata for spatial H-matrix clustering
    indptr = b_ext_csc.indptr
    indices = b_ext_csc.indices
    dof_segs: list[np.ndarray] = []
    dof_midpoints = np.zeros((m_total, 3), dtype=np.float64)
    dof_lo = np.zeros((m_total, 3), dtype=np.float64)
    dof_hi = np.zeros((m_total, 3), dtype=np.float64)
    for d in range(m_total):
        r_d = indices[indptr[d] : indptr[d + 1]]
        s_d = np.unique(r_d // 2)
        dof_segs.append(s_d)
        if s_d.size > 0:
            pts = np.vstack([los[s_d], his[s_d]])
            dof_lo[d] = pts.min(axis=0)
            dof_hi[d] = pts.max(axis=0)
            if d >= m_orig:
                ci = d - m_orig
                dof_midpoints[d] = (
                    los[cap_segs[ci]] if cap_sides[ci] == 0 else his[cap_segs[ci]]
                )
            else:
                dof_midpoints[d] = mids[s_d].mean(axis=0)

    load_rows: list[tuple[np.ndarray, np.ndarray, complex]] = []
    for ld in model.loads:
        row = seg_avg_csr.getrow(ld.segment)
        if row.nnz > 0:
            load_rows.append(
                (row.indices.astype(np.intp, copy=True),
                 row.data.astype(np.float64, copy=True),
                 complex(ld.impedance))
            )

    return PwsBasisData(
        n_segments=n,
        m_orig=m_orig,
        n_caps=n_caps,
        m_total=m_total,
        b_ext_csr=b_ext_csr,
        b_ext_csc=b_ext_csc,
        seg_avg_csr=seg_avg_csr,
        avg_w=avg_w,
        z_cw=z_cw,
        z_cc=z_cc,
        dof_segs=dof_segs,
        dof_midpoints=dof_midpoints,
        dof_lo=dof_lo,
        dof_hi=dof_hi,
        load_rows=load_rows,
        seg_inc_csc=seg_inc_csc,
    )


__all__ = [
    "FORMULATION_PWS_ID",
    "PwsBasisData",
    "assemble_pws_impedance",
    "assemble_pws_segment_blocks",
    "assemble_pws_segment_subblock",
    "build_pws_basis_and_caps",
    "pws_basis_eval",
]
