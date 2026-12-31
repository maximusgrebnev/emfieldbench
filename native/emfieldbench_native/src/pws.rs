//! Fused multi-threaded FP64 Piecewise-Sinusoidal (PWS) Galerkin segment-block
//! impedance assembly (`AFB-EFIE-PWS-3.0`) — both full square `(2N, 2N)` and
//! arbitrary rectangular `(2*nm, 2*ns)` sub-blocks for `matrix_free` & `hmat`.
//!
//! Matches `emfieldbench.formulation.pws.assemble_pws_segment_blocks` and
//! `_pws_rect_segment_block` to `< 1e-13` relative accuracy with zero `(nm, ns)`
//! scratch allocations and full IEEE FP64 Gauss-AGM `ellipk(m)`.

use std::f64::consts::{FRAC_PI_2, PI};

use crate::pool::{parallel_for_chunks, SyncMutPtr};

const NEAR_FACTOR: f64 = 4.5;
const INV_4PI: f64 = 1.0 / (4.0 * PI);
const TWO_PI_SQ: f64 = 2.0 * PI * PI;
const FOUR_PI_SQ: f64 = 4.0 * PI * PI;

const XI_FAR: [f64; 2] = [2.11324865405187134e-01, 7.88675134594812866e-01];
const W_FAR: [f64; 2] = [0.5, 0.5];

const XI_NEAR: [f64; 8] = [
    1.98550717512319119e-02,
    1.01666761293186636e-01,
    2.37233795041835505e-01,
    4.08282678752175054e-01,
    5.91717321247824946e-01,
    7.62766204958164495e-01,
    8.98333238706813364e-01,
    9.80144928248768088e-01,
];

const W_NEAR: [f64; 8] = [
    5.06142681451882612e-02,
    1.11190517226687227e-01,
    1.56853322938943579e-01,
    1.81341891689180912e-01,
    1.81341891689180912e-01,
    1.56853322938943579e-01,
    1.11190517226687227e-01,
    5.06142681451882612e-02,
];

/// Complete elliptic integral of the first kind `K(m)` via Gauss AGM (~5 iters, full FP64).
#[inline(always)]
fn ellipk(m: f64) -> f64 {
    let m_clamped = m.min(1.0 - 1.0e-16).max(0.0);
    let mut a = 1.0_f64;
    let mut b = (1.0 - m_clamped).sqrt();
    if b <= 0.0 {
        return f64::INFINITY;
    }
    for _ in 0..16 {
        let next_a = 0.5 * (a + b);
        let next_b = (a * b).sqrt();
        if (a - b).abs() <= 1.0e-15 * a {
            a = next_a;
            break;
        }
        a = next_a;
        b = next_b;
    }
    FRAC_PI_2 / a
}

#[inline(always)]
fn int_ln_abs(a_lo: f64, b_hi: f64) -> f64 {
    let f = |x: f64| -> f64 {
        let ax = x.abs();
        if ax > 0.0 {
            x * ax.max(1.0e-300).ln() - x
        } else {
            0.0
        }
    };
    f(b_hi) - f(a_lo)
}

#[inline(always)]
fn int_x_ln_abs(a_lo: f64, b_hi: f64) -> f64 {
    let f = |x: f64| -> f64 {
        let ax = x.abs();
        if ax > 0.0 {
            0.5 * x * x * ax.max(1.0e-300).ln() - 0.25 * x * x
        } else {
            0.0
        }
    };
    f(b_hi) - f(a_lo)
}

#[inline(always)]
fn cyl_remainder(z: f64, a: f64, c0: f64) -> f64 {
    let az = z.abs();
    if az <= 1.0e-13 * a {
        return 0.0;
    }
    let denom_sq = z * z + 4.0 * a * a;
    let m_val = (4.0 * a * a) / denom_sq;
    let g_c = ellipk(m_val) / (TWO_PI_SQ * denom_sq.sqrt());
    let g_s = c0 * (8.0 * a / az.max(1.0e-300)).ln();
    g_c - g_s
}

#[inline(always)]
fn eval_basis_val(xi: f64, kl: f64) -> (f64, f64, f64, f64) {
    if kl.abs() < 1.0e-3 {
        (1.0 - xi, xi, -1.0, 1.0)
    } else {
        let s_all = kl.sin();
        let inv_s = 1.0 / s_all;
        let pm = (kl * (1.0 - xi)).sin() * inv_s;
        let pp = (kl * xi).sin() * inv_s;
        let dpm = -kl * (kl * (1.0 - xi)).cos() * inv_s;
        let dpp = kl * (kl * xi).cos() * inv_s;
        (pm, pp, dpm, dpp)
    }
}

struct SegPrep {
    xp_far: Vec<[[f64; 3]; 2]>,
    xp_near: Vec<[[f64; 3]; 8]>,
    pm_f: Vec<[f64; 2]>,
    pp_f: Vec<[f64; 2]>,
    dpm_f: Vec<[f64; 2]>,
    dpp_f: Vec<[f64; 2]>,
    pm_n: Vec<[f64; 8]>,
    pp_n: Vec<[f64; 8]>,
    dpm_n: Vec<[f64; 8]>,
    dpp_n: Vec<[f64; 8]>,
    geom_tans: Vec<[f64; 3]>,
}

fn prep_segments(los: &[f64], his: &[f64], lengths: &[f64], n: usize, k: f64) -> SegPrep {
    let mut xp_far = vec![[[0.0_f64; 3]; 2]; n];
    let mut xp_near = vec![[[0.0_f64; 3]; 8]; n];
    let mut pm_f = vec![[0.0_f64; 2]; n];
    let mut pp_f = vec![[0.0_f64; 2]; n];
    let mut dpm_f = vec![[0.0_f64; 2]; n];
    let mut dpp_f = vec![[0.0_f64; 2]; n];
    let mut pm_n = vec![[0.0_f64; 8]; n];
    let mut pp_n = vec![[0.0_f64; 8]; n];
    let mut dpm_n = vec![[0.0_f64; 8]; n];
    let mut dpp_n = vec![[0.0_f64; 8]; n];
    let mut geom_tans = vec![[0.0_f64; 3]; n];

    for i in 0..n {
        let len = lengths[i];
        let inv_l = 1.0 / len;
        let lo = [los[3 * i], los[3 * i + 1], los[3 * i + 2]];
        let hi = [his[3 * i], his[3 * i + 1], his[3 * i + 2]];
        let d = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        geom_tans[i] = [d[0] * inv_l, d[1] * inv_l, d[2] * inv_l];

        let kl = k * len;
        for q in 0..2 {
            let xi = XI_FAR[q];
            xp_far[i][q] = [lo[0] + xi * d[0], lo[1] + xi * d[1], lo[2] + xi * d[2]];
            let (pm, pp, dpm, dpp) = eval_basis_val(xi, kl);
            pm_f[i][q] = pm;
            pp_f[i][q] = pp;
            dpm_f[i][q] = dpm;
            dpp_f[i][q] = dpp;
        }
        for q in 0..8 {
            let xi = XI_NEAR[q];
            xp_near[i][q] = [lo[0] + xi * d[0], lo[1] + xi * d[1], lo[2] + xi * d[2]];
            let (pm, pp, dpm, dpp) = eval_basis_val(xi, kl);
            pm_n[i][q] = pm;
            pp_n[i][q] = pp;
            dpm_n[i][q] = dpm;
            dpp_n[i][q] = dpp;
        }
    }

    SegPrep {
        xp_far,
        xp_near,
        pm_f,
        pp_f,
        dpm_f,
        dpp_f,
        pm_n,
        pp_n,
        dpm_n,
        dpp_n,
        geom_tans,
    }
}

/// Assemble an arbitrary rectangular `(2*nm, 2*ns)` complex128 PWS half-segment block.
#[allow(clippy::too_many_arguments)]
pub fn assemble_pws_rect_blocks_impl(
    los_m: &[f64],
    his_m: &[f64],
    mids_m: &[f64],
    tans_m: &[f64],
    lengths_m: &[f64],
    radii_m: &[f64],
    nm: usize,
    los_s: &[f64],
    his_s: &[f64],
    mids_s: &[f64],
    cur_tans_s: &[f64],
    lengths_s: &[f64],
    radii_s: &[f64],
    ns: usize,
    k: f64,
    omega: f64,
    scalar_sign: f64,
    exact_cylinder: bool,
    mu0: f64,
    eps0: f64,
    n_threads: usize,
    z2_out: &mut [f64],
) {
    assemble_pws_rect_blocks_core(
        los_m,
        his_m,
        mids_m,
        tans_m,
        lengths_m,
        radii_m,
        nm,
        los_s,
        his_s,
        mids_s,
        cur_tans_s,
        lengths_s,
        radii_s,
        ns,
        k,
        omega,
        scalar_sign,
        exact_cylinder,
        mu0,
        eps0,
        n_threads,
        false,
        z2_out,
    );
}

/// Overwrite only near pairs (`d_mid < NEAR_FACTOR * max(len_i, len_j)`) in an
/// already-populated `(2N, 2N)` PWS half-segment matrix (used by hybrid GPU
/// backends `gpu_metal` and `gpu_dense` to eliminate Python near-pair overhead).
#[allow(clippy::too_many_arguments)]
pub fn overwrite_pws_near_pairs_impl(
    los: &[f64],
    his: &[f64],
    mids: &[f64],
    tans: &[f64],
    los_s: &[f64],
    his_s: &[f64],
    mids_s: &[f64],
    cur_tans_s: &[f64],
    lengths: &[f64],
    radii: &[f64],
    n: usize,
    k: f64,
    omega: f64,
    scalar_sign: f64,
    exact_cylinder: bool,
    mu0: f64,
    eps0: f64,
    n_threads: usize,
    z2_inout: &mut [f64],
) {
    assemble_pws_rect_blocks_core(
        los,
        his,
        mids,
        tans,
        lengths,
        radii,
        n,
        los_s,
        his_s,
        mids_s,
        cur_tans_s,
        lengths,
        radii,
        n,
        k,
        omega,
        scalar_sign,
        exact_cylinder,
        mu0,
        eps0,
        n_threads,
        true,
        z2_inout,
    );
}

#[allow(clippy::too_many_arguments)]
fn assemble_pws_rect_blocks_core(
    los_m: &[f64],
    his_m: &[f64],
    mids_m: &[f64],
    tans_m: &[f64],
    lengths_m: &[f64],
    radii_m: &[f64],
    nm: usize,
    los_s: &[f64],
    his_s: &[f64],
    mids_s: &[f64],
    cur_tans_s: &[f64],
    lengths_s: &[f64],
    radii_s: &[f64],
    ns: usize,
    k: f64,
    omega: f64,
    scalar_sign: f64,
    exact_cylinder: bool,
    mu0: f64,
    eps0: f64,
    n_threads: usize,
    near_only: bool,
    z2_out: &mut [f64],
) {
    if nm == 0 || ns == 0 {
        return;
    }

    let prep_m = prep_segments(los_m, his_m, lengths_m, nm, k);
    let prep_s = prep_segments(los_s, his_s, lengths_s, ns, k);

    let cs_im = -scalar_sign / (omega * eps0);
    let row_stride = 4 * ns; // 2*ns complex128 entries = 4*ns f64s per row
    let z_ptr = SyncMutPtr(z2_out.as_mut_ptr());

    // Only parallelize when total work justifies thread-scope dispatch
    let eff_threads = if nm * ns < 1024 { 1 } else { n_threads.max(1) };
    let chunk = (nm / (eff_threads * 4)).clamp(1, 32);

    parallel_for_chunks(nm, chunk, eff_threads, |r0, r1| {
        for i in r0..r1 {
            let len_i = lengths_m[i];
            let rad_i = radii_m[i];
            let mid_i = [mids_m[3 * i], mids_m[3 * i + 1], mids_m[3 * i + 2]];
            let tan_i = [tans_m[3 * i], tans_m[3 * i + 1], tans_m[3 * i + 2]];
            let xfm = &prep_m.xp_far[i];
            let xnm = &prep_m.xp_near[i];

            let (row0, row1) = unsafe {
                let p0 = z_ptr.as_ptr().add((2 * i) * row_stride);
                let p1 = z_ptr.as_ptr().add((2 * i + 1) * row_stride);
                (
                    std::slice::from_raw_parts_mut(p0, row_stride),
                    std::slice::from_raw_parts_mut(p1, row_stride),
                )
            };

            for j in 0..ns {
                let len_j = lengths_s[j];
                let rad_j = radii_s[j];
                let dxm = mid_i[0] - mids_s[3 * j];
                let dym = mid_i[1] - mids_s[3 * j + 1];
                let dzm = mid_i[2] - mids_s[3 * j + 2];
                let d_mid2 = dxm * dxm + dym * dym + dzm * dzm;
                let thresh = NEAR_FACTOR * len_i.max(len_j);
                if near_only && d_mid2 >= thresh * thresh {
                    continue;
                }

                let tan_j = [cur_tans_s[3 * j], cur_tans_s[3 * j + 1], cur_tans_s[3 * j + 2]];
                let tan_dot = tan_i[0] * tan_j[0] + tan_i[1] * tan_j[1] + tan_i[2] * tan_j[2];
                let cv_im = omega * mu0 * len_i * len_j * tan_dot;

                let (
                    v00_re, v00_im, v01_re, v01_im, v10_re, v10_im, v11_re, v11_im,
                    s00_re, s00_im, s01_re, s01_im, s10_re, s10_im, s11_re, s11_im,
                ) = if d_mid2 >= thresh * thresh {
                    let a2 = rad_i * rad_j;
                    let xfn = &prep_s.xp_far[j];
                    let mut v00_r = 0.0; let mut v00_i = 0.0;
                    let mut v01_r = 0.0; let mut v01_i = 0.0;
                    let mut v10_r = 0.0; let mut v10_i = 0.0;
                    let mut v11_r = 0.0; let mut v11_i = 0.0;
                    let mut s00_r = 0.0; let mut s00_i = 0.0;
                    let mut s01_r = 0.0; let mut s01_i = 0.0;
                    let mut s10_r = 0.0; let mut s10_i = 0.0;
                    let mut s11_r = 0.0; let mut s11_i = 0.0;

                    for p in 0..2 {
                        let wp = W_FAR[p];
                        let wm_p = wp * prep_m.pm_f[i][p];
                        let wp_p = wp * prep_m.pp_f[i][p];
                        let dm_p = wp * prep_m.dpm_f[i][p];
                        let dp_p = wp * prep_m.dpp_f[i][p];
                        let xm = xfm[p];
                        for q in 0..2 {
                            let wq = W_FAR[q];
                            let wm_q = wq * prep_s.pm_f[j][q];
                            let wp_q = wq * prep_s.pp_f[j][q];
                            let dm_q = wq * prep_s.dpm_f[j][q];
                            let dp_q = wq * prep_s.dpp_f[j][q];
                            let xn = xfn[q];
                            let dx = xm[0] - xn[0];
                            let dy = xm[1] - xn[1];
                            let dz = xm[2] - xn[2];
                            let r = (dx * dx + dy * dy + dz * dz + a2).sqrt();
                            let (sk, ck) = (-k * r).sin_cos();
                            let inv_r = INV_4PI / r;
                            let g_r = ck * inv_r;
                            let g_i = sk * inv_r;

                            let w00 = wm_p * wm_q; v00_r += w00 * g_r; v00_i += w00 * g_i;
                            let w01 = wm_p * wp_q; v01_r += w01 * g_r; v01_i += w01 * g_i;
                            let w10 = wp_p * wm_q; v10_r += w10 * g_r; v10_i += w10 * g_i;
                            let w11 = wp_p * wp_q; v11_r += w11 * g_r; v11_i += w11 * g_i;

                            let u00 = dm_p * dm_q; s00_r += u00 * g_r; s00_i += u00 * g_i;
                            let u01 = dm_p * dp_q; s01_r += u01 * g_r; s01_i += u01 * g_i;
                            let u10 = dp_p * dm_q; s10_r += u10 * g_r; s10_i += u10 * g_i;
                            let u11 = dp_p * dp_q; s11_r += u11 * g_r; s11_i += u11 * g_i;
                        }
                    }
                    (
                        v00_r, v00_i, v01_r, v01_i, v10_r, v10_i, v11_r, v11_i,
                        s00_r, s00_i, s01_r, s01_i, s10_r, s10_i, s11_r, s11_i,
                    )
                } else {
                    let p1_n = [los_s[3 * j], los_s[3 * j + 1], los_s[3 * j + 2]];
                    let gt_n = prep_s.geom_tans[j];
                    let ap = (rad_i * rad_j).sqrt();
                    let ap2 = ap * ap;
                    let xnn = &prep_s.xp_near[j];

                    let mut u_arr = [0.0_f64; 8];
                    let mut rho_perp2_arr = [0.0_f64; 8];
                    let mut max_rp2 = 0.0_f64;
                    for p in 0..8 {
                        let dx = xnm[p][0] - p1_n[0];
                        let dy = xnm[p][1] - p1_n[1];
                        let dz = xnm[p][2] - p1_n[2];
                        let u = dx * gt_n[0] + dy * gt_n[1] + dz * gt_n[2];
                        let d2 = dx * dx + dy * dy + dz * dz;
                        let rp2 = (d2 - u * u).max(0.0);
                        u_arr[p] = u;
                        rho_perp2_arr[p] = rp2;
                        if rp2 > max_rp2 {
                            max_rp2 = rp2;
                        }
                    }

                    let cos_coax =
                        (tan_i[0] * gt_n[0] + tan_i[1] * gt_n[1] + tan_i[2] * gt_n[2]).abs();
                    let is_coax = exact_cylinder
                        && cos_coax > 0.999
                        && max_rp2 < (0.05 * ap) * (0.05 * ap);

                    let kl_n = k * len_j;
                    let sm_n = kl_n.abs() < 1.0e-3;
                    let kl_ns = if sm_n { 1.0 } else { kl_n };
                    let inv_sn_all = if sm_n { 1.0 } else { 1.0 / kl_ns.sin() };
                    let inv_len_j = 1.0 / len_j;

                    let c0_cyl = 1.0 / (FOUR_PI_SQ * ap);
                    let ln8a = (8.0 * ap).ln();

                    let mut v00_r = 0.0; let mut v00_i = 0.0;
                    let mut v01_r = 0.0; let mut v01_i = 0.0;
                    let mut v10_r = 0.0; let mut v10_i = 0.0;
                    let mut v11_r = 0.0; let mut v11_i = 0.0;
                    let mut s00_r = 0.0; let mut s00_i = 0.0;
                    let mut s01_r = 0.0; let mut s01_i = 0.0;
                    let mut s10_r = 0.0; let mut s10_i = 0.0;
                    let mut s11_r = 0.0; let mut s11_i = 0.0;

                    let pmn_j = &prep_s.pm_n[j];
                    let ppn_j = &prep_s.pp_n[j];
                    let dpmn_j = &prep_s.dpm_n[j];
                    let dppn_j = &prep_s.dpp_n[j];

                    for p in 0..8 {
                        let u = u_arr[p];
                        let (i0_st, i1_st) = if !is_coax {
                            let d_perp2 = rho_perp2_arr[p] + ap2;
                            let d_perp = d_perp2.sqrt();
                            let s1 = -u;
                            let s2 = len_j - u;
                            let r1 = (s1 * s1 + d_perp2).sqrt();
                            let r2 = (s2 * s2 + d_perp2).sqrt();
                            let i0_raw = (s2 / d_perp).asinh() - (s1 / d_perp).asinh();
                            let i1_raw = ((r2 - r1) + u * i0_raw) * inv_len_j;
                            ((i0_raw * INV_4PI) * inv_len_j, (i1_raw * INV_4PI) * inv_len_j)
                        } else {
                            let s1 = -u;
                            let s2 = len_j - u;
                            let i0_sg = c0_cyl * (ln8a * len_j - int_ln_abs(s1, s2));
                            let i1_sg = (u * i0_sg
                                + c0_cyl
                                    * (ln8a * 0.5 * (s2 * s2 - s1 * s1)
                                        - int_x_ln_abs(s1, s2)))
                                * inv_len_j;
                            let u_sp = u.clamp(0.0, len_j);
                            let rem_r = len_j - u_sp;
                            let mut i0_rm = 0.0_f64;
                            let mut i1_rm = 0.0_f64;
                            for q in 0..8 {
                                let wq = W_NEAR[q];
                                let sl = u_sp * XI_NEAR[q];
                                let sr = u_sp + rem_r * XI_NEAR[q];
                                let rl = cyl_remainder(sl - u, ap, c0_cyl);
                                let rr = cyl_remainder(sr - u, ap, c0_cyl);
                                i0_rm += wq * (u_sp * rl + rem_r * rr);
                                i1_rm += wq
                                    * (u_sp * (sl * inv_len_j) * rl
                                        + rem_r * (sr * inv_len_j) * rr);
                            }
                            ((i0_sg + i0_rm) * inv_len_j, (i1_sg + i1_rm) * inv_len_j)
                        };

                        let xi_c = (u * inv_len_j).clamp(0.0, 1.0);
                        let (pm_c, pp_c, dpm_c, dpp_c, ddpm_c, ddpp_c) = if sm_n {
                            (1.0 - xi_c, xi_c, -1.0, 1.0, 0.0, 0.0)
                        } else {
                            let a_m = kl_ns * (1.0 - xi_c);
                            let a_p = kl_ns * xi_c;
                            let (sm_v, cm_v) = a_m.sin_cos();
                            let (sp_v, cp_v) = a_p.sin_cos();
                            let kl2 = kl_ns * kl_ns;
                            (
                                sm_v * inv_sn_all,
                                sp_v * inv_sn_all,
                                -kl_ns * cm_v * inv_sn_all,
                                kl_ns * cp_v * inv_sn_all,
                                -kl2 * sm_v * inv_sn_all,
                                -kl2 * sp_v * inv_sn_all,
                            )
                        };

                        let mut in_vm_r = (pm_c - dpm_c * xi_c) * i0_st + dpm_c * i1_st;
                        let mut in_vm_i = 0.0_f64;
                        let mut in_vp_r = (pp_c - dpp_c * xi_c) * i0_st + dpp_c * i1_st;
                        let mut in_vp_i = 0.0_f64;
                        let mut in_sm_r = (dpm_c - ddpm_c * xi_c) * i0_st + ddpm_c * i1_st;
                        let mut in_sm_i = 0.0_f64;
                        let mut in_sp_r = (dpp_c - ddpp_c * xi_c) * i0_st + ddpp_c * i1_st;
                        let mut in_sp_i = 0.0_f64;

                        let obs = xnm[p];
                        for q in 0..8 {
                            let wq = W_NEAR[q];
                            let src = xnn[q];
                            let dx = obs[0] - src[0];
                            let dy = obs[1] - src[1];
                            let dz = obs[2] - src[2];
                            let rn = (dx * dx + dy * dy + dz * dz + ap2).sqrt();
                            let inv_rn = INV_4PI / rn;
                            let (sh, ch) = (0.5 * k * rn).sin_cos();
                            let g_sm_r = (-2.0 * sh * sh) * inv_rn;
                            let g_sm_i = (-2.0 * sh * ch) * inv_rn;

                            let g_st = if is_coax {
                                let zc = XI_NEAR[q] * len_j - u;
                                let az = zc.abs();
                                if az > 1.0e-13 * ap {
                                    let denom_sq = zc * zc + 4.0 * ap2;
                                    let mc = (4.0 * ap2) / denom_sq;
                                    ellipk(mc) / (TWO_PI_SQ * denom_sq.sqrt())
                                } else {
                                    0.0
                                }
                            } else {
                                inv_rn
                            };

                            let dxi = XI_NEAR[q] - xi_c;
                            let wg_st = wq * g_st;
                            let wg_sm_r = wq * g_sm_r;
                            let wg_sm_i = wq * g_sm_i;

                            let f_vm = pmn_j[q];
                            let rem_vm = f_vm - (pm_c + dpm_c * dxi);
                            in_vm_r += wg_st * rem_vm + wg_sm_r * f_vm;
                            in_vm_i += wg_sm_i * f_vm;

                            let f_vp = ppn_j[q];
                            let rem_vp = f_vp - (pp_c + dpp_c * dxi);
                            in_vp_r += wg_st * rem_vp + wg_sm_r * f_vp;
                            in_vp_i += wg_sm_i * f_vp;

                            let f_sm = dpmn_j[q];
                            let rem_sm = f_sm - (dpm_c + ddpm_c * dxi);
                            in_sm_r += wg_st * rem_sm + wg_sm_r * f_sm;
                            in_sm_i += wg_sm_i * f_sm;

                            let f_sp = dppn_j[q];
                            let rem_sp = f_sp - (dpp_c + ddpp_c * dxi);
                            in_sp_r += wg_st * rem_sp + wg_sm_r * f_sp;
                            in_sp_i += wg_sm_i * f_sp;
                        }

                        let wp = W_NEAR[p];
                        let wm_o = wp * prep_m.pm_n[i][p];
                        let wp_o = wp * prep_m.pp_n[i][p];
                        let dm_o = wp * prep_m.dpm_n[i][p];
                        let dp_o = wp * prep_m.dpp_n[i][p];

                        v00_r += wm_o * in_vm_r; v00_i += wm_o * in_vm_i;
                        v01_r += wm_o * in_vp_r; v01_i += wm_o * in_vp_i;
                        v10_r += wp_o * in_vm_r; v10_i += wp_o * in_vm_i;
                        v11_r += wp_o * in_vp_r; v11_i += wp_o * in_vp_i;

                        s00_r += dm_o * in_sm_r; s00_i += dm_o * in_sm_i;
                        s01_r += dm_o * in_sp_r; s01_i += dm_o * in_sp_i;
                        s10_r += dp_o * in_sm_r; s10_i += dp_o * in_sm_i;
                        s11_r += dp_o * in_sp_r; s11_i += dp_o * in_sp_i;
                    }

                    (
                        v00_r, v00_i, v01_r, v01_i, v10_r, v10_i, v11_r, v11_i,
                        s00_r, s00_i, s01_r, s01_i, s10_r, s10_i, s11_r, s11_i,
                    )
                };

                let c0 = 4 * j;
                row0[c0] = -cv_im * v00_im - cs_im * s00_im;
                row0[c0 + 1] = cv_im * v00_re + cs_im * s00_re;
                row0[c0 + 2] = -cv_im * v01_im - cs_im * s01_im;
                row0[c0 + 3] = cv_im * v01_re + cs_im * s01_re;

                row1[c0] = -cv_im * v10_im - cs_im * s10_im;
                row1[c0 + 1] = cv_im * v10_re + cs_im * s10_re;
                row1[c0 + 2] = -cv_im * v11_im - cs_im * s11_im;
                row1[c0 + 3] = cv_im * v11_re + cs_im * s11_re;
            }
        }
    });
}

/// Square `(2N, 2N)` wrapper delegating to `assemble_pws_rect_blocks_impl`.
#[allow(clippy::too_many_arguments)]
pub fn assemble_pws_segment_blocks_impl(
    los: &[f64],
    his: &[f64],
    mids: &[f64],
    tans: &[f64],
    los_s: &[f64],
    his_s: &[f64],
    mids_s: &[f64],
    cur_tans_s: &[f64],
    lengths: &[f64],
    radii: &[f64],
    n: usize,
    k: f64,
    omega: f64,
    scalar_sign: f64,
    exact_cylinder: bool,
    mu0: f64,
    eps0: f64,
    n_threads: usize,
    z2_out: &mut [f64],
) {
    assemble_pws_rect_blocks_impl(
        los,
        his,
        mids,
        tans,
        lengths,
        radii,
        n,
        los_s,
        his_s,
        mids_s,
        cur_tans_s,
        lengths,
        radii,
        n,
        k,
        omega,
        scalar_sign,
        exact_cylinder,
        mu0,
        eps0,
        n_threads,
        z2_out,
    );
}
