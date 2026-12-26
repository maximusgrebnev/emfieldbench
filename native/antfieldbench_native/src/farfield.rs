//! Fused multi-threaded FP64 CPU 3D far-field radiation integrals (`N(r_hat)`).
//!
//! Computes `N(r_hat)` directly in stack registers with zero `(K, T)` temporary
//! phase-matrix allocation for both 3D RWG surfaces and thin-wire segments.

use std::f64::consts::PI;

use crate::pool::{parallel_for_chunks, SyncMutPtr};


/// 3D RWG surface radiation vector `N(r_hat) = sum_t exp(j k r_hat . c_t) M_t`.
///
/// - `r_hat`: `(n_dirs, 3)` float64
/// - `cents`: `(n_src, 3)` float64
/// - `mom`: `(n_src, 3)` complex128 interleaved (`n_src * 6` f64)
/// - `out_nvec`: `(n_dirs, 3)` complex128 interleaved (`n_dirs * 6` f64)
pub fn rwg_far_field_nvec_impl(
    r_hat: &[f64],
    cents: &[f64],
    mom: &[f64],
    n_dirs: usize,
    n_src: usize,
    k: f64,
    n_threads: usize,
    out_nvec: &mut [f64],
) {
    if n_dirs == 0 {
        return;
    }
    if n_src == 0 {
        out_nvec.fill(0.0);
        return;
    }

    let out_ptr = SyncMutPtr(out_nvec.as_mut_ptr());
    let chunk = (n_dirs / (n_threads.max(1) * 8)).clamp(32, 512);
    parallel_for_chunks(n_dirs, chunk, n_threads, |d0, d1| {
        for d in d0..d1 {
            let rx = k * r_hat[3 * d];
            let ry = k * r_hat[3 * d + 1];
            let rz = k * r_hat[3 * d + 2];

            let mut nx_r = 0.0_f64;
            let mut nx_i = 0.0_f64;
            let mut ny_r = 0.0_f64;
            let mut ny_i = 0.0_f64;
            let mut nz_r = 0.0_f64;
            let mut nz_i = 0.0_f64;

            for t in 0..n_src {
                let phase = rx * cents[3 * t] + ry * cents[3 * t + 1] + rz * cents[3 * t + 2];
                let (sp, cp) = phase.sin_cos();
                let m0 = 6 * t;
                let mx_r = mom[m0];
                let mx_i = mom[m0 + 1];
                let my_r = mom[m0 + 2];
                let my_i = mom[m0 + 3];
                let mz_r = mom[m0 + 4];
                let mz_i = mom[m0 + 5];

                nx_r += cp * mx_r - sp * mx_i;
                nx_i += cp * mx_i + sp * mx_r;
                ny_r += cp * my_r - sp * my_i;
                ny_i += cp * my_i + sp * my_r;
                nz_r += cp * mz_r - sp * mz_i;
                nz_i += cp * mz_i + sp * mz_r;
            }

            unsafe {
                let dst = std::slice::from_raw_parts_mut(out_ptr.as_ptr().add(6 * d), 6);
                dst[0] = nx_r;
                dst[1] = nx_i;
                dst[2] = ny_r;
                dst[3] = ny_i;
                dst[4] = nz_r;
                dst[5] = nz_i;
            }
        }
    });
}

/// Thin-wire segment radiation vector:
/// `N(r_hat) = sum_s exp(j k r_hat . mid_s) * sinc(kl_inv2pi_s * (r_hat . tan_s)) * scaled_tans_s`
/// where `sinc(x) = sin(pi x) / (pi x)` (matching `numpy.sinc`).
#[allow(clippy::too_many_arguments)]
pub fn wire_far_field_nvec_impl(
    r_hat: &[f64],
    mids: &[f64],
    tans: &[f64],
    kl_inv2pi: &[f64],
    scaled_tans: &[f64],
    n_dirs: usize,
    n_segs: usize,
    k: f64,
    n_threads: usize,
    out_nvec: &mut [f64],
) {
    if n_dirs == 0 {
        return;
    }
    if n_segs == 0 {
        out_nvec.fill(0.0);
        return;
    }

    let out_ptr = SyncMutPtr(out_nvec.as_mut_ptr());
    let chunk = (n_dirs / (n_threads.max(1) * 8)).clamp(32, 512);
    parallel_for_chunks(n_dirs, chunk, n_threads, |d0, d1| {
        for d in d0..d1 {
            let ux = r_hat[3 * d];
            let uy = r_hat[3 * d + 1];
            let uz = r_hat[3 * d + 2];
            let krx = k * ux;
            let kry = k * uy;
            let krz = k * uz;

            let mut nx_r = 0.0_f64;
            let mut nx_i = 0.0_f64;
            let mut ny_r = 0.0_f64;
            let mut ny_i = 0.0_f64;
            let mut nz_r = 0.0_f64;
            let mut nz_i = 0.0_f64;

            for s in 0..n_segs {
                let s3 = 3 * s;
                let phase = krx * mids[s3] + kry * mids[s3 + 1] + krz * mids[s3 + 2];
                let kd = ux * tans[s3] + uy * tans[s3 + 1] + uz * tans[s3 + 2];
                let arg = PI * (kd * kl_inv2pi[s]);
                let sc = if arg.abs() < 1.0e-8 {
                    1.0 - (arg * arg) / 6.0
                } else {
                    arg.sin() / arg
                };
                let (sp, cp) = phase.sin_cos();
                let wr = cp * sc;
                let wi = sp * sc;

                let st0 = 6 * s;
                let sx_r = scaled_tans[st0];
                let sx_i = scaled_tans[st0 + 1];
                let sy_r = scaled_tans[st0 + 2];
                let sy_i = scaled_tans[st0 + 3];
                let sz_r = scaled_tans[st0 + 4];
                let sz_i = scaled_tans[st0 + 5];

                nx_r += wr * sx_r - wi * sx_i;
                nx_i += wr * sx_i + wi * sx_r;
                ny_r += wr * sy_r - wi * sy_i;
                ny_i += wr * sy_i + wi * sy_r;
                nz_r += wr * sz_r - wi * sz_i;
                nz_i += wr * sz_i + wi * sz_r;
            }

            unsafe {
                let dst = std::slice::from_raw_parts_mut(out_ptr.as_ptr().add(6 * d), 6);
                dst[0] = nx_r;
                dst[1] = nx_i;
                dst[2] = ny_r;
                dst[3] = ny_i;
                dst[4] = nz_r;
                dst[5] = nz_i;
            }
        }
    });
}
