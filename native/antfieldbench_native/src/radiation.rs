//! Fused multi-threaded FP64 full-sphere wire radiation-power integral
//! (`NUMERICAL_CONVENTIONS §8`: 400-pt GL cos(theta) x 720-pt phi = 288k dirs).
//!
//! Accumulates `sum w * (|N(r_hat)|^2 - |r_hat . N(r_hat)|^2)` directly in
//! stack registers with zero `(288000, 3)` complex128 output buffer allocation.

use std::f64::consts::PI;
use std::sync::Mutex;

use crate::pool::parallel_for_chunks;

/// Return `sum_{d=0..n_dirs} w[d] * |N_perp(r_hat[d])|^2` for thin-wire segments.
#[allow(clippy::too_many_arguments)]
pub fn wire_radiation_power_sum_impl(
    r_hat: &[f64],
    weights: &[f64],
    mids: &[f64],
    tans: &[f64],
    kl_inv2pi: &[f64],
    scaled_tans: &[f64],
    n_dirs: usize,
    n_segs: usize,
    k: f64,
    n_threads: usize,
) -> f64 {
    if n_dirs == 0 || n_segs == 0 {
        return 0.0;
    }

    // Store per-chunk partial sums in deterministic chunk-index order so
    // 1T == NT is strictly reproducible to machine epsilon.
    let chunk = (n_dirs / (n_threads.max(1) * 8)).clamp(256, 2048);
    let n_chunks = (n_dirs + chunk - 1) / chunk;
    let partials: Mutex<Vec<f64>> = Mutex::new(vec![0.0_f64; n_chunks]);

    parallel_for_chunks(n_dirs, chunk, n_threads, |d0, d1| {
        let mut local_sum = 0.0_f64;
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

            let ndot_r = nx_r * ux + ny_r * uy + nz_r * uz;
            let ndot_i = nx_i * ux + ny_i * uy + nz_i * uz;
            let n2 = (nx_r * nx_r + nx_i * nx_i)
                + (ny_r * ny_r + ny_i * ny_i)
                + (nz_r * nz_r + nz_i * nz_i);
            let ndot2 = ndot_r * ndot_r + ndot_i * ndot_i;
            local_sum += weights[d] * (n2 - ndot2);
        }
        let cid = d0 / chunk;
        let mut guard = partials.lock().unwrap();
        guard[cid] = local_sum;
    });

    let guard = partials.lock().unwrap();
    guard.iter().copied().sum()
}
