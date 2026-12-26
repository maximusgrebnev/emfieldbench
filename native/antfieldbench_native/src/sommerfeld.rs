//! Fused multi-threaded FP64 Sommerfeld real-ground remainder assembly
//! (`assemble_sommerfeld_remainder*`, M2d-B / AFB-EFIE-PWS-3.0).
//!
//! Performs 4x4 bivariate cubic Lagrange interpolation across the prebuilt
//! `SommerfeldGrid` regions, azimuth-projected remainder field evaluation
//! (NEC-2 theory manual eqs 143-147), and `(q x q)` basis contraction
//! completely in stack registers with zero intermediate `(chunk*q, N*q, 4, 4)`
//! memory allocations.

use std::f64::consts::FRAC_PI_2;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::pool::{parallel_for_chunks, SyncMutPtr};

const TH_SPLIT_RAD: f64 = 30.0 * std::f64::consts::PI / 180.0;

#[inline(always)]
fn lagrange4(u: f64) -> [f64; 4] {
    let u0 = u;
    let u1 = u - 1.0;
    let u2 = u - 2.0;
    let u3 = u - 3.0;
    [
        -u1 * u2 * u3 / 6.0,
        u0 * u2 * u3 / 2.0,
        -u0 * u1 * u3 / 2.0,
        u0 * u1 * u2 / 6.0,
    ]
}

struct RegionView<'a> {
    r0: f64,
    dr: f64,
    n_r: usize,
    th0: f64,
    dth: f64,
    n_th: usize,
    /// Interleaved `[re, im]` complex128 slice of shape `(4, n_r, n_th)`
    vals: &'a [f64],
}

impl<'a> RegionView<'a> {
    /// Evaluate all 4 surfaces `(IrhoV, IzV, IrhoH, IphiH)` at `(r1, th)` via 4x4 cubic Lagrange.
    #[inline(always)]
    fn eval4(&self, r1: f64, th: f64) -> [(f64, f64); 4] {
        let fr = (r1 - self.r0) / self.dr;
        let ft = (th - self.th0) / self.dth;
        let max_i0 = (self.n_r as isize) - 4;
        let max_j0 = (self.n_th as isize) - 4;
        let i0 = ((fr.floor() as isize) - 1).clamp(0, max_i0) as usize;
        let j0 = ((ft.floor() as isize) - 1).clamp(0, max_j0) as usize;
        let wr = lagrange4(fr - (i0 as f64));
        let wt = lagrange4(ft - (j0 as f64));

        let plane_stride = self.n_r * self.n_th;
        let mut out = [(0.0_f64, 0.0_f64); 4];
        for s in 0..4 {
            let base_s = s * plane_stride;
            let mut acc_r = 0.0_f64;
            let mut acc_i = 0.0_f64;
            for di in 0..4 {
                let wi = wr[di];
                let row_off = base_s + (i0 + di) * self.n_th + j0;
                let mut inner_r = 0.0_f64;
                let mut inner_i = 0.0_f64;
                for dj in 0..4 {
                    let wj = wt[dj];
                    let idx = 2 * (row_off + dj);
                    inner_r += wj * self.vals[idx];
                    inner_i += wj * self.vals[idx + 1];
                }
                acc_r += wi * inner_r;
                acc_i += wi * inner_i;
            }
            out[s] = (acc_r, acc_i);
        }
        out
    }
}

/// Assemble the `(n_seg * n_basis, n_seg * n_basis)` complex128 Sommerfeld
/// remainder matrix `Q` directly from prebuilt `SommerfeldGrid` region tables.
///
/// Returns `0` on success, or `1` if any pair exceeds `r1_max` (signaling the
/// caller to fall back to the Python large-`R1` asymptotic continuation path).
#[allow(clippy::too_many_arguments)]
pub fn assemble_sommerfeld_q_impl(
    nodes: &[f64],     // (n_seg, q, 3)
    tang: &[f64],      // (n_seg, 3)
    w_basis: &[f64],   // (n_seg, n_basis, q)
    n_seg: usize,
    n_basis: usize,    // 1 (pulse) or 2 (galerkin/pws)
    q_pts: usize,      // e.g. 8
    ground_z: f64,
    k2: f64,
    r_break: f64,
    r_near: f64,
    r1_max: f64,
    reg_r0: &[f64],
    reg_dr: &[f64],
    reg_nr: &[usize],
    reg_th0: &[f64],
    reg_dth: &[f64],
    reg_nth: &[usize],
    reg_offsets: &[usize], // in complex128 elements (multiply by 2 for f64)
    reg_vals_flat: &[f64],
    n_regions: usize,
    n_threads: usize,
    q_out: &mut [f64],
) -> i32 {
    if n_seg == 0 || n_basis == 0 || q_pts == 0 {
        return 0;
    }

    let mut regions: Vec<RegionView<'_>> = Vec::with_capacity(n_regions);
    for r in 0..n_regions {
        let len_c = 4 * reg_nr[r] * reg_nth[r];
        let start_f = 2 * reg_offsets[r];
        regions.push(RegionView {
            r0: reg_r0[r],
            dr: reg_dr[r],
            n_r: reg_nr[r],
            th0: reg_th0[r],
            dth: reg_dth[r],
            n_th: reg_nth[r],
            vals: &reg_vals_flat[start_f..start_f + 2 * len_c],
        });
    }

    // Precompute source horizontal tangent frame (th_src, ux, uy, tz) per segment
    let mut th_src = vec![0.0_f64; n_seg];
    let mut ux_src = vec![1.0_f64; n_seg];
    let mut uy_src = vec![0.0_f64; n_seg];
    let mut tz_src = vec![0.0_f64; n_seg];
    for s in 0..n_seg {
        let tx = tang[3 * s];
        let ty = tang[3 * s + 1];
        let tz = tang[3 * s + 2];
        let th = tx.hypot(ty);
        th_src[s] = th;
        tz_src[s] = tz;
        if th > 1.0e-12 {
            ux_src[s] = tx / th;
            uy_src[s] = ty / th;
        }
    }

    let tiny = 1.0e-12 * r1_max;
    let dim = n_seg * n_basis;
    let row_stride = 2 * dim;
    let q_ptr = SyncMutPtr(q_out.as_mut_ptr());
    let overflowed = AtomicBool::new(false);

    let chunk = (n_seg / (n_threads.max(1) * 4)).clamp(1, 16);
    parallel_for_chunks(n_seg, chunk, n_threads, |o0, o1| {
        for o in o0..o1 {
            if overflowed.load(Ordering::Relaxed) {
                return;
            }
            let tox = tang[3 * o];
            let toy = tang[3 * o + 1];
            let toz = tang[3 * o + 2];
            let obs_base = o * q_pts * 3;
            let wob_base = o * n_basis * q_pts;

            for s in 0..n_seg {
                let th_s = th_src[s];
                let ux = ux_src[s];
                let uy = uy_src[s];
                let tz_s = tz_src[s];
                let src_base = s * q_pts * 3;
                let wsb_base = s * n_basis * q_pts;

                // Up to 2x2 basis block for segment pair (o, s)
                let mut blk_r = [[0.0_f64; 2]; 2];
                let mut blk_i = [[0.0_f64; 2]; 2];

                for a in 0..q_pts {
                    let ox = nodes[obs_base + 3 * a];
                    let oy = nodes[obs_base + 3 * a + 1];
                    let oz = nodes[obs_base + 3 * a + 2] - ground_z;

                    // Pre-accumulate inner q_pts contraction for each source basis j
                    let mut inner_r = [0.0_f64; 2];
                    let mut inner_i = [0.0_f64; 2];

                    for b in 0..q_pts {
                        let sx = nodes[src_base + 3 * b];
                        let sy = nodes[src_base + 3 * b + 1];
                        let sz = nodes[src_base + 3 * b + 2] - ground_z;

                        let dx = ox - sx;
                        let dy = oy - sy;
                        let rho = dx.hypot(dy);
                        let hh = oz + sz;
                        let r1 = (rho * rho + hh * hh).sqrt();
                        if r1 > r1_max {
                            overflowed.store(true, Ordering::Relaxed);
                            return;
                        }
                        let th = hh.atan2(rho).clamp(0.0, FRAC_PI_2);
                        let grazing = th <= TH_SPLIT_RAD;
                        let reg_idx = if r1 <= r_break {
                            if grazing { 0 } else { 1 }
                        } else if r1 <= r_near {
                            if grazing { 2 } else { 3 }
                        } else if grazing {
                            4
                        } else {
                            5
                        };

                        let [(irv_r, irv_i), (izv_r, izv_i), (irh_r, irh_i), (iph_r, iph_i)] =
                            regions[reg_idx].eval4(r1, th);

                        let (sk, ck) = (-k2 * r1).sin_cos();
                        let inv_r1 = 1.0 / r1;
                        let gr = ck * inv_r1;
                        let gi = sk * inv_r1;

                        let (dhx, dhy) = if rho > tiny {
                            let inv_rho = 1.0 / rho;
                            (dx * inv_rho, dy * inv_rho)
                        } else {
                            (ux, uy)
                        };
                        let cphi = ux * dhx + uy * dhy;
                        let sphi = ux * dhy - uy * dhx;

                        let tc = th_s * cphi;
                        let ts = th_s * sphi;

                        // Raw surface combinations before multiplying by g
                        let ar_r = tz_s * irv_r + tc * irh_r;
                        let ar_i = tz_s * irv_i + tc * irh_i;
                        let ap_r = ts * iph_r;
                        let ap_i = ts * iph_i;
                        let az_r = tz_s * izv_r - tc * irv_r;
                        let az_i = tz_s * izv_i - tc * irv_i;

                        // Project onto observer tangent before multiplying by g (linear!)
                        let p_r = tox * (dhx * ar_r - dhy * ap_r)
                            + toy * (dhy * ar_r + dhx * ap_r)
                            + toz * az_r;
                        let p_i = tox * (dhx * ar_i - dhy * ap_i)
                            + toy * (dhy * ar_i + dhx * ap_i)
                            + toz * az_i;

                        let fq_r = gr * p_r - gi * p_i;
                        let fq_i = gr * p_i + gi * p_r;

                        for jb in 0..n_basis {
                            let wb = w_basis[wsb_base + jb * q_pts + b];
                            inner_r[jb] += wb * fq_r;
                            inner_i[jb] += wb * fq_i;
                        }
                    }

                    for ib in 0..n_basis {
                        let wa = w_basis[wob_base + ib * q_pts + a];
                        for jb in 0..n_basis {
                            blk_r[ib][jb] += wa * inner_r[jb];
                            blk_i[ib][jb] += wa * inner_i[jb];
                        }
                    }
                }

                // Write disjoint rows [o * n_basis .. (o + 1) * n_basis)
                unsafe {
                    for ib in 0..n_basis {
                        let row_idx = o * n_basis + ib;
                        let dst = std::slice::from_raw_parts_mut(
                            q_ptr.as_ptr().add(row_idx * row_stride),
                            row_stride,
                        );
                        for jb in 0..n_basis {
                            let col_off = 2 * (s * n_basis + jb);
                            dst[col_off] = blk_r[ib][jb];
                            dst[col_off + 1] = blk_i[ib][jb];
                        }
                    }
                }
            }
        }
    });

    if overflowed.load(Ordering::Relaxed) {
        1
    } else {
        0
    }
}
