//! Fused multi-threaded FP64 3D RWG Surface EFIE assembly (`AFB-EFIE-RWG-3D-1.0`).
//!
//! Matches `emfieldbench.formulation.rwg.assemble_rwg_impedance` to `< 1e-13`
//! relative accuracy while eliminating `O(T^2)` temporary triangle-moment arrays
//! (`S0, Sm, Sn, D_dot`) and keeping Dunavant 7-pt quadrature + exact Wilton
//! (1984) `1/R` singularity extraction completely L1/L2 cache-resident.

use std::f64::consts::PI;
use std::sync::Mutex;

use crate::pool::{parallel_for_chunks, SyncMutPtr};

pub(crate) const NEAR_DIAM_FACTOR: f64 = 4.0;
const INV_4PI: f64 = 1.0 / (4.0 * PI);

const A1: f64 = 0.059715871789770;
const B1: f64 = 0.470142064105115;
const A2: f64 = 0.797426985353087;
const B2: f64 = 0.101286507323456;

const BARY7: [[f64; 3]; 7] = [
    [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
    [A1, B1, B1],
    [B1, A1, B1],
    [B1, B1, A1],
    [A2, B2, B2],
    [B2, A2, B2],
    [B2, B2, A2],
];

pub(crate) const W7: [f64; 7] = [
    0.225,
    0.132394152788506,
    0.132394152788506,
    0.132394152788506,
    0.125939180544827,
    0.125939180544827,
    0.125939180544827,
];

#[derive(Clone, Copy)]
pub(crate) struct TriGeom {
    pub(crate) v: [[f64; 3]; 3],
    pub(crate) cent: [f64; 3],
    pub(crate) area: f64,
    pub(crate) diam: f64,
    pub(crate) n_hat: [f64; 3],
    pub(crate) l_hat: [[f64; 3]; 3],
    pub(crate) u_hat: [[f64; 3]; 3],
    pub(crate) qpts: [[f64; 3]; 7],
}

#[derive(Clone, Copy)]
pub(crate) struct IncidentEdge {
    pub(crate) edge_idx: usize,
    pub(crate) scale: f64, // sign * edge_len / area
    pub(crate) r_opp: [f64; 3],
}

#[inline(always)]
pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline(always)]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline(always)]
pub(crate) fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn build_one_tri_geom(verts: &[f64], tris: &[i64], t: usize, z_flip: f64) -> TriGeom {
    let i0 = tris[3 * t] as usize;
    let i1 = tris[3 * t + 1] as usize;
    let i2 = tris[3 * t + 2] as usize;
    let v0 = [verts[3 * i0], verts[3 * i0 + 1], z_flip * verts[3 * i0 + 2]];
    let v1 = [verts[3 * i1], verts[3 * i1 + 1], z_flip * verts[3 * i1 + 2]];
    let v2 = [verts[3 * i2], verts[3 * i2 + 1], z_flip * verts[3 * i2 + 2]];

    let e0 = sub3(v1, v0);
    let e1 = sub3(v2, v1);
    let e2 = sub3(v0, v2);
    let n_vec = cross3(e0, sub3(v2, v0));
    let area2 = norm3(n_vec);
    let inv_a2 = 1.0 / area2.max(1.0e-30);
    let n_hat = [n_vec[0] * inv_a2, n_vec[1] * inv_a2, n_vec[2] * inv_a2];
    let area = 0.5 * area2;

    let d0 = norm3(e0);
    let d1 = norm3(e1);
    let d2 = norm3(e2);
    let diam = d0.max(d1).max(d2);

    let cent = [
        (v0[0] + v1[0] + v2[0]) / 3.0,
        (v0[1] + v1[1] + v2[1]) / 3.0,
        (v0[2] + v1[2] + v2[2]) / 3.0,
    ];

    let edges = [e0, e1, e2];
    let lens = [d0, d1, d2];
    let mut l_hat = [[0.0; 3]; 3];
    let mut u_hat = [[0.0; 3]; 3];
    for ei in 0..3 {
        let inv_l = 1.0 / lens[ei].max(1.0e-30);
        let lh = [
            edges[ei][0] * inv_l,
            edges[ei][1] * inv_l,
            edges[ei][2] * inv_l,
        ];
        l_hat[ei] = lh;
        u_hat[ei] = cross3(lh, n_hat);
    }

    let mut qpts = [[0.0; 3]; 7];
    for p in 0..7 {
        let [b0, b1, b2] = BARY7[p];
        qpts[p] = [
            b0 * v0[0] + b1 * v1[0] + b2 * v2[0],
            b0 * v0[1] + b1 * v1[1] + b2 * v2[1],
            b0 * v0[2] + b1 * v1[2] + b2 * v2[2],
        ];
    }

    TriGeom {
        v: [v0, v1, v2],
        cent,
        area,
        diam,
        n_hat,
        l_hat,
        u_hat,
        qpts,
    }
}

pub(crate) fn build_tri_geom(verts: &[f64], tris: &[i64], n_tris: usize, z_flip: f64) -> Vec<TriGeom> {
    let mut out = Vec::with_capacity(n_tris);
    for t in 0..n_tris {
        out.push(build_one_tri_geom(verts, tris, t, z_flip));
    }
    out
}

/// Exact analytic Wilton (1984) `1/R` scalar and vector integrals over triangle `ts`
/// using precomputed triangle edge frames (without `1 / (4*pi)` factor).
#[inline(always)]
fn wilton_1_over_r(obs: [f64; 3], ts: &TriGeom) -> (f64, [f64; 3]) {
    let n_hat = ts.n_hat;
    let d = dot3(sub3(obs, ts.v[0]), n_hat);
    let abs_d = d.abs();
    let rho = [
        obs[0] - d * n_hat[0],
        obs[1] - d * n_hat[1],
        obs[2] - d * n_hat[2],
    ];

    let mut i_s = 0.0_f64;
    let mut i_rho = [0.0_f64; 3];

    let pairs = [(0usize, 1usize), (1usize, 2usize), (2usize, 0usize)];
    for ei in 0..3 {
        let (ia, ib) = pairs[ei];
        let va = ts.v[ia];
        let vb = ts.v[ib];
        let l_hat = ts.l_hat[ei];
        let u_hat = ts.u_hat[ei];

        let ra = sub3(va, rho);
        let rb = sub3(vb, rho);
        let l_minus = dot3(ra, l_hat);
        let l_plus = dot3(rb, l_hat);
        let p0 = dot3(ra, u_hat);

        let r_minus = norm3(sub3(va, obs));
        let r_plus = norm3(sub3(vb, obs));
        let r0_sq = p0 * p0 + d * d;

        let num = if l_plus >= 0.0 {
            r_plus + l_plus
        } else {
            r0_sq / (r_plus - l_plus).max(1.0e-30)
        };
        let den = if l_minus >= 0.0 {
            r_minus + l_minus
        } else {
            r0_sq / (r_minus - l_minus).max(1.0e-30)
        };
        let log_term = if num > 1.0e-30 && den > 1.0e-30 {
            (num / den).ln()
        } else {
            0.0
        };

        let t_plus = (p0 * l_plus).atan2(r0_sq + abs_d * r_plus);
        let t_minus = (p0 * l_minus).atan2(r0_sq + abs_d * r_minus);
        i_s += p0 * log_term - abs_d * (t_plus - t_minus);

        let v_coeff = 0.5 * (r0_sq * log_term + l_plus * r_plus - l_minus * r_minus);
        i_rho[0] += v_coeff * u_hat[0];
        i_rho[1] += v_coeff * u_hat[1];
        i_rho[2] += v_coeff * u_hat[2];
    }

    let i_r = [
        i_rho[0] + rho[0] * i_s,
        i_rho[1] + rho[1] * i_s,
        i_rho[2] + rho[2] * i_s,
    ];
    (i_s, i_r)
}

#[derive(Clone, Copy)]
pub(crate) struct TriMoments {
    pub(crate) s0_re: f64,
    pub(crate) s0_im: f64,
    pub(crate) sm_re: [f64; 3],
    pub(crate) sm_im: [f64; 3],
    pub(crate) sn_re: [f64; 3],
    pub(crate) sn_im: [f64; 3],
    pub(crate) dd_re: f64,
    pub(crate) dd_im: f64,
}

#[inline(always)]
pub(crate) fn eval_tri_pair(to: &TriGeom, ts: &TriGeom, k: f64) -> TriMoments {
    let dc = sub3(to.cent, ts.cent);
    let r_c = norm3(dc);
    let d_max = to.diam.max(ts.diam);

    if r_c >= NEAR_DIAM_FACTOR * d_max {
        if r_c <= 0.0 {
            return TriMoments {
                s0_re: 0.0,
                s0_im: 0.0,
                sm_re: [0.0; 3],
                sm_im: [0.0; 3],
                sn_re: [0.0; 3],
                sn_im: [0.0; 3],
                dd_re: 0.0,
                dd_im: 0.0,
            };
        }
        let (s_kr, c_kr) = (-k * r_c).sin_cos();
        let pref = to.area * ts.area * (INV_4PI / r_c);
        let s0_re = pref * c_kr;
        let s0_im = pref * s_kr;
        let co = to.cent;
        let cs = ts.cent;
        let cc = dot3(co, cs);
        return TriMoments {
            s0_re,
            s0_im,
            sm_re: [s0_re * co[0], s0_re * co[1], s0_re * co[2]],
            sm_im: [s0_im * co[0], s0_im * co[1], s0_im * co[2]],
            sn_re: [s0_re * cs[0], s0_re * cs[1], s0_re * cs[2]],
            sn_im: [s0_im * cs[0], s0_im * cs[1], s0_im * cs[2]],
            dd_re: s0_re * cc,
            dd_im: s0_im * cc,
        };
    }

    // Near/self triangle pair: exact Wilton 1/R + 7x7 Dunavant smooth remainder
    let mut s0_re = 0.0_f64;
    let mut s0_im = 0.0_f64;
    let mut sm_re = [0.0_f64; 3];
    let mut sm_im = [0.0_f64; 3];
    let mut sn_re = [0.0_f64; 3];
    let mut sn_im = [0.0_f64; 3];
    let mut dd_re = 0.0_f64;
    let mut dd_im = 0.0_f64;

    let area_s = ts.area;
    for p in 0..7 {
        let obs = to.qpts[p];
        let wp = W7[p];
        let (is_w, ir_w) = wilton_1_over_r(obs, ts);
        let is_st = is_w * INV_4PI;
        let ir_st = [ir_w[0] * INV_4PI, ir_w[1] * INV_4PI, ir_w[2] * INV_4PI];

        let mut is_sm_re = 0.0_f64;
        let mut is_sm_im = 0.0_f64;
        let mut ir_sm_re = [0.0_f64; 3];
        let mut ir_sm_im = [0.0_f64; 3];

        for q in 0..7 {
            let src = ts.qpts[q];
            let wq = W7[q];
            let rn = norm3(sub3(obs, src));
            let (g_re, g_im) = if rn > 1.0e-14 {
                let (sh, ch) = (0.5 * k * rn).sin_cos();
                let inv_r = INV_4PI / rn;
                // expm1(-j k r) = -2 sin^2(kr/2) - j 2 sin(kr/2) cos(kr/2)
                ((-2.0 * sh * sh) * inv_r, (-2.0 * sh * ch) * inv_r)
            } else {
                (0.0, -k * INV_4PI)
            };
            let wg_re = wq * g_re;
            let wg_im = wq * g_im;
            is_sm_re += wg_re;
            is_sm_im += wg_im;
            ir_sm_re[0] += wg_re * src[0];
            ir_sm_re[1] += wg_re * src[1];
            ir_sm_re[2] += wg_re * src[2];
            ir_sm_im[0] += wg_im * src[0];
            ir_sm_im[1] += wg_im * src[1];
            ir_sm_im[2] += wg_im * src[2];
        }

        let is_re = is_st + area_s * is_sm_re;
        let is_im = area_s * is_sm_im;
        let ir_re = [
            ir_st[0] + area_s * ir_sm_re[0],
            ir_st[1] + area_s * ir_sm_re[1],
            ir_st[2] + area_s * ir_sm_re[2],
        ];
        let ir_im = [
            area_s * ir_sm_im[0],
            area_s * ir_sm_im[1],
            area_s * ir_sm_im[2],
        ];

        s0_re += wp * is_re;
        s0_im += wp * is_im;
        sm_re[0] += wp * is_re * obs[0];
        sm_re[1] += wp * is_re * obs[1];
        sm_re[2] += wp * is_re * obs[2];
        sm_im[0] += wp * is_im * obs[0];
        sm_im[1] += wp * is_im * obs[1];
        sm_im[2] += wp * is_im * obs[2];
        sn_re[0] += wp * ir_re[0];
        sn_re[1] += wp * ir_re[1];
        sn_re[2] += wp * ir_re[2];
        sn_im[0] += wp * ir_im[0];
        sn_im[1] += wp * ir_im[1];
        sn_im[2] += wp * ir_im[2];
        dd_re += wp * dot3(obs, ir_re);
        dd_im += wp * dot3(obs, ir_im);
    }

    let area_o = to.area;
    TriMoments {
        s0_re: area_o * s0_re,
        s0_im: area_o * s0_im,
        sm_re: [area_o * sm_re[0], area_o * sm_re[1], area_o * sm_re[2]],
        sm_im: [area_o * sm_im[0], area_o * sm_im[1], area_o * sm_im[2]],
        sn_re: [area_o * sn_re[0], area_o * sn_re[1], area_o * sn_re[2]],
        sn_im: [area_o * sn_im[0], area_o * sn_im[1], area_o * sn_im[2]],
        dd_re: area_o * dd_re,
        dd_im: area_o * dd_im,
    }
}

#[inline(always)]
pub(crate) fn accumulate_incident_pair(
    contrib_row: &mut [f64],
    ea: &IncidentEdge,
    eb: &IncidentEdge,
    mom: &TriMoments,
    c_v_re: f64,
    c_v_im: f64,
    c_s_re: f64,
    c_s_im: f64,
) {
    let ra = ea.r_opp;
    let rb = eb.r_opp;
    let rarb = dot3(ra, rb);
    let ra_sn_re = dot3(ra, mom.sn_re);
    let ra_sn_im = dot3(ra, mom.sn_im);
    let rb_sm_re = dot3(rb, mom.sm_re);
    let rb_sm_im = dot3(rb, mom.sm_im);

    let vec_re = mom.dd_re - ra_sn_re - rb_sm_re + rarb * mom.s0_re;
    let vec_im = mom.dd_im - ra_sn_im - rb_sm_im + rarb * mom.s0_im;

    let inv_aa = ea.scale * eb.scale;
    // inv_aa * (c_v * vec + c_s * s0)
    let term_re = (c_v_re * vec_re - c_v_im * vec_im) + (c_s_re * mom.s0_re - c_s_im * mom.s0_im);
    let term_im = (c_v_re * vec_im + c_v_im * vec_re) + (c_s_re * mom.s0_im + c_s_im * mom.s0_re);

    let off = 2 * eb.edge_idx;
    contrib_row[off] += inv_aa * term_re;
    contrib_row[off + 1] += inv_aa * term_im;
}


/// Assemble the full `(M, M)` complex128 RWG EFIE impedance matrix directly into `z_out`.
#[allow(clippy::too_many_arguments)]
pub fn assemble_rwg_impedance_impl(
    verts: &[f64],
    tris: &[i64],
    n_tris: usize,
    edge_tp: &[i64],
    edge_tm: &[i64],
    edge_op: &[i64],
    edge_om: &[i64],
    edge_len: &[f64],
    m: usize,
    k: f64,
    c_v_re: f64,
    c_v_im: f64,
    c_s_re: f64,
    c_s_im: f64,
    has_image: bool,
    zs_re: f64,
    zs_im: f64,
    n_threads: usize,
    z_out: &mut [f64],
) {
    if m == 0 || n_tris == 0 {
        return;
    }
    z_out.fill(0.0);

    let tri_o = build_tri_geom(verts, tris, n_tris, 1.0);
    let tri_img = if has_image {
        Some(build_tri_geom(verts, tris, n_tris, -1.0))
    } else {
        None
    };

    // Build per-triangle incident edge lists for direct and (optional) image source verts.
    let mut inc_o: Vec<Vec<IncidentEdge>> = vec![Vec::new(); n_tris];
    let mut inc_img: Vec<Vec<IncidentEdge>> = if has_image {
        vec![Vec::new(); n_tris]
    } else {
        Vec::new()
    };

    for idx in 0..m {
        let tp = edge_tp[idx] as usize;
        let op = edge_op[idx] as usize;
        let el = edge_len[idx];
        let rp = [verts[3 * op], verts[3 * op + 1], verts[3 * op + 2]];
        let sc_p = el / tri_o[tp].area;
        inc_o[tp].push(IncidentEdge {
            edge_idx: idx,
            scale: sc_p,
            r_opp: rp,
        });
        if has_image {
            inc_img[tp].push(IncidentEdge {
                edge_idx: idx,
                scale: sc_p,
                r_opp: [rp[0], rp[1], -rp[2]],
            });
        }

        let tm_raw = edge_tm[idx];
        if tm_raw >= 0 {
            let tm = tm_raw as usize;
            let om = edge_om[idx] as usize;
            let rm = [verts[3 * om], verts[3 * om + 1], verts[3 * om + 2]];
            let sc_m = -el / tri_o[tm].area;
            inc_o[tm].push(IncidentEdge {
                edge_idx: idx,
                scale: sc_m,
                r_opp: rm,
            });
            if has_image {
                inc_img[tm].push(IncidentEdge {
                    edge_idx: idx,
                    scale: sc_m,
                    r_opp: [rm[0], rm[1], -rm[2]],
                });
            }
        }
    }

    // Active source triangles (skip any triangle with zero RWG edges).
    let active_s: Vec<usize> = (0..n_tris).filter(|&t| !inc_o[t].is_empty()).collect();

    // Per-edge-row locks: each edge has at most 2 incident triangles (t_plus and
    // t_minus), so each lock is taken at most twice in the entire assembly and
    // IEEE-754 addition `a + b == b + a` makes the result bit-deterministic!
    let row_locks: Vec<Mutex<()>> = (0..m).map(|_| Mutex::new(())).collect();
    let z_ptr = SyncMutPtr(z_out.as_mut_ptr());
    let row_stride = 2 * m;

    let chunk = (n_tris / (n_threads.max(1) * 8)).clamp(1, 16);
    parallel_for_chunks(n_tris, chunk, n_threads, |t0, t1| {
        let mut local_rows: Vec<Vec<f64>> = Vec::new();
        for ti in t0..t1 {
            let edges_a = &inc_o[ti];
            let deg_a = edges_a.len();
            if deg_a == 0 {
                continue;
            }
            if local_rows.len() < deg_a {
                local_rows.resize_with(deg_a, || vec![0.0_f64; row_stride]);
            }
            for row in local_rows.iter_mut().take(deg_a) {
                row.fill(0.0);
            }

            let geom_o = &tri_o[ti];

            // Direct interaction pass
            for &tj in &active_s {
                let mom = eval_tri_pair(geom_o, &tri_o[tj], k);
                let edges_b = &inc_o[tj];
                for ka in 0..deg_a {
                    let ea = &edges_a[ka];
                    let crow = &mut local_rows[ka];
                    for eb in edges_b {
                        accumulate_incident_pair(
                            crow, ea, eb, &mom, c_v_re, c_v_im, c_s_re, c_s_im,
                        );
                    }
                }
            }

            // Optional PEC/real image pass (negated c_v, c_s and z-flipped source verts)
            if let Some(ref t_img) = tri_img {
                for &tj in &active_s {
                    let mom = eval_tri_pair(geom_o, &t_img[tj], k);
                    let edges_b = &inc_img[tj];
                    for ka in 0..deg_a {
                        let ea = &edges_a[ka];
                        let crow = &mut local_rows[ka];
                        for eb in edges_b {
                            accumulate_incident_pair(
                                crow, ea, eb, &mom, -c_v_re, -c_v_im, -c_s_re, -c_s_im,
                            );
                        }
                    }
                }
            }

            // Merge per-edge contributions into Z under per-row lock
            for ka in 0..deg_a {
                let edge_a = edges_a[ka].edge_idx;
                let crow = &local_rows[ka];
                let _guard = row_locks[edge_a].lock().unwrap();
                unsafe {
                    let dst = std::slice::from_raw_parts_mut(
                        z_ptr.as_ptr().add(edge_a * row_stride),
                        row_stride,
                    );
                    for j in 0..row_stride {
                        dst[j] += crow[j];
                    }
                }
            }
        }
    });

    // Optional sparse metallic sheet loss Z_s * int_S f_p . f_q dS
    if zs_re != 0.0 || zs_im != 0.0 {
        for ti in 0..n_tris {
            let owners = &inc_o[ti];
            if owners.is_empty() {
                continue;
            }
            let geom = &tri_o[ti];
            let area = geom.area;
            for ea in owners {
                let cp = 0.5 * ea.scale;
                for eb in owners {
                    let cq = 0.5 * eb.scale;
                    let mut acc = 0.0_f64;
                    for p in 0..7 {
                        let qp = geom.qpts[p];
                        let dp = sub3(qp, ea.r_opp);
                        let dq = sub3(qp, eb.r_opp);
                        acc += W7[p] * (cp * cq) * dot3(dp, dq);
                    }
                    let dot_val = area * acc;
                    let off = (ea.edge_idx * m + eb.edge_idx) * 2;
                    z_out[off] += zs_re * dot_val;
                    z_out[off + 1] += zs_im * dot_val;
                }
            }
        }
    }
}

/// Evaluate an arbitrary `(n_rows, n_cols)` complex128 sub-block of the 3D RWG
/// impedance matrix without ever materializing full `(M, M)` or `(T, T)` arrays
/// (building block for H-Matrix / ACA & matrix-free 3D RWG solvers).
///
/// Groups touched row/column edges by triangle so each `(obs_tri, src_tri)` pair
/// is evaluated once and symmetrized to match `assemble_rwg_impedance` to FP64
/// machine precision.
#[allow(clippy::too_many_arguments)]
pub fn rwg_eval_block_impl(
    verts: &[f64],
    tris: &[i64],
    n_tris: usize,
    edge_tp: &[i64],
    edge_tm: &[i64],
    edge_op: &[i64],
    edge_om: &[i64],
    edge_len: &[f64],
    row_edges: &[i64],
    col_edges: &[i64],
    k: f64,
    c_v_re: f64,
    c_v_im: f64,
    c_s_re: f64,
    c_s_im: f64,
    has_image: bool,
    zs_re: f64,
    zs_im: f64,
    n_threads: usize,
    out_blk: &mut [f64],
) {
    let nr = row_edges.len();
    let nc = col_edges.len();
    if nr == 0 || nc == 0 || n_tris == 0 {
        return;
    }
    out_blk.fill(0.0);

    // Build compact touched-triangle sets & incident-edge tables for rows and cols
    let mut r_slot = vec![usize::MAX; n_tris];
    let mut r_tris: Vec<usize> = Vec::new();
    let mut tri_r: Vec<TriGeom> = Vec::new();
    let mut inc_r: Vec<Vec<IncidentEdge>> = Vec::new();

    for (r_local, &er) in row_edges.iter().enumerate() {
        let idx = er as usize;
        let el = edge_len[idx];
        let tp = edge_tp[idx] as usize;
        let rt = if r_slot[tp] == usize::MAX {
            let s = r_tris.len();
            r_slot[tp] = s;
            r_tris.push(tp);
            tri_r.push(build_one_tri_geom(verts, tris, tp, 1.0));
            inc_r.push(Vec::new());
            s
        } else {
            r_slot[tp]
        };
        let op = edge_op[idx] as usize;
        let rp = [verts[3 * op], verts[3 * op + 1], verts[3 * op + 2]];
        inc_r[rt].push(IncidentEdge {
            edge_idx: r_local,
            scale: el / tri_r[rt].area,
            r_opp: rp,
        });

        let tm_raw = edge_tm[idx];
        if tm_raw >= 0 {
            let tm = tm_raw as usize;
            let rtm = if r_slot[tm] == usize::MAX {
                let s = r_tris.len();
                r_slot[tm] = s;
                r_tris.push(tm);
                tri_r.push(build_one_tri_geom(verts, tris, tm, 1.0));
                inc_r.push(Vec::new());
                s
            } else {
                r_slot[tm]
            };
            let om = edge_om[idx] as usize;
            let rm = [verts[3 * om], verts[3 * om + 1], verts[3 * om + 2]];
            inc_r[rtm].push(IncidentEdge {
                edge_idx: r_local,
                scale: -el / tri_r[rtm].area,
                r_opp: rm,
            });
        }
    }

    let mut c_slot = vec![usize::MAX; n_tris];
    let mut c_tris: Vec<usize> = Vec::new();
    let mut tri_c: Vec<TriGeom> = Vec::new();
    let mut inc_c: Vec<Vec<IncidentEdge>> = Vec::new();
    let mut inc_c_img: Vec<Vec<IncidentEdge>> = Vec::new();

    for (c_local, &ec) in col_edges.iter().enumerate() {
        let idx = ec as usize;
        let el = edge_len[idx];
        let tp = edge_tp[idx] as usize;
        let ct = if c_slot[tp] == usize::MAX {
            let s = c_tris.len();
            c_slot[tp] = s;
            c_tris.push(tp);
            tri_c.push(build_one_tri_geom(verts, tris, tp, 1.0));
            inc_c.push(Vec::new());
            if has_image {
                inc_c_img.push(Vec::new());
            }
            s
        } else {
            c_slot[tp]
        };
        let op = edge_op[idx] as usize;
        let rp = [verts[3 * op], verts[3 * op + 1], verts[3 * op + 2]];
        let sc_p = el / tri_c[ct].area;
        inc_c[ct].push(IncidentEdge {
            edge_idx: c_local,
            scale: sc_p,
            r_opp: rp,
        });
        if has_image {
            inc_c_img[ct].push(IncidentEdge {
                edge_idx: c_local,
                scale: sc_p,
                r_opp: [rp[0], rp[1], -rp[2]],
            });
        }

        let tm_raw = edge_tm[idx];
        if tm_raw >= 0 {
            let tm = tm_raw as usize;
            let ctm = if c_slot[tm] == usize::MAX {
                let s = c_tris.len();
                c_slot[tm] = s;
                c_tris.push(tm);
                tri_c.push(build_one_tri_geom(verts, tris, tm, 1.0));
                inc_c.push(Vec::new());
                if has_image {
                    inc_c_img.push(Vec::new());
                }
                s
            } else {
                c_slot[tm]
            };
            let om = edge_om[idx] as usize;
            let rm = [verts[3 * om], verts[3 * om + 1], verts[3 * om + 2]];
            let sc_m = -el / tri_c[ctm].area;
            inc_c[ctm].push(IncidentEdge {
                edge_idx: c_local,
                scale: sc_m,
                r_opp: rm,
            });
            if has_image {
                inc_c_img[ctm].push(IncidentEdge {
                    edge_idx: c_local,
                    scale: sc_m,
                    r_opp: [rm[0], rm[1], -rm[2]],
                });
            }
        }
    }

    let n_rt = r_tris.len();
    let n_ct = c_tris.len();
    let tri_c_img: Option<Vec<TriGeom>> = if has_image {
        Some(
            c_tris
                .iter()
                .map(|&t| build_one_tri_geom(verts, tris, t, -1.0))
                .collect(),
        )
    } else {
        None
    };
    let tri_r_img: Option<Vec<TriGeom>> = if has_image {
        Some(
            r_tris
                .iter()
                .map(|&t| build_one_tri_geom(verts, tris, t, -1.0))
                .collect(),
        )
    } else {
        None
    };

    let row_stride = 2 * nc;
    let out_ptr = SyncMutPtr(out_blk.as_mut_ptr());
    let eff_threads = if n_rt * n_ct < 512 || n_rt < 4 {
        1
    } else {
        n_threads.max(1)
    };
    let row_locks: Vec<Mutex<()>> = if eff_threads > 1 {
        (0..nr).map(|_| Mutex::new(())).collect()
    } else {
        Vec::new()
    };
    let chunk = (n_rt / (eff_threads * 4)).clamp(1, 16);

    parallel_for_chunks(n_rt, chunk, eff_threads, |rt0, rt1| {
        let mut local_rows: Vec<Vec<f64>> = Vec::new();
        for rt in rt0..rt1 {
            let edges_a = &inc_r[rt];
            let deg_a = edges_a.len();
            if deg_a == 0 {
                continue;
            }
            if local_rows.len() < deg_a {
                local_rows.resize_with(deg_a, || vec![0.0_f64; row_stride]);
            }
            for row in local_rows.iter_mut().take(deg_a) {
                row.fill(0.0);
            }

            let orig_ta = r_tris[rt];
            let go = &tri_r[rt];

            // Direct interaction pass (symmetrized once per triangle pair)
            for ct in 0..n_ct {
                let gs = &tri_c[ct];
                let mut mom = eval_tri_pair(go, gs, k);
                if orig_ta == c_tris[ct] {
                    for ax in 0..3 {
                        let sr = 0.5 * (mom.sm_re[ax] + mom.sn_re[ax]);
                        let si = 0.5 * (mom.sm_im[ax] + mom.sn_im[ax]);
                        mom.sm_re[ax] = sr;
                        mom.sn_re[ax] = sr;
                        mom.sm_im[ax] = si;
                        mom.sn_im[ax] = si;
                    }
                } else {
                    let rc = norm3(sub3(go.cent, gs.cent));
                    if rc < NEAR_DIAM_FACTOR * go.diam.max(gs.diam) {
                        let mr = eval_tri_pair(gs, go, k);
                        mom.s0_re = 0.5 * (mom.s0_re + mr.s0_re);
                        mom.s0_im = 0.5 * (mom.s0_im + mr.s0_im);
                        mom.dd_re = 0.5 * (mom.dd_re + mr.dd_re);
                        mom.dd_im = 0.5 * (mom.dd_im + mr.dd_im);
                        for ax in 0..3 {
                            let sm_r = 0.5 * (mom.sm_re[ax] + mr.sn_re[ax]);
                            let sm_i = 0.5 * (mom.sm_im[ax] + mr.sn_im[ax]);
                            let sn_r = 0.5 * (mom.sn_re[ax] + mr.sm_re[ax]);
                            let sn_i = 0.5 * (mom.sn_im[ax] + mr.sm_im[ax]);
                            mom.sm_re[ax] = sm_r;
                            mom.sm_im[ax] = sm_i;
                            mom.sn_re[ax] = sn_r;
                            mom.sn_im[ax] = sn_i;
                        }
                    }
                }

                let edges_b = &inc_c[ct];
                for ka in 0..deg_a {
                    let ea = &edges_a[ka];
                    let crow = &mut local_rows[ka];
                    for eb in edges_b {
                        accumulate_incident_pair(
                            crow, ea, eb, &mom, c_v_re, c_v_im, c_s_re, c_s_im,
                        );
                    }
                }
            }

            // Optional PEC/real image pass (symmetrized once per near image pair)
            if let (Some(ref tc_img), Some(ref tr_img)) = (&tri_c_img, &tri_r_img) {
                for ct in 0..n_ct {
                    let gs_i = &tc_img[ct];
                    let mut mom_i = eval_tri_pair(go, gs_i, k);
                    let rc_i = norm3(sub3(go.cent, gs_i.cent));
                    if rc_i < NEAR_DIAM_FACTOR * go.diam.max(gs_i.diam) {
                        let mr_i = eval_tri_pair(&tri_c[ct], &tr_img[rt], k);
                        mom_i.s0_re = 0.5 * (mom_i.s0_re + mr_i.s0_re);
                        mom_i.s0_im = 0.5 * (mom_i.s0_im + mr_i.s0_im);
                        mom_i.dd_re = 0.5 * (mom_i.dd_re + mr_i.dd_re);
                        mom_i.dd_im = 0.5 * (mom_i.dd_im + mr_i.dd_im);
                        let z_sign = [1.0_f64, 1.0_f64, -1.0_f64];
                        for ax in 0..3 {
                            let sgn = z_sign[ax];
                            let sm_r = 0.5 * (mom_i.sm_re[ax] + sgn * mr_i.sn_re[ax]);
                            let sm_i = 0.5 * (mom_i.sm_im[ax] + sgn * mr_i.sn_im[ax]);
                            let sn_r = 0.5 * (mom_i.sn_re[ax] + sgn * mr_i.sm_re[ax]);
                            let sn_i = 0.5 * (mom_i.sn_im[ax] + sgn * mr_i.sm_im[ax]);
                            mom_i.sm_re[ax] = sm_r;
                            mom_i.sm_im[ax] = sm_i;
                            mom_i.sn_re[ax] = sn_r;
                            mom_i.sn_im[ax] = sn_i;
                        }
                    }

                    let edges_b = &inc_c_img[ct];
                    for ka in 0..deg_a {
                        let ea = &edges_a[ka];
                        let crow = &mut local_rows[ka];
                        for eb in edges_b {
                            accumulate_incident_pair(
                                crow, ea, eb, &mom_i, -c_v_re, -c_v_im, -c_s_re, -c_s_im,
                            );
                        }
                    }
                }
            }

            // Optional metallic sheet loss on coincident triangle orig_ta == orig_tb
            if zs_re != 0.0 || zs_im != 0.0 {
                let ct_same = c_slot[orig_ta];
                if ct_same != usize::MAX {
                    let edges_b = &inc_c[ct_same];
                    let area = go.area;
                    for ka in 0..deg_a {
                        let ea = &edges_a[ka];
                        let cp = 0.5 * ea.scale;
                        let crow = &mut local_rows[ka];
                        for eb in edges_b {
                            let cq = 0.5 * eb.scale;
                            let mut dot_acc = 0.0_f64;
                            for p in 0..7 {
                                let qp = go.qpts[p];
                                dot_acc += W7[p]
                                    * (cp * cq)
                                    * dot3(sub3(qp, ea.r_opp), sub3(qp, eb.r_opp));
                            }
                            let dv = area * dot_acc;
                            let off = 2 * eb.edge_idx;
                            crow[off] += zs_re * dv;
                            crow[off + 1] += zs_im * dv;
                        }
                    }
                }
            }

            // Merge per-row contributions into out_blk
            for ka in 0..deg_a {
                let r_local = edges_a[ka].edge_idx;
                let crow = &local_rows[ka];
                let _guard = if eff_threads > 1 {
                    Some(row_locks[r_local].lock().unwrap())
                } else {
                    None
                };
                unsafe {
                    let dst = std::slice::from_raw_parts_mut(
                        out_ptr.as_ptr().add(r_local * row_stride),
                        row_stride,
                    );
                    for j in 0..row_stride {
                        dst[j] += crow[j];
                    }
                }
            }
        }
    });
}

