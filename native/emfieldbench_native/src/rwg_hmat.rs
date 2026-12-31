//! Multi-level 3D RWG H-Matrix / ACA solver core (`AFB-13`, ABI v3).
//!
//! Precomputes triangle geometry (`TriGeom`) and per-edge metadata once,
//! builds a balanced spatial binary cluster tree + symmetric block-cluster
//! tree exploiting complex reciprocity (`Z = Z^T`), runs multi-threaded
//! partial-pivoting ACA compression (with Frobenius stopping, disjoint-cluster
//! safeguards, and adaptive multi-level subdivision on rank saturation),
//! factors exact leaf diagonal blocks for Block-Jacobi / Block-SGS
//! preconditioning, and executes lock-free multi-threaded H-matrix matvecs.

use std::f64::consts::PI;
use std::sync::Mutex;

use crate::pool::parallel_for_chunks;
use crate::rwg::{
    accumulate_incident_pair, build_tri_geom, dot3, eval_tri_pair, norm3, sub3, IncidentEdge,
    TriGeom, TriMoments, NEAR_DIAM_FACTOR, W7,
};

const MAX_CLUSTER_KR: f64 = 6.0 * PI;

#[derive(Clone, Copy)]
struct EdgeInfo {
    tp: usize,
    tm: i64,
    sc_p: f64,
    sc_m: f64,
    rp: [f64; 3],
    rm: [f64; 3],
    rp_img: [f64; 3],
    rm_img: [f64; 3],
    mid: [f64; 3],
    lo: [f64; 3],
    hi: [f64; 3],
}

struct RwgMeshCtx {
    tri_o: Vec<TriGeom>,
    tri_img: Option<Vec<TriGeom>>,
    edges: Vec<EdgeInfo>,
    k: f64,
    c_v_re: f64,
    c_v_im: f64,
    c_s_re: f64,
    c_s_im: f64,
    has_image: bool,
    zs_re: f64,
    zs_im: f64,
}

struct ClusterNode {
    idx: Vec<usize>,
    center: [f64; 3],
    radius: f64,
    left: Option<usize>,
    right: Option<usize>,
    leaf_id: Option<usize>,
    depth: usize,
}

struct NearTask {
    a: usize,
    b: usize,
    sym: bool,
}

struct FarTask {
    a: usize,
    b: usize,
    sym: bool,
}

struct NearBlock {
    row_idx: Vec<usize>,
    col_idx: Vec<usize>,
    row_leaf: usize,
    col_leaf: usize,
    sym: bool,
    /// Row-major interleaved complex128: `len == 2 * nr * nc`.
    data: Vec<f64>,
}

struct FarBlock {
    row_idx: Vec<usize>,
    col_idx: Vec<usize>,
    sym: bool,
    rank: usize,
    /// Row-major `(nr, rank)` complex128: `len == 2 * nr * rank`.
    u: Vec<f64>,
    /// Row-major `(rank, nc)` complex128: `len == 2 * rank * nc`.
    w: Vec<f64>,
    stop_reason: u8, // 0 = tol, 1 = max_rank, 2 = zero
    stop_ratio: f64,
    entry_evals: u64,
}

struct DiagLu {
    idx: Vec<usize>,
    n: usize,
    lu: Vec<f64>, // row-major complex128 (n, n)
    piv: Vec<usize>,
    ok: bool,
}

struct NearAdj {
    block_idx: usize,
    other_leaf: usize,
    /// If true, this leaf is `col_leaf` of the stored `(row_leaf, col_leaf)` block,
    /// so we multiply by `B^T` (plain transpose).
    transpose: bool,
}

pub struct RwgHmatHandle {
    pub m: usize,
    pub n_blocks: usize,
    pub n_tree_nodes: usize,
    pub tree_depth: usize,
    near: Vec<NearBlock>,
    far: Vec<FarBlock>,
    diag_lu: Vec<DiagLu>,
    near_lower: Vec<Vec<NearAdj>>,
    near_upper: Vec<Vec<NearAdj>>,
    mem_near_bytes: u64,
    mem_far_bytes: u64,
    mem_precond_bytes: u64,
    entry_evals: u64,
}

#[derive(Clone, Copy)]
pub struct RwgHmatStatsOut {
    pub n_blocks: u64,
    pub n_tree_nodes: u64,
    pub tree_depth: u64,
    pub n_near: u64,
    pub n_far: u64,
    pub rank_min: u64,
    pub rank_max: u64,
    pub rank_sum: u64,
    pub stop_by_tol: u64,
    pub stop_by_max_rank: u64,
    pub stop_by_zero: u64,
    pub mem_near_bytes: u64,
    pub mem_far_bytes: u64,
    pub mem_precond_bytes: u64,
    pub entry_evals: u64,
    pub stop_ratio_max: f64,
}

/// Compact per-cluster triangle lookup for fast O(n_tris_cluster) row/col probes.
struct ClusterTriCache {
    tris: Vec<usize>,
    inc: Vec<Vec<IncidentEdge>>,
    inc_img: Vec<Vec<IncidentEdge>>,
}

fn build_cluster_tri_cache(ctx: &RwgMeshCtx, edge_ids: &[usize]) -> ClusterTriCache {
    let mut pairs: Vec<(usize, IncidentEdge, Option<IncidentEdge>)> =
        Vec::with_capacity(edge_ids.len() * 2);
    for (local_i, &eid) in edge_ids.iter().enumerate() {
        let e = &ctx.edges[eid];
        let ie_p = IncidentEdge {
            edge_idx: local_i,
            scale: e.sc_p,
            r_opp: e.rp,
        };
        let ie_p_img = if ctx.has_image {
            Some(IncidentEdge {
                edge_idx: local_i,
                scale: e.sc_p,
                r_opp: e.rp_img,
            })
        } else {
            None
        };
        pairs.push((e.tp, ie_p, ie_p_img));

        if e.tm >= 0 {
            let tm = e.tm as usize;
            let ie_m = IncidentEdge {
                edge_idx: local_i,
                scale: e.sc_m,
                r_opp: e.rm,
            };
            let ie_m_img = if ctx.has_image {
                Some(IncidentEdge {
                    edge_idx: local_i,
                    scale: e.sc_m,
                    r_opp: e.rm_img,
                })
            } else {
                None
            };
            pairs.push((tm, ie_m, ie_m_img));
        }
    }
    pairs.sort_unstable_by_key(|p| p.0);

    let mut tris: Vec<usize> = Vec::new();
    let mut inc: Vec<Vec<IncidentEdge>> = Vec::new();
    let mut inc_img: Vec<Vec<IncidentEdge>> = Vec::new();

    for (t, ie, ie_img) in pairs {
        if tris.last().copied() != Some(t) {
            tris.push(t);
            inc.push(Vec::with_capacity(3));
            if ctx.has_image {
                inc_img.push(Vec::with_capacity(3));
            }
        }
        inc.last_mut().unwrap().push(ie);
        if let Some(im) = ie_img {
            inc_img.last_mut().unwrap().push(im);
        }
    }

    ClusterTriCache { tris, inc, inc_img }
}

#[inline(always)]
fn symmetrize_direct_moment(
    go: &TriGeom,
    gs: &TriGeom,
    ta: usize,
    tb: usize,
    k: f64,
) -> TriMoments {
    let mut mom = eval_tri_pair(go, gs, k);
    if ta == tb {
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
    mom
}

#[inline(always)]
fn symmetrize_image_moment(
    go: &TriGeom,
    gs_orig: &TriGeom,
    go_img: &TriGeom,
    gs_img: &TriGeom,
    k: f64,
) -> TriMoments {
    let mut mom_i = eval_tri_pair(go, gs_img, k);
    let rc_i = norm3(sub3(go.cent, gs_img.cent));
    if rc_i < NEAR_DIAM_FACTOR * go.diam.max(gs_img.diam) {
        let mr_i = eval_tri_pair(gs_orig, go_img, k);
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
    mom_i
}

/// Evaluate an exact `(nr, nc)` dense sub-block from precomputed `RwgMeshCtx`.
fn eval_dense_subblock(ctx: &RwgMeshCtx, row_edges: &[usize], col_edges: &[usize]) -> Vec<f64> {
    let nr = row_edges.len();
    let nc = col_edges.len();
    let mut out = vec![0.0_f64; 2 * nr * nc];
    if nr == 0 || nc == 0 {
        return out;
    }

    let r_cache = build_cluster_tri_cache(ctx, row_edges);
    let c_cache = build_cluster_tri_cache(ctx, col_edges);
    let row_stride = 2 * nc;
    let has_zs = ctx.zs_re != 0.0 || ctx.zs_im != 0.0;

    for rt in 0..r_cache.tris.len() {
        let orig_ta = r_cache.tris[rt];
        let go = &ctx.tri_o[orig_ta];
        let edges_a = &r_cache.inc[rt];

        // Direct pass
        for ct in 0..c_cache.tris.len() {
            let orig_tb = c_cache.tris[ct];
            let gs = &ctx.tri_o[orig_tb];
            let mom = symmetrize_direct_moment(go, gs, orig_ta, orig_tb, ctx.k);
            let edges_b = &c_cache.inc[ct];
            for ea in edges_a {
                let row_slice = &mut out[ea.edge_idx * row_stride..(ea.edge_idx + 1) * row_stride];
                for eb in edges_b {
                    accumulate_incident_pair(
                        row_slice, ea, eb, &mom, ctx.c_v_re, ctx.c_v_im, ctx.c_s_re, ctx.c_s_im,
                    );
                }
            }
        }

        // Optional PEC/real image pass
        if let Some(ref t_img) = ctx.tri_img {
            let go_img = &t_img[orig_ta];
            for ct in 0..c_cache.tris.len() {
                let orig_tb = c_cache.tris[ct];
                let mom_i = symmetrize_image_moment(
                    go,
                    &ctx.tri_o[orig_tb],
                    go_img,
                    &t_img[orig_tb],
                    ctx.k,
                );
                let edges_b = &c_cache.inc_img[ct];
                for ea in edges_a {
                    let row_slice =
                        &mut out[ea.edge_idx * row_stride..(ea.edge_idx + 1) * row_stride];
                    for eb in edges_b {
                        accumulate_incident_pair(
                            row_slice,
                            ea,
                            eb,
                            &mom_i,
                            -ctx.c_v_re,
                            -ctx.c_v_im,
                            -ctx.c_s_re,
                            -ctx.c_s_im,
                        );
                    }
                }
            }
        }

        // Optional metallic sheet loss on coincident triangle
        if has_zs {
            if let Ok(ct_same) = c_cache.tris.binary_search(&orig_ta) {
                let edges_b = &c_cache.inc[ct_same];
                let area = go.area;
                for ea in edges_a {
                    let cp = 0.5 * ea.scale;
                    let row_slice =
                        &mut out[ea.edge_idx * row_stride..(ea.edge_idx + 1) * row_stride];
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
                        row_slice[off] += ctx.zs_re * dv;
                        row_slice[off + 1] += ctx.zs_im * dv;
                    }
                }
            }
        }
    }

    out
}

/// Evaluate one exact row (edge `eid` vs `target_cache`) into `out` (`len == 2 * n_target`).
/// Because `Z = Z^T`, the exact same function evaluates a column when `target_cache`
/// is the row cluster cache!
fn eval_one_edge_vs_cache(
    ctx: &RwgMeshCtx,
    eid: usize,
    target_cache: &ClusterTriCache,
    out: &mut [f64],
) {
    out.fill(0.0);
    let e = &ctx.edges[eid];
    let has_zs = ctx.zs_re != 0.0 || ctx.zs_im != 0.0;

    let mut halves = [(0usize, IncidentEdge { edge_idx: 0, scale: 0.0, r_opp: [0.0; 3] }); 2];
    let mut n_halves = 1usize;
    halves[0] = (
        e.tp,
        IncidentEdge {
            edge_idx: 0,
            scale: e.sc_p,
            r_opp: e.rp,
        },
    );
    if e.tm >= 0 {
        halves[1] = (
            e.tm as usize,
            IncidentEdge {
                edge_idx: 0,
                scale: e.sc_m,
                r_opp: e.rm,
            },
        );
        n_halves = 2;
    }

    for h in 0..n_halves {
        let (orig_ta, ea) = halves[h];
        let go = &ctx.tri_o[orig_ta];

        for ct in 0..target_cache.tris.len() {
            let orig_tb = target_cache.tris[ct];
            let gs = &ctx.tri_o[orig_tb];
            let mom = symmetrize_direct_moment(go, gs, orig_ta, orig_tb, ctx.k);
            for eb in &target_cache.inc[ct] {
                accumulate_incident_pair(
                    out, &ea, eb, &mom, ctx.c_v_re, ctx.c_v_im, ctx.c_s_re, ctx.c_s_im,
                );
            }
        }

        if let Some(ref t_img) = ctx.tri_img {
            let go_img = &t_img[orig_ta];
            for ct in 0..target_cache.tris.len() {
                let orig_tb = target_cache.tris[ct];
                let mom_i = symmetrize_image_moment(
                    go,
                    &ctx.tri_o[orig_tb],
                    go_img,
                    &t_img[orig_tb],
                    ctx.k,
                );
                for eb in &target_cache.inc_img[ct] {
                    accumulate_incident_pair(
                        out,
                        &ea,
                        eb,
                        &mom_i,
                        -ctx.c_v_re,
                        -ctx.c_v_im,
                        -ctx.c_s_re,
                        -ctx.c_s_im,
                    );
                }
            }
        }

        if has_zs {
            if let Ok(ct_same) = target_cache.tris.binary_search(&orig_ta) {
                let area = go.area;
                let cp = 0.5 * ea.scale;
                for eb in &target_cache.inc[ct_same] {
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
                    out[off] += ctx.zs_re * dv;
                    out[off + 1] += ctx.zs_im * dv;
                }
            }
        }
    }
}

struct AcaOutput {
    rank: usize,
    u: Vec<f64>, // row-major (nr, rank) complex128
    w: Vec<f64>, // row-major (rank, nc) complex128
    stop_reason: u8,
    stop_ratio: f64,
    entry_evals: u64,
}

/// Adaptive Cross Approximation (partial pivoting + Frobenius stopping +
/// disjoint-cluster probe safeguard) on a far RWG block `(row_edges, col_edges)`.
fn aca_compress_rwg_block(
    ctx: &RwgMeshCtx,
    row_edges: &[usize],
    col_edges: &[usize],
    tol: f64,
    max_rank: usize,
) -> AcaOutput {
    let nr = row_edges.len();
    let nc = col_edges.len();
    let k_cap = max_rank.min(nr).min(nc);
    if nr == 0 || nc == 0 || k_cap == 0 {
        return AcaOutput {
            rank: 0,
            u: Vec::new(),
            w: Vec::new(),
            stop_reason: 2,
            stop_ratio: 0.0,
            entry_evals: 0,
        };
    }

    let r_cache = build_cluster_tri_cache(ctx, row_edges);
    let c_cache = build_cluster_tri_cache(ctx, col_edges);

    let mut us: Vec<Vec<f64>> = Vec::with_capacity(k_cap.min(32));
    let mut ws: Vec<Vec<f64>> = Vec::with_capacity(k_cap.min(32));
    let mut used_rows = vec![false; nr];
    let mut used_cols = vec![false; nc];
    let mut evals: u64 = 0;

    let mut row_buf = vec![0.0_f64; 2 * nc];
    let mut col_buf = vec![0.0_f64; 2 * nr];
    let mut probe_buf = vec![0.0_f64; 2 * nc];

    let eval_res_row = |i_loc: usize,
                        us: &[Vec<f64>],
                        ws: &[Vec<f64>],
                        buf: &mut [f64],
                        evals: &mut u64| {
        eval_one_edge_vs_cache(ctx, row_edges[i_loc], &c_cache, buf);
        *evals += nc as u64;
        for l in 0..us.len() {
            let ur = us[l][2 * i_loc];
            let ui = us[l][2 * i_loc + 1];
            let wl = &ws[l];
            for j in 0..nc {
                let wr = wl[2 * j];
                let wi = wl[2 * j + 1];
                buf[2 * j] -= ur * wr - ui * wi;
                buf[2 * j + 1] -= ur * wi + ui * wr;
            }
        }
    };

    let eval_res_col = |j_loc: usize,
                        us: &[Vec<f64>],
                        ws: &[Vec<f64>],
                        buf: &mut [f64],
                        evals: &mut u64| {
        eval_one_edge_vs_cache(ctx, col_edges[j_loc], &r_cache, buf);
        *evals += nr as u64;
        for l in 0..us.len() {
            let wr = ws[l][2 * j_loc];
            let wi = ws[l][2 * j_loc + 1];
            let ul = &us[l];
            for i in 0..nr {
                let ur = ul[2 * i];
                let ui = ul[2 * i + 1];
                buf[2 * i] -= ur * wr - ui * wi;
                buf[2 * i + 1] -= ur * wi + ui * wr;
            }
        }
    };

    // Initial seed: probe up to 4 strided rows to handle disjoint/orthogonal array clusters
    let n_init = nr.min(4);
    let mut cur_row = 0usize;
    let mut best_init_max = -1.0_f64;
    for s in 0..n_init {
        let cand_i = (s * nr) / n_init;
        eval_res_row(cand_i, &us, &ws, &mut probe_buf, &mut evals);
        let mut mx = 0.0_f64;
        for j in 0..nc {
            let a2 = probe_buf[2 * j] * probe_buf[2 * j]
                + probe_buf[2 * j + 1] * probe_buf[2 * j + 1];
            if a2 > mx {
                mx = a2;
            }
        }
        if mx > best_init_max {
            best_init_max = mx;
            cur_row = cand_i;
            row_buf.copy_from_slice(&probe_buf);
        }
    }

    let mut have_row_buf = true;
    let mut frob_sq = 0.0_f64;
    let mut first_pivot_abs = 0.0_f64;
    let stop_reason: u8;
    let mut stop_ratio = 0.0_f64;
    let mut stride_cursor = (nr / 3).max(1);

    loop {
        if !have_row_buf {
            eval_res_row(cur_row, &us, &ws, &mut row_buf, &mut evals);
        }
        have_row_buf = false;

        // Find largest pivot column in current residual row
        let mut best_j = usize::MAX;
        let mut best_j_abs2 = 0.0_f64;
        for j in 0..nc {
            if used_cols[j] {
                continue;
            }
            let a2 = row_buf[2 * j] * row_buf[2 * j] + row_buf[2 * j + 1] * row_buf[2 * j + 1];
            if a2 > best_j_abs2 {
                best_j_abs2 = a2;
                best_j = j;
            }
        }

        if best_j == usize::MAX || best_j_abs2 <= 1.0e-300 {
            used_rows[cur_row] = true;
            // Try one unvisited strided row before declaring zero residual
            let mut found_next = None;
            for step in 0..nr {
                let idx = (stride_cursor + step) % nr;
                if !used_rows[idx] {
                    stride_cursor = (idx + (nr / 3).max(1)) % nr;
                    found_next = Some(idx);
                    break;
                }
            }
            if let Some(next_i) = found_next {
                eval_res_row(next_i, &us, &ws, &mut row_buf, &mut evals);
                let mut mx2 = 0.0_f64;
                for j in 0..nc {
                    if !used_cols[j] {
                        let a2 = row_buf[2 * j] * row_buf[2 * j]
                            + row_buf[2 * j + 1] * row_buf[2 * j + 1];
                        if a2 > mx2 {
                            mx2 = a2;
                        }
                    }
                }
                if mx2 > 1.0e-300 && (first_pivot_abs == 0.0 || mx2.sqrt() > tol * first_pivot_abs)
                {
                    cur_row = next_i;
                    have_row_buf = true;
                    continue;
                }
            }
            stop_reason = if us.is_empty() { 2 } else { 0 };
            break;
        }

        let rho_re = row_buf[2 * best_j];
        let rho_im = row_buf[2 * best_j + 1];
        let rho_abs = best_j_abs2.sqrt();
        if us.is_empty() {
            first_pivot_abs = rho_abs;
        }

        if us.len() >= k_cap {
            stop_reason = if k_cap < nr.min(nc) { 1 } else { 0 };
            stop_ratio = if first_pivot_abs > 0.0 {
                rho_abs / first_pivot_abs
            } else {
                0.0
            };
            break;
        }

        used_rows[cur_row] = true;
        used_cols[best_j] = true;

        eval_res_col(best_j, &us, &ws, &mut col_buf, &mut evals);

        // Balanced scaling without complex sqrt:
        // u_k = col / sqrt(|rho|), w_k = row * (sqrt(|rho|) / rho)
        // => u_k * w_k = col * row / rho
        let s = rho_abs.sqrt();
        let inv_s = 1.0 / s;
        let w_scale_re = (s * rho_re) / best_j_abs2;
        let w_scale_im = -(s * rho_im) / best_j_abs2;

        let mut uk = vec![0.0_f64; 2 * nr];
        let mut wk = vec![0.0_f64; 2 * nc];
        let mut uk_norm2 = 0.0_f64;
        let mut wk_norm2 = 0.0_f64;

        let mut next_row = usize::MAX;
        let mut next_row_abs2 = -1.0_f64;
        for i in 0..nr {
            let cr = col_buf[2 * i];
            let ci = col_buf[2 * i + 1];
            let a2 = cr * cr + ci * ci;
            if !used_rows[i] && a2 > next_row_abs2 {
                next_row_abs2 = a2;
                next_row = i;
            }
            let ur = cr * inv_s;
            let ui = ci * inv_s;
            uk[2 * i] = ur;
            uk[2 * i + 1] = ui;
            uk_norm2 += ur * ur + ui * ui;
        }

        for j in 0..nc {
            let rr = row_buf[2 * j];
            let ri = row_buf[2 * j + 1];
            let wr = rr * w_scale_re - ri * w_scale_im;
            let wi = rr * w_scale_im + ri * w_scale_re;
            wk[2 * j] = wr;
            wk[2 * j + 1] = wi;
            wk_norm2 += wr * wr + wi * wi;
        }

        // Incremental Frobenius norm update:
        // ||A_k||_F^2 = ||A_{k-1}||_F^2 + 2 Re sum_l (u_l^H u_k)(w_l^H w_k) + ||u_k||^2 ||w_k||^2
        let mut cross = 0.0_f64;
        for l in 0..us.len() {
            let mut du_r = 0.0_f64;
            let mut du_i = 0.0_f64;
            let ul = &us[l];
            for i in 0..nr {
                let ar = ul[2 * i];
                let ai = ul[2 * i + 1];
                let br = uk[2 * i];
                let bi = uk[2 * i + 1];
                du_r += ar * br + ai * bi;
                du_i += ar * bi - ai * br;
            }
            let mut dw_r = 0.0_f64;
            let mut dw_i = 0.0_f64;
            let wl = &ws[l];
            for j in 0..nc {
                let ar = wl[2 * j];
                let ai = wl[2 * j + 1];
                let br = wk[2 * j];
                let bi = wk[2 * j + 1];
                dw_r += ar * br + ai * bi;
                dw_i += ar * bi - ai * br;
            }
            cross += du_r * dw_r - du_i * dw_i;
        }
        let step_norm2 = uk_norm2 * wk_norm2;
        frob_sq = (frob_sq + 2.0 * cross + step_norm2).max(step_norm2);
        let step_ratio = (step_norm2 / frob_sq.max(1.0e-300)).sqrt();

        us.push(uk);
        ws.push(wk);

        if step_ratio <= tol {
            // Safeguard: probe one strided unvisited row to prevent early stop on
            // disjoint/orthogonal sub-blocks (e.g. dual-pol AESA elements).
            let mut extra_row = None;
            if us.len() < k_cap && nr > us.len() + 1 {
                for step in 0..nr {
                    let idx = (stride_cursor + step) % nr;
                    if !used_rows[idx] {
                        stride_cursor = (idx + (nr / 3).max(1)) % nr;
                        extra_row = Some(idx);
                        break;
                    }
                }
            }
            if let Some(ex_i) = extra_row {
                eval_res_row(ex_i, &us, &ws, &mut probe_buf, &mut evals);
                let mut ex_norm2 = 0.0_f64;
                for j in 0..nc {
                    ex_norm2 += probe_buf[2 * j] * probe_buf[2 * j]
                        + probe_buf[2 * j + 1] * probe_buf[2 * j + 1];
                }
                if (ex_norm2 * (nr as f64)).sqrt() > 5.0 * tol * frob_sq.sqrt() {
                    cur_row = ex_i;
                    row_buf.copy_from_slice(&probe_buf);
                    have_row_buf = true;
                    continue;
                }
            }
            stop_reason = 0; // tol
            stop_ratio = step_ratio;
            break;
        }

        if next_row == usize::MAX {
            stop_reason = 0;
            stop_ratio = step_ratio;
            break;
        }
        cur_row = next_row;
    }

    let rank = us.len();
    let mut u_flat = vec![0.0_f64; 2 * nr * rank];
    let mut w_flat = vec![0.0_f64; 2 * rank * nc];
    for k_i in 0..rank {
        let uk = &us[k_i];
        for i in 0..nr {
            let dst = 2 * (i * rank + k_i);
            u_flat[dst] = uk[2 * i];
            u_flat[dst + 1] = uk[2 * i + 1];
        }
        let dst_row = 2 * k_i * nc;
        w_flat[dst_row..dst_row + 2 * nc].copy_from_slice(&ws[k_i]);
    }

    AcaOutput {
        rank,
        u: u_flat,
        w: w_flat,
        stop_reason,
        stop_ratio,
        entry_evals: evals,
    }
}

fn build_cluster_tree(edges: &[EdgeInfo], block_size: usize) -> (Vec<ClusterNode>, Vec<usize>, usize) {
    let m = edges.len();
    let mut nodes: Vec<ClusterNode> = Vec::new();
    let mut leaves: Vec<usize> = Vec::new();
    if m == 0 {
        return (nodes, leaves, 0);
    }

    fn rec(
        edges: &[EdgeInfo],
        mut idx: Vec<usize>,
        block_size: usize,
        depth: usize,
        nodes: &mut Vec<ClusterNode>,
        leaves: &mut Vec<usize>,
    ) -> usize {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut m_lo = [f64::INFINITY; 3];
        let mut m_hi = [f64::NEG_INFINITY; 3];
        for &eid in &idx {
            let e = &edges[eid];
            for ax in 0..3 {
                if e.lo[ax] < lo[ax] {
                    lo[ax] = e.lo[ax];
                }
                if e.hi[ax] > hi[ax] {
                    hi[ax] = e.hi[ax];
                }
                if e.mid[ax] < m_lo[ax] {
                    m_lo[ax] = e.mid[ax];
                }
                if e.mid[ax] > m_hi[ax] {
                    m_hi[ax] = e.mid[ax];
                }
            }
        }
        let center = [
            0.5 * (lo[0] + hi[0]),
            0.5 * (lo[1] + hi[1]),
            0.5 * (lo[2] + hi[2]),
        ];
        let radius = 0.5 * norm3(sub3(hi, lo));

        let my_id = nodes.len();
        if idx.len() <= block_size {
            idx.sort_unstable();
            let lid = leaves.len();
            leaves.push(my_id);
            nodes.push(ClusterNode {
                idx,
                center,
                radius,
                left: None,
                right: None,
                leaf_id: Some(lid),
                depth,
            });
            return my_id;
        }

        let span = [m_hi[0] - m_lo[0], m_hi[1] - m_lo[1], m_hi[2] - m_lo[2]];
        let axis = if span[0] >= span[1] && span[0] >= span[2] {
            0
        } else if span[1] >= span[2] {
            1
        } else {
            2
        };

        idx.sort_by(|&a, &b| {
            edges[a].mid[axis]
                .total_cmp(&edges[b].mid[axis])
                .then_with(|| a.cmp(&b))
        });
        let mid = idx.len() / 2;
        let right_idx = idx.split_off(mid);
        let left_idx = idx;

        let mut all_sorted = Vec::with_capacity(left_idx.len() + right_idx.len());
        all_sorted.extend_from_slice(&left_idx);
        all_sorted.extend_from_slice(&right_idx);
        all_sorted.sort_unstable();

        nodes.push(ClusterNode {
            idx: all_sorted,
            center,
            radius,
            left: None,
            right: None,
            leaf_id: None,
            depth,
        });

        let l_id = rec(edges, left_idx, block_size, depth + 1, nodes, leaves);
        let r_id = rec(edges, right_idx, block_size, depth + 1, nodes, leaves);
        nodes[my_id].left = Some(l_id);
        nodes[my_id].right = Some(r_id);
        my_id
    }

    let root_idx: Vec<usize> = (0..m).collect();
    rec(edges, root_idx, block_size, 0, &mut nodes, &mut leaves);
    let max_depth = nodes.iter().map(|n| n.depth).max().unwrap_or(0);
    (nodes, leaves, max_depth)
}

#[inline(always)]
fn is_admissible(a: &ClusterNode, b: &ClusterNode, eta: f64) -> bool {
    if eta <= 0.0 {
        return false;
    }
    norm3(sub3(a.center, b.center)) >= eta * (a.radius + b.radius)
}

fn collect_block_tasks(
    nodes: &[ClusterNode],
    a: usize,
    b: usize,
    eta: f64,
    k: f64,
    near_tasks: &mut Vec<NearTask>,
    far_tasks: &mut Vec<FarTask>,
) {
    if a == b {
        if let (Some(l), Some(r)) = (nodes[a].left, nodes[a].right) {
            collect_block_tasks(nodes, l, l, eta, k, near_tasks, far_tasks);
            collect_block_tasks(nodes, l, r, eta, k, near_tasks, far_tasks);
            collect_block_tasks(nodes, r, r, eta, k, near_tasks, far_tasks);
        } else {
            near_tasks.push(NearTask { a, b, sym: false });
        }
        return;
    }

    let na = &nodes[a];
    let nb = &nodes[b];
    let a_kids = na.left.is_some();
    let b_kids = nb.left.is_some();

    if is_admissible(na, nb, eta) {
        let max_kr = k * na.radius.max(nb.radius);
        if (!a_kids && !b_kids) || max_kr <= MAX_CLUSTER_KR {
            far_tasks.push(FarTask { a, b, sym: true });
            return;
        }
    }

    if !a_kids && !b_kids {
        near_tasks.push(NearTask { a, b, sym: true });
        return;
    }

    if a_kids && (!b_kids || na.radius >= nb.radius) {
        let (al, ar) = (na.left.unwrap(), na.right.unwrap());
        collect_block_tasks(nodes, al, b, eta, k, near_tasks, far_tasks);
        collect_block_tasks(nodes, ar, b, eta, k, near_tasks, far_tasks);
    } else {
        let (bl, br) = (nb.left.unwrap(), nb.right.unwrap());
        collect_block_tasks(nodes, a, bl, eta, k, near_tasks, far_tasks);
        collect_block_tasks(nodes, a, br, eta, k, near_tasks, far_tasks);
    }
}

fn process_far_task_recursive(
    ctx: &RwgMeshCtx,
    nodes: &[ClusterNode],
    a: usize,
    b: usize,
    sym: bool,
    tol: f64,
    max_rank: usize,
    out_near: &mut Vec<NearBlock>,
    out_far: &mut Vec<FarBlock>,
) {
    let na = &nodes[a];
    let nb = &nodes[b];
    let nr = na.idx.len();
    let nc = nb.idx.len();
    let a_kids = na.left.is_some();
    let b_kids = nb.left.is_some();

    let aca = aca_compress_rwg_block(ctx, &na.idx, &nb.idx, tol, max_rank);

    // If rank saturated or compression didn't beat dense storage, subdivide when non-leaf!
    let no_savings = aca.rank * (nr + nc) >= nr * nc;
    if (aca.stop_reason == 1 || no_savings) && (a_kids || b_kids) {
        if a_kids && (!b_kids || na.radius >= nb.radius) {
            let (al, ar) = (na.left.unwrap(), na.right.unwrap());
            process_far_task_recursive(ctx, nodes, al, b, sym, tol, max_rank, out_near, out_far);
            process_far_task_recursive(ctx, nodes, ar, b, sym, tol, max_rank, out_near, out_far);
        } else {
            let (bl, br) = (nb.left.unwrap(), nb.right.unwrap());
            process_far_task_recursive(ctx, nodes, a, bl, sym, tol, max_rank, out_near, out_far);
            process_far_task_recursive(ctx, nodes, a, br, sym, tol, max_rank, out_near, out_far);
        }
        return;
    }

    if aca.stop_reason == 1 && no_savings && !a_kids && !b_kids {
        let data = eval_dense_subblock(ctx, &na.idx, &nb.idx);
        out_near.push(NearBlock {
            row_idx: na.idx.clone(),
            col_idx: nb.idx.clone(),
            row_leaf: na.leaf_id.unwrap(),
            col_leaf: nb.leaf_id.unwrap(),
            sym,
            data,
        });
        return;
    }

    out_far.push(FarBlock {
        row_idx: na.idx.clone(),
        col_idx: nb.idx.clone(),
        sym,
        rank: aca.rank,
        u: aca.u,
        w: aca.w,
        stop_reason: aca.stop_reason,
        stop_ratio: aca.stop_ratio,
        entry_evals: aca.entry_evals,
    });
}

/// Partial-pivoting complex128 LU factorization in-place (`n x n` row-major).
fn lu_factor_complex128(a: &mut [f64], n: usize) -> (Vec<usize>, bool) {
    let mut piv: Vec<usize> = (0..n).collect();
    for k in 0..n {
        let mut p_row = k;
        let mut max_abs2 = -1.0_f64;
        for i in k..n {
            let off = 2 * (i * n + k);
            let a2 = a[off] * a[off] + a[off + 1] * a[off + 1];
            if a2 > max_abs2 {
                max_abs2 = a2;
                p_row = i;
            }
        }
        if !max_abs2.is_finite() || max_abs2 <= 1.0e-300 {
            return (piv, false);
        }
        if p_row != k {
            piv.swap(k, p_row);
            for j in 0..n {
                let o1 = 2 * (k * n + j);
                let o2 = 2 * (p_row * n + j);
                a.swap(o1, o2);
                a.swap(o1 + 1, o2 + 1);
            }
        }
        let diag_off = 2 * (k * n + k);
        let dr = a[diag_off];
        let di = a[diag_off + 1];
        let d2 = dr * dr + di * di;
        let inv_dr = dr / d2;
        let inv_di = -di / d2;

        for i in (k + 1)..n {
            let ik = 2 * (i * n + k);
            let ar = a[ik];
            let ai = a[ik + 1];
            let mr = ar * inv_dr - ai * inv_di;
            let mi = ar * inv_di + ai * inv_dr;
            a[ik] = mr;
            a[ik + 1] = mi;

            let row_i = 2 * i * n;
            let row_k = 2 * k * n;
            for j in (k + 1)..n {
                let kj = row_k + 2 * j;
                let ij = row_i + 2 * j;
                let kr = a[kj];
                let ki = a[kj + 1];
                a[ij] -= mr * kr - mi * ki;
                a[ij + 1] -= mr * ki + mi * kr;
            }
        }
    }
    (piv, true)
}

/// Solve `L U x = P b` given factorized `(lu, piv)` where `b` has length `2*n`.
fn lu_solve_complex128(lu: &[f64], piv: &[usize], n: usize, b: &[f64], x: &mut [f64]) {
    // Apply row permutation: x[i] = b[piv[i]]
    for i in 0..n {
        let p = piv[i];
        x[2 * i] = b[2 * p];
        x[2 * i + 1] = b[2 * p + 1];
    }
    // Forward substitution: L y = P b (unit lower triangular)
    for i in 1..n {
        let mut sr = x[2 * i];
        let mut si = x[2 * i + 1];
        let row_i = 2 * i * n;
        for j in 0..i {
            let lr = lu[row_i + 2 * j];
            let li = lu[row_i + 2 * j + 1];
            let xr = x[2 * j];
            let xi = x[2 * j + 1];
            sr -= lr * xr - li * xi;
            si -= lr * xi + li * xr;
        }
        x[2 * i] = sr;
        x[2 * i + 1] = si;
    }
    // Back substitution: U x = y
    for i in (0..n).rev() {
        let mut sr = x[2 * i];
        let mut si = x[2 * i + 1];
        let row_i = 2 * i * n;
        for j in (i + 1)..n {
            let ur = lu[row_i + 2 * j];
            let ui = lu[row_i + 2 * j + 1];
            let xr = x[2 * j];
            let xi = x[2 * j + 1];
            sr -= ur * xr - ui * xi;
            si -= ur * xi + ui * xr;
        }
        let dr = lu[row_i + 2 * i];
        let di = lu[row_i + 2 * i + 1];
        let d2 = dr * dr + di * di;
        x[2 * i] = (sr * dr + si * di) / d2;
        x[2 * i + 1] = (si * dr - sr * di) / d2;
    }
}

/// Build a multi-level 3D RWG H-Matrix handle.
/// Returns `Ok(Box<RwgHmatHandle>)`, or `Err(est_bytes)` if `max_memory_bytes` would be exceeded.
#[allow(clippy::too_many_arguments)]
pub fn rwg_hmat_create_impl(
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
    block_size: usize,
    eta: f64,
    tol: f64,
    max_rank: usize,
    max_memory_bytes: u64,
    n_threads: usize,
) -> Result<Box<RwgHmatHandle>, u64> {
    let eff_threads = n_threads.max(1);
    let tri_o = build_tri_geom(verts, tris, n_tris, 1.0);
    let tri_img = if has_image {
        Some(build_tri_geom(verts, tris, n_tris, -1.0))
    } else {
        None
    };

    let mut edges = Vec::with_capacity(m);
    for idx in 0..m {
        let tp = edge_tp[idx] as usize;
        let op = edge_op[idx] as usize;
        let el = edge_len[idx];
        let rp = [verts[3 * op], verts[3 * op + 1], verts[3 * op + 2]];
        let sc_p = el / tri_o[tp].area;

        let tv = tri_o[tp].v;
        // Midpoint of shared edge (u, v) = 0.5 * (v0 + v1 + v2 - v_op)
        let mid = [
            0.5 * (tv[0][0] + tv[1][0] + tv[2][0] - rp[0]),
            0.5 * (tv[0][1] + tv[1][1] + tv[2][1] - rp[1]),
            0.5 * (tv[0][2] + tv[1][2] + tv[2][2] - rp[2]),
        ];
        let mut lo = [
            tv[0][0].min(tv[1][0]).min(tv[2][0]),
            tv[0][1].min(tv[1][1]).min(tv[2][1]),
            tv[0][2].min(tv[1][2]).min(tv[2][2]),
        ];
        let mut hi = [
            tv[0][0].max(tv[1][0]).max(tv[2][0]),
            tv[0][1].max(tv[1][1]).max(tv[2][1]),
            tv[0][2].max(tv[1][2]).max(tv[2][2]),
        ];

        let tm_raw = edge_tm[idx];
        let (sc_m, rm) = if tm_raw >= 0 {
            let tm = tm_raw as usize;
            let om = edge_om[idx] as usize;
            let rm_v = [verts[3 * om], verts[3 * om + 1], verts[3 * om + 2]];
            for ax in 0..3 {
                if rm_v[ax] < lo[ax] {
                    lo[ax] = rm_v[ax];
                }
                if rm_v[ax] > hi[ax] {
                    hi[ax] = rm_v[ax];
                }
            }
            (-el / tri_o[tm].area, rm_v)
        } else {
            (0.0, [0.0; 3])
        };

        edges.push(EdgeInfo {
            tp,
            tm: tm_raw,
            sc_p,
            sc_m,
            rp,
            rm,
            rp_img: [rp[0], rp[1], -rp[2]],
            rm_img: [rm[0], rm[1], -rm[2]],
            mid,
            lo,
            hi,
        });
    }

    let ctx = RwgMeshCtx {
        tri_o,
        tri_img,
        edges,
        k,
        c_v_re,
        c_v_im,
        c_s_re,
        c_s_im,
        has_image,
        zs_re,
        zs_im,
    };

    let (nodes, leaves, tree_depth) = build_cluster_tree(&ctx.edges, block_size.max(2));
    let n_leaves = leaves.len();

    let mut near_tasks: Vec<NearTask> = Vec::new();
    let mut far_tasks: Vec<FarTask> = Vec::new();
    if !nodes.is_empty() {
        collect_block_tasks(&nodes, 0, 0, eta, k, &mut near_tasks, &mut far_tasks);
    }

    // Honest upfront memory estimate before allocating dense/ACA blocks
    let mut est_near: u64 = 0;
    let mut est_precond: u64 = 0;
    for nt in &near_tasks {
        let nr = nodes[nt.a].idx.len() as u64;
        let nc = nodes[nt.b].idx.len() as u64;
        est_near += 16 * nr * nc;
        if !nt.sym {
            est_precond += 16 * nr * nc;
        }
    }
    let est_rank = (max_rank as u64).min(16);
    let mut est_far: u64 = 0;
    for ft in &far_tasks {
        let nr = nodes[ft.a].idx.len() as u64;
        let nc = nodes[ft.b].idx.len() as u64;
        est_far += 16 * est_rank * (nr + nc);
    }
    let est_total = est_near + est_far + est_precond;
    if max_memory_bytes > 0 && est_total > max_memory_bytes {
        return Err(est_total);
    }

    // Parallel near-block assembly
    let near_mutex: Mutex<Vec<NearBlock>> = Mutex::new(Vec::with_capacity(near_tasks.len()));
    let n_near_tasks = near_tasks.len();
    let near_chunk = (n_near_tasks / (eff_threads * 4)).clamp(1, 8);
    parallel_for_chunks(n_near_tasks, near_chunk, eff_threads, |i0, i1| {
        let mut local: Vec<NearBlock> = Vec::with_capacity(i1 - i0);
        for ti in i0..i1 {
            let nt = &near_tasks[ti];
            let na = &nodes[nt.a];
            let nb = &nodes[nt.b];
            let data = eval_dense_subblock(&ctx, &na.idx, &nb.idx);
            local.push(NearBlock {
                row_idx: na.idx.clone(),
                col_idx: nb.idx.clone(),
                row_leaf: na.leaf_id.unwrap(),
                col_leaf: nb.leaf_id.unwrap(),
                sym: nt.sym,
                data,
            });
        }
        near_mutex.lock().unwrap().extend(local);
    });

    // Parallel far-block ACA compression (with adaptive subdivision if saturated)
    let far_mutex: Mutex<Vec<FarBlock>> = Mutex::new(Vec::with_capacity(far_tasks.len()));
    let extra_near_mutex: Mutex<Vec<NearBlock>> = Mutex::new(Vec::new());
    let n_far_tasks = far_tasks.len();
    let far_chunk = (n_far_tasks / (eff_threads * 4)).clamp(1, 8);
    parallel_for_chunks(n_far_tasks, far_chunk, eff_threads, |i0, i1| {
        let mut local_far: Vec<FarBlock> = Vec::with_capacity(i1 - i0);
        let mut local_near: Vec<NearBlock> = Vec::new();
        for ti in i0..i1 {
            let ft = &far_tasks[ti];
            process_far_task_recursive(
                &ctx,
                &nodes,
                ft.a,
                ft.b,
                ft.sym,
                tol,
                max_rank,
                &mut local_near,
                &mut local_far,
            );
        }
        if !local_far.is_empty() {
            far_mutex.lock().unwrap().extend(local_far);
        }
        if !local_near.is_empty() {
            extra_near_mutex.lock().unwrap().extend(local_near);
        }
    });

    let mut near = near_mutex.into_inner().unwrap();
    near.extend(extra_near_mutex.into_inner().unwrap());
    let mut far = far_mutex.into_inner().unwrap();

    // Deterministic ordering for reproducible matvec & Block-SGS sweeps
    near.sort_unstable_by_key(|b| (b.row_leaf, b.col_leaf));
    far.sort_unstable_by_key(|b| {
        (
            b.row_idx.first().copied().unwrap_or(0),
            b.col_idx.first().copied().unwrap_or(0),
            b.row_idx.len(),
            b.col_idx.len(),
        )
    });

    // Build leaf diagonal LU factors & near-block adjacency for Block-Jacobi / Block-SGS
    let mut diag_block_indices: Vec<Option<usize>> = vec![None; n_leaves];
    let mut near_lower: Vec<Vec<NearAdj>> = (0..n_leaves).map(|_| Vec::new()).collect();
    let mut near_upper: Vec<Vec<NearAdj>> = (0..n_leaves).map(|_| Vec::new()).collect();

    for (bi, nb) in near.iter().enumerate() {
        if nb.row_leaf == nb.col_leaf {
            diag_block_indices[nb.row_leaf] = Some(bi);
        } else {
            let la = nb.row_leaf;
            let lb = nb.col_leaf;
            if lb < la {
                near_lower[la].push(NearAdj {
                    block_idx: bi,
                    other_leaf: lb,
                    transpose: false,
                });
                near_upper[lb].push(NearAdj {
                    block_idx: bi,
                    other_leaf: la,
                    transpose: true,
                });
            } else {
                near_upper[la].push(NearAdj {
                    block_idx: bi,
                    other_leaf: lb,
                    transpose: false,
                });
                near_lower[lb].push(NearAdj {
                    block_idx: bi,
                    other_leaf: la,
                    transpose: true,
                });
            }
        }
    }

    let diag_lu_slots: Mutex<Vec<(usize, DiagLu)>> = Mutex::new(Vec::with_capacity(n_leaves));
    let lu_chunk = (n_leaves / (eff_threads * 4)).clamp(1, 8);
    parallel_for_chunks(n_leaves, lu_chunk, eff_threads, |l0, l1| {
        let mut local = Vec::with_capacity(l1 - l0);
        for li in l0..l1 {
            let node = &nodes[leaves[li]];
            let n = node.idx.len();
            if let Some(bi) = diag_block_indices[li] {
                let mut lu = near[bi].data.clone();
                let (piv, ok) = lu_factor_complex128(&mut lu, n);
                local.push((
                    li,
                    DiagLu {
                        idx: node.idx.clone(),
                        n,
                        lu,
                        piv,
                        ok,
                    },
                ));
            } else {
                local.push((
                    li,
                    DiagLu {
                        idx: node.idx.clone(),
                        n,
                        lu: Vec::new(),
                        piv: Vec::new(),
                        ok: false,
                    },
                ));
            }
        }
        diag_lu_slots.lock().unwrap().extend(local);
    });
    let mut diag_pairs = diag_lu_slots.into_inner().unwrap();
    diag_pairs.sort_unstable_by_key(|p| p.0);
    let diag_lu: Vec<DiagLu> = diag_pairs.into_iter().map(|p| p.1).collect();

    let mut mem_near_bytes: u64 = 0;
    let mut entry_evals: u64 = 0;
    for nb in &near {
        mem_near_bytes += (nb.data.len() * 8) as u64;
        entry_evals += (nb.row_idx.len() * nb.col_idx.len()) as u64;
    }
    let mut mem_far_bytes: u64 = 0;
    for fb in &far {
        mem_far_bytes += ((fb.u.len() + fb.w.len()) * 8) as u64;
        entry_evals += fb.entry_evals;
    }
    let mem_precond_bytes: u64 = diag_lu.iter().map(|d| (d.lu.len() * 8) as u64).sum();

    Ok(Box::new(RwgHmatHandle {
        m,
        n_blocks: n_leaves,
        n_tree_nodes: nodes.len(),
        tree_depth,
        near,
        far,
        diag_lu,
        near_lower,
        near_upper,
        mem_near_bytes,
        mem_far_bytes,
        mem_precond_bytes,
        entry_evals,
    }))
}

impl RwgHmatHandle {
    pub fn stats(&self) -> RwgHmatStatsOut {
        let mut rank_min = u64::MAX;
        let mut rank_max = 0u64;
        let mut rank_sum = 0u64;
        let mut stop_by_tol = 0u64;
        let mut stop_by_max_rank = 0u64;
        let mut stop_by_zero = 0u64;
        let mut stop_ratio_max = 0.0_f64;

        for fb in &self.far {
            let r = fb.rank as u64;
            if r < rank_min {
                rank_min = r;
            }
            if r > rank_max {
                rank_max = r;
            }
            rank_sum += r;
            match fb.stop_reason {
                0 => stop_by_tol += 1,
                1 => stop_by_max_rank += 1,
                _ => stop_by_zero += 1,
            }
            if fb.stop_ratio > stop_ratio_max {
                stop_ratio_max = fb.stop_ratio;
            }
        }
        if self.far.is_empty() {
            rank_min = 0;
        }

        RwgHmatStatsOut {
            n_blocks: self.n_blocks as u64,
            n_tree_nodes: self.n_tree_nodes as u64,
            tree_depth: self.tree_depth as u64,
            n_near: self.near.len() as u64,
            n_far: self.far.len() as u64,
            rank_min,
            rank_max,
            rank_sum,
            stop_by_tol,
            stop_by_max_rank,
            stop_by_zero,
            mem_near_bytes: self.mem_near_bytes,
            mem_far_bytes: self.mem_far_bytes,
            mem_precond_bytes: self.mem_precond_bytes,
            entry_evals: self.entry_evals,
            stop_ratio_max,
        }
    }

    pub fn matvec(&self, x: &[f64], y_out: &mut [f64], n_threads: usize) {
        let m = self.m;
        y_out.fill(0.0);
        if m == 0 {
            return;
        }

        let total_blocks = self.near.len() + self.far.len();
        let eff_threads = if total_blocks < 16 || m < 256 {
            1
        } else {
            n_threads.max(1).min(total_blocks)
        };

        let apply_range = |b0: usize, b1: usize, acc: &mut [f64]| {
            let n_near = self.near.len();
            let mut tmp: Vec<f64> = Vec::new();
            let mut tmp2: Vec<f64> = Vec::new();
            let mut x_loc_q: Vec<f64> = Vec::new();

            for bi in b0..b1 {
                if bi < n_near {
                    let nb = &self.near[bi];
                    let nr = nb.row_idx.len();
                    let nc = nb.col_idx.len();
                    if x_loc_q.len() < 2 * nc {
                        x_loc_q.resize(2 * nc, 0.0);
                    }
                    for j in 0..nc {
                        let gj = nb.col_idx[j];
                        x_loc_q[2 * j] = x[2 * gj];
                        x_loc_q[2 * j + 1] = x[2 * gj + 1];
                    }
                    let row_stride = 2 * nc;
                    for i in 0..nr {
                        let gi = nb.row_idx[i];
                        let row = &nb.data[i * row_stride..(i + 1) * row_stride];
                        let mut sr = 0.0_f64;
                        let mut si = 0.0_f64;
                        for j in 0..nc {
                            let ar = row[2 * j];
                            let ai = row[2 * j + 1];
                            let xr = x_loc_q[2 * j];
                            let xi = x_loc_q[2 * j + 1];
                            sr += ar * xr - ai * xi;
                            si += ar * xi + ai * xr;
                        }
                        acc[2 * gi] += sr;
                        acc[2 * gi + 1] += si;
                    }
                    if nb.sym {
                        for i in 0..nr {
                            let gi = nb.row_idx[i];
                            let xr = x[2 * gi];
                            let xi = x[2 * gi + 1];
                            let row = &nb.data[i * row_stride..(i + 1) * row_stride];
                            for j in 0..nc {
                                let gj = nb.col_idx[j];
                                let ar = row[2 * j];
                                let ai = row[2 * j + 1];
                                acc[2 * gj] += ar * xr - ai * xi;
                                acc[2 * gj + 1] += ar * xi + ai * xr;
                            }
                        }
                    }
                } else {
                    let fb = &self.far[bi - n_near];
                    let rank = fb.rank;
                    if rank == 0 {
                        continue;
                    }
                    let nr = fb.row_idx.len();
                    let nc = fb.col_idx.len();
                    if tmp.len() < 2 * rank {
                        tmp.resize(2 * rank, 0.0);
                    }
                    if x_loc_q.len() < 2 * nc {
                        x_loc_q.resize(2 * nc, 0.0);
                    }
                    for j in 0..nc {
                        let gj = fb.col_idx[j];
                        x_loc_q[2 * j] = x[2 * gj];
                        x_loc_q[2 * j + 1] = x[2 * gj + 1];
                    }
                    // tmp = W @ x[col_idx]
                    for k_i in 0..rank {
                        let w_row = &fb.w[2 * k_i * nc..2 * (k_i + 1) * nc];
                        let mut sr = 0.0_f64;
                        let mut si = 0.0_f64;
                        for j in 0..nc {
                            let wr = w_row[2 * j];
                            let wi = w_row[2 * j + 1];
                            let xr = x_loc_q[2 * j];
                            let xi = x_loc_q[2 * j + 1];
                            sr += wr * xr - wi * xi;
                            si += wr * xi + wi * xr;
                        }
                        tmp[2 * k_i] = sr;
                        tmp[2 * k_i + 1] = si;
                    }
                    // acc[row_idx] += U @ tmp
                    for i in 0..nr {
                        let gi = fb.row_idx[i];
                        let u_row = &fb.u[2 * i * rank..2 * (i + 1) * rank];
                        let mut sr = 0.0_f64;
                        let mut si = 0.0_f64;
                        for k_i in 0..rank {
                            let ur = u_row[2 * k_i];
                            let ui = u_row[2 * k_i + 1];
                            let tr = tmp[2 * k_i];
                            let ti = tmp[2 * k_i + 1];
                            sr += ur * tr - ui * ti;
                            si += ur * ti + ui * tr;
                        }
                        acc[2 * gi] += sr;
                        acc[2 * gi + 1] += si;
                    }
                    if fb.sym {
                        // Symmetric transpose: acc[col_idx] += W^T @ (U^T @ x[row_idx])
                        if tmp2.len() < 2 * rank {
                            tmp2.resize(2 * rank, 0.0);
                        }
                        for v in tmp2.iter_mut().take(2 * rank) {
                            *v = 0.0;
                        }
                        for i in 0..nr {
                            let gi = fb.row_idx[i];
                            let xr = x[2 * gi];
                            let xi = x[2 * gi + 1];
                            let u_row = &fb.u[2 * i * rank..2 * (i + 1) * rank];
                            for k_i in 0..rank {
                                let ur = u_row[2 * k_i];
                                let ui = u_row[2 * k_i + 1];
                                tmp2[2 * k_i] += ur * xr - ui * xi;
                                tmp2[2 * k_i + 1] += ur * xi + ui * xr;
                            }
                        }
                        for k_i in 0..rank {
                            let tr = tmp2[2 * k_i];
                            let ti = tmp2[2 * k_i + 1];
                            let w_row = &fb.w[2 * k_i * nc..2 * (k_i + 1) * nc];
                            for j in 0..nc {
                                let gj = fb.col_idx[j];
                                let wr = w_row[2 * j];
                                let wi = w_row[2 * j + 1];
                                acc[2 * gj] += wr * tr - wi * ti;
                                acc[2 * gj + 1] += wr * ti + wi * tr;
                            }
                        }
                    }
                }
            }
        };

        if eff_threads <= 1 {
            apply_range(0, total_blocks, y_out);
            return;
        }

        let mut partials: Vec<Vec<f64>> = (0..eff_threads).map(|_| vec![0.0_f64; 2 * m]).collect();
        let stride = (total_blocks + eff_threads - 1) / eff_threads;
        std::thread::scope(|scope| {
            for (tid, slot) in partials.iter_mut().enumerate() {
                let b0 = tid * stride;
                let b1 = (b0 + stride).min(total_blocks);
                if b0 >= b1 {
                    continue;
                }
                let f = &apply_range;
                scope.spawn(move || {
                    f(b0, b1, slot);
                });
            }
        });
        for p in &partials {
            for idx in 0..(2 * m) {
                y_out[idx] += p[idx];
            }
        }
    }

    /// Apply preconditioner (`mode = 0`: Block-Jacobi, `mode = 1`: Block-SGS).
    pub fn apply_precond(&self, mode: i32, r: &[f64], z_out: &mut [f64], n_threads: usize) {
        let m = self.m;
        if m == 0 {
            return;
        }
        let n_leaves = self.diag_lu.len();
        if mode == 0 {
            // Block-Jacobi: independent diagonal solves per leaf
            z_out.fill(0.0);
            let eff_threads = if n_leaves < 4 || m < 512 {
                1
            } else {
                n_threads.max(1).min(n_leaves)
            };
            if eff_threads <= 1 {
                let mut rhs_loc = Vec::new();
                let mut sol_loc = Vec::new();
                for d in &self.diag_lu {
                    rhs_loc.resize(2 * d.n, 0.0);
                    sol_loc.resize(2 * d.n, 0.0);
                    for (loc_i, &gi) in d.idx.iter().enumerate() {
                        rhs_loc[2 * loc_i] = r[2 * gi];
                        rhs_loc[2 * loc_i + 1] = r[2 * gi + 1];
                    }
                    if d.ok {
                        lu_solve_complex128(&d.lu, &d.piv, d.n, &rhs_loc, &mut sol_loc);
                    } else {
                        sol_loc.copy_from_slice(&rhs_loc);
                    }
                    for (loc_i, &gi) in d.idx.iter().enumerate() {
                        z_out[2 * gi] = sol_loc[2 * loc_i];
                        z_out[2 * gi + 1] = sol_loc[2 * loc_i + 1];
                    }
                }
            } else {
                let z_ptr = crate::pool::SyncMutPtr(z_out.as_mut_ptr());
                let chunk = (n_leaves / (eff_threads * 2)).clamp(1, 8);
                parallel_for_chunks(n_leaves, chunk, eff_threads, |l0, l1| {
                    let mut rhs_loc = Vec::new();
                    let mut sol_loc = Vec::new();
                    for li in l0..l1 {
                        let d = &self.diag_lu[li];
                        rhs_loc.resize(2 * d.n, 0.0);
                        sol_loc.resize(2 * d.n, 0.0);
                        for (loc_i, &gi) in d.idx.iter().enumerate() {
                            rhs_loc[2 * loc_i] = r[2 * gi];
                            rhs_loc[2 * loc_i + 1] = r[2 * gi + 1];
                        }
                        if d.ok {
                            lu_solve_complex128(&d.lu, &d.piv, d.n, &rhs_loc, &mut sol_loc);
                        } else {
                            sol_loc.copy_from_slice(&rhs_loc);
                        }
                        // Leaves have strictly disjoint global indices -> safe lock-free writes!
                        unsafe {
                            let base = z_ptr.as_ptr();
                            for (loc_i, &gi) in d.idx.iter().enumerate() {
                                *base.add(2 * gi) = sol_loc[2 * loc_i];
                                *base.add(2 * gi + 1) = sol_loc[2 * loc_i + 1];
                            }
                        }
                    }
                });
            }
            return;
        }

        // Mode 1: Block-SGS  (D + L) D^-1 (D + U) z = r
        let mut y = vec![0.0_f64; 2 * m];
        let mut rhs_loc: Vec<f64> = Vec::new();
        let mut sol_loc: Vec<f64> = Vec::new();
        let mut other_loc: Vec<f64> = Vec::new();

        // Forward sweep: y_i = D_i^-1 (r_i - sum_{j < i} Z_{ij} y_j)
        for li in 0..n_leaves {
            let d = &self.diag_lu[li];
            let n = d.n;
            rhs_loc.resize(2 * n, 0.0);
            sol_loc.resize(2 * n, 0.0);
            for (loc_i, &gi) in d.idx.iter().enumerate() {
                rhs_loc[2 * loc_i] = r[2 * gi];
                rhs_loc[2 * loc_i + 1] = r[2 * gi + 1];
            }
            for adj in &self.near_lower[li] {
                let nb = &self.near[adj.block_idx];
                let oj_idx = &self.diag_lu[adj.other_leaf].idx;
                let nj = oj_idx.len();
                other_loc.resize(2 * nj, 0.0);
                for (loc_j, &gj) in oj_idx.iter().enumerate() {
                    other_loc[2 * loc_j] = y[2 * gj];
                    other_loc[2 * loc_j + 1] = y[2 * gj + 1];
                }
                if !adj.transpose {
                    // nb is (li, other_leaf) of shape (n, nj)
                    let stride = 2 * nj;
                    for i in 0..n {
                        let row = &nb.data[i * stride..(i + 1) * stride];
                        let mut sr = 0.0_f64;
                        let mut si = 0.0_f64;
                        for j in 0..nj {
                            let ar = row[2 * j];
                            let ai = row[2 * j + 1];
                            let yr = other_loc[2 * j];
                            let yi = other_loc[2 * j + 1];
                            sr += ar * yr - ai * yi;
                            si += ar * yi + ai * yr;
                        }
                        rhs_loc[2 * i] -= sr;
                        rhs_loc[2 * i + 1] -= si;
                    }
                } else {
                    // nb is (other_leaf, li) of shape (nj, n), multiply by B^T
                    let stride = 2 * n;
                    for j in 0..nj {
                        let yr = other_loc[2 * j];
                        let yi = other_loc[2 * j + 1];
                        let row = &nb.data[j * stride..(j + 1) * stride];
                        for i in 0..n {
                            let ar = row[2 * i];
                            let ai = row[2 * i + 1];
                            rhs_loc[2 * i] -= ar * yr - ai * yi;
                            rhs_loc[2 * i + 1] -= ar * yi + ai * yr;
                        }
                    }
                }
            }
            if d.ok {
                lu_solve_complex128(&d.lu, &d.piv, n, &rhs_loc, &mut sol_loc);
            } else {
                sol_loc.copy_from_slice(&rhs_loc);
            }
            for (loc_i, &gi) in d.idx.iter().enumerate() {
                y[2 * gi] = sol_loc[2 * loc_i];
                y[2 * gi + 1] = sol_loc[2 * loc_i + 1];
            }
        }

        // Backward sweep: z_i = y_i - D_i^-1 (sum_{j > i} Z_{ij} z_j)
        z_out.fill(0.0);
        for li in (0..n_leaves).rev() {
            let d = &self.diag_lu[li];
            let n = d.n;
            if self.near_upper[li].is_empty() {
                for &gi in &d.idx {
                    z_out[2 * gi] = y[2 * gi];
                    z_out[2 * gi + 1] = y[2 * gi + 1];
                }
                continue;
            }
            rhs_loc.resize(2 * n, 0.0);
            for v in rhs_loc.iter_mut().take(2 * n) {
                *v = 0.0;
            }
            sol_loc.resize(2 * n, 0.0);
            for adj in &self.near_upper[li] {
                let nb = &self.near[adj.block_idx];
                let oj_idx = &self.diag_lu[adj.other_leaf].idx;
                let nj = oj_idx.len();
                other_loc.resize(2 * nj, 0.0);
                for (loc_j, &gj) in oj_idx.iter().enumerate() {
                    other_loc[2 * loc_j] = z_out[2 * gj];
                    other_loc[2 * loc_j + 1] = z_out[2 * gj + 1];
                }
                if !adj.transpose {
                    let stride = 2 * nj;
                    for i in 0..n {
                        let row = &nb.data[i * stride..(i + 1) * stride];
                        let mut sr = 0.0_f64;
                        let mut si = 0.0_f64;
                        for j in 0..nj {
                            let ar = row[2 * j];
                            let ai = row[2 * j + 1];
                            let zr = other_loc[2 * j];
                            let zi = other_loc[2 * j + 1];
                            sr += ar * zr - ai * zi;
                            si += ar * zi + ai * zr;
                        }
                        rhs_loc[2 * i] += sr;
                        rhs_loc[2 * i + 1] += si;
                    }
                } else {
                    let stride = 2 * n;
                    for j in 0..nj {
                        let zr = other_loc[2 * j];
                        let zi = other_loc[2 * j + 1];
                        let row = &nb.data[j * stride..(j + 1) * stride];
                        for i in 0..n {
                            let ar = row[2 * i];
                            let ai = row[2 * i + 1];
                            rhs_loc[2 * i] += ar * zr - ai * zi;
                            rhs_loc[2 * i + 1] += ar * zi + ai * zr;
                        }
                    }
                }
            }
            if d.ok {
                lu_solve_complex128(&d.lu, &d.piv, n, &rhs_loc, &mut sol_loc);
            } else {
                sol_loc.copy_from_slice(&rhs_loc);
            }
            for (loc_i, &gi) in d.idx.iter().enumerate() {
                z_out[2 * gi] = y[2 * gi] - sol_loc[2 * loc_i];
                z_out[2 * gi + 1] = y[2 * gi + 1] - sol_loc[2 * loc_i + 1];
            }
        }
    }

    /// Extract up to `k_keep` largest-magnitude entries per row directly from
    /// the already-computed exact `near` blocks (zero extra kernel evaluations).
    /// Always retains the diagonal entry `(i, i)`. Returns total emitted NNZ.
    pub fn extract_near_topk(
        &self,
        k_keep: usize,
        rows_out: &mut [i32],
        cols_out: &mut [i32],
        vals_out: &mut [f64],
        n_threads: usize,
    ) -> usize {
        let m = self.m;
        if m == 0 || k_keep == 0 {
            return 0;
        }
        let n_leaves = self.diag_lu.len();
        let mut diag_block_for_leaf: Vec<Option<usize>> = vec![None; n_leaves];
        let mut diag_inv_abs: Vec<f64> = vec![1.0_f64; m];
        for (bi, nb) in self.near.iter().enumerate() {
            if nb.row_leaf == nb.col_leaf {
                diag_block_for_leaf[nb.row_leaf] = Some(bi);
                let nc = nb.col_idx.len();
                for (i_loc, &gi) in nb.row_idx.iter().enumerate() {
                    if i_loc < nc && nb.col_idx[i_loc] == gi {
                        let off = (i_loc * nc + i_loc) * 2;
                        let vr = nb.data[off];
                        let vi = nb.data[off + 1];
                        let mag = (vr * vr + vi * vi).sqrt();
                        if mag > 1.0e-30 {
                            diag_inv_abs[gi] = 1.0 / mag;
                        }
                    }
                }
            }
        }

        // Parallel per-leaf extraction into per-leaf buckets, then deterministic copy
        let eff_threads = if n_leaves < 4 || m < 512 {
            1
        } else {
            n_threads.max(1).min(n_leaves)
        };
        let buckets: Mutex<Vec<(usize, Vec<(i32, i32, f64, f64)>)>> =
            Mutex::new(Vec::with_capacity(n_leaves));
        let chunk = (n_leaves / (eff_threads * 2)).clamp(1, 8);
        parallel_for_chunks(n_leaves, chunk, eff_threads, |l0, l1| {
            let mut local_out: Vec<(usize, Vec<(i32, i32, f64, f64)>)> =
                Vec::with_capacity(l1 - l0);
            let mut row_cands: Vec<(usize, f64, f64, f64)> = Vec::new();
            for li in l0..l1 {
                let d = &self.diag_lu[li];
                let nr = d.n;
                let mut leaf_entries: Vec<(i32, i32, f64, f64)> =
                    Vec::with_capacity(nr * k_keep.min(nr.max(1) * 4));
                let diag_bi = diag_block_for_leaf[li];

                for i_loc in 0..nr {
                    let gi = d.idx[i_loc];
                    row_cands.clear();
                    let mut diag_val = (0.0_f64, 0.0_f64);
                    let mut has_diag = false;

                    // Diagonal block entries (ranked by equilibrated |Z_ij|^2 / |Z_jj|)
                    if let Some(bi) = diag_bi {
                        let nb = &self.near[bi];
                        let nc = nb.col_idx.len();
                        let row = &nb.data[i_loc * 2 * nc..(i_loc + 1) * 2 * nc];
                        for j_loc in 0..nc {
                            let gj = nb.col_idx[j_loc];
                            let vr = row[2 * j_loc];
                            let vi = row[2 * j_loc + 1];
                            if gj == gi {
                                diag_val = (vr, vi);
                                has_diag = true;
                            } else {
                                let score = (vr * vr + vi * vi) * diag_inv_abs[gj];
                                row_cands.push((gj, vr, vi, score));
                            }
                        }
                    }

                    // Off-diagonal near blocks touching leaf `li`
                    for adj in self.near_lower[li].iter().chain(self.near_upper[li].iter()) {
                        let nb = &self.near[adj.block_idx];
                        if !adj.transpose {
                            let nc = nb.col_idx.len();
                            let row = &nb.data[i_loc * 2 * nc..(i_loc + 1) * 2 * nc];
                            for j_loc in 0..nc {
                                let gj = nb.col_idx[j_loc];
                                let vr = row[2 * j_loc];
                                let vi = row[2 * j_loc + 1];
                                let score = (vr * vr + vi * vi) * diag_inv_abs[gj];
                                row_cands.push((gj, vr, vi, score));
                            }
                        } else {
                            // nb is (other_leaf, li) of shape (nj, nr); column `i_loc`
                            let nj = nb.row_idx.len();
                            let stride = 2 * nr;
                            for j_loc in 0..nj {
                                let gj = nb.row_idx[j_loc];
                                let off = j_loc * stride + 2 * i_loc;
                                let vr = nb.data[off];
                                let vi = nb.data[off + 1];
                                let score = (vr * vr + vi * vi) * diag_inv_abs[gj];
                                row_cands.push((gj, vr, vi, score));
                            }
                        }
                    }

                    if has_diag {
                        leaf_entries.push((gi as i32, gi as i32, diag_val.0, diag_val.1));
                    }
                    let rem = if has_diag {
                        k_keep.saturating_sub(1)
                    } else {
                        k_keep
                    };
                    if rem > 0 && !row_cands.is_empty() {
                        if row_cands.len() > rem {
                            row_cands.select_nth_unstable_by(rem, |a, b| b.3.total_cmp(&a.3));
                            row_cands.truncate(rem);
                        }
                        for &(gj, vr, vi, _) in &row_cands {
                            leaf_entries.push((gi as i32, gj as i32, vr, vi));
                        }
                    }
                }
                local_out.push((li, leaf_entries));
            }
            buckets.lock().unwrap().extend(local_out);
        });

        let mut all_buckets = buckets.into_inner().unwrap();
        all_buckets.sort_unstable_by_key(|p| p.0);

        let cap = rows_out.len().min(cols_out.len()).min(vals_out.len() / 2);
        let mut pos = 0usize;
        for (_, entries) in all_buckets {
            for (r, c, vr, vi) in entries {
                if pos >= cap {
                    return pos;
                }
                rows_out[pos] = r;
                cols_out[pos] = c;
                vals_out[2 * pos] = vr;
                vals_out[2 * pos + 1] = vi;
                pos += 1;
            }
        }
        pos
    }
}
